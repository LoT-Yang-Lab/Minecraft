"""第六步：在 R1 → R2 → R3 三个空间任务块上连续训练三类 Agent，记录真实反馈和首取区域。"""

import argparse
import gzip
import hashlib
import json
import math
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.organization_experiment.common import load_world, parse_beam_width
from script.organization_experiment.train import AGENTS, LEARNING_PARAMS, SHARED_PARAMS, run_repeat
from script.spatial_experiment.step1_screen_tasks import REGIONS, TEMPLATES

BLOCKS = REGIONS
DATA_DIR = ROOT / "data/spatial_experiment"
SELECTION = DATA_DIR / "advantage_6/selected_30_per_region.csv"
SEED = 2026112606


def train(input_path, output_dir, repeats=100, workers=8, seed=SEED, beam_width=1):
    """每个重复训练独立模型，每块用完全部入选题，块内随机排列，块间保留 Q。"""
    if min(workers, repeats) < 1 or seed < 0:
        raise ValueError("进程数、重复数须为正整数，种子须为非负整数")
    if beam_width is not None and beam_width != 1:
        raise ValueError("空间实验比较束宽 1 和不限宽两种条件")
    input_path, output_dir = Path(input_path), Path(output_dir)
    tasks = pd.read_csv(input_path)
    tasks = tasks.loc[tasks.outcome.isin(BLOCKS)].sort_values("task_id").copy()
    quotas = pd.crosstab(tasks.outcome, tasks.template).reindex(index=BLOCKS, columns=TEMPLATES, fill_value=0)
    if (tasks.task_id.duplicated().any() or quotas.to_numpy().min() <= 0
            or quotas.to_numpy().min() != quotas.to_numpy().max() or quotas.to_numpy().sum() != len(tasks)):
        raise ValueError("R1、R2、R3 须使用不同题号，且三个块内两种模板的题数须相等")
    tasks["category"] = tasks.outcome
    block_size = int(quotas.iloc[0].sum())

    # 开局空背包，仅三个取件格产生可选区域。这个物理条件对所有 Agent 一致。
    world, _ = load_world()
    task_info = {}
    for task in tasks.itertuples(index=False):
        available = {world.room_regions[world.cell_rooms[cell]] for cell in (task.A1, task.A2, task.A3)}
        task_info[task.task_id] = dict(layout_id=task.layout_id, template=task.template,
                                       template_region=task.template_region, available_regions="|".join(sorted(available)))

    run = partial(run_repeat, tasks=tasks, per_block=block_size, seed=seed, beam_width=beam_width, blocks=BLOCKS)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir) as temporary:
        stage = Path(temporary)
        results = []
        repeat_ids = range(1, repeats + 1)
        with ExitStack() as stack:
            logs = stack.enter_context(gzip.open(stage / "training_traces.jsonl.gz", "wt",
                                                 encoding="utf-8", compresslevel=4))
            if repeats > 1 and workers > 1:
                pool = stack.enter_context(ProcessPoolExecutor(max_workers=min(workers, repeats)))
                runs = pool.map(run, repeat_ids)
            else:
                runs = map(run, repeat_ids)
            for repeat, (rows, traces) in enumerate(runs, 1):
                for row, trace in zip(rows, traces, strict=True):
                    info = task_info[row["task_id"]]
                    row.update(info)
                    if row["first_region"] not in info["available_regions"].split("|"):
                        raise ValueError("首次实际取件发生在开局无货可取的区域")
                    if row["agent"] == "Location":
                        # 单局可能重复进入一个区域。Agent 会在结算时将这些调用的全部反馈归给该区。
                        returns = trace["learning"]["returns"]
                        if set(returns) != set(REGIONS) or not math.isclose(
                            sum(returns.values()), row["reward"], abs_tol=1e-9
                        ):
                            raise ValueError("三个区域的归属回报应覆盖全部环境反馈")
                        first_call = trace["calls"][0]
                        if (first_call["selected"] != row["first_region"]
                                or "|".join(first_call["available"]) != row["available_regions"]):
                            raise ValueError("开局的实际区域调用与首取观测或可选区域不符")
                        for region in REGIONS:
                            row[f"return_{region.lower()}"] = returns[region]
                    trace.update(info)
                    logs.write(json.dumps(trace, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
                results.extend(rows)
                if repeat == repeats or repeat % 10 == 0:
                    print(f"已记录 {repeat}/{repeats} 次独立重复。", flush=True)

        # 只有全部重复完成后再发布 CSV、压缩逐步轨迹和配置。
        pd.DataFrame(results).to_csv(stage / "training_trials.csv", index=False)
        manifest = dict(
            blocks=BLOCKS, tasks_per_block=block_size, per_template=int(quotas.iloc[0, 0]),
            repeats=repeats, agents=list(AGENTS), beam_width=beam_width, **SHARED_PARAMS, **LEARNING_PARAMS,
            q_initial=0, seed=seed, task_source=str(input_path), task_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
            task_order="先按题号排序，各重复独立、各块内不放回打乱；三类 Agent 共享该重复题序，各自执行和学习。",
            available_regions="本局空背包时在物理上可首取的区域；该集合由三个取件格的位置确定。",
            step_columns=["action", "item", "next_cell", "cost", "reward"],
        )
        (stage / "training_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        for name in ("training_traces.jsonl.gz", "training_trials.csv", "training_manifest.json"):
            (stage / name).replace(output_dir / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SELECTION, help="区域入选题单")
    parser.add_argument("--beam-width", type=parse_beam_width, default=1, metavar="{1,unlimited}")
    parser.add_argument("--output-dir", type=Path, help="默认按搜索宽度分别保存")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    directory = DATA_DIR / "experiment"
    if args.beam_width is None:
        directory = directory / "unlimited"
    train(args.input, args.output_dir or directory, args.repeats, args.workers, args.seed, args.beam_width)

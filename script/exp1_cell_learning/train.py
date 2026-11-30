"""在格子级实验一题库中，按配送结构、优势档、布局逐层抽题，比较两个训练块。"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from script.exp1_task_selection.experiment_map import MAP_PATH
from script.world_executions.step1_run import PARAMS


DATA = ROOT / "data" / "exp1_cell_learning"
DEFAULT_SEED = 20261126
ORDERS = {"P_then_B": ("Package", "Batch"), "B_then_P": ("Batch", "Package")}
TRIAL_FIELDS = (
    "block_length", "order", "alpha", "repeat", "trial", "block", "block_trial", "structure_group",
    "step_gap", "selection_rank", "level2", "level0", "agent", "behavior", "events", "n_steps",
    "reward", "programs", "q_before", "q_after", "p_package_after", "p_batch_after", "region_returns",
)


def sample_schedules(bank, lengths, repeats, seed):
    """一次生成所有配对题序；同一 repeat 的两个方向只交换阶段，各块长度共用阶段前缀。"""
    if not lengths or len(set(lengths)) != len(lengths) or min(lengths) < 1 or repeats < 1 or seed < 0:
        raise ValueError("块长须各不相同且为正，重复数须为正，种子须非负")
    # 一个格子对应一个已选布局，布局只有一道原始具体题。通过三维索引显式地均匀抽取三个层次。
    structures = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "X", "XI")
    index = pd.MultiIndex.from_product(
        [structures, range(1, 8), range(1, 6)], names=["structure_group", "abs_gap", "selection_rank"]
    )
    cubes = {}
    if len(bank) != 700 or bank.level2.nunique() != 700 or bank.level0.nunique() != 700:
        raise ValueError("两侧合计须有 700 个不同的格子级 level2 和 700 个具体任务")
    for name, sign in (("Package", 1), ("Batch", -1)):
        subset = bank.loc[bank.step_gap * sign > 0].copy()
        subset["abs_gap"] = subset.step_gap.abs()
        ids = subset.set_index(index.names, verify_integrity=True).level0.reindex(index)
        if ids.isna().any() or not subset.favored.eq(name).all():
            raise ValueError(f"{name} 题库的方向、配送结构、优势档或每格 5 个布局不完整")
        cubes[name] = ids.to_numpy(dtype=np.int64).reshape(10, 7, 5)

    records = []
    for repeat in range(1, repeats + 1):
        # 各侧独立有放回；先生成最长的一份，30 局条件可复用同侧 60 局的前 30 题。
        blocks = {}
        for stream, (name, cube) in enumerate(cubes.items(), start=1):
            rng = np.random.default_rng([seed, repeat, 0, stream])
            group, gap, rank = rng.integers(0, cube.shape, size=(max(lengths), 3)).T
            blocks[name] = cube[group, gap, rank].tolist()
        for length in lengths:
            for order, names in ORDERS.items():
                for phase, name in enumerate(names):
                    for block_trial, level0 in enumerate(blocks[name][:length], start=1):
                        trial = phase * length + block_trial
                        records.append((length, order, repeat, trial, name, block_trial, level0))
    schedule = pd.DataFrame(records, columns=[
        "block_length", "order", "repeat", "trial", "block", "block_trial", "level0"
    ])
    fields = ["level0", "level2", "structure_group", "step_gap", "selection_rank"]
    return schedule.merge(bank[fields], on="level0", validate="many_to_one", sort=False)


def _initialize_worker(tasks, seed):
    global _tasks, _training_seed
    _tasks, _training_seed = tasks, seed


def _simulate(job):
    from script.exp1_cell_learning.execution import run_episodes

    _, _, repeat, alpha, level0s = job
    return run_episodes(_tasks, level0s, alpha=alpha, seed=_training_seed, repeat=repeat)


def train(bank_path, output, *, lengths, alphas, repeats, seed, workers):
    from script.exp1_cell_learning.execution import prepare_execution

    if (not alphas or len(set(alphas)) != len(alphas) or any(not 0 <= alpha <= 1 for alpha in alphas)
            or workers < 1):
        raise ValueError("学习率须互不相同且在 [0,1] 内，并行数须为正")
    bank = pd.read_csv(bank_path)
    schedule = sample_schedules(bank, lengths, repeats, seed)
    task_meta = bank.set_index("level0")[["structure_group", "step_gap", "selection_rank", "level2"]].to_dict("index")
    jobs = []
    for (length, order, repeat), group in schedule.groupby(["block_length", "order", "repeat"], sort=False):
        level0s = group.sort_values("trial").level0.to_list()
        for alpha in alphas:
            jobs.append((length, order, repeat, alpha, level0s))

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory, threadpool_limits(limits=1, user_api="blas"):
        temp = Path(directory)
        schedule.to_csv(temp / "schedules.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1})
        print(f"已排好 {len(schedule):,} 个试次位置，正在按实验地图还原 {len(bank)} 道题", flush=True)
        tasks = prepare_execution(bank)
        print(f"开始 {len(jobs):,} 次独立初始化的训练，每次在两个 block 间连续学习", flush=True)
        count = 0
        with (gzip.open(temp / "trials.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=1) as stream,
              ProcessPoolExecutor(max_workers=min(workers, len(jobs)), initializer=_initialize_worker,
                                  initargs=(tasks, seed)) as pool):
            writer = csv.DictWriter(stream, fieldnames=TRIAL_FIELDS)
            writer.writeheader()
            for finished, (job, rows) in enumerate(zip(jobs, pool.map(_simulate, jobs), strict=True), 1):
                length, order, repeat, alpha, level0s = job
                if len(rows) != len(level0s) * 3:
                    raise ValueError(f"第 {repeat} 次重复三种 Agent 的逐局记录不齐")
                for row in rows:
                    trial = row["trial"]
                    level0 = row["level0"]
                    if level0 != level0s[trial - 1]:
                        raise ValueError("实际任务与配对排程不一致")
                    block_num, within = divmod(trial - 1, length)
                    writer.writerow(dict(block_length=length, order=order, alpha=alpha, repeat=repeat,
                                         block=ORDERS[order][block_num], block_trial=within + 1,
                                         **task_meta[level0], **row))
                count += len(rows)
                if finished % 200 == 0 or finished == len(jobs):
                    print(f"已完成 {finished:,}/{len(jobs):,} 个训练条件与重复组合", flush=True)
        settings = dict(
            source_bank=bank_path.name, bank_sha256=hashlib.sha256(bank_path.read_bytes()).hexdigest(),
            map=str(MAP_PATH.relative_to(ROOT)), map_sha256=hashlib.sha256(MAP_PATH.read_bytes()).hexdigest(),
            blocks=ORDERS, block_lengths=list(lengths), repeats=repeats, alphas=list(alphas), seed=seed,
            sampling="每局独立有放回：均匀抽 10 种结构、7 档绝对步差、5 个布局，再取该布局的原始具体任务",
            paired="三个 Agent 和学习率共享排程；反序只换整块；短块是长块的同阶段前缀",
            execution="每个 Agent 逐格运行同一 DeliveryEnv，观测环境反馈并于终局结算",
            agents=["Basic", "Object", "Location"], initial_q=0.0, beta=1.0, beam_width=1, fixed_ties=True,
            **PARAMS, scheduled_positions=len(schedule), trial_records=count,
        )
        (temp / "settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for path in temp.iterdir():
            path.replace(output / path.name)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=DATA / "task_bank.csv")
    parser.add_argument("--output-dir", type=Path, default=DATA)
    parser.add_argument("--block-lengths", type=int, nargs="+", default=[30, 60])
    parser.add_argument("--alphas", type=float, nargs="+", default=[.1, .2, .3])
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    total = train(args.bank, args.output_dir, lengths=args.block_lengths, alphas=args.alphas,
                  repeats=args.repeats, seed=args.seed, workers=args.workers)
    print(f"已保存 {total:,} 条 Agent 逐局记录：{args.output_dir}", flush=True)

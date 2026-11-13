"""按固定 SR 执行器的真实期望净收益复核三个纯结构任务集。"""

import argparse
import csv
import hashlib
import json
import shutil
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from cognitivemap.legacy_agent import normative
from cognitivemap.legacy_agent.schemas import SCHEMAS, SCHEMA_UNITS
from cognitivemap.legacy_agent.sr_controller import SRController
from cognitivemap.task import DeliveryEnv


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAP = ROOT / "data/maps/rooms_center_001"
SOURCE_SCHEMAS = {"package": "Package-all", "batch": "Batch", "free": "Free"}


def filter_tasks(source_dir, output_dir, layout_path, step_cost=0.1, cognitive_cost=0.02):
    """保留源类别模式唯一占优的任务，源文件和任务标识保持原样。"""
    source_dir, output_dir, layout_path = Path(source_dir), Path(output_dir), Path(layout_path)
    with (source_dir / "package.csv").open(encoding="utf-8", newline="") as file:
        first = next(csv.DictReader(file))
    env = DeliveryEnv(layout_path, first, completion_bonus=100, step_cost=step_cost)
    sr = SRController(action_cost=step_cost)
    sr.reset(env.neighbors)
    navigation_steps = normative.build_navigation_steps(sr)
    cells = {tuple(cell): index for index, cell in enumerate(env.cells)}
    penalties = np.asarray([SCHEMA_UNITS[schema] for schema in SCHEMAS]) * cognitive_cost
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "navigation_steps.npy", navigation_steps)
    shutil.copyfile(layout_path, output_dir / "grid_layout.json")
    audit_fields = [
        "task_id", "layout_id", "trial_id", "class", "source_schema", "accepted", "best_schemas", "margin",
        *[field for kind in SOURCE_SCHEMAS for field in (f"{kind}_steps", f"{kind}_return")],
    ]
    classes, source_hashes = {}, {}
    start = time.perf_counter()
    with (output_dir / "audit.csv").open("w", encoding="utf-8", newline="") as audit_file:
        audit_writer = csv.DictWriter(audit_file, fieldnames=audit_fields)
        audit_writer.writeheader()
        for kind, schema in SOURCE_SCHEMAS.items():
            path = source_dir / f"{kind}.csv"
            source_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            counts = {
                "source_count": 0, "accepted_count": 0, "rejected_count": 0,
                "strict_mismatch_count": 0, "tie_count": 0,
                "best_schema_counts": {name: 0 for name in SCHEMAS},
            }
            layouts, trials, accepted_layouts, accepted_trials = set(), set(), set(), set()
            schema_index = SCHEMAS.index(schema)
            with ExitStack() as stack:
                source = stack.enter_context(path.open(encoding="utf-8", newline=""))
                output = stack.enter_context((output_dir / path.name).open("w", encoding="utf-8", newline=""))
                reader = csv.DictReader(source)
                writer = csv.DictWriter(output, fieldnames=reader.fieldnames)
                writer.writeheader()
                for row in reader:
                    env.start_pos = cells[int(row["player_row"]), int(row["player_col"])]
                    env.targets = {
                        goal: cells[int(row[f"{goal}_row"]), int(row[f"{goal}_col"])]
                        for goal in ("A1", "A2", "A3", "B1", "B2", "B3")
                    }
                    values = normative.build_initial_values(env, sr, navigation_steps, cognitive_cost)
                    steps = (env.completion_bonus - penalties - values) / step_cost
                    best = np.isclose(values, values.max(), rtol=0, atol=1e-10)
                    accepted = bool(best.sum() == 1 and best[schema_index])
                    counts["source_count"] += 1
                    counts["accepted_count"] += int(accepted)
                    layouts.add(row["layout_id"])
                    trials.add(row["trial_id"])
                    for name, selected in zip(SCHEMAS, best):
                        counts["best_schema_counts"][name] += int(selected)
                    if accepted:
                        writer.writerow(row)
                        accepted_layouts.add(row["layout_id"])
                        accepted_trials.add(row["trial_id"])
                    elif best.sum() > 1:
                        counts["tie_count"] += 1
                    else:
                        counts["strict_mismatch_count"] += 1
                    audit_writer.writerow({
                        **{name: row[name] for name in ("task_id", "layout_id", "trial_id", "class")},
                        "source_schema": schema, "accepted": int(accepted),
                        "best_schemas": "+".join(name for name, selected in zip(SCHEMAS, best) if selected),
                        "margin": float(values[schema_index] - np.delete(values, schema_index).max()),
                        **{f"{name}_steps": float(steps[i]) for i, name in enumerate(SOURCE_SCHEMAS)},
                        **{f"{name}_return": float(values[i]) for i, name in enumerate(SOURCE_SCHEMAS)},
                    })
                    if counts["source_count"] % 10000 == 0:
                        print(f"{kind}: {counts['source_count']} 已复核，保留 {counts['accepted_count']}，"
                              f"用时 {time.perf_counter() - start:.1f}s", flush=True)
            counts.update({
                "rejected_count": counts["source_count"] - counts["accepted_count"],
                "acceptance_rate": counts["accepted_count"] / counts["source_count"] if counts["source_count"] else 0.0,
                "source_layout_count": len(layouts), "accepted_layout_count": len(accepted_layouts),
                "source_trial_count": len(trials), "accepted_trial_count": len(accepted_trials),
            })
            classes[kind] = counts
            print(f"{kind}: {counts['source_count']} → {counts['accepted_count']}，"
                  f"异类最优 {counts['strict_mismatch_count']}，并列 {counts['tie_count']}", flush=True)

    paths = {
        "filter": Path(__file__).resolve(), "normative": Path(normative.__file__),
        "sr": ROOT / "src/cognitivemap/legacy_agent/sr_controller.py",
        "schemas": ROOT / "src/cognitivemap/legacy_agent/schemas.py",
    }
    summary = {
        "source_dir": str(source_dir.resolve()), "layout_path": str(layout_path.resolve()),
        "layout_sha256": hashlib.sha256(layout_path.read_bytes()).hexdigest(),
        "source_files_sha256": source_hashes,
        "code_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
        "navigation_steps_sha256": hashlib.sha256((output_dir / "navigation_steps.npy").read_bytes()).hexdigest(),
        "step_cost": step_cost, "cognitive_cost": cognitive_cost, "completion_bonus": env.completion_bonus,
        "gamma_sr": sr.gamma, "navigation_action_cost": sr.action_cost, "navigation_goal_reward": sr.goal_reward,
        "schemas": list(SCHEMAS), "cognitive_units": SCHEMA_UNITS,
        "source_count": sum(row["source_count"] for row in classes.values()),
        "accepted_count": sum(row["accepted_count"] for row in classes.values()),
        "rejected_count": sum(row["rejected_count"] for row in classes.values()),
        "classes": classes,
        "selection_rule": "目标取 raw SR 最大值，动作取单目标 Q 最大值；np.isclose(rtol=0,atol=1e-10) 并列均匀",
        "return_rule": "100-step_cost*期望移动与交互步数-cognitive_cost*固定认知单元数；Package保持取送承诺",
        "acceptance_rule": "源结构对应模式必须唯一取得最高真实期望净收益；异类最优和所有并列均剔除，不重分配",
        "audit_rule": "只使用固定地图和执行规则，不使用学习权重、预测Q、训练/测试选择结果",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    table = "\n".join(
        f"| {kind} | {stats['source_count']} | {stats['accepted_count']} | {stats['strict_mismatch_count']} | "
        f"{stats['tie_count']} | {stats['acceptance_rate']:.2%} |"
        for kind, stats in classes.items()
    )
    (output_dir / "README.md").write_text(f"""# 固定执行器收益复核任务集

原始 `structure_tasks` 的三类任务首先满足对应结构的全局物理最短顺序唯一占优。
本目录在该条件上进一步要求：同名固定模式的**真实期望净收益唯一最高**。

| 来源 | 原始任务 | 保留 | 异类唯一最优 | 并列最优 | 保留率 |
|---|---:|---:|---:|---:|---:|
{table}

## 执行与筛选

- 移动和交互成本 `{step_cost}`；认知单位成本 `{cognitive_cost}`；成功奖金 `100`。
- Package-all、Batch、Free 分别扣 `3/2/6` 个认知单元。
- 按当前 SR 最大 Q 动作策略求解目标导航期望步数；目标按 raw SR 最大值选择，并列均匀。
- Package 选中 A 后必须完成对应 B；Batch 先全部 A 再全部 B；Free 每次从合法事件中选择。
- 完整期望包含所有目标与动作并列分支；源类别模式必须唯一占优，否则剔除，不改投其他类别。

## 文件与使用

`package.csv`、`batch.csv`、`free.csv` 仅含通过复核的源行，保留原始列、ID和物理最优分类。
`audit.csv` 包含所有源任务三个模式的期望步数、净收益、最优模式、源模式领先差与接受标记。
`navigation_steps.npy` 保存本次导航期望步数矩阵；`grid_layout.json` 为地图快照；`summary.json` 保存参数、计数和输入/代码指纹。

运行 `python script/filter_execution_tasks.py` 可按默认参数重建。本步骤未重新采样、未调整类间数量，也未重新训练模型。
本目录是执行器对齐后的子集；源任务集保留用于复核，不依据模型预测或测试成绩删任务。
""", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_MAP / "structure_tasks")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MAP / "execution_tasks")
    parser.add_argument("--layout-path", type=Path, default=DEFAULT_MAP / "grid_layout.json")
    parser.add_argument("--step-cost", type=float, default=0.1)
    parser.add_argument("--cognitive-cost", type=float, default=0.02)
    args = parser.parse_args()
    summary = filter_tasks(args.source_dir, args.output_dir, args.layout_path, args.step_cost, args.cognitive_cost)
    print(f"总计 {summary['source_count']} → {summary['accepted_count']}，剔除 {summary['rejected_count']}")


if __name__ == "__main__":
    main()

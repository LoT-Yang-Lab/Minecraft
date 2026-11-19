"""为分析4抽取相对Free期望收益优势至少20%的20个Package和20个Batch任务。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cognitivemap.legacy_agent import SRController, build_navigation_steps
from cognitivemap.legacy_agent.task_filter import classify_execution
from cognitivemap.task import DeliveryEnv
from cognitivemap.task.optimal import EVENTS, classify_cost_interval
from script.build_classification_dataset import sample_layouts


BASE = ROOT / "data/maps/rooms_center_001"


def select_tasks(source_dir=BASE / "grid_tasks",
                 output_dir=BASE / "task_classification/sequential_selection",
                 per_class=20, min_ratio=0.2, seed=0):
    """仅从训练侧筛选，按布局轮转抽样，再独立重算全局类别与三模式期望收益。"""
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    source = json.loads((source_dir / "summary.json").read_text())
    split = json.loads((source_dir / "split.json").read_text())
    kinds, units = ("package", "batch", "free"), np.asarray([3, 2, 6])
    bonus, step_cost, cognitive_cost = (source[key] for key in
                                      ("completion_bonus", "step_cost", "cognitive_cost"))
    rows, capacity = [], {}
    for index, kind in enumerate(kinds[:2]):
        with (source_dir / f"{kind}.csv").open(newline="", encoding="utf-8") as file:
            pool = [row for row in csv.DictReader(file) if row["split"] == "train"]
        eligible = []
        for row in pool:
            steps = np.asarray([float(row[f"greedy_steps_{mode}"]) for mode in kinds])
            rewards = bonus - step_cost * steps - cognitive_cost * units
            ratio = (rewards.max() - rewards[2]) / rewards.max()
            if ratio >= min_ratio:
                eligible.append(row)
        capacity[kind] = {"train_count": len(pool), "eligible_count": len(eligible),
                          "eligible_layouts": len({row["layout_id"] for row in eligible})}
        rows.extend(sample_layouts(eligible, per_class, np.random.default_rng([seed, index])))

    env = DeliveryEnv(source_dir / "grid_layout.json", rows[0], bonus, step_cost)
    sr = SRController(gamma=source["gamma_sr"], action_cost=step_cost,
                      goal_reward=source["navigation_goal_reward"])
    sr.reset(env.neighbors)
    navigation_steps = build_navigation_steps(sr)
    cells = {tuple(cell): i for i, cell in enumerate(env.cells)}
    selected, returns = [], []
    for trial, row in enumerate(rows, 1):
        env.start_pos = cells[int(row["player_row"]), int(row["player_col"])]
        env.targets = {event: cells[int(row[f"{event}_row"]), int(row[f"{event}_col"])]
                       for event in EVENTS}
        global_result = classify_cost_interval(env.distances, env.start_pos, env.targets,
                                               step_cost, source["cost_range"])
        result = classify_execution(env, sr, navigation_steps, row["class"], cognitive_cost)
        assert global_result["accepted"] and global_result["class"] == row["class"]
        assert result["accepted"] and result["greedy_best_mode"] == row["class"]
        rewards = [result[f"greedy_reward_{kind}"] for kind in kinds]
        np.testing.assert_allclose(rewards, [float(row[f"greedy_reward_{kind}"]) for kind in kinds],
                                   rtol=0, atol=1e-10)
        gap = max(rewards) - rewards[2]
        ratio = gap / max(rewards)
        assert ratio >= min_ratio and int(row["layout_id"]) in split["train_layout_ids"]
        selected.append({"trial": trial, **row, "relative_gain": ratio})
        returns.append({"trial": trial, "task_id": row["task_id"], "source_class": row["class"],
                        **dict(zip((f"{kind}_reward" for kind in kinds), rewards)),
                        "best_reward": max(rewards), "reward_gap": gap, "relative_gain": ratio})

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (("train", selected), ("task_returns", returns)):
        with (output_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
    summary = {
        "seed": seed, "per_class": per_class, "min_relative_gain": min_ratio,
        "completion_bonus": bonus, "step_cost": step_cost, "cognitive_cost": cognitive_cost,
        "source_dir": str(source_dir.resolve()), "task_count": len(rows), "capacity": capacity,
        "selected_task_ids": [int(row["task_id"]) for row in selected],
        "selection_rule": "只使用基础池train侧；先筛相对Free期望收益优势，再按布局轮转、布局内无放回抽样；先Package后Batch",
        "relative_gain_rule": "(三模式最高SR期望收益 - Free的SR期望收益) / 三模式最高SR期望收益",
        "evaluation_scope": "固定SR三模式精确期望，不是学习Q或一次执行收益；本步骤未训练Agent",
        "checks": {"global_labels": len(rows), "execution_labels": len(rows),
                   "relative_gain_threshold": len(rows), "train_only": True},
        "per_class_results": {
            kind: {"task_count": sum(row["class"] == kind for row in selected),
                   "layout_count": len({row["layout_id"] for row in selected if row["class"] == kind}),
                   "min_relative_gain": min(row["relative_gain"] for row in returns if row["source_class"] == kind),
                   "mean_relative_gain": float(np.mean([row["relative_gain"] for row in returns if row["source_class"] == kind]))}
            for kind in kinds[:2]
        },
        "input_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in [source_dir / name for name in
                                      ("summary.json", "split.json", "grid_layout.json", "package.csv", "batch.csv")]},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=BASE / "grid_tasks")
    parser.add_argument("--output-dir", type=Path, default=BASE / "task_classification/sequential_selection")
    parser.add_argument("--per-class", type=int, default=20)
    parser.add_argument("--min-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    print(json.dumps(select_tasks(**vars(parser.parse_args())), ensure_ascii=False, indent=2))

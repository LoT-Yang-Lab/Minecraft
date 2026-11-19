"""从三类区间稳定的真实格子任务，构造等量且布局隔离的监督分类数据集。"""

import argparse
from collections import Counter, defaultdict, deque
import csv
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np

from cognitivemap.legacy_agent import SRController
from cognitivemap.legacy_agent.normative import build_navigation_steps
from cognitivemap.legacy_agent.task_filter import classify_execution
from cognitivemap.task.grid import build_grid, build_grid_distances
from cognitivemap.task.optimal import CLASSES, EVENTS, classify_cost_interval


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/maps/rooms_center_001"


def sample_layouts(rows, count, rng):
    """在随机排列的布局间轮转，布局内无放回抽样。"""
    groups = defaultdict(list)
    for row in rows:
        groups[int(row["layout_id"])].append(row)
    pending = deque()
    for layout_id in rng.permutation(sorted(groups)):
        group = groups[layout_id]
        rng.shuffle(group)
        pending.append(group)
    selected = []
    while len(selected) < count:
        group = pending.popleft()
        selected.append(group.pop())
        if group:
            pending.append(group)
    return selected


def build_dataset(source_dir=BASE / "grid_tasks", output_dir=BASE / "task_classification/datasets",
                  train_per_class=1600, evaluation_per_class=200, seed=0):
    """从原基础池等量抽样；复用占位布局划分，不按20%收益优势筛选。"""
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    layout_path, split_path = source_dir / "grid_layout.json", source_dir / "split.json"
    source_summary = json.loads((source_dir / "summary.json").read_text(encoding="utf-8"))
    if source_summary.get("source_dataset_kind", "base") != "base":
        raise ValueError("监督分类数据必须从原基础池抽样，不能使用高优势池")
    step_cost, cost_range = source_summary["step_cost"], tuple(source_summary["cost_range"])
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    split = json.loads(split_path.read_text(encoding="utf-8"))
    parts = ("train", "validation", "test")
    layout_sets = {part: set(split[f"{part}_layout_ids"]) for part in parts}
    pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
    assert all(not layout_sets[a] & layout_sets[b] for a, b in pairs)
    cells, distances = build_grid_distances(build_grid(layout))
    indices = {tuple(pos): i for i, pos in enumerate(cells)}
    execution_filter = "execution_rule" in source_summary
    if execution_filter:
        sr = SRController(gamma=source_summary["gamma_sr"], action_cost=step_cost,
                          goal_reward=source_summary["navigation_goal_reward"])
        sr.reset(tuple(tuple(np.flatnonzero(row == 1)) for row in distances))
        navigation_steps = build_navigation_steps(sr)
        env = SimpleNamespace(step_cost=step_cost, completion_bonus=source_summary["completion_bonus"])
    frames, capacity = {part: [] for part in parts}, {part: {} for part in parts}
    source_paths = [layout_path, source_dir / "summary.json", split_path]
    for kind_index, kind in enumerate(CLASSES):
        path = source_dir / f"{kind}.csv"
        source_paths.append(path)
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        assert all(row["class"] == row["robust_class"] == row["structure_class"] == kind for row in rows)
        for part_index, part in enumerate(parts):
            available = [row for row in rows if int(row["layout_id"]) in layout_sets[part]]
            count = train_per_class if part == "train" else evaluation_per_class
            capacity[part][kind] = {
                "task_count": len(available), "layout_count": len({row["layout_id"] for row in available}),
            }
            assert len(available) >= count
            selected = sample_layouts(available, count, np.random.default_rng([seed, part_index, kind_index]))
            for row in selected:
                start = indices[int(row["player_row"]), int(row["player_col"])]
                targets = {event: indices[int(row[f"{event}_row"]), int(row[f"{event}_col"])]
                           for event in EVENTS}
                result = classify_cost_interval(distances, start, targets, step_cost, cost_range)
                assert result["accepted"] and result["class"] == result["structure_class"] == kind
                assert result["optimal_types"] == (kind,) and result["interval_min_margin"] > 0
                for name in ("min_moves", "total_steps", "min_package", "min_batch", "min_free", "optimal_count"):
                    assert int(row[name]) == result[name]
                if execution_filter:
                    env.start_pos, env.targets = start, targets
                    execution = classify_execution(env, sr, navigation_steps, kind, source_summary["cognitive_cost"])
                    assert execution["accepted"] and execution["greedy_best_mode"] == row["greedy_best_mode"] == kind
                    assert "+".join(map(str, execution["greedy_sequence_ids"])) == row["greedy_sequence_ids"]
                    for mode in CLASSES:
                        assert np.isclose(execution[f"greedy_reward_{mode}"], float(row[f"greedy_reward_{mode}"]),
                                          rtol=0, atol=1e-10)
                frames[part].append({**row, "split": part,
                                     "optimal_sequence_ids": "+".join(map(str, result["optimal_sequence_ids"]))})

    output_dir.mkdir(parents=True, exist_ok=True)
    counts, selected_layouts, seen_tasks, dataset = {}, {}, set(), []
    for part_index, part in enumerate(parts):
        rows = frames[part]
        np.random.default_rng([seed, part_index, len(CLASSES)]).shuffle(rows)
        task_ids = {int(row["task_id"]) for row in rows}
        assert len(task_ids) == len(rows) and not task_ids & seen_tasks
        seen_tasks.update(task_ids)
        selected_layouts[part] = {int(row["layout_id"]) for row in rows}
        counts[part] = {
            "task_count": len(rows), "layout_count": len(selected_layouts[part]),
            "class_counts": dict(Counter(row["class"] for row in rows)),
            "class_layout_counts": {kind: len({row["layout_id"] for row in rows if row["class"] == kind})
                                    for kind in CLASSES},
            "within_class_tied_optima": sum(int(row["optimal_count"]) > 1 for row in rows),
        }
        dataset.extend(rows)
    overlaps = {f"{a}_{b}": len(selected_layouts[a] & selected_layouts[b]) for a, b in pairs}
    assert not any(overlaps.values())
    for name, rows in (("dataset", dataset), *frames.items()):
        with (output_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    shutil.copyfile(layout_path, output_dir / "grid_layout.json")
    shutil.copyfile(split_path, output_dir / "split.json")
    code_paths = [Path(__file__), ROOT / "src/cognitivemap/task/optimal.py", ROOT / "src/cognitivemap/task/grid.py"]
    if execution_filter:
        code_paths.extend(ROOT / f"src/cognitivemap/legacy_agent/{name}.py"
                          for name in ("task_filter", "normative", "sr_controller", "schemas"))
    summary = {
        "seed": seed, "train_per_class": train_per_class, "evaluation_per_class": evaluation_per_class,
        "source_dataset_kind": "base", "execution_filter": execution_filter,
        "source_pool_description": source_summary.get("pool_description", source_summary.get(
            "class_rule", "全局认知成本区间稳定；历史来源未声明SR执行一致性筛选")),
        "task_count": len(dataset), "class_counts": dict(Counter(row["class"] for row in dataset)),
        "step_cost": step_cost, "cost_range": list(cost_range),
        "cognitive_units": {"package": 3, "batch": 2, "free": 6},
        "classes": list(CLASSES), "splits": counts, "source_capacity": capacity,
        "layout_overlap_counts": overlaps, "duplicate_task_count": 0,
        "label_checks": len(seen_tasks), "endpoint_checks": 2 * len(seen_tasks), "label_mismatches": 0,
        "source_dir": str(source_dir.resolve()), "split_path": str(split_path.resolve()),
        "label_rule": "具体格子90条合法顺序按互斥Package6/Batch36/Free48计费；认知成本区间两个端点全部最优顺序同类，严格优于其他类别；允许同类并列",
        "class_rule": "Package为三个连续AiBi块；Batch为AAABBB；Free为其余合法事件结构",
        "sampling_rule": "从原基础池复用占位layout_id划分；每类每集合按布局轮转、布局内无放回抽取，未按20%收益优势筛选",
        "feature_scope": "输入只由任务坐标构造；类别、顺序、步数、成本和任务编号均不作为特征",
        "source_scope": "真实格子任务直接按最优序列分类，不按房间中心类别预筛选；每房至多一个目标，player固定中心",
        "input_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths},
        "code_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in code_paths},
        "output_sha256": {name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
                          for name in ("dataset.csv", "train.csv", "validation.csv", "test.csv", "grid_layout.json", "split.json")},
    }
    if execution_filter:
        summary.update({name: source_summary[name] for name in
                        ("cognitive_cost", "completion_bonus", "gamma_sr", "navigation_goal_reward",
                         "tie_rtol", "tie_atol", "execution_rule")})
        summary["label_rule"] += "；固定SR唯一收益最佳模式及其全部事件分支结构必须同类"
        summary["execution_checks"] = len(seen_tasks)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=BASE / "grid_tasks")
    parser.add_argument("--output-dir", type=Path, default=BASE / "task_classification/datasets")
    parser.add_argument("--train-per-class", type=int, default=1600)
    parser.add_argument("--evaluation-per-class", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    summary = build_dataset(args.source_dir, args.output_dir, args.train_per_class, args.evaluation_per_class, args.seed)
    for part, counts in summary["splits"].items():
        print(f"{part}: {counts['task_count']}任务，{counts['layout_count']}占位布局，{counts['class_counts']}")
    print(f"已复核{summary['label_checks']}个标签的{summary['endpoint_checks']}个区间端点；布局重叠为0；输出：{args.output_dir}")


if __name__ == "__main__":
    main()

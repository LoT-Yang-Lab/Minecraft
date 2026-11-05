"""逐房间布局采样格子任务，保留结构优势较大且布局均衡的三类任务。"""

import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cognitivemap.task.grid import build_grid, build_grid_distances
from cognitivemap.task.optimal import EVENTS, SEQUENCE_INDICES, TYPE_MASKS
from script.analyze_room_feature_distribution import build_room_distances
from script.classify_room_tasks import enumerate_layouts, enumerate_trials


BASE = ROOT / "data/maps/rooms_center_001"
DEFAULT_DATASETS = BASE / "top_gap_task_datasets"
FEATURES = ("d_PP", "d_DD", "d_PD")
KINDS = ("package", "batch", "mixed")
CONDITIONS = tuple("_".join(parts) for parts in product(("near", "far"), repeat=3))
SOURCES = {"package": "far_far_near", "batch": "near_near_far", "mixed": "far_far_far"}
SPLITS = ("calibration", "train", "test")
COMBINATIONS = 9 ** len(EVENTS)


def build_room_layouts(seed=0):
    """枚举全部具体布局，先按占位布局冻结划分，再计算三个房间特征。"""
    layouts = enumerate_layouts()
    order = np.random.default_rng(seed).permutation([row["layout_id"] for row in layouts])
    n = len(order) // 5
    split = {int(value): name for name, ids in zip(SPLITS, (order[:n], order[n:3 * n], order[3 * n:]))
             for value in ids}
    distances, _ = build_room_distances()
    pairs = ((("A1", "A2"), ("A1", "A3"), ("A2", "A3")),
             (("B1", "B2"), ("B1", "B3"), ("B2", "B3")),
             (("A1", "B1"), ("A2", "B2"), ("A3", "B3")))
    rows = []
    for trial in enumerate_trials(layouts):
        sums = [sum(distances[trial[a], trial[b]] for a, b in group) for group in pairs]
        condition = "" if 6 in sums else "_".join("near" if value <= 5 else "far" for value in sums)
        rows.append({**trial, "room_trial_id": trial["trial_id"], "split": split[trial["layout_id"]],
                     "condition": condition, "dataset": condition,
                     **dict(zip(FEATURES, (value / 3 for value in sums)))})
    return pd.DataFrame(rows), pd.DataFrame({"layout_id": sorted(split),
                                           "split": [split[value] for value in sorted(split)]})


def sequence_costs(distances, start, positions):
    """批量精确求三类最短移动数；Mixed只含其余48条序列，不是Free程序。"""
    routes = np.asarray(positions)[:, SEQUENCE_INDICES]
    moves = distances[start, routes[:, :, 0]] + distances[routes[:, :, :-1], routes[:, :, 1:]].sum(axis=2)
    costs = np.column_stack([moves[:, TYPE_MASKS[name]].min(axis=1)
                             for name in ("package", "batch", "free")])
    deltas = np.column_stack([np.delete(costs, i, axis=1).min(axis=1) - costs[:, i] for i in range(3)])
    return costs, deltas


def select_balanced(candidates, count, rng):
    """每布局候选已按优势降序；逐rank轮询布局，避免多样本布局独占名额。"""
    if count == 0:
        return []
    order = rng.permutation(len(candidates))
    selected = []
    for rank in range(max(len(row["indices"]) for row in candidates)):
        for index in order:
            if rank < len(candidates[index]["indices"]):
                selected.append((int(index), rank))
                if len(selected) == count:
                    return selected
    raise ValueError(f"当前划分仅有 {len(selected)} 个合格任务，无法抽取 {count} 个；请增加每布局采样量")


def _positions(codes, room_ids, tiles):
    digits = np.asarray(codes)[:, None] // (9 ** np.arange(len(EVENTS))) % 9
    return tiles[np.asarray(room_ids)[None, :], digits]


def _task_row(layout, code, position, costs, deltas, cells, player, sample_id, task_id=None):
    row = layout.to_dict()
    row.update({"task_id": int(layout.room_trial_id) * COMBINATIONS + int(code) if task_id is None else task_id,
                "sample_id": int(sample_id), "position_code": int(code),
                "player_row": int(cells[player, 0]), "player_col": int(cells[player, 1])})
    for event, pos in zip(EVENTS, position):
        row[f"{event}_row"], row[f"{event}_col"] = map(int, cells[pos])
    row.update({f"J_{kind}": int(cost) for kind, cost in zip(KINDS, costs)})
    row.update({f"delta_{kind}": int(delta) for kind, delta in zip(KINDS, deltas)})
    return row


def _configuration(samples_per_layout, tasks_per_class, epsilon, seed):
    inputs = [Path(__file__), ROOT / "script/classify_room_tasks.py",
              ROOT / "script/analyze_room_feature_distribution.py", ROOT / "src/cognitivemap/task/grid.py",
              ROOT / "src/cognitivemap/task/optimal.py", BASE / "grid_layout.json"]
    config = {"samples_per_layout": samples_per_layout, "tasks_per_class": tasks_per_class,
              "epsilon": epsilon, "seed": seed, "conditions_per_group": 50,
              "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in inputs}}
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    return config, digest


def build_datasets(output_dir=DEFAULT_DATASETS, samples_per_layout=1000, tasks_per_class=1200,
                   epsilon=2, seed=0, force=False):
    """按固定房间条件采样，以真实最短路筛选、布局内取高优势、布局间均衡抽取。"""
    output_dir = Path(output_dir)
    config, digest = _configuration(samples_per_layout, tasks_per_class, epsilon, seed)
    summary_path = output_dir / "summary.json"
    if summary_path.exists() and not force:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary["config_hash"] != digest:
            raise ValueError("生成参数或来源文件已改变；请设置 force=True 重新生成")
        if any(hashlib.sha256((output_dir / name).read_bytes()).hexdigest() != value
               for name, value in summary["output_sha256"].items()):
            raise ValueError("已保存的数据文件被修改；请设置 force=True 重新生成")
        return summary

    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.unlink(missing_ok=True)
    layouts, layout_split = build_room_layouts(seed)
    layout = json.loads((BASE / "grid_layout.json").read_text(encoding="utf-8"))
    grid = build_grid(layout)
    cells, distances = build_grid_distances(grid)
    cell_ids = {tuple(cell): i for i, cell in enumerate(cells)}
    player = cell_ids[tuple(layout["rooms"]["L10"])]
    tiles = np.asarray([np.flatnonzero(grid[tuple(cells.T)] == room) for room in range(1, 11)])
    counts = {"calibration": tasks_per_class // 5, "train": 2 * tasks_per_class // 5}
    counts["test"] = tasks_per_class - sum(counts.values())
    sampling, histogram, selected, datasets = [], [], [], []
    selected_codes = {}

    for kind_index, kind in enumerate(KINDS):
        source = layouts.loc[layouts.condition == SOURCES[kind]]
        groups = {name: [] for name in SPLITS}
        gap_counts = {name: Counter() for name in SPLITS}
        for room in source.itertuples(index=False):
            row = pd.Series(room._asdict())
            rng = np.random.default_rng([seed, int(row.room_trial_id), 17])
            codes = rng.choice(COMBINATIONS, size=samples_per_layout, replace=False)
            positions = _positions(codes, [row[event] for event in EVENTS], tiles)
            costs, deltas = sequence_costs(distances, player, positions)
            gap_counts[row.split].update(map(int, deltas[:, kind_index]))
            eligible = np.flatnonzero(deltas[:, kind_index] >= epsilon)
            indices = eligible[np.argsort(-deltas[eligible, kind_index], kind="stable")]
            audit = {"source_class": kind, "dataset": SOURCES[kind], "split": row.split,
                     "room_trial_id": int(row.room_trial_id), "layout_id": int(row.layout_id),
                     "pairing_id": int(row.pairing_id), "sampled_count": samples_per_layout,
                     "eligible_count": len(eligible), "selected_count": 0}
            sampling.append(audit)
            if len(indices):
                groups[row.split].append({"layout": row, "codes": codes, "positions": positions,
                                          "costs": costs, "deltas": deltas, "indices": indices, "audit": audit})

        kind_rows = []
        for split_index, name in enumerate(SPLITS):
            histogram.extend({"source_class": kind, "split": name, "delta": delta, "count": count}
                             for delta, count in sorted(gap_counts[name].items()))
            chosen = select_balanced(groups[name], counts[name], np.random.default_rng([seed, kind_index, split_index, 29]))
            for index, rank in chosen:
                candidate = groups[name][index]
                sample = candidate["indices"][rank]
                room = candidate["layout"]
                code = int(candidate["codes"][sample])
                task = _task_row(room, code, candidate["positions"][sample], candidate["costs"][sample],
                                 candidate["deltas"][sample], cells, player, int(sample) + 1)
                task.update({"source_class": kind, "advantage_class": kind, "selection_rank": rank + 1})
                kind_rows.append(task)
                candidate["audit"]["selected_count"] += 1
                selected_codes.setdefault(int(room.room_trial_id), set()).add(code)
        selected.extend(kind_rows)
        deltas = [row[f"delta_{kind}"] for row in kind_rows]
        datasets.append({"pattern": kind, "condition": SOURCES[kind], "concrete_layouts": len(source),
                         "sampled_tasks": len(source) * samples_per_layout,
                         "eligible_tasks": sum(item["eligible_count"] for item in sampling if item["source_class"] == kind),
                         "selected_tasks": len(kind_rows),
                         "selected_concrete_layouts": len({row["room_trial_id"] for row in kind_rows}),
                         "selected_occupancy_layouts": len({row["layout_id"] for row in kind_rows}),
                         "min_delta": min(deltas), "median_delta": float(np.median(deltas)), "max_delta": max(deltas)})

    # 条件热图固定读取全部八组，而不是只读取当前训练阶段的三组或筛后任务。
    conditions = []
    for condition_index, condition in enumerate(CONDITIONS):
        source = layouts.loc[(layouts.condition == condition) & (layouts.split == "test")].reset_index(drop=True)
        rng = np.random.default_rng([seed, condition_index, 41])
        for sample in range(50):
            room = source.iloc[rng.integers(len(source))]
            code = int(rng.integers(COMBINATIONS))
            used = selected_codes.setdefault(int(room.room_trial_id), set())
            while code in used:
                code = int(rng.integers(COMBINATIONS))
            used.add(code)
            positions = _positions([code], [room[event] for event in EVENTS], tiles)
            costs, deltas = sequence_costs(distances, player, positions)
            task = _task_row(room, code, positions[0], costs[0], deltas[0], cells, player, sample + 1,
                             task_id=10_000_000_000 + condition_index * 50 + sample)
            task.update({"source_class": "condition", "advantage_class": "", "selection_rank": 0})
            conditions.append(task)

    selected = pd.DataFrame(selected)
    outputs = []
    for name in SPLITS:
        selected.loc[selected.split == name].to_csv(output_dir / f"{name}.csv", index=False)
        outputs.append(f"{name}.csv")
    frames = {"conditions.csv": pd.DataFrame(conditions), "layout_split.csv": layout_split,
              "room_layouts.csv": layouts, "layout_sampling.csv": pd.DataFrame(sampling),
              "candidate_gaps.csv": pd.DataFrame(histogram),
              "all_features.csv": layouts.loc[layouts.condition != "", list(FEATURES)].drop_duplicates().sort_values(list(FEATURES))}
    for name, frame in frames.items():
        frame.to_csv(output_dir / name, index=False)
        outputs.append(name)
    shutil.copyfile(BASE / "grid_layout.json", output_dir / "grid_layout.json")
    outputs.append("grid_layout.json")
    summary = {**config, "config_hash": digest, "output_dir": str(output_dir.resolve()),
               "layout_count": len(layout_split), "concrete_layout_count": len(layouts),
               "condition_layout_counts": layouts.loc[layouts.condition != ""].groupby("condition").size().to_dict(),
               "sampled_tasks": len(sampling) * samples_per_layout, "total_tasks": len(selected),
               "condition_tasks": len(conditions), "feature_order": list(FEATURES),
               "split_tasks_per_class": counts, "datasets": datasets,
               "feature_rule": "d_PP为三个取件点两两房间距离均值，d_DD为三个送件点两两房间距离均值，d_PD为三个匹配取送对房间距离均值；近≤5/3、远≥7/3、舍弃2；不归一化",
               "split_rule": "1680个占位layout_id先按同一seed随机排列，全局20%校准、40%训练、40%测试；全部配对和房内位置继承，不同集合占位布局完全隔离",
               "sampling_rule": "每个指定条件的具体房间布局等量无放回采样六目标的9^6种房内格子组合；player固定L10中心；每房间仅一个目标",
               "cost_rule": "真实四邻接格子BFS最短移动数；精确枚举全部90条合法事件顺序：Package6条、Batch36条、Mixed48条；不含SR、认知成本、交互、奖金或返程",
               "selection_rule": "Delta_C=min(另两类J)-J_C；先保留Delta>=epsilon，再在每个具体room_trial_id内按Delta降序；每个集合内按rank轮询布局，余数由固定随机布局顺序分配；达标布局不足时不降低阈值",
               "condition_rule": "八组条件每组50题，随机选测试占位布局后随机房内位置；不按Delta筛选，不与所选任务重复；仅供条件热图，保持独立于训练和校准",
               "rank_rule": "selection_rank从1开始，表示任务在其具体房间布局内按Delta降序的名次；优势并列沿用随机采样顺序",
               "label_rule": "实验者标签只用于构建任务池与汇报；不作为Agent输入、训练目标或额外奖励；Mixed结构不同于允许全部合法序列的Free程序",
               "elapsed_seconds": time.perf_counter() - started,
               "output_sha256": {name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest() for name in outputs}}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATASETS)
    parser.add_argument("--samples-per-layout", type=int, default=1000)
    parser.add_argument("--tasks-per-class", type=int, default=1200)
    parser.add_argument("--epsilon", type=float, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = build_datasets(args.output_dir, args.samples_per_layout, args.tasks_per_class, args.epsilon, args.seed, args.force)
    for row in result["datasets"]:
        print(f"{row['pattern']}：采样{row['sampled_tasks']:,}题，合格{row['eligible_tasks']:,}题，保留{row['selected_tasks']:,}题；优势范围{row['min_delta']}—{row['max_delta']}步，中位数{row['median_delta']:g}步")
    print(f"数据：{args.output_dir}；本次生成用时{result['elapsed_seconds']:.2f}秒")

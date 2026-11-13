"""每房最多两个目标：按新房间特征与真实格子路线构建分析8任务。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.task.grid import build_grid, build_grid_distances
from cognitivemap.task.optimal import EVENTS
from script.analyze_two_item_room_features import enumerate_features
from script.build_normative_tasks import (
    CONDITIONS, FEATURES, KINDS, ROOM_EDGES, SOURCE_MAP, SOURCES, SPLITS,
    _select, build_layout, build_room_distances, sequence_costs,
)


DEFAULT_DATASETS = ROOT / "data/maps/rooms_normative_max2_001"
ID_STRIDE = 6 * 9 ** 6
CONDITION_ID = 1_000_000_000_000
COVERAGE_ID = 2_000_000_000_000


def build_room_layouts(layout, seed=0):
    """占位先全局划分；同房时整对重编号去重，保留所有不同配对。"""
    occupancies, layouts = enumerate_features(build_room_distances(layout))
    order = np.random.default_rng(seed).permutation(occupancies.layout_id)
    n = len(order) // 5
    split = {int(value): name for name, values in zip(SPLITS, (order[:n], order[n:3 * n], order[3 * n:]))
             for value in values}
    for event in EVENTS:
        layouts[event] = layouts[event].str[1:].astype(int) - 1
    layouts["trial_id"] = layouts.concrete_id
    layouts["room_trial_id"] = layouts.concrete_id
    layouts["split"] = layouts.layout_id.map(split)
    sums = layouts[["sum_PP", "sum_DD", "sum_PD"]].to_numpy()
    near = sums <= np.array([4, 4, 2])
    far = sums >= 7
    layouts["condition"] = ["_".join("near" if value else "far" for value in row) if legal else ""
                            for row, legal in zip(near, (near | far).all(axis=1))]
    layouts["dataset"] = layouts.condition
    rooms = layouts[list(EVENTS)].to_numpy()
    layouts["empty_rooms"] = [" ".join(map(str, sorted(set(range(9)) - set(row)))) for row in rooms]
    layouts["double_rooms"] = [len(row) - len(set(row)) for row in rooms]
    return layouts, pd.DataFrame({"layout_id": sorted(split), "split": [split[value] for value in sorted(split)]})


def position_count(room):
    """每个单目标房间9种格子，每个双目标房间有序9×8种格子。"""
    doubles = int(room.double_rooms)
    return 9 ** (6 - doubles) * 8 ** doubles


def _positions(codes, room, tiles, centers):
    """混合进制直接解码全部合法落点；同房的第二目标跳过已占格子。"""
    codes = np.asarray(codes, dtype=np.int64)
    room_ids = np.asarray([room[event] for event in EVENTS], dtype=int)
    count = position_count(room)
    remaining = codes % count
    digits = np.empty((len(codes), len(EVENTS)), dtype=np.int64)
    first = {}
    for i, room_id in enumerate(room_ids):
        radix = 8 if room_id in first else 9
        digit = remaining % radix
        remaining = remaining // radix
        if room_id in first:
            digit += digit >= digits[:, first[room_id]]
        else:
            first[room_id] = i
        digits[:, i] = digit
    positions = tiles[room_ids[None, :], digits]
    empty = np.asarray([int(value) for value in room.empty_rooms.split()])
    player_rooms = empty[codes // count]
    return centers[player_rooms], positions, player_rooms


def _task_row(room, code, pos, cost, delta, cells, start, player_room, sample_id, task_id=None):
    count = position_count(room)
    row = room.to_dict()
    row.update({"task_id": int(room.room_trial_id) * ID_STRIDE + int(code) if task_id is None else int(task_id),
                "sample_id": int(sample_id), "position_code": int(code) % count,
                "start_slot": int(code) // count, "player": int(player_room),
                "player_row": int(cells[start, 0]), "player_col": int(cells[start, 1])})
    for event, position in zip(EVENTS, pos):
        row[f"{event}_row"], row[f"{event}_col"] = map(int, cells[position])
    row.update({f"J_{kind}": int(value) for kind, value in zip(KINDS, cost)})
    row.update({f"delta_{kind}": int(value) for kind, value in zip(KINDS, delta)})
    return row


def source_layouts(layouts, kind):
    """八条件用PD≤2/3；强Package源再限制PD≤1/3。"""
    selected = layouts.condition.eq(SOURCES[kind])
    if kind == "package":
        selected &= layouts.sum_PD.le(1)
    return layouts.loc[selected]


def build_datasets(output_dir=DEFAULT_DATASETS, samples_per_layout=1000, tasks_per_class=1200,
                   coverage_per_condition=1000, seed=0, epsilon=2, force=False):
    """同房不重格；几何筛选与SR学习完全分离；参数及输入输出均记录hash。"""
    inputs = (Path(__file__), SOURCE_MAP, ROOT / "script/build_normative_tasks.py",
              ROOT / "script/analyze_two_item_room_features.py", ROOT / "script/classify_room_tasks.py",
              ROOT / "src/cognitivemap/task/grid.py", ROOT / "src/cognitivemap/task/optimal.py")
    config = {"samples_per_layout": samples_per_layout, "tasks_per_class": tasks_per_class,
              "coverage_per_condition": coverage_per_condition, "seed": seed, "epsilon": epsilon,
              "conditions_per_group": 50, "source_sha256": {
                  str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}}
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    output_dir = Path(output_dir)
    summary_path = output_dir / "summary.json"
    if summary_path.exists() and not force:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary["config_hash"] != digest:
            raise ValueError("生成参数或源文件改变；请设置force=True重新生成")
        if any(hashlib.sha256((output_dir / name).read_bytes()).hexdigest() != value
               for name, value in summary["output_sha256"].items()):
            raise ValueError("数据文件被修改；请设置force=True重新生成")
        return summary

    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.unlink(missing_ok=True)
    layout = build_layout()
    layouts, splits = build_room_layouts(layout, seed)
    grid = build_grid(layout)
    cells, distances = build_grid_distances(grid)
    cell_ids = {tuple(cell): i for i, cell in enumerate(cells)}
    centers = np.array([cell_ids[tuple(layout["rooms"][f"L{i}"])] for i in range(1, 10)])
    tiles = np.array([np.flatnonzero(grid[tuple(cells.T)] == room) for room in range(1, 10)])
    counts = {"calibration": tasks_per_class // 5, "train": 2 * tasks_per_class // 5}
    counts["test"] = tasks_per_class - sum(counts.values())
    selected, sampling, histogram, reports = [], [], [], []
    used_codes = {}

    for kind_index, kind in enumerate(KINDS):
        source = source_layouts(layouts, kind)
        groups = {name: [] for name in SPLITS}
        gaps = {name: Counter() for name in SPLITS}
        for row in source.itertuples(index=False):
            room = pd.Series(row._asdict())
            rng = np.random.default_rng([seed, int(room.room_trial_id), 17])
            combinations = len(room.empty_rooms.split()) * position_count(room)
            codes = rng.choice(combinations, samples_per_layout, replace=False)
            starts, positions, player_rooms = _positions(codes, room, tiles, centers)
            costs, deltas = sequence_costs(distances, starts, positions)
            eligible = np.flatnonzero(deltas[:, kind_index] >= epsilon)
            indices = eligible[np.argsort(-deltas[eligible, kind_index], kind="stable")]
            gaps[room.split].update(map(int, deltas[:, kind_index]))
            audit = {"source_class": kind, "split": room.split, "condition": room.condition,
                     "room_trial_id": int(room.room_trial_id), "layout_id": int(room.layout_id),
                     "pairing_id": int(room.pairing_id), "sampled_count": len(codes),
                     "legal_combinations": combinations, "eligible_count": len(indices), "selected_count": 0}
            sampling.append(audit)
            if len(indices):
                groups[room.split].append({"room": room, "codes": codes, "starts": starts,
                                          "positions": positions, "player_rooms": player_rooms,
                                          "costs": costs, "deltas": deltas, "indices": indices, "audit": audit})
        kind_rows = []
        for split_index, split in enumerate(SPLITS):
            histogram.extend({"source_class": kind, "split": split, "delta": delta, "count": count}
                             for delta, count in sorted(gaps[split].items()))
            for index, rank in _select(groups[split], counts[split], np.random.default_rng([seed, kind_index, split_index, 29])):
                candidate = groups[split][index]
                sample = candidate["indices"][rank]
                room = candidate["room"]
                code = int(candidate["codes"][sample])
                task = _task_row(room, code, candidate["positions"][sample], candidate["costs"][sample],
                                 candidate["deltas"][sample], cells, candidate["starts"][sample],
                                 candidate["player_rooms"][sample], sample + 1)
                task.update({"source_class": kind, "advantage_class": kind, "selection_rank": rank + 1})
                kind_rows.append(task)
                candidate["audit"]["selected_count"] += 1
                used_codes.setdefault(int(room.room_trial_id), set()).add(code)
        selected.extend(kind_rows)
        delta = [row[f"delta_{kind}"] for row in kind_rows]
        reports.append({"pattern": kind, "condition": SOURCES[kind], "concrete_layouts": len(source),
                        "sampled_tasks": len(source) * samples_per_layout,
                        "eligible_tasks": sum(row["eligible_count"] for row in sampling if row["source_class"] == kind),
                        "selected_tasks": len(kind_rows), "selected_concrete_layouts": len({row["room_trial_id"] for row in kind_rows}),
                        "min_delta": min(delta), "median_delta": float(np.median(delta)), "max_delta": max(delta)})
        print(f"{kind}：{len(source)}个布局，评估{len(source) * samples_per_layout:,}题，保留{len(kind_rows)}题", flush=True)

    conditions, coverage, coverage_summary = [], [], {}
    for condition_index, condition in enumerate(CONDITIONS):
        all_rooms = layouts.loc[layouts.condition == condition].reset_index(drop=True)
        test_rooms = all_rooms.loc[all_rooms.split == "test"].reset_index(drop=True)
        rng = np.random.default_rng([seed, condition_index, 41])
        for i in range(50):
            room = test_rooms.iloc[rng.integers(len(test_rooms))]
            combinations = len(room.empty_rooms.split()) * position_count(room)
            used = used_codes.setdefault(int(room.room_trial_id), set())
            code = int(rng.integers(combinations))
            while code in used:
                code = int(rng.integers(combinations))
            used.add(code)
            starts, positions, player_rooms = _positions([code], room, tiles, centers)
            costs, deltas = sequence_costs(distances, starts, positions)
            task = _task_row(room, code, positions[0], costs[0], deltas[0], cells, starts[0], player_rooms[0], i + 1,
                             task_id=CONDITION_ID + condition_index * 50 + i)
            task.update({"source_class": "condition", "advantage_class": "", "selection_rank": 0})
            conditions.append(task)
        rng = np.random.default_rng([seed, condition_index, 53])
        frequencies = Counter(dict.fromkeys((*KINDS, "none"), 0))
        for i in range(coverage_per_condition):
            room = all_rooms.iloc[rng.integers(len(all_rooms))]
            combinations = len(room.empty_rooms.split()) * position_count(room)
            code = int(rng.integers(combinations))
            starts, positions, player_rooms = _positions([code], room, tiles, centers)
            costs, deltas = sequence_costs(distances, starts, positions)
            winner = np.flatnonzero(deltas[0] >= epsilon)
            dominant = KINDS[int(winner[0])] if len(winner) else "none"
            frequencies[dominant] += 1
            task = _task_row(room, code, positions[0], costs[0], deltas[0], cells, starts[0], player_rooms[0], i + 1,
                             task_id=COVERAGE_ID + condition_index * coverage_per_condition + i)
            task.update({"source_class": "coverage", "dominant_class": dominant})
            coverage.append(task)
        coverage_summary[condition] = {"total": coverage_per_condition, "count": dict(frequencies),
                                       "rate": {name: count / coverage_per_condition for name, count in frequencies.items()}}

    selected = pd.DataFrame(selected)
    frames = {f"{name}.csv": selected.loc[selected.split == name] for name in SPLITS}
    frames.update({"conditions.csv": pd.DataFrame(conditions), "coverage_tasks.csv": pd.DataFrame(coverage),
                   "room_layouts.csv": layouts, "layout_split.csv": splits, "layout_sampling.csv": pd.DataFrame(sampling),
                   "candidate_gaps.csv": pd.DataFrame(histogram),
                   "all_features.csv": layouts.loc[layouts.condition != "", list(FEATURES)].drop_duplicates().sort_values(list(FEATURES))})
    for name, frame in frames.items():
        frame.to_csv(output_dir / name, index=False)
    (output_dir / "grid_layout.json").write_text(json.dumps(layout, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    outputs = [*frames, "grid_layout.json"]
    summary = {**config, "config_hash": digest, "output_dir": str(output_dir.resolve()),
               "room_count": 9, "room_edges": [list(edge) for edge in ROOM_EDGES], "room_distances": build_room_distances(layout).tolist(),
               "grid_shape": list(grid.shape), "walkable_cells": len(cells), "layout_count": len(splits),
               "concrete_layout_count": len(layouts), "condition_layout_counts": layouts.loc[layouts.condition != ""].groupby("condition").size().to_dict(),
               "source_layout_counts": {kind: len(source_layouts(layouts, kind)) for kind in KINDS},
               "sampled_tasks": len(sampling) * samples_per_layout, "total_tasks": len(selected), "condition_tasks": len(conditions),
               "coverage_tasks": len(coverage), "coverage": coverage_summary, "datasets": reports, "selection_summary": reports,
               "split_tasks_per_class": counts, "feature_order": list(FEATURES), "derivation": layout["derivation"],
               "feature_thresholds": {"d_PP": {"near_max": 4 / 3, "far_min": 7 / 3},
                                      "d_DD": {"near_max": 4 / 3, "far_min": 7 / 3},
                                      "d_PD": {"near_max": 2 / 3, "far_min": 7 / 3}},
               "package_max_pd": 1 / 3,
               "feature_rule": "九房间最短跳数；同房为0；PP/DD近≤4/3、远≥7/3；PD近≤2/3、远≥7/3；中间排除，不归一化。",
               "source_rule": "Package取远远近且PD≤1/3；Batch取近近远；Mixed取远远远。",
               "split_rule": "18648个占位layout_id全局seed固定约20%校准、40%训练、40%测试；全部配对、起点、格子继承划分。",
               "sampling_rule": "每房最多两个目标；双目标不同格；每具体布局在全部合法格子和空房中心起点组合中等概率无放回采样；player均匀选空房。",
               "cost_rule": "真实四邻接格子BFS，90条序列：Package6、Batch36、Mixed48；J仅移动，无SR、认知成本、交互或奖金。",
               "selection_rule": "目标类delta≥epsilon；每具体布局内降序，split内按rank轮询布局；并列保持随机采样顺序，不降低阈值。",
               "coverage_rule": "八条件各自独立有放回均匀抽具体布局、合法格子及空房起点；不筛选不去重，分母保留none，不参与训练与校准。",
               "condition_rule": "每条件50题只取test占位，排除与主任务和自身重复；不按优势筛选；远远近不附加Package源PD≤1/3。",
               "elapsed_seconds": time.perf_counter() - started,
               "output_sha256": {name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest() for name in outputs}}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATASETS)
    parser.add_argument("--samples-per-layout", type=int, default=1000)
    parser.add_argument("--tasks-per-class", type=int, default=1200)
    parser.add_argument("--coverage-per-condition", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epsilon", type=float, default=2)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = build_datasets(**vars(args))
    print(f"每房最多两目标任务：{args.output_dir}；{result['total_tasks']}题，用时{result['elapsed_seconds']:.2f}秒")

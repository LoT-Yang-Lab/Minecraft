"""派生九房间地图，按几何最优路线构建 normative 实验任务。"""

import argparse
from collections import Counter
import hashlib
from itertools import product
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
from cognitivemap.task.optimal import EVENTS, SEQUENCE_INDICES, TYPE_MASKS
from script.classify_room_tasks import enumerate_layouts, enumerate_trials


SOURCE_MAP = ROOT / "data/maps/rooms_center_001/grid_layout.json"
DEFAULT_DATASETS = ROOT / "data/maps/rooms_normative_001"
FEATURES = ("d_PP", "d_DD", "d_PD")
KINDS = ("package", "batch", "mixed")
SPLITS = ("calibration", "train", "test")
CONDITIONS = tuple("_".join(parts) for parts in product(("near", "far"), repeat=3))
SOURCES = {"package": "far_far_near", "batch": "near_near_far", "mixed": "far_far_far"}
ROOM_MAPPING = dict(zip((f"L{i}" for i in range(1, 10)),
                        ("L2", "L3", "L1", "L4", "L6", "L5", "L7", "L9", "L8")))
ROOM_EDGES = (("L1", "L2"), ("L1", "L3"), ("L2", "L3"),
              ("L4", "L5"), ("L4", "L6"), ("L5", "L6"),
              ("L7", "L8"), ("L7", "L9"), ("L8", "L9"),
              ("L2", "L4"), ("L5", "L7"), ("L8", "L1"))
POSITION_CODES = 9 ** len(EVENTS)
COMBINATIONS = 3 * POSITION_CODES


def build_layout(source_path=SOURCE_MAP):
    """保留外围四邻接格子，去除中心，合并三处团内岔口的两段走廊。"""
    source = json.loads(Path(source_path).read_text(encoding="utf-8"))
    corridors = []
    internal = {}
    for corridor in source["corridors"]:
        if corridor["kind"] == "center":
            continue
        nodes = corridor["nodes"]
        joint = next((node for node in nodes if node.startswith("J_")), None)
        if joint is None:
            corridors.append({**corridor, "nodes": [ROOM_MAPPING[node] for node in nodes]})
        else:
            internal.setdefault(joint, []).append(corridor)
    for segments in internal.values():
        first, second = segments
        corridors.append({"nodes": [ROOM_MAPPING[first["nodes"][0]], ROOM_MAPPING[second["nodes"][1]]],
                          "kind": "internal", "waypoints": first["waypoints"] + second["waypoints"][1:]})
    return {
        "description": "九个3×3房间与十二条四邻接走廊；起点随机选择无目标房间的中心。",
        "size": source["size"], "room_size": [3, 3],
        "rooms": {f"L{i}": source["rooms"][next(old for old, new in ROOM_MAPPING.items() if new == f"L{i}")]
                  for i in range(1, 10)},
        "junctions": {}, "corridors": corridors,
        "derivation": {"source": str(Path(source_path).relative_to(ROOT)), "room_mapping": ROOM_MAPPING,
                       "rule": "保留原格子坐标；删除L10、J0和全部center通道；合并J_A/J_B/J_C两段；房间重编号后为文档十二边。"},
    }


def build_room_distances(layout):
    """只从新地图的十二条房间边计算最短跳数，不使用旧中心房间。"""
    distances = np.full((9, 9), 9, dtype=np.int64)
    np.fill_diagonal(distances, 0)
    for corridor in layout["corridors"]:
        a, b = (int(room[1:]) - 1 for room in corridor["nodes"])
        distances[a, b] = distances[b, a] = 1
    for room in range(9):
        distances = np.minimum(distances, distances[:, room, None] + distances[None, room, :])
    return distances


def build_room_layouts(layout, seed=0):
    """1680占位先全局划分，再枚举六种配对和三项平均房间距离。"""
    occupancies = enumerate_layouts()
    order = np.random.default_rng(seed).permutation([row["layout_id"] for row in occupancies])
    n = len(order) // 5
    split = {int(value): name for name, values in zip(SPLITS, (order[:n], order[n:3 * n], order[3 * n:]))
             for value in values}
    empty = {row["layout_id"]: " ".join(map(str, row["empty_rooms"])) for row in occupancies}
    distances = build_room_distances(layout)
    pairs = ((("A1", "A2"), ("A1", "A3"), ("A2", "A3")),
             (("B1", "B2"), ("B1", "B3"), ("B2", "B3")),
             (("A1", "B1"), ("A2", "B2"), ("A3", "B3")))
    rows = []
    for trial in enumerate_trials(occupancies):
        trial.pop("player")
        sums = [sum(distances[trial[a], trial[b]] for a, b in group) for group in pairs]
        condition = "" if 6 in sums else "_".join("near" if value <= 5 else "far" for value in sums)
        rows.append({**trial, "room_trial_id": trial["trial_id"], "empty_rooms": empty[trial["layout_id"]],
                     "split": split[trial["layout_id"]], "condition": condition, "dataset": condition,
                     **dict(zip(FEATURES, (value / 3 for value in sums)))})
    return pd.DataFrame(rows), pd.DataFrame({"layout_id": sorted(split),
                                           "split": [split[value] for value in sorted(split)]})


def sequence_costs(distances, starts, positions):
    """精确枚举90条序列；三个互斥类别分别含6、36、48条。"""
    routes = np.asarray(positions)[:, SEQUENCE_INDICES]
    starts = np.asarray(starts).reshape(-1, 1)
    moves = distances[starts, routes[:, :, 0]] + distances[routes[:, :, :-1], routes[:, :, 1:]].sum(axis=2)
    costs = np.column_stack([moves[:, TYPE_MASKS[name]].min(axis=1) for name in ("package", "batch", "free")])
    deltas = np.column_stack([np.delete(costs, i, axis=1).min(axis=1) - costs[:, i] for i in range(3)])
    return costs, deltas


def _positions(codes, room, tiles, centers):
    codes = np.asarray(codes)
    digits = codes[:, None] // (9 ** np.arange(len(EVENTS))) % 9
    positions = tiles[np.asarray([room[event] for event in EVENTS])[None, :], digits]
    empty = np.asarray([int(value) for value in room["empty_rooms"].split()])
    player_rooms = empty[codes // POSITION_CODES]
    return centers[player_rooms], positions, player_rooms


def _task_row(room, code, pos, cost, delta, cells, start, player_room, sample_id, task_id=None):
    row = room.to_dict()
    row.update({"task_id": (int(room.room_trial_id) - 1) * COMBINATIONS + int(code) + 1
                if task_id is None else int(task_id), "sample_id": int(sample_id),
                "position_code": int(code) % POSITION_CODES, "start_slot": int(code) // POSITION_CODES,
                "player": int(player_room), "player_row": int(cells[start, 0]), "player_col": int(cells[start, 1])})
    for event, position in zip(EVENTS, pos):
        row[f"{event}_row"], row[f"{event}_col"] = map(int, cells[position])
    row.update({f"J_{kind}": int(value) for kind, value in zip(KINDS, cost)})
    row.update({f"delta_{kind}": int(value) for kind, value in zip(KINDS, delta)})
    return row


def _select(candidates, count, rng):
    """各布局内部已按优势排序，逐rank轮询布局分配相同份额。"""
    if count == 0:
        return []
    order = rng.permutation(len(candidates))
    selected = []
    for rank in range(max((len(row["indices"]) for row in candidates), default=0)):
        for index in order:
            if rank < len(candidates[index]["indices"]):
                selected.append((int(index), rank))
                if len(selected) == count:
                    return selected
    if len(selected) != count:
        raise ValueError(f"该划分仅有{len(selected)}个达标任务，无法选取{count}个；增加每布局采样量")
    return selected


def build_datasets(output_dir=DEFAULT_DATASETS, samples_per_layout=1000, tasks_per_class=1200,
                   coverage_per_condition=1000, seed=0, epsilon=2, force=False):
    """纯几何生成、冻结划分和按布局筛选；SR不参与任何筛选或标签。"""
    inputs = (Path(__file__), SOURCE_MAP, ROOT / "script/classify_room_tasks.py",
              ROOT / "src/cognitivemap/task/grid.py", ROOT / "src/cognitivemap/task/optimal.py")
    config = {"samples_per_layout": samples_per_layout, "tasks_per_class": tasks_per_class,
              "coverage_per_condition": coverage_per_condition, "seed": seed, "epsilon": epsilon,
              "conditions_per_group": 50,
              "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}}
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
        source = layouts.loc[layouts.condition == SOURCES[kind]]
        groups = {name: [] for name in SPLITS}
        gaps = {name: Counter() for name in SPLITS}
        for row in source.itertuples(index=False):
            room = pd.Series(row._asdict())
            rng = np.random.default_rng([seed, int(room.room_trial_id), 17])
            codes = rng.choice(COMBINATIONS, samples_per_layout, replace=False)
            starts, positions, player_rooms = _positions(codes, room, tiles, centers)
            costs, deltas = sequence_costs(distances, starts, positions)
            eligible = np.flatnonzero(deltas[:, kind_index] >= epsilon)
            indices = eligible[np.argsort(-deltas[eligible, kind_index], kind="stable")]
            gaps[room.split].update(map(int, deltas[:, kind_index]))
            audit = {"source_class": kind, "split": room.split, "condition": room.condition,
                     "room_trial_id": int(room.room_trial_id), "layout_id": int(room.layout_id),
                     "pairing_id": int(room.pairing_id), "sampled_count": len(codes),
                     "eligible_count": len(indices), "selected_count": 0}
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
            used = used_codes.setdefault(int(room.room_trial_id), set())
            code = int(rng.integers(COMBINATIONS))
            while code in used:
                code = int(rng.integers(COMBINATIONS))
            used.add(code)
            starts, positions, player_rooms = _positions([code], room, tiles, centers)
            costs, deltas = sequence_costs(distances, starts, positions)
            task = _task_row(room, code, positions[0], costs[0], deltas[0], cells, starts[0], player_rooms[0], i + 1,
                             task_id=20_000_000_000 + condition_index * 50 + i)
            task.update({"source_class": "condition", "advantage_class": "", "selection_rank": 0})
            conditions.append(task)
        rng = np.random.default_rng([seed, condition_index, 53])
        frequencies = Counter(dict.fromkeys((*KINDS, "none"), 0))
        for i in range(coverage_per_condition):
            room = all_rooms.iloc[rng.integers(len(all_rooms))]
            code = int(rng.integers(COMBINATIONS))
            starts, positions, player_rooms = _positions([code], room, tiles, centers)
            costs, deltas = sequence_costs(distances, starts, positions)
            winner = np.flatnonzero(deltas[0] >= epsilon)
            dominant = KINDS[int(winner[0])] if len(winner) else "none"
            frequencies[dominant] += 1
            task = _task_row(room, code, positions[0], costs[0], deltas[0], cells, starts[0], player_rooms[0], i + 1,
                             task_id=30_000_000_000 + condition_index * coverage_per_condition + i)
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
               "sampled_tasks": len(sampling) * samples_per_layout, "total_tasks": len(selected), "condition_tasks": len(conditions),
               "coverage_tasks": len(coverage), "coverage": coverage_summary, "datasets": reports,
               "split_tasks_per_class": counts, "feature_order": list(FEATURES), "derivation": layout["derivation"],
               "feature_rule": "新十二边九房间图最短跳数；PP/DD两两均值与PD匹配均值；近≤5/3，远≥7/3，中间2排除，不归一化。",
               "split_rule": "1680个占位layout_id全局按seed固定20%校准、40%训练、40%测试；全部配对、起点、房内格子继承划分。",
               "sampling_rule": "每具体布局从3×9^6种组合无放回抽样；六目标占六个不同房间并在各自九格均匀；player均匀选三个空房间的中心。",
               "cost_rule": "真实四邻接格子BFS距离，枚举90条顺序：Package6、Batch36、Mixed48；J只计移动，无SR、认知成本、交互或奖金。",
               "selection_rule": "目标类delta≥epsilon；每room_trial_id内降序，split内按rank轮询布局；优势并列保持随机采样顺序，不降低阈值。",
               "coverage_rule": "每条件独立有放回均匀抽具体房间布局、随机起点和目标格，不按成本筛选；分母含none，不重新归一化，不用于训练或选参。",
               "condition_rule": "每条件50题只取test占位布局，随机起点与目标格，排除与主任务或自身物理重复；不按优势筛选。",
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
    print(f"九房间任务已保存：{args.output_dir}；{result['total_tasks']}题，用时{result['elapsed_seconds']:.2f}秒")

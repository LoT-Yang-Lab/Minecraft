"""第二步：从完整任务库提取指定优势的三类候选，构造房间和格子两套 21 维距离向量。"""

import argparse
import hashlib
from itertools import combinations, permutations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse.csgraph import shortest_path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.task_screening.step1_generate_tasks import NAMES, cell_distances

POINTS = ("S", "A1", "A2", "A3", "B1", "B2", "B3")
PAIRS = list(combinations(range(7), 2))
ORIGINS, TARGETS = np.array(PAIRS).T


def pair_relabelings():
    """只允许三整对货物重编号。每行给出一种重编号下 21 个距离列的新顺序。"""
    columns = np.zeros((7, 7), dtype=int)
    columns[ORIGINS, TARGETS] = columns[TARGETS, ORIGINS] = np.arange(len(PAIRS))
    orders = []
    for pickup_order in permutations((1, 2, 3)):
        delivery_order = [i + 3 for i in pickup_order]
        order = np.array([0, *pickup_order, *delivery_order])
        orders.append(columns[order[ORIGINS], order[TARGETS]])
    return np.array(orders)


RELABELINGS = pair_relabelings()


def squared_distances(points, anchors):
    """计算到各参考结构的最小 RMS 距离平方。整对换编号保持向量范数不变。"""
    points = np.asarray(points, dtype=np.float32, order="C")
    anchors = np.asarray(anchors, dtype=np.float32, order="C")
    norms = np.sum(anchors ** 2, axis=1)
    result = np.empty((len(points), len(anchors)), dtype=np.float32)
    # 每个区块只保存当前最大内积。等价于显式试遍六种编号，选择平方差最小的一种。
    aligned = [np.ascontiguousarray(anchors[:, order]) for order in RELABELINGS]
    for start in range(0, len(points), 256):
        batch = points[start:start + 256]
        best = batch @ aligned[0].T
        for candidate in aligned[1:]:
            np.maximum(best, batch @ candidate.T, out=best)
        squared = np.sum(batch ** 2, axis=1)[:, None] + norms - 2 * best
        result[start:start + len(batch)] = np.maximum(squared, 0) / points.shape[1]
    return result


def canonical_vectors(vectors):
    """每个向量取六种整对编号中字典序最小的表示，用于识别距离完全相同的结构。"""
    best = vectors.copy()
    rows = np.arange(len(best))
    for order in RELABELINGS[1:]:
        other = vectors[:, order]
        # 只有第一处不同的分量决定字典序。完全相同的两行保持原样。
        first_difference = np.argmax(other != best, axis=1)
        smaller = other[rows, first_difference] < best[rows, first_difference]
        best[smaller] = other[smaller]
    return best


def task_distance_features(room_map, start_cell, positions):
    """每行按 A1、A2、A3、B1、B2、B3 给定格子，返回含起点的 21 对房间跳数和格子步数。"""
    # 格子尺度保留每一步移动。房间尺度将同一房间内的所有格子合为一个点。
    cells = cell_distances(room_map)
    if not np.array_equal(cells, cells.T):
        raise ValueError("21 维表示要求格子间的距离对称")
    cell_rooms = np.array([int(room_map.cell_rooms[i][1:]) for i in range(len(cells))])
    adjacent = np.zeros((cell_rooms.max() + 1, cell_rooms.max() + 1), dtype=bool)
    origin, target = np.nonzero(cells == 1)
    adjacent[cell_rooms[origin], cell_rooms[target]] = True
    hops = shortest_path(adjacent, directed=False, unweighted=True).astype(int)

    points = np.column_stack((np.full(len(positions), start_cell), positions))
    rooms = cell_rooms[points]
    room_hops = hops[rooms[:, ORIGINS], rooms[:, TARGETS]]
    cell_steps = cells[points[:, ORIGINS], points[:, TARGETS]]
    return room_hops, cell_steps


def extract_features(data_dir, advantage):
    """只读取母表；每类保存该优势的全部候选，空类也保存相同列结构。"""
    from cognitivemap.environment import RoomMap

    if advantage < 1:
        raise ValueError("请指定正整数优势；优势为 0 的并列题保存在完整任务库中")
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    map_bytes = (ROOT / manifest["map"]).read_bytes()
    if hashlib.sha256(map_bytes).hexdigest() != manifest["map_sha256"]:
        raise ValueError("当前地图与生成任务时的地图不一致")
    room_map = RoomMap(json.loads(map_bytes))

    # 保留母表的原始行号与配对顺序，可用原始位置直接还原每一道任务。
    with np.load(data_dir / "tasks.npz") as table:
        task_ids = np.flatnonzero(table["steps_saved"] == advantage)
        positions = table["positions"][task_ids]
        labels = table["labels"][task_ids]
        layout_ids = table["layout_ids"][task_ids]
        minima = table["min_actions"][task_ids]
    room_hops, cell_steps = task_distance_features(room_map, manifest["start_cell"], positions)
    column_names = np.array([f"{POINTS[i]}-{POINTS[j]}" for i, j in PAIRS])

    destination = data_dir / f"advantage_{advantage}"
    destination.mkdir(exist_ok=True)
    for label, name in enumerate(NAMES):
        select = labels == label
        np.savez_compressed(
            destination / f"{name.lower()}.npz", task_ids=task_ids[select],
            layout_ids=layout_ids[select], positions=positions[select], min_actions=minima[select],
            cell_steps=cell_steps[select], room_hops=room_hops[select], feature_columns=column_names,
        )
        print(f"{name}：{select.sum():,} 题，{len(np.unique(layout_ids[select])):,} 个房间布局，"
              f"{len(np.unique(canonical_vectors(room_hops[select]), axis=0)):,} 种房间距离结构，"
              f"{len(np.unique(canonical_vectors(cell_steps[select]), axis=0)):,} 种格子距离结构")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--advantage", type=int, required=True, help="次优类别比最优类别多走的确切步数")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/task_screening", help="第一步生成的任务库目录")
    args = parser.parse_args()
    if args.advantage < 1:
        parser.error("优势须为正整数；优势 0 表示跨类别并列")
    extract_features(args.data_dir, args.advantage)


if __name__ == "__main__":
    main()

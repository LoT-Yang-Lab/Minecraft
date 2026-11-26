"""对四份候选题单分别分组并给结构排序，保留全部题目供后续编排 block。"""

import argparse
import csv
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from script.task_screening.step2_task_features import PAIRS, POINTS, canonical_vectors, task_distance_features
from script.task_screening.step3_select_tasks import DEFAULT_MIN_ROOM_DISTANCE, squared_sums
from script.world_executions.worlds import CELL_FIELDS, cells_from_record, load_map

DATA = ROOT / "data/world_executions"
POOLS = {"Package": "object_tasks/package_tasks.csv", "Batch": "object_tasks/batch_tasks.csv",
         "R1": "region_tasks/r1_tasks.csv", "R2": "region_tasks/r2_tasks.csv"}
ROOMS = ("p_a", "p_b", "p_c", "d_a", "d_b", "d_c")
FIELDS = ("pool", "world_id", *ROOMS, *CELL_FIELDS, "layout_id", "structure_id", "representative_world_id",
          "structure_rank", "within_room_threshold", "nearest_previous_room", "nearest_previous_cell")


def rank_structures(room, cell, min_room_distance):
    """按旧版贪心规则排序；没有满足房间门槛的候选后，继续按最近格子距离排序。"""
    # 平方和为整数。距离相等时按输入顺序（代表题号从小到大）决定。
    size, dimensions = cell.shape
    if size == 1:
        return [(0, True, None, None)]
    room_scores = squared_sums(room, room)
    cell_scores = squared_sums(cell, cell)
    eligible = np.sqrt(room_scores / dimensions) >= min_room_distance
    left, right = np.triu_indices(size, 1)
    pairs = np.flatnonzero(eligible[left, right])
    if not len(pairs):
        pairs = np.arange(len(left))
    best = pairs[np.argmax(cell_scores[left[pairs], right[pairs]])]
    first, second = int(left[best]), int(right[best])
    order = [(first, True, None, None)]
    remaining = np.ones(size, dtype=bool)
    remaining[first] = False
    near_room = room_scores[first].copy()
    near_cell = cell_scores[first].copy()
    passes = eligible[first].copy()

    while remaining.any():
        if len(order) == 1:
            chosen = second
        else:
            candidates = np.flatnonzero(remaining & passes)
            if not len(candidates):
                candidates = np.flatnonzero(remaining)
            chosen = candidates[np.argmax(near_cell[candidates])]
        order.append((chosen, bool(passes[chosen]), math.sqrt(near_room[chosen] / dimensions),
                      math.sqrt(near_cell[chosen] / dimensions)))
        # 只需维护到任一已选结构的最小距离，加入一个代表后更新一次。
        remaining[chosen] = False
        passes &= eligible[chosen]
        near_room = np.minimum(near_room, room_scores[chosen])
        near_cell = np.minimum(near_cell, cell_scores[chosen])
    return order


def process_pools(data_dir, output_dir, min_room_distance=DEFAULT_MIN_ROOM_DISTANCE):
    if not math.isfinite(min_room_distance) or min_room_distance < 0:
        raise ValueError("房间距离门槛须为有限非负数")
    room_map = load_map()
    centers = {r: room_map.cell_ids[tuple(xy)] for r, xy in room_map.layout["rooms"].items()}
    start = centers[room_map.layout["player_room"]]
    records = []
    room_features, cell_features = [], []

    for pool, relative_path in POOLS.items():
        with (Path(data_dir) / relative_path).open(newline="", encoding="utf-8-sig") as f:
            rows = sorted(csv.DictReader(f), key=lambda row: int(row["world_id"]))
        if not rows:
            print(f"{pool}：题库为空")
            continue
        # 新题单记录实际交互格；旧单房条件的题单只记房号，交互格固定为房间中心。
        positions = np.array([cells_from_record(row, centers) for row in rows])
        room, cell = task_distance_features(room_map, start, positions)
        room_features.extend(room)
        cell_features.extend(cell)

        # 实际房间布局只消除整对重命名；几何结构还允许不同房间产生相同距离。
        layouts, structures = {}, {}
        representatives = []
        for i, (row, vector) in enumerate(zip(rows, canonical_vectors(cell))):
            layout = tuple(sorted((row[f"p_{item}"], row[f"d_{item}"]) for item in "abc"))
            layout_id = layouts.setdefault(layout, len(layouts) + 1)
            key = tuple(vector)
            if key not in structures:
                structures[key] = len(representatives)
                representatives.append(i)
            group = structures[key]
            records.append(dict(pool=pool, world_id=int(row["world_id"]), **{k: row[k] for k in ROOMS},
                                **dict(zip(CELL_FIELDS, positions[i])),
                                layout_id=layout_id, structure_id=group + 1,
                                representative_world_id=int(rows[representatives[group]]["world_id"])))

        order = rank_structures(room[representatives], cell[representatives], min_room_distance)
        ranks = {group + 1: (rank, int(passes), near_room, near_cell)
                 for rank, (group, passes, near_room, near_cell) in enumerate(order, 1)}
        for record in records[-len(rows):]:
            rank, passes, near_room, near_cell = ranks[record["structure_id"]]
            record.update(structure_rank=rank, within_room_threshold=passes,
                          nearest_previous_room=near_room, nearest_previous_cell=near_cell)
        print(f"{pool}：{len(rows)} 题，{len(layouts)} 个房间布局，{len(order)} 个距离结构，"
              f"房间门槛内可连续选 {sum(entry[1] for entry in order)} 个")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "tasks.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    columns = [f"{POINTS[a]}-{POINTS[b]}" for a, b in PAIRS]
    np.savez_compressed(output_dir / "features.npz", pool=np.array([r["pool"] for r in records], dtype=str),
                        world_id=np.array([r["world_id"] for r in records], dtype=int), columns=columns,
                        room_hops=np.array(room_features, dtype=int).reshape(-1, len(PAIRS)),
                        cell_steps=np.array(cell_features, dtype=int).reshape(-1, len(PAIRS)),
                        min_room_distance=min_room_distance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=DATA / "task_structures")
    parser.add_argument("--min-room-distance", type=float, default=DEFAULT_MIN_ROOM_DISTANCE)
    args = parser.parse_args()
    process_pools(args.data_dir, args.output_dir, args.min_room_distance)

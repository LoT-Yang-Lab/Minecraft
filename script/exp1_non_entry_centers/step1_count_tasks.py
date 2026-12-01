"""枚举入口房间留空、每区两个房间中心格的取送任务。"""

import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from script.exp1_non_entry_centers.worlds import CELL_FIELDS, load_map, room_neighbors

OUTPUT_DIR = ROOT / "data/exp1_non_entry_centers"
ROOM_FIELDS = tuple(field.removeprefix("cell_") for field in CELL_FIELDS)

# 每组给出一个代表矩阵，行表示取件区、列表示送达区。
GROUP_NAMES = {
    "I": "Fully matched", "II": "Reciprocal delivery", "III": "Parallel delivery",
    "IV": "Cyclic delivery", "V": "Acyclic delivery",
}
REPRESENTATIVES = {
    "I":   ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "II":  ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
    "III": ((1, 0, 0), (0, 0, 2), (0, 0, 0)),
    "IV":  ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    "V":   ((0, 1, 1), (0, 0, 1), (0, 0, 0)),
}


def classify_matrices():
    """区域换名同时置换行、列，保持配送方向。"""
    labels = {}
    for group, matrix in REPRESENTATIVES.items():
        for order in permutations(range(3)):
            variant = tuple(tuple(matrix[i][j] for j in order) for i in order)
            labels[variant] = group
    return labels


def generate_task_set(output_dir: Path):
    """按固定顺序枚举具体摆放，取送配对相同的六种整对换号共用一个布局编号。"""
    room_map = load_map()
    entry_rooms = room_neighbors(room_map)[room_map.layout["player_room"]]
    region_index = {room: int(region[1:]) - 1 for room, region in room_map.room_regions.items()}
    outside = sorted(region_index, key=lambda room: int(room[1:]))
    centers = {room: room_map.cell_ids[tuple(room_map.layout["rooms"][room])] for room in outside}
    structure_names = classify_matrices()
    layout_ids = {}
    counts = Counter()
    matrices = defaultdict(set)

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as directory:
        temp = Path(directory)
        with (temp / "tasks.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow((*ROOM_FIELDS, "delivery_pair_layout_id", "layout_type", "delivery_matrix",
                             "region_occupancy", "structure_group", *CELL_FIELDS))
            for rooms in permutations(outside, 6):
                regions = [region_index[room] for room in rooms]
                if any(regions.count(region) != 2 for region in range(3)):
                    continue
                # 在完整 2–2–2 枚举中先分配编号，再筛入口，保持与已发布题库的编号一致。
                pairs = tuple(sorted(zip(rooms[:3], rooms[3:], strict=True)))
                layout_id = layout_ids.setdefault(pairs, len(layout_ids))
                if not entry_rooms.isdisjoint(rooms):
                    continue

                matrix = [[0] * 3 for _ in range(3)]
                for pickup, dropoff in pairs:
                    matrix[region_index[pickup]][region_index[dropoff]] += 1
                matrix_key = tuple(map(tuple, matrix))
                group = structure_names[matrix_key]
                counts[group] += 1
                matrices[group].add(matrix_key)
                writer.writerow((*rooms, layout_id, GROUP_NAMES[group], json.dumps(matrix, separators=(",", ":")),
                                 "2-2-2", group, *(centers[room] for room in rooms)))

        with (temp / "structure_counts.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("structure_group", "layout_type", "matrix_count", "task_count"))
            for group in GROUP_NAMES:
                writer.writerow((group, GROUP_NAMES[group], len(matrices[group]), counts[group]))
        for table in temp.iterdir():
            table.replace(output_dir / table.name)
    return counts


if __name__ == "__main__":
    counts = generate_task_set(OUTPUT_DIR)
    print(f"已保存 {sum(counts.values())} 个具体任务：{OUTPUT_DIR}")

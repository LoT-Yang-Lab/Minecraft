"""统计 2–2–2 的房间中心任务，可指定三区的入口房间是否允许放置取送点。"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from script.exp1_task_selection.experiment_map import load_map, room_neighbors
from script.exp1_task_selection.layout_groups import GROUP_NAMES, classify_matrices
from script.world_executions.worlds import CELL_FIELDS, enumerate_worlds

OUTPUT_DIR = ROOT / "data/exp1_non_entry_centers"
ROOM_FIELDS = tuple(field.removeprefix("cell_") for field in CELL_FIELDS)


def generate_task_set(output_dir: Path, *, allow_entry=False):
    """按固定顺序枚举具体摆放，取送配对相同的六种整对换号共用一个布局编号。"""
    room_map = load_map()
    entry_rooms = room_neighbors(room_map)[room_map.layout["player_room"]]
    region_index = {room: int(region[1:]) - 1 for room, region in room_map.room_regions.items()}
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
            for world in enumerate_worlds(room_map, max_per_room=1, region_counts=(2, 2, 2)):
                # 配对编号在完整 2–2–2 枚举中首次出现时分配，再筛入口，以便跨条件比较。
                pairs = tuple(sorted(zip(world.rooms[:3], world.rooms[3:], strict=True)))
                layout_id = layout_ids.setdefault(pairs, len(layout_ids))
                if not allow_entry and not entry_rooms.isdisjoint(world.rooms):
                    continue

                matrix = [[0] * 3 for _ in range(3)]
                for pickup, dropoff in pairs:
                    matrix[region_index[pickup]][region_index[dropoff]] += 1
                matrix_key = tuple(map(tuple, matrix))
                layout_type, group = structure_names[matrix_key]
                counts[group] += 1
                matrices[group].add(matrix_key)
                writer.writerow((*world.rooms, layout_id, layout_type, json.dumps(matrix, separators=(",", ":")),
                                 "2-2-2", group, *world.cells))

        with (temp / "structure_counts.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("structure_group", "layout_type", "matrix_count", "task_count"))
            for group in ("I", "II", "III", "IV", "V"):
                writer.writerow((group, GROUP_NAMES[group], len(matrices[group]), counts[group]))
        for table in temp.iterdir():
            table.replace(output_dir / table.name)
    return counts


if __name__ == "__main__":
    counts = generate_task_set(OUTPUT_DIR)
    print(f"已保存 {sum(counts.values())} 个具体任务：{OUTPUT_DIR}")

"""枚举实验一的 2–2–2 与 3–2–1 任务。每房最多一个取送点，均在房间中心。

p_a、p_b、p_c 是三件物品的取件房间，d_a、d_b、d_c 是对应投放房间。
level1、level2、level3 在联合题库内统一编号；layout_type 保留方向，structure_group 为 I–XI。
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from script.exp1_task_selection.experiment_map import load_map, room_neighbors
from script.exp1_task_selection.layout_groups import classify_matrices
from script.world_executions.worlds import enumerate_worlds


DEFAULT_OUTPUT = ROOT / "data/exp1_task_selection/combined/task_layouts.csv"
OCCUPANCIES = ((2, 2, 2), (3, 2, 1))
FIELDS = (
    "p_a", "p_b", "p_c", "d_a", "d_b", "d_c",
    "level1", "level2", "level3", "layout_type", "delivery_matrix", "kappa", "region_occupancy", "structure_group",
)


def generate_layouts(output: Path):
    """枚举两种区域占用，在同一题库内统一编号。"""
    room_map = load_map()
    region_of = {room: int(region[1:]) - 1 for room, region in room_map.room_regions.items()}
    entry_rooms = room_neighbors(room_map)[room_map.layout["player_room"]]
    matrix_labels = classify_matrices()
    relations, positions = {}, {}
    task_count = 0

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        table = Path(directory) / "task_layouts.csv"
        with table.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            for counts in OCCUPANCIES:
                occupancy = "-".join(map(str, counts))
                for world in enumerate_worlds(room_map, max_per_room=1, region_counts=counts):
                    pickups, dropoffs = world.rooms[:3], world.rooms[3:]
                    # 配送关系忽略整对换号；取送点位进一步忽略取送之间的配对。
                    pairs = tuple(sorted(zip(pickups, dropoffs)))
                    sites = (tuple(sorted(pickups)), tuple(sorted(dropoffs)))
                    level2 = relations.setdefault(pairs, len(relations))
                    level3 = positions.setdefault(sites, len(positions))

                    matrix = [[0] * 3 for _ in range(3)]
                    for pickup, dropoff in pairs:
                        matrix[region_of[pickup]][region_of[dropoff]] += 1
                    layout_type, group = matrix_labels[tuple(map(tuple, matrix))]

                    # 按 A、B、C、a、b、c 的顺序记录各区的入口房间 E 和普通房间 N。
                    kappa = ["", "", ""]
                    for room in world.rooms:
                        kappa[region_of[room]] += "E" if room in entry_rooms else "N"
                    writer.writerow((
                        *world.rooms, task_count, level2, level3, layout_type,
                        json.dumps(matrix, separators=(",", ":")), json.dumps(kappa, separators=(",", ":")),
                        occupancy, group,
                    ))
                    task_count += 1
        table.replace(output)
    return task_count, len(relations), len(positions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="联合任务布局 CSV")
    args = parser.parse_args()
    tasks, relations, positions = generate_layouts(args.output)
    print(f"{args.output}：{tasks:,} 个具体任务，{relations:,} 种 level2，{positions:,} 种 level3")

"""按物理布局相似度排列四份原始题单，逐题绘制完整地图。"""

import argparse
import csv
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.cluster.hierarchy import leaves_list, linkage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from script.task_screening._layout_figures import layout_pages
from script.task_screening.step1_generate_tasks import cell_distances
from script.world_executions.step6_rank_task_structures import DATA, POOLS
from script.world_executions.worlds import cells_from_record, load_map


def order_layouts(rows, centers, distances):
    """相同取送配对位置的题连续展示。不同摆法按固定地图上的实际位移排序。"""
    groups = {}
    for row in sorted(rows, key=lambda r: int(r["world_id"])):
        cells = cells_from_record(row, centers)
        key = tuple(sorted(zip(cells[:3], cells[3:])))
        groups.setdefault(key, []).append((int(row["world_id"]), cells))

    # 对每对摆法，尝试六种整对对应。取代价最小的对应，代价为六个端点位移之和。
    keys = list(groups)
    order = range(len(keys))
    if len(keys) > 1:
        points = np.array(keys)
        permutations_of_pairs = list(permutations(range(3)))
        condensed = []
        for index, source in enumerate(points[:-1]):
            others = points[index + 1:]
            costs = [distances[source, others[:, perm, :]].sum(axis=(1, 2)) for perm in permutations_of_pairs]
            condensed.extend(np.min(costs, axis=0))
        tree = linkage(condensed, method="average", optimal_ordering=True)
        order = leaves_list(tree)

    tasks = []
    for group_number, index in enumerate(order, start=1):
        for world_id, cells in groups[keys[index]]:
            task = dict(task_id=world_id, selection_order=len(tasks) + 1,
                        template=f"Layout {group_number:02d}")
            # 分组允许重编号，绘图仍标出每道题自己的 1、2、3。
            for number, (pickup, delivery) in enumerate(zip(cells[:3], cells[3:]), start=1):
                task[f"A{number}"] = pickup
                task[f"B{number}"] = delivery
            tasks.append(task)
    return pd.DataFrame(tasks)


def plot_raw_layouts(data_dir, output_dir):
    room_map = load_map()
    centers = {room: room_map.cell_ids[tuple(xy)] for room, xy in room_map.layout["rooms"].items()}
    start = centers[room_map.layout["player_room"]]
    distances = cell_distances(room_map)
    for pool, relative_path in POOLS.items():
        with (data_dir / relative_path).open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        tasks = order_layouts(rows, centers, distances)
        directory = output_dir / pool
        directory.mkdir(parents=True, exist_ok=True)
        generated = set()
        if rows:
            for filename, fig in layout_pages(room_map, start, {pool: tasks}, show_regions=True):
                path = directory / filename
                fig.savefig(path, dpi=180, facecolor="white")
                plt.close(fig)
                generated.add(path)
        # 再次运行时若题数变少，只移除同一类别上次生成的多余分页。
        for path in directory.glob(f"{pool}_[0-9]*-[0-9]*.png"):
            if path not in generated:
                path.unlink()
        print(f"{pool}：{len(rows)} 题，{len(generated)} 页")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures/world_executions/per_region_2_max_per_room_1/raw_layouts")
    args = parser.parse_args()
    plot_raw_layouts(args.data_dir, args.output_dir)

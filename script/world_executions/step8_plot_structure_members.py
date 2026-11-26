"""每种取送点占房布局绘一张图，逐一展示该题库已选中的具体任务。"""

import argparse
from math import ceil, sqrt
from pathlib import Path
import sys
from types import SimpleNamespace

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from script.task_screening._layout_figures import DROPOFF, PICKUP, REGION_FILLS, START, draw_task_layout
from script.world_executions.step6_rank_task_structures import DATA, POOLS
from script.world_executions.worlds import cells_from_record, load_map


def occupancy_groups(tasks):
    """同类端点独立忽略编号；例如只互换两个送达点的编号也属于同一布局。"""
    groups = {}
    for task in tasks.sort_values("world_id").itertuples(index=False):
        pickups = tuple(sorted((task.p_a, task.p_b, task.p_c)))
        deliveries = tuple(sorted((task.d_a, task.d_b, task.d_c)))
        groups.setdefault((pickups, deliveries), []).append(task)
    return groups


def plot_members(table, output_dir, *, data_dir=DATA):
    if table is None:
        tasks = pd.concat([pd.read_csv(data_dir / path).assign(pool=pool) for pool, path in POOLS.items()])
    else:
        tasks = pd.read_csv(table)
    room_map = load_map()
    centers = {room: room_map.cell_ids[tuple(xy)] for room, xy in room_map.layout["rooms"].items()}
    start = centers[room_map.layout["player_room"]]
    legend = [Line2D([], [], marker=m, color=c, linestyle="none", label=label)
              for m, c, label in (("o", PICKUP, "Pickup"), ("s", DROPOFF, "Delivery"), ("*", START, "Start"))]
    legend.extend(Patch(facecolor=color, edgecolor="#85939B", label=r) for r, color in REGION_FILLS.items())

    for pool in POOLS:
        pool_tasks = tasks[tasks.pool == pool]
        groups = occupancy_groups(pool_tasks)
        directory = output_dir / pool
        directory.mkdir(parents=True, exist_ok=True)
        for layout, ((pickups, deliveries), members) in enumerate(groups.items(), start=1):
            n = len(members)
            cols = min(5, ceil(sqrt(n)))
            rows = ceil(n / cols)
            fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=(max(4.6, 3.55 * cols), 3.4 * rows + 1.45))
            height = fig.get_figheight()
            fig.subplots_adjust(left=.025, right=.98, bottom=.025, top=1-1.37/height, wspace=.09, hspace=.2)
            fig.suptitle(f"{pool}   ·   Layout {layout:02d}", x=.025, y=1-.12/height,
                         ha="left", va="top", fontsize=15, fontweight="bold", color=START)
            fig.text(.025, 1-.43/height, f"Pickup: {', '.join(pickups)}     Delivery: {', '.join(deliveries)}",
                     ha="left", va="top", fontsize=9, color=START)
            fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.016, 1-.66/height),
                       frameon=False, ncol=3 if cols == 1 else len(legend), handletextpad=.25, columnspacing=.9)
            for panel, (ax, task) in enumerate(zip(axes.flat, members), 1):
                cells = cells_from_record(task._asdict(), centers)
                endpoints = dict(zip(("A1", "A2", "A3", "B1", "B2", "B3"), cells, strict=True))
                view = SimpleNamespace(task_id=task.world_id, selection_order=panel,
                                       template="", **endpoints)
                draw_task_layout(ax, room_map, start, view, show_regions=True)
                ax.set_title(f"ID {task.world_id}", loc="left", fontsize=10, color=START)
            for ax in axes.flat[n:]:
                ax.set_visible(False)
            fig.savefig(directory / f"Layout_{layout:02d}.png", dpi=180, facecolor="white")
            plt.close(fig)
        # 当前题单可能比上一次产生更少布局；只清理本脚本编号范围外的旧图。
        for path in directory.glob("Layout_*.png"):
            number = path.stem.removeprefix("Layout_")
            if number.isdecimal() and int(number) > len(groups):
                path.unlink()
        print(f"{pool}：{len(pool_tasks)} 道入选题，{len(groups)} 种取送点占房布局")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--data-dir", type=Path, default=DATA, help="含四份原始入选 CSV 的目录")
    inputs.add_argument("--table", type=Path, help="也可读取含 pool 和六个房间字段的逐题合并表")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures/world_executions/per_region_2_max_per_room_1/structure_members")
    args = parser.parse_args()
    plot_members(args.table, args.output_dir, data_dir=args.data_dir)

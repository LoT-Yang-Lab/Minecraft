"""绘制筛选后 Object 题库的优势密度与具体任务地图；每道题只计一次。"""

import argparse
from pathlib import Path

from script.world_executions.plot_task_advantage_densities import BANDWIDTH, draw_panel
from script.world_executions.step8_plot_structure_members import occupancy_groups
from script.task_screening._layout_figures import layout_pages
from script.world_executions.worlds import cells_from_record, load_map

from matplotlib import pyplot as plt
import pandas as pd


def render(data_dir, figure_dir):
    room_map = load_map()
    centers = {room: room_map.cell_ids[tuple(xy)] for room, xy in room_map.layout["rooms"].items()}
    start = centers[room_map.layout["player_room"]]
    layouts_dir = figure_dir / "layouts"
    layouts_dir.mkdir(parents=True, exist_ok=True)
    samples = {}
    selections = {}
    for pool in ("Package", "Batch"):
        tasks = pd.read_csv(data_dir / "object_tasks" / f"{pool.lower()}_tasks.csv")
        samples[pool] = tasks.advantage.to_numpy()
        views = []
        # 与训练使用相同的占房布局编号；同一布局内按题号相邻排列。
        for layout, members in enumerate(occupancy_groups(tasks).values(), start=1):
            for task in members:
                cells = cells_from_record(task._asdict(), centers)
                view = dict(task_id=task.world_id, selection_order=len(views) + 1,
                            template=f"Layout {layout:02d}   ·   Δ {task.advantage:.1f}")
                for number, (pickup, delivery) in enumerate(zip(cells[:3], cells[3:]), start=1):
                    view[f"A{number}"] = pickup
                    view[f"B{number}"] = delivery
                views.append(view)
        selections[pool] = pd.DataFrame(views)

    for filename, fig in layout_pages(room_map, start, selections, show_regions=True):
        fig.savefig(layouts_dir / filename, dpi=180, facecolor="white")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.55), layout="constrained")
    draw_panel(ax, samples, max(v.max() for v in samples.values()) + 4 * BANDWIDTH)
    ax.set_ylabel("Probability density")
    fig.savefig(figure_dir / "object_advantage_density.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    render(args.data_dir, args.figure_dir)

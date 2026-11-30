"""筛选两项收益优势均至少 0.1 的区域题，保存训练题单、具体格子布局和优势分布。"""

import argparse
from pathlib import Path

import pandas as pd

from script.world_executions.plot_task_advantage_densities import BANDWIDTH, draw_panel
from script.task_screening._layout_figures import layout_pages
from script.world_executions.step8_plot_structure_members import occupancy_groups
from script.world_executions.worlds import cells_from_record, load_map

from matplotlib import pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
CONDITION = "per_region_2_max_per_room_2"
SUBSET = "region_advantage_ge_0p1"
METRICS = {
    "min_region_advantage": "Regional return advantage",
    "target_first_advantage": "Target-first return vs. Basic",
}


def prepare(data_dir, output_dir, figure_dir):
    room_map = load_map()
    centers = {room: room_map.cell_ids[tuple(xy)] for room, xy in room_map.layout["rooms"].items()}
    start = centers[room_map.layout["player_room"]]
    tasks_dir = output_dir / "region_tasks"
    layouts_dir = figure_dir / "layouts"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    layouts_dir.mkdir(parents=True, exist_ok=True)
    banks, selections = {}, {}
    for region in ("R1", "R2"):
        filename = f"{region.lower()}_tasks.csv"
        raw = pd.read_csv(data_dir / "region_tasks" / filename,
                          dtype={"best_target_first_priorities": str})
        # 原始题单将十进制奖励差写为精确的小数（包括 0.1），此处保留等号。
        tasks = raw[raw[list(METRICS)].ge(0.1).all(axis=1)]
        if tasks.empty:
            raise ValueError(f"{region} 没有满足两项阈值的任务")
        tasks.to_csv(tasks_dir / filename, index=False)
        banks[region] = tasks
        groups = occupancy_groups(tasks)
        views = []
        for layout, members in enumerate(groups.values(), start=1):
            for task in members:
                cells = cells_from_record(task._asdict(), centers)
                view = dict(task_id=task.world_id, selection_order=len(views) + 1,
                            template=f"Layout {layout:02d}")
                view.update(zip(("A1", "A2", "A3", "B1", "B2", "B3"), cells, strict=True))
                views.append(view)
        selections[region] = pd.DataFrame(views)
        print(f"{region} 保留 {len(tasks)}/{len(raw)} 道题，{len(groups)} 个占房布局。")

    # 布局内按题号排序，绘图和训练都使用题单中保存的六个实际格子。
    for filename, fig in layout_pages(room_map, start, selections, show_regions=True):
        fig.savefig(layouts_dir / filename, dpi=180, facecolor="white")
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 3.65), sharey=True, layout="constrained")
    xmax = max(b[list(METRICS)].max().max() for b in banks.values()) + 4 * BANDWIDTH
    for ax, (field, title) in zip(axes, METRICS.items(), strict=True):
        samples = {region: bank[field].to_numpy() for region, bank in banks.items()}
        draw_panel(ax, samples, xmax, title)
    axes[0].set_ylabel("Probability density")
    fig.savefig(figure_dir / "region_advantage_density.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/world_executions" / CONDITION)
    parser.add_argument("--output-dir", type=Path, help="默认放在原始数据目录下的阈值子目录")
    parser.add_argument("--figure-dir", type=Path,
                        default=ROOT / "figures/world_executions" / CONDITION / SUBSET)
    args = parser.parse_args()
    prepare(args.data_dir, args.output_dir or args.data_dir / SUBSET, args.figure_dir)

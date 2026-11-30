"""在同一张格子地图上绘制任务筛选清单，每页 2 行 5 列。"""

from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle

PICKUP = "#0072A5"
DROPOFF = "#F1AC46"
START = "#263540"
REGION_FILLS = {"R1": "#DAECE3", "R2": "#E8E0F1", "R3": "#F4E1D3"}


def draw_task_layout(ax, room_map, start_cell, task, show_regions=False, *, door_links=None):
    """按正式地图坐标标出六个取送格。区域任务另标房间分区与本题模板。"""
    # 先画门两端的连接，再用白底房间盖住室内线段，空白处只留下中性的细虚线。
    if door_links is None:
        door_links = [[door["from"][::-1], door["to"][::-1]] for door in room_map.layout["doors"]]
    ax.add_collection(LineCollection(door_links, colors="#AEB9BF", linewidths=0.65,
                                     linestyles=(0, (2, 2)), zorder=0))
    grid_lines = []
    for room, (row, col) in room_map.layout["rooms"].items():
        region = room_map.room_regions.get(room)
        fill = REGION_FILLS.get(region, "white") if show_regions else "white"
        ax.add_patch(Rectangle((col - 1.5, row - 1.5), 3, 3, facecolor=fill,
                               edgecolor="#85939B", linewidth=0.65, zorder=1))
        for offset in (-0.5, 0.5):
            grid_lines.append([(col - 1.5, row + offset), (col + 1.5, row + offset)])
            grid_lines.append([(col + offset, row - 1.5), (col + offset, row + 1.5)])
        ax.text(col, row - 1.85, room, fontsize=5.4, color="#52616B", ha="center", va="bottom",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.1), zorder=3)
    ax.add_collection(LineCollection(grid_lines, colors="#DAE0E3", linewidths=0.45, zorder=2))

    # 标记大小用格子为单位，两个事件即使在相邻格子也能分开阅读。
    for pair in (1, 2, 3):
        row, col = room_map.cells[getattr(task, f"A{pair}")]
        ax.add_patch(Circle((col, row), 0.47, facecolor=PICKUP, edgecolor="none", zorder=4))
        ax.text(col, row, str(pair), color="white", fontsize=5.2, fontweight="bold",
                ha="center", va="center", zorder=5)
        row, col = room_map.cells[getattr(task, f"B{pair}")]
        ax.add_patch(Rectangle((col - 0.45, row - 0.45), 0.9, 0.9,
                               facecolor=DROPOFF, edgecolor="none", zorder=4))
        ax.text(col, row, str(pair), color="#362813", fontsize=5.2, fontweight="bold",
                ha="center", va="center", zorder=5)
    row, col = room_map.cells[start_cell]
    ax.plot(col, row, marker="*", markersize=6.5, color=START, linestyle="none", zorder=5)

    rows, cols = room_map.cells.T
    ax.set(xlim=(cols.min() - 1.3, cols.max() + 1.3),
           ylim=(rows.max() + 1.1, rows.min() - 2.2), aspect="equal")
    ax.set_axis_off()
    title = f"{task.selection_order:02d}   ·   ID {task.task_id}"
    if show_regions:
        title += f"   ·   {task.template}"
    ax.set_title(title, loc="left", fontsize=9, color=START, pad=4)


def layout_pages(room_map, start_cell, selections, show_regions=False):
    """按题单顺序生成各组的布局页，返回文件名与 Figure，供 notebook 显示和保存。"""
    labels = ("Pickup A", "Delivery B", "Start") if show_regions else ("取件 A", "交付 B", "起点")
    symbols = (("o", PICKUP), ("s", DROPOFF), ("*", START))
    legend = [
        Line2D([], [], linestyle="none", marker=marker, color=color, markersize=7, label=label)
        for (marker, color), label in zip(symbols, labels)
    ]
    if show_regions:
        for region, color in REGION_FILLS.items():
            legend.append(Patch(facecolor=color, edgecolor="#85939B", linewidth=0.5, label=region))

    for name, chosen in selections.items():
        ordered = chosen.sort_values("selection_order")
        for offset in range(0, len(ordered), 10):
            page = ordered.iloc[offset:offset + 10]
            first, last = page["selection_order"].iloc[[0, -1]]
            fig, axes = plt.subplots(2, 5, figsize=(17.5, 7.45))
            fig.subplots_adjust(left=0.02, right=0.985, top=0.88, bottom=0.025, wspace=0.10, hspace=0.20)
            fig.suptitle(f"{name}   ·   {first:02d}–{last:02d}", x=0.022, y=0.974, ha="left",
                         fontsize=19, fontweight="bold", color=START)
            fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(0.985, 0.966),
                       frameon=False, ncol=len(legend), handletextpad=0.25, columnspacing=1.1)
            for ax, task in zip(axes.flat, page.itertuples(index=False)):
                draw_task_layout(ax, room_map, start_cell, task, show_regions)
            for ax in axes.flat[len(page):]:
                ax.set_visible(False)
            yield f"{name}_{first:02d}-{last:02d}.png", fig

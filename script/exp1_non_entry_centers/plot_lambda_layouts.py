"""每个 λ 一个文件夹，每个优势档一张图，按配对布局 ID 从左到右、从上到下排列。"""

import argparse
import csv
import sys
from collections import defaultdict
from math import ceil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from script.exp1_cell_task_selection.plot_selected_step_gap_layouts import MEEPLE, PAIR_COLORS, PLAYER, ROOM_CENTERS
from script.exp1_task_selection.experiment_map import load_map, room_neighbors

DATA = ROOT / "data/exp1_non_entry_centers/basic_mixed_lambda_bands"
FIGURES = ROOT / "figures/exp1_non_entry_centers/task_layouts"
LAMBDAS = tuple(f"{tick / 10:.1f}" for tick in range(11))
BANDS = tuple(range(-2, 3))


def draw_layout(ax, task, regions, edges):
    """沿用参考图的四排房间；中央棋子为起点，方块和同色圆环构成一对。"""
    for rooms in regions.values():
        ax.add_patch(Polygon([ROOM_CENTERS[r] for r in rooms], closed=True,
                             facecolor="#EEF2F4", edgecolor="none", zorder=0))
    ax.add_collection(LineCollection(edges, colors="#8B9FA8", linewidths=.85, zorder=1))
    for room, (x, y) in ROOM_CENTERS.items():
        border = "#71878E" if room == "L0" else "#A7B7BE"
        ax.add_patch(FancyBboxPatch((x - 1.47, y - 1.47), 2.94, 2.94,
                                   boxstyle="round,pad=0,rounding_size=.35", facecolor="white",
                                   edgecolor=border, linewidth=.95, zorder=2))
    for letter, color in PAIR_COLORS.items():
        x, y = ROOM_CENTERS[task[f"p_{letter.lower()}"]]
        ax.add_patch(Rectangle((x - .97, y - .97), 1.94, 1.94,
                               facecolor=color, edgecolor="none", zorder=3))
        ax.text(x, y, letter, color="white", ha="center", va="center", fontsize=7.5, weight="bold", zorder=4)
        x, y = ROOM_CENTERS[task[f"d_{letter.lower()}"]]
        ax.add_patch(Circle((x, y), .99, facecolor="white", edgecolor=color, linewidth=1.35, zorder=3))
        ax.text(x, y, letter, color=color, ha="center", va="center", fontsize=7.5, weight="bold", zorder=4)
    ax.plot(*ROOM_CENTERS["L0"], marker=MEEPLE, markersize=10.5, markeredgewidth=0,
            color=PLAYER, linestyle="none", zorder=3)
    ax.set(xlim=(-10.9, 10.9), ylim=(17.25, -2.1), aspect="equal")
    ax.set_axis_off()
    # 标题直接读取题库中的精确比较结果，等号表示多类并列最优。
    pair = task["best_of_package_batch"].replace("|", " = ")
    overall = task["best_of_package_batch_mixed"].replace("|", " = ")
    ax.set_title(f"P vs B: {pair}\nAll three: {overall}", fontsize=8, linespacing=1.2,
                 color="#29383F", pad=3, loc="center")


def plot_band(lam, band, tasks, regions, edges):
    """画布随题数扩展；每道题占用相同的物理尺寸，末行不足时左右居中。"""
    n = len(tasks)
    if not n:
        raise ValueError(f"λ={lam} 的 {band:+d} 档没有可画的布局")
    rows = ceil(n / 5)
    cols = ceil(n / rows)
    fig = plt.figure(figsize=(2.2 * cols, 2.38 * rows), facecolor="white")
    for index, task in enumerate(tasks):
        row, col = divmod(index, cols)
        row_count = min(cols, n - row * cols)
        left = (col + (cols - row_count) / 2 + .035) / cols
        bottom = (rows - 1 - row + .03) / rows
        ax = fig.add_axes([left, bottom, .93 / cols, .79 / rows])
        draw_layout(ax, task, regions, edges)

    folder = FIGURES / f"lambda_{lam}"
    folder.mkdir(parents=True, exist_ok=True)
    band_label = "0" if band == 0 else f"{band:+d}"
    path = folder / f"column_{band + 3:02d}_band_{band_label}.png"
    # 在 PNG 元数据中保留面板顺序，读图时无需把 ID 叠在图上。
    ids = ",".join(task["delivery_pair_layout_id"] for task in tasks)
    fig.savefig(path, dpi=240, facecolor="white", metadata={"delivery_pair_layout_ids": ids})
    plt.close(fig)
    return path


def plot_layouts(lambdas, bands):
    room_map = load_map()
    edges = [(ROOM_CENTERS[a], ROOM_CENTERS[b]) for a, neighbors in room_neighbors(room_map).items()
             for b in sorted(neighbors) if a < b]
    for lam in lambdas:
        groups = defaultdict(list)
        with (DATA / f"lambda_{lam}.csv").open(encoding="utf-8", newline="") as stream:
            for task in csv.DictReader(stream):
                groups[int(task["advantage_band"])].append(task)
        for band in bands:
            tasks = sorted(groups[band], key=lambda task: int(task["delivery_pair_layout_id"]))
            print(plot_band(lam, band, tasks, room_map.layout["regions"], edges), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lambda", dest="lam", choices=LAMBDAS, help="仅绘制指定 λ，默认全部")
    parser.add_argument("--band", type=int, choices=BANDS, help="仅绘制指定优势档，默认全部")
    args = parser.parse_args()
    plot_layouts((args.lam,) if args.lam else LAMBDAS, (args.band,) if args.band is not None else BANDS)

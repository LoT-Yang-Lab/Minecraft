"""按配送结构与实测步差，将每格选中的具体任务并排画在实验一地图上。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from html import escape
from itertools import repeat
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.path import Path as PlotPath
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from script.exp1_cell_task_selection.plot_level2_step_gap_by_structure import DATA_DIR, FIGURE_DIR
from script.exp1_cell_task_selection.select_layouts_by_step_gap import MAX_GAP, PER_CELL
from script.exp1_task_selection.experiment_map import load_map, room_neighbors
from script.exp1_task_selection.layout_groups import GROUP_NAMES

SELECTION = f"abs_gap_le_{MAX_GAP}_selected_{PER_CELL}"
FONT = {"font.family": ["DejaVu Sans", "Noto Sans CJK JP", "Droid Sans Fallback"]}
INK = "#263540"
PLAYER = "#46585B"
PAIR_COLORS = {"A": "#246DCE", "B": "#8645AB", "C": "#008873"}
# 参考图从上到下的四排房间。只平移整间房，房间内每格仍占一个坐标单位。
ROOM_ROWS = (("L3",), ("L1", "L2"), ("L8", "L0", "L4"), ("L9", "L7", "L5", "L6"))
ROOM_CENTERS = {
    room: ((col - row / 2) * 5.9, row * 5.05)
    for row, rooms in enumerate(ROOM_ROWS) for col, room in enumerate(rooms)
}
# 起点与图例使用同一个棋子轮廓。标记局部坐标的正 y 朝上。
MEEPLE = PlotPath([
    (-.12, .25), (-.18, .34), (-.17, .44), (-.09, .51), (.09, .51), (.17, .44),
    (.18, .34), (.12, .25), (.32, .22), (.49, .02), (.46, -.08), (.36, -.10),
    (.24, -.04), (.33, -.40), (.27, -.48), (.12, -.48), (0, -.27), (-.12, -.48),
    (-.27, -.48), (-.33, -.40), (-.24, -.04), (-.36, -.10), (-.46, -.08),
    (-.49, .02), (-.32, .22), (-.12, .25),
], closed=True)


def display_cell(room_map, cell):
    """把题目的真实格子平移到对应的示意房间，保留它相对房间中心的行、列偏移。"""
    room = room_map.cell_rooms[cell]
    row, col = room_map.cells[cell]
    center_row, center_col = room_map.layout["rooms"][room]
    x, y = ROOM_CENTERS[room]
    return x + (col - center_col), y + (row - center_row)


def draw_task(ax, room_map, task, edges, *, show_room_ids):
    """房间按参考图排列，连线表示地图的真实邻接。取件与投放使用同一字母与颜色。"""
    ax.add_collection(LineCollection([(ROOM_CENTERS[a], ROOM_CENTERS[b]) for a, b in edges],
                                     colors=["#657E85" if "L0" in edge else "#98ACB9" for edge in edges],
                                     linewidths=1.0, zorder=0))
    grid = []
    for room, (x, y) in ROOM_CENTERS.items():
        border = "#71888D" if room == "L0" else "#98ACB9"
        ax.add_patch(FancyBboxPatch((x - 1.5, y - 1.5), 3, 3, boxstyle="round,pad=0,rounding_size=0.24",
                                    facecolor="white", edgecolor=border, linewidth=0.95, zorder=1))
        for offset in (-0.5, 0.5):
            grid.append([(x + offset, y - 1.48), (x + offset, y + 1.48)])
            grid.append([(x - 1.48, y + offset), (x + 1.48, y + offset)])
        # 每张图最左一个面板给出房间编号，后面的面板共用相同方位。
        if show_room_ids:
            tx, ty, ha, va = x, y + 1.73, "center", "top"
            if room == "L3":
                ty, va = y - 1.73, "bottom"
            elif room in ("L1", "L8"):
                tx, ty, ha, va = x - 1.82, y, "right", "center"
            elif room in ("L2", "L4"):
                tx, ty, ha, va = x + 1.82, y, "left", "center"
            ax.text(tx, ty, room, ha=ha, va=va, fontsize=6.0, color="#516570", zorder=3)
    ax.add_collection(LineCollection(grid, colors="#E0E6EA", linewidths=0.40, zorder=2))

    for region, rooms in room_map.layout["regions"].items():
        xs, ys = zip(*(ROOM_CENTERS[room] for room in rooms))
        ax.text(sum(xs) / len(xs), sum(ys) / len(ys), rf"$\Lambda_{{{region[1:]}}}$",
                ha="center", va="center", fontsize=9.5, color="#344661", zorder=3)

    for letter, color in PAIR_COLORS.items():
        for role in ("p", "d"):
            x, y = display_cell(room_map, getattr(task, f"cell_{role}_{letter.lower()}"))
            if role == "p":
                marker = Rectangle((x - 0.43, y - 0.43), 0.86, 0.86, facecolor=color, edgecolor=color, linewidth=0.6)
                text_color = "white"
            else:
                marker = Circle((x, y), 0.44, facecolor="white", edgecolor=color, linewidth=1.1)
                text_color = color
            marker.set_zorder(4)
            ax.add_patch(marker)
            ax.text(x, y, letter, ha="center", va="center", color=text_color, fontsize=6.4, weight="bold", zorder=5)
    ax.plot(*display_cell(room_map, task.start_cell), marker=MEEPLE, markersize=13, color=PLAYER,
            markeredgewidth=0, linestyle="none", zorder=5)
    ax.set(xlim=(-11.35, 11.35), ylim=(18.05, -2.85), aspect="equal")
    ax.set_axis_off()
    ax.set_title(f"{task.selection_rank:02d}   ·   ID {task.level0}", loc="left", fontsize=9, color=INK, pad=4)


def render_cell(room_map, rows, output):
    """一题一个等尺寸面板，少于五题时收窄画布。rows 已按入选顺序排列。"""
    first = rows.iloc[0]
    gap = int(first.step_gap)
    if gap == 0:
        comparison = "Package 与 Batch 步数相同"
    elif gap > 0:
        comparison = f"Package 少走 {gap} 步"
    else:
        comparison = f"Batch 少走 {abs(gap)} 步"
    title = f"{first.structure_group} · {first.structure_name}"
    region = first.region_occupancy.replace("-", "–")
    signed_gap = f"{gap:+d}".replace("-", "−") if gap else "0"

    panel, gutter, margin = 4.0, 0.16, 0.24  # 英寸；两题和五题的每个格子保持相同大小。
    width = 2 * margin + len(rows) * panel + (len(rows) - 1) * gutter
    # 连哪两间房从实验地图读取；参考图只指定房间在纸面上的位置。
    edges = [(a, b) for a, others in room_neighbors(room_map).items() for b in sorted(others) if a < b]
    fig, axes = plt.subplots(1, len(rows), figsize=(width, 5.15), squeeze=False, facecolor="white")
    try:
        fig.subplots_adjust(left=margin / width, right=1 - margin / width, bottom=0.14,
                            top=0.78, wspace=gutter / panel)
        fig.text(margin / width, 0.95, title, va="top", fontsize=17, weight="semibold", color=INK)
        fig.text(margin / width, 0.866, f"{region}    ·    Δ = {signed_gap}    ·    {comparison}",
                 va="top", fontsize=10, color="#475663")
        for ax, task in zip(axes[0], rows.itertuples(index=False), strict=True):
            draw_task(ax, room_map, task, edges, show_room_ids=(ax is axes[0, 0]))
            ax.text(0.5, -0.04, f"Package {task.package_steps} 步   ·   Batch {task.batch_steps} 步",
                    transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color="#475663")

        legend = [Line2D([], [], linestyle="none", marker=marker, markersize=8, color=PLAYER,
                         markerfacecolor=face, label=label)
                  for marker, face, label in [("s", PLAYER, "取件"), ("o", "white", "投放"), (MEEPLE, PLAYER, "起点")]]
        fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(margin / width, 0.025),
                   ncol=3, frameon=False, borderaxespad=0, handletextpad=0.25, columnspacing=1.1, fontsize=9)
        fig.text(1 - margin / width, 0.05, "A、B、C 按同色字母配对",
                 ha="right", va="center", color="#475663", fontsize=9)

        # PNG 元数据保留图内从左至右的具体题号，可直接回查原题单。
        metadata = {"Title": title, "Description": "三角房间布局，实心方块取件，空心圆投放。",
                    "structure_group": first.structure_group, "step_gap": str(gap),
                    "level0_ids": ",".join(rows.level0.astype(str))}
        with TemporaryDirectory(dir=output.parent) as scratch:
            tmp = Path(scratch) / output.name
            fig.savefig(tmp, dpi=200, facecolor="white", metadata=metadata)
            tmp.replace(output)
    finally:
        plt.close(fig)


def plot_structure(rows, output_dir):
    room_map = load_map()
    group = rows.iloc[0].structure_group
    number = list(GROUP_NAMES).index(group) + 1
    folder = Path(f"{number:02d}_{group}_{GROUP_NAMES[group].replace(' ', '_')}")
    (output_dir / folder).mkdir(parents=True, exist_ok=True)
    pages = []
    with plt.rc_context(FONT):
        for gap, members in rows.groupby("step_gap", sort=True):
            members = members.sort_values("selection_rank")
            code = f"{int(gap):+03d}" if gap else "00"
            path = folder / f"step_gap_{code}.png"
            render_cell(room_map, members, output_dir / path)
            pages.append((group, int(gap), len(members), path))
    return pages


def write_index(output_dir, pages):
    """索引沿用热图的行列，单击入选数打开本格唯一的一张 PNG。"""
    links = {(group, gap): (count, path) for group, gap, count, path in pages}
    gaps = range(-MAX_GAP, MAX_GAP + 1)
    headings = "".join(f"<th scope='col'>{gap:+d}</th>" if gap else "<th scope='col'>0</th>" for gap in gaps)
    body = []
    for group, name in GROUP_NAMES.items():
        cells = [f"<tr><th scope='row'>{group} · {escape(name)}</th>"]
        for gap in gaps:
            if (group, gap) in links:
                count, path = links[group, gap]
                cells.append(f'<td><a href="{escape(path.as_posix(), quote=True)}">{count}</a></td>')
            else:
                cells.append("<td>—</td>")
        body.append("".join(cells) + "</tr>")
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>入选任务布局</title>
<style>
body{font:15px system-ui,sans-serif;color:#263540;margin:2rem}h1{font-size:1.5rem}p{color:#475663}
section{overflow-x:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:center;white-space:nowrap;padding:.45rem;border-bottom:1px solid #dbe2e6}
th:first-child{text-align:left}td{color:#87939b}td a{display:block;color:#155b8e;text-underline-offset:3px}
</style><h1>入选任务布局</h1><p>步差 = Batch 步数 − Package 步数。点击入选数查看三角布局，实心方块取件，空心圆投放。</p>
<section><table><thead><tr><th scope="col">配送结构</th>"""
    (output_dir / "index.html").write_text(
        html + headings + "</tr></thead><tbody>" + "\n".join(body) + "</tbody></table></section></html>",
        encoding="utf-8",
    )


def plot_layouts(selection_dir, output_dir, workers):
    tasks = pd.read_csv(selection_dir / "selected_tasks.csv")
    summary = pd.read_csv(selection_dir / "cell_summary.csv")
    keys = ["structure_group", "step_gap"]
    counts = summary.set_index(keys)["selected_count"]
    actual = tasks.groupby(keys).size()
    if (not actual.sort_index().equals(counts[counts.gt(0)].sort_index())
            or not tasks.level0.is_unique or not tasks.level2.is_unique):
        raise ValueError("题单与分格统计的入选数或唯一编号不匹配")
    if not (tasks.batch_steps - tasks.package_steps).eq(tasks.step_gap).all():
        raise ValueError("题单步差与两种策略的实测步数不符")
    groups = [rows for _, rows in tasks.groupby("structure_group", sort=False)]
    if workers == 1:
        per_structure = [plot_structure(rows, output_dir) for rows in groups]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            per_structure = list(pool.map(plot_structure, groups, repeat(output_dir)))
    pages = [page for group_pages in per_structure for page in group_pages]
    write_index(output_dir, pages)
    print(f"{len(groups)} 个结构目录，{len(pages)} 张图，共 {len(tasks):,} 道具体任务。\n{output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-dir", type=Path, default=DATA_DIR / "item_cost_0" / SELECTION)
    parser.add_argument("--output-dir", type=Path, default=FIGURE_DIR / SELECTION)
    parser.add_argument("--workers", type=int, default=4, help="并行绘制的配送结构数")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 必须是正整数")
    plot_layouts(args.selection_dir, args.output_dir, args.workers)

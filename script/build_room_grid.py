"""导出固定的十房间地图、实际距离表和地图图像。"""

import argparse
import json
from pathlib import Path

import numpy as np

from cognitivemap.task.grid import build_grid, measure_grid


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LAYOUT = ROOT / "data/maps/rooms_center_001/grid_layout.json"
DEFAULT_FIGURE = ROOT / "figures/room_structure_datasets/continuous_grid.png"
CHINESE_FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def write_grid(grid, player_position, path):
    """用 #、.、S 分别保存墙、可走格和玩家起点。"""
    characters = np.where(grid < 0, "#", ".")
    characters[tuple(player_position)] = "S"
    Path(path).write_text("\n".join("".join(row) for row in characters) + "\n", encoding="utf-8")


def plot_grid(grid, layout, path, metrics=None):
    """显示房间、逐格走廊和房间外岔口。"""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    font_manager.fontManager.addfont(str(CHINESE_FONT))
    font_name = font_manager.FontProperties(fname=CHINESE_FONT).get_name()
    colors = ["#273445", "#a3b0bd", *["#d5ebe2"] * 3, *["#eee3c0"] * 3, *["#e4d9ed"] * 3, "#f4dfaa", "#47a8ad", "#e9b949"]
    display = grid + 1
    for corridor in layout["corridors"]:
        if corridor["kind"] == "internal":
            continue
        color = 12 if corridor["kind"] == "outer" else 13
        for (r1, c1), (r2, c2) in zip(corridor["waypoints"], corridor["waypoints"][1:]):
            dr, dc = (r2 > r1) - (r2 < r1), (c2 > c1) - (c2 < c1)
            for i in range(abs(r2 - r1) + abs(c2 - c1) + 1):
                p = (r1 + i * dr, c1 + i * dc)
                if grid[p] == 0:
                    display[p] = color
    metrics = measure_grid(layout, grid) if metrics is None else metrics
    height, width = grid.shape
    with plt.rc_context({"font.family": font_name, "axes.unicode_minus": False}):
        fig, ax = plt.subplots(figsize=(max(10, width * 0.4), max(8, height * 0.4)))
        ax.imshow(display, cmap=ListedColormap(colors), norm=BoundaryNorm(np.arange(-0.5, 14.5), len(colors)), interpolation="nearest")
        ax.set_aspect("equal")
        ax.set_xticks(np.arange(0, width, 2))
        ax.set_yticks(np.arange(0, height, 2))
        ax.set_xticks(np.arange(-0.5, width, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, height, 1), minor=True)
        ax.grid(which="minor", color="#64748b", linewidth=0.4)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_xlabel("列（每格 1 步）")
        ax.set_ylabel("行（每格 1 步）")
        for room, (r, c) in layout["rooms"].items():
            ax.text(c, r, f"{layout['labels'][room]}\n{room}", ha="center", va="center", fontsize=10, fontweight="bold", color="#172033")
        for r, c in layout["junctions"].values():
            ax.plot(c, r, "o", color="#805b0c", markersize=4)
        ax.set_title(
            "固定十房间格子地图\n"
            f"10 个 3×3 房间 · 4 个岔口 · 19 段通道 · 可走 {metrics['walkable_cells']} 格\n"
            "团内距离 6 / 9 / 9 步 · 外围直连 18 步\n"
            "S 到团内岔口 12 步 · 到相邻房间中心 15 步 · 到各团远端房间 24 步",
            fontsize=13, pad=14,
        )
        ax.legend(handles=[
            Patch(facecolor="#d5ebe2", edgecolor="#64748b", label="3×3 房间"),
            Patch(facecolor=colors[1], label="团内通道"),
            Patch(facecolor=colors[12], label="外围通道"),
            Patch(facecolor=colors[13], label="中心通道"),
            Patch(facecolor=colors[0], label="墙"),
        ], loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=5, frameon=False)
        fig.tight_layout()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)


def main(argv=None):
    """从唯一布局生成字符地图、距离表和图像。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-path", type=Path, default=DEFAULT_LAYOUT, help="固定布局 JSON")
    parser.add_argument("--figure-path", type=Path, default=DEFAULT_FIGURE, help="地图图像路径")
    args = parser.parse_args(argv)
    layout = json.loads(args.layout_path.read_text(encoding="utf-8"))
    grid = build_grid(layout)
    metrics = measure_grid(layout, grid)
    write_grid(grid, layout["rooms"][layout["player_room"]], args.layout_path.with_name("grid.txt"))
    args.layout_path.with_name("grid_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plot_grid(grid, layout, args.figure_path, metrics)
    print(f"地图：{args.layout_path.parent}；图像：{args.figure_path}")
    print(f"房间 {metrics['room_cells']} 格，走廊 {metrics['corridor_cells']} 格，共 {metrics['walkable_cells']} 格；外围直连更短 {metrics['outer']['outside_shorter_count']}/3 对")


if __name__ == "__main__":
    main()

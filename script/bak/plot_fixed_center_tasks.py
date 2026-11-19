"""固定中央起点候选任务：真实地图与三类优势的平滑密度。"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from cognitivemap.task.grid import build_grid


KINDS = ("package", "batch", "mixed")
NAMES = {"package": "Package", "batch": "Batch", "mixed": "Mixed"}
COLORS = {"package": "#b77a19", "batch": "#b91b64", "mixed": "#2563eb"}
LINES = {"package": "-", "batch": "--", "mixed": "-."}
STYLE = {"font.family": "Noto Sans CJK JP", "font.size": 11,
         "axes.spines.top": False, "axes.spines.right": False,
         "figure.facecolor": "white", "axes.facecolor": "white",
         "savefig.facecolor": "white"}


def _save(fig, figure_dir, name):
    if figure_dir is not None:
        directory = Path(figure_dir)
        directory.mkdir(parents=True, exist_ok=True)
        fig.savefig(directory / f"{name}.png", dpi=160, bbox_inches="tight")
    return fig


def plot_advantage_distribution(data_dir, figure_dir=None, bandwidth=1.5):
    """由各类频数计算固定带宽高斯核密度，在零处反射以保留非负支持。"""
    distribution = pd.read_csv(Path(data_dir) / "distribution.csv")
    x = np.linspace(0, distribution.advantage.max() + 5 * bandwidth, 800)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        for kind in KINDS:
            counts = distribution.loc[distribution.kind.eq(kind)].groupby("advantage")["count"].sum()
            values = counts.index.to_numpy(dtype=float)
            weights = counts.to_numpy(dtype=float) / counts.sum()
            direct = (x[:, None] - values) / bandwidth
            reflected = (x[:, None] + values) / bandwidth
            density = ((np.exp(-.5 * direct**2) + np.exp(-.5 * reflected**2)) @ weights
                       / (bandwidth * np.sqrt(2 * np.pi)))
            ax.plot(x, density, color=COLORS[kind], linestyle=LINES[kind],
                    linewidth=2, label=NAMES[kind])
        ax.set_xlabel("优势 Δ（步）")
        ax.set_ylabel("概率密度")
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        ax.legend(frameon=False, loc="upper right")
        fig.subplots_adjust(left=.105, right=.985, bottom=.15, top=.98)
        return _save(fig, figure_dir, "advantage_distribution")


def plot_fixed_center_map(data_dir, figure_dir=None):
    """按实际四邻接格子地图绘制房间和固定起点，不放置目标示例。"""
    layout = json.loads((Path(data_dir) / "grid_layout.json").read_text(encoding="utf-8"))
    grid = build_grid(layout)
    start_room = layout["player_room"]
    start_r, start_c = layout["rooms"][start_room]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 8))
        categories = np.where(grid < 0, 0, np.where(grid == 0, 1, 2))
        palette = ["#253447", "#eac45b", "#edf1f6"]
        ax.imshow(categories, cmap=ListedColormap(palette), vmin=0, vmax=2,
                  interpolation="nearest")
        for room, (r, c) in layout["rooms"].items():
            offset = .85 if room == start_room else 0
            ax.text(c, r + offset, room, ha="center", va="center",
                    fontsize=10, weight="bold", color="#1e293b", zorder=4)
        ax.scatter(start_c, start_r, color="#101827", edgecolors="white",
                   linewidth=1, s=220, zorder=3, label=f"player：{start_room} 中心")
        ax.text(start_c, start_r, "P", ha="center", va="center", color="white",
                fontsize=10, weight="bold", zorder=4)
        ax.set_xticks(np.arange(-.5, grid.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-.5, grid.shape[0], 1), minor=True)
        ax.grid(which="minor", color="#94a3b8", linewidth=.3)
        ax.tick_params(which="minor", length=0)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=9))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        ax.set_xlabel("列：相邻可走格移动一步")
        ax.set_ylabel("行")
        ax.set_title("十房间固定地图与起点", fontsize=15, pad=14)
        handles = [Patch(facecolor=palette[2], edgecolor="#94a3b8", label="3×3 房间"),
                   Patch(facecolor=palette[1], label="走廊"),
                   Patch(facecolor=palette[0], label="墙"), ax.collections[0]]
        ax.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.11),
                  frameon=False, fontsize=10)
        fig.subplots_adjust(left=.08, right=.98, top=.90, bottom=.17)
        fig.text(.5, .015, "L1–L9 放置六个目标，每房最多一个；L10 仅用于固定 player 起点。\n"
                 "全部通路按格子上下左右移动；图中不放置目标。",
                 ha="center", va="bottom", fontsize=9, color="#475569")
        return _save(fig, figure_dir, "fixed_center_map")

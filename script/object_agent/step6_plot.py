"""步骤6：分别绘制 Package 和 Batch 的理论进度认知图。

只读取步骤5的 display_projections.json 中的理论边。Batch 绘制一个
单次取送面板；Package 左列绘制整对取送，右列展开为单次取送。
单次取送面板使用完整的基础 Collect/Deliver 进度图作为浅灰背景。
本步骤不读取或回放物理日志，不改写单题搜索图和轨迹图。
"""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from script.basic_agent.step6_plot import COLLECT, DELIVER, STYLE, _positions

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch


BACKGROUND = "#D8DEE5"


def _basic_graph():
    """独立枚举三个物品的完整基础进度图：27节点、54条单次边。"""
    nodes = ["".join(map(str, progress)) for progress in product(range(3), repeat=3)]
    edges = []
    for source in nodes:
        for item, progress in enumerate(source):
            if progress == "2":
                continue
            target = source[:item] + str(int(progress) + 1) + source[item + 1 :]
            edges.append({"source": source, "target": target})
    return nodes, edges


def _draw_graph(ax, nodes, edges, positions, active_edges, edge_colors=None):
    """每条边只画一次，允许的理论边彩色显示，其余基础边为浅灰。"""
    active_nodes = {node for edge in active_edges for node in edge}
    # 先画灰色背景，再画允许的动作，使交叉处的彩色边保持清晰。
    for edge in sorted(edges, key=lambda edge: (edge["source"], edge["target"]) in active_edges):
        source, target = edge["source"], edge["target"]
        active = (source, target) in active_edges
        color = BACKGROUND
        if active:
            if edge_colors is not None:
                color = edge_colors[source, target]
            else:
                # 0→1是取件；1→2和压缩后的整对0→2均使用交付色。
                color = (
                    COLLECT if any(before == "0" and after == "1" for before, after in zip(source, target)) else DELIVER
                )
        ax.add_patch(
            FancyArrowPatch(
                positions[source],
                positions[target],
                arrowstyle="-|>",
                mutation_scale=6.5,
                shrinkA=8.5,
                shrinkB=8.5,
                linewidth=0.85 if active else 0.65,
                color=color,
                alpha=0.95 if active else 0.85,
                zorder=2 if active else 1,
                gid=f"{source}->{target}",
            )
        )
    for node in nodes:
        x, y = positions[node]
        active = node in active_nodes
        ax.scatter(
            x,
            y,
            s=250,
            facecolor="white",
            edgecolor="#333333" if active else BACKGROUND,
            linewidth=0.7,
            zorder=3,
        )
        ax.text(x, y, node, ha="center", va="center", fontsize=7, color="black" if active else BACKGROUND, zorder=4)
    extent = max(abs(x) for x, _ in positions.values()) + 0.65
    ranks = [y for _, y in positions.values()]
    ax.set(xlim=(-extent, extent), ylim=(min(ranks) - 0.45, max(ranks) + 0.45), aspect="equal")
    ax.axis("off")


def plot_theory(displays, schema):
    """Batch返回一个理论面板，Package返回配对、展开两个理论面板。"""
    panels = [("compressed", "Paired"), ("full", "Expanded")] if schema == "Package" else [("full", "Theory")]
    basic_nodes, basic_edges = _basic_graph()
    # 两个程序的展开面板使用同一套完整基础图坐标，便于逐节点比较。
    basic_positions = _positions(basic_nodes, basic_edges)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(panels), figsize=(12 if len(panels) == 2 else 6.6, 6.6), squeeze=False)
        fig.subplots_adjust(
            left=0.04,
            right=0.96,
            top=0.88,
            bottom=0.12,
            hspace=0.4,
            wspace=0.18,
        )
        for column, (level, label) in enumerate(panels):
            edges = [edge for edge in displays[level]["theoretical_edges"] if edge["schema"] == schema]
            active_edges = {(edge["source"], edge["target"]) for edge in edges}
            active_nodes = {node for edge in active_edges for node in edge}
            if level == "compressed":
                nodes = sorted(active_nodes)
                positions = _positions(nodes, edges)
                handles = [Line2D([], [], color=DELIVER, linewidth=1, label="Paired actions")]
            else:
                nodes, edges, positions = basic_nodes, basic_edges, basic_positions
                handles = [
                    Line2D([], [], color=COLLECT, linewidth=1, label="Collect"),
                    Line2D([], [], color=DELIVER, linewidth=1, label="Deliver"),
                    Line2D([], [], color=BACKGROUND, linewidth=1, label="Basic actions"),
                ]
            ax = axes[0, column]
            _draw_graph(ax, nodes, edges, positions, active_edges)
            ax.set_title(f"{schema} · {label}", fontsize=10, pad=23)
            statistics = f"{len(active_nodes)} nodes · {len(active_edges)} edges"
            if level == "full":
                statistics = f"Active: {statistics}"
            ax.text(
                0.5,
                1.025,
                statistics,
                transform=ax.transAxes,
                ha="center",
                fontsize=8,
                color="#555555",
            )
            ax.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.045),
                ncol=len(handles),
                frameon=False,
                fontsize=8,
                handlelength=2,
                columnspacing=1.8,
            )
        return fig


def plot_results(data_dir, figure_dir):
    """仅读投影文件，分别保存两个程序的认知图，不触碰单题示例图。"""
    displays = json.loads((data_dir / "display_projections.json").read_text(encoding="utf-8"))
    for schema in ("Package", "Batch"):
        destination = figure_dir / schema.lower()
        destination.mkdir(parents=True, exist_ok=True)
        figure = plot_theory(displays, schema)
        figure.savefig(destination / "cognitive_map.png", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        print(f"{schema}认知图已保存：{destination / 'cognitive_map.png'}")


def main():
    """指定输入投影目录和输出图目录，生成两个程序各自的理论认知图。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/object_agent/cognitive_map")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/object_agent")
    args = parser.parse_args()
    plot_results(args.data_dir, args.figure_dir)


if __name__ == "__main__":
    main()

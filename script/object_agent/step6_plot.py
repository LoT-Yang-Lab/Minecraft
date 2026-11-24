"""步骤6：分别绘制 Package 和 Batch 的进度认知图。

只读取步骤5的 display_projections.json。Package 上行使用已按真实trial
压缩的整对取送边，下行保留真实的单次取送中间态；Batch仅画单次取送边。
每行均为理论、观察、差异三列，分别输出两个程序的 cognitive_map.png。
本步骤不读取或回放物理日志，不改写步骤1的单题搜索图和轨迹图。
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from script.basic_agent.step6_plot import COLLECT, DELIVER, STYLE, _positions

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch


# Package 的整对边用橙色；Batch 的单次边区分蓝色取件与橙色交付。
# 差异列统一使用匹配、缺失、额外三色。
SCHEMA_COLORS = {"Package": DELIVER, "Batch": COLLECT}
OBSERVED = "#D8DEE5"
MISSING = "#8E6BB0"
EXTRA = "#C44E52"


def _edge_key(edge):
    """显示边按程序与两端进度识别，保留输入投影中的程序身份。"""
    return edge["schema"], edge["source"], edge["target"]


def _draw_graph(ax, nodes, edges, positions, panel, theory, observed):
    """画一个面板；三列共用坐标，观察列只画真实投影中已有的边。

    单次边按取／送动作着色，整对边仍用Package颜色。观察线宽表示本程序同源进度内的经验频率；差异列用灰色表示匹配、
    紫色虚线表示缺失、红色表示额外。此处不拼接路径或估计未观察到的边。
    """
    for edge in edges:
        key = _edge_key(edge)
        color, width, style = SCHEMA_COLORS[edge["schema"]], 0.7, "-"
        # 单次边的0→1是取件，1→2是交付；上行Package的0→2保持整对颜色。
        for before, after in zip(edge["source"], edge["target"]):
            if before == "0" and after == "1":
                color = COLLECT
                break
            if before == "1" and after == "2":
                color = DELIVER
                break
        if panel == 1:
            width = 0.55 + 1.65 * edge["frequency"]
        elif panel == 2:
            if key not in theory:
                color, width = EXTRA, 1.1
            elif key not in observed:
                color, width, style = MISSING, 1.1, "--"
            else:
                color, width = OBSERVED, 0.7
        ax.add_patch(
            FancyArrowPatch(
                positions[edge["source"]],
                positions[edge["target"]],
                arrowstyle="-|>",
                mutation_scale=6.5,
                shrinkA=8.5,
                shrinkB=8.5,
                linewidth=width,
                linestyle=style,
                color=color,
                alpha=0.9,
                zorder=1,
            )
        )
    for node in nodes:
        x, y = positions[node]
        ax.scatter(x, y, s=250, facecolor="white", edgecolor="#333333", linewidth=0.7, zorder=2)
        ax.text(x, y, node, ha="center", va="center", fontsize=7, color="black", zorder=3)
    # 三列用同一范围，未观察到的节点保留空位，便于逐位置比较理论与数据。
    extent = max(abs(x) for x, _ in positions.values()) + 0.65
    ranks = [y for _, y in positions.values()]
    ax.set(xlim=(-extent, extent), ylim=(min(ranks) - 0.45, max(ranks) + 0.45), aspect="equal")
    ax.axis("off")


def plot_comparison(displays, schema):
    """Package返回上下两行三列，Batch保留一行三列，均不混入另一程序。

    Package上行整对图为8节点12边，下行展开图为20节点24边；Batch为15/24。
    下行直接读取full里的真实Package投影，不由上行观察边虚构中间事件。
    """
    if schema == "Package":
        rows = [("compressed", "Paired"), ("full", "Expanded")]
        size = (12, 9.4)
    else:
        rows = [("full", None)]
        size = (12, 4.7)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(rows), 3, figsize=size, squeeze=False)
        if len(rows) == 2:
            fig.subplots_adjust(left=0.055, right=0.985, top=0.93, bottom=0.07, hspace=0.48, wspace=0.1)
        else:
            fig.subplots_adjust(left=0.035, right=0.985, top=0.84, bottom=0.13, wspace=0.1)
        for row, (level, label) in enumerate(rows):
            projection = displays[level]
            theory = {_edge_key(edge): edge for edge in projection["theoretical_edges"] if edge["schema"] == schema}
            observed = {
                _edge_key(edge): edge.copy() for edge in projection["observed_edges"] if edge["schema"] == schema
            }
            # 各行分别按当前程序同源出发的真实次数归一化；副本不修改原始数据。
            outgoing_counts = {}
            for edge in observed.values():
                source = edge["source"]
                outgoing_counts[source] = outgoing_counts.get(source, 0) + edge["count"]
            for edge in observed.values():
                edge["frequency"] = edge["count"] / outgoing_counts[edge["source"]]
            combined = {**theory, **observed}
            # 理论与观察各用自己的边端点取节点，只在排版时共用位置，不能补边。
            theoretical_nodes = {node for edge in theory.values() for node in (edge["source"], edge["target"])}
            observed_nodes = {node for edge in observed.values() for node in (edge["source"], edge["target"])}
            nodes = sorted(theoretical_nodes | observed_nodes)
            positions = _positions(nodes, combined.values())
            missing = theory.keys() - observed.keys()
            extra = observed.keys() - theory.keys()
            panels = (
                (sorted(theoretical_nodes), theory, f"{len(theoretical_nodes)} nodes · {len(theory)} edges"),
                (sorted(observed_nodes), observed, f"{len(observed_nodes)} nodes · {len(observed)} edges"),
                (nodes, combined, f"Missing {len(missing)} · Extra {len(extra)}"),
            )
            for panel, (panel_nodes, edges, statistics) in enumerate(panels):
                ax = axes[row, panel]
                _draw_graph(ax, panel_nodes, edges.values(), positions, panel, theory, observed)
                ax.text(
                    0.0, 1.1, chr(ord("a") + row * 3 + panel), transform=ax.transAxes, fontsize=9, fontweight="bold"
                )
                ax.set_title(("Theory", "Observed", "Difference")[panel], fontsize=9, pad=21)
                ax.text(0.5, 1.025, statistics, transform=ax.transAxes, ha="center", fontsize=7.5, color="#555555")
            if label:
                bounds = axes[row, 0].get_position()
                fig.text(0.015, bounds.y0 + bounds.height / 2, label, rotation=90, ha="center", va="center", fontsize=9)

            if schema == "Package" and level == "compressed":
                handles = [Line2D([], [], color=SCHEMA_COLORS[schema], linewidth=1, label=schema)]
            else:
                handles = [
                    Line2D([], [], color=COLLECT, linewidth=1, label="CollectItem"),
                    Line2D([], [], color=DELIVER, linewidth=1, label="DeliverItem"),
                ]
            handles.extend(
                [
                    Line2D([], [], color=OBSERVED, linewidth=1, label="Matched"),
                    Line2D([], [], color=MISSING, linewidth=1.1, linestyle="--", label="Missing"),
                    Line2D([], [], color=EXTRA, linewidth=1.1, label="Extra"),
                ]
            )
            legend_y = 0.51 if len(rows) == 2 and row == 0 else 0.025
            fig.legend(
                handles=handles,
                loc="lower center",
                bbox_to_anchor=(0.5, legend_y),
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
    for schema in SCHEMA_COLORS:
        destination = figure_dir / schema.lower()
        destination.mkdir(parents=True, exist_ok=True)
        figure = plot_comparison(displays, schema)
        figure.savefig(destination / "cognitive_map.png", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        print(f"{schema}认知图已保存：{destination / 'cognitive_map.png'}")


def main():
    """指定输入投影目录和输出图目录，生成两个程序各自的认知图。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/object_cognitive_map")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/object_agent")
    args = parser.parse_args()
    plot_results(args.data_dir, args.figure_dir)


if __name__ == "__main__":
    main()

"""步骤6：只读取步骤5摘要，绘制全部任务的进度认知图。

三列分别为理论图、实际观察图和差异图，宏边为 CollectItem 或
DeliverItem。此步只输出 cognitive_map.png，不重画单题轨迹或搜索图，
也不将理论边补到观察图中。
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib

# 批量绘图不打开交互窗口，适合在服务器或编辑器中直接执行。
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch


ROOT = Path(__file__).resolve().parents[2]
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "svg.fonttype": "none",
}
# 取件和送件固定配色；差异图另用紫色表示缺失、红色表示额外观测。
COLLECT = "#0072B2"
DELIVER = "#E69F00"
MISSING = "#8E6BB0"
EXTRA = "#C44E52"


def _edge_key(edge):
    """以进度端点、程序和物品识别一条投影边，不把不同操作混在一起。"""
    return edge["source"], edge["target"], edge["program"], edge["item"]


def _positions(nodes, edges):
    """按纯进度分层，供Basic和Object的投影图共用排版。

    三位进度的总和决定纵层0至6；同层逆字典序左右排列、整体居中。
    使用理论/观察节点并集定位，避免观察缺点时改变剩余节点的位置；
    横向距离仅用于排版，不代表物理距离或成本。edges参数保留给共用
    此布局的Object绘图脚本，布局本身只依赖进度节点。
    """
    layers = defaultdict(list)
    for node in sorted(nodes, reverse=True):
        layers[sum(map(int, node))].append(node)
    return {
        node: (index - (len(layer) - 1) / 2, rank) for rank, layer in layers.items() for index, node in enumerate(layer)
    }


def plot_comparison(summary):
    """用一行三列比较全部任务的进度投影，观察列只画真实记录。

    三列共享同一节点布局；Difference按边集合标出匹配、缺失和额外边。
    本图不显示某个具体任务的位置状态搜索图，也不读取逐题数据。
    """
    projection = summary["projection"]
    nodes = projection["theoretical_nodes"]
    edges = projection["theoretical_edges"]
    observed = {_edge_key(edge): edge for edge in projection["observed_edges"]}
    visited = set(projection["observed_nodes"])
    theoretical = {_edge_key(edge) for edge in edges}
    pos = _positions(set(nodes) | visited, edges)
    missing = theoretical - observed.keys()
    extra = observed.keys() - theoretical

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.7))
        fig.subplots_adjust(left=0.035, right=0.985, top=0.84, bottom=0.13, wspace=0.1)
        for panel, ax in enumerate(axes):
            # 观察面板不遍历理论边，所以真实未出现的边不会被画成已观察。
            panel_edges = list(observed.values()) if panel == 1 else edges
            if panel == 2:
                panel_edges = [*edges, *(observed[key] for key in sorted(extra))]
            for edge in panel_edges:
                key = _edge_key(edge)
                color = COLLECT if edge["program"] == "CollectItem" else DELIVER
                width, alpha, style = 0.75, 0.75, "-"
                if panel == 1:
                    # frequency是该进度节点出边的观察比例；线宽不表示reward或成本。
                    width = 0.55 + 1.65 * observed[key]["frequency"]
                    alpha = 0.8
                elif panel == 2:
                    # 红实线=额外边；灰线=匹配；紫虚线=未观测。
                    if key in extra:
                        color, width, alpha = EXTRA, 1.4, 0.95
                    elif key in observed:
                        color, width, alpha = "#D8DEE5", 0.75, 0.75
                    elif key in missing:
                        color, width, alpha, style = MISSING, 1.4, 0.95, (0, (3, 3))
                ax.add_patch(
                    FancyArrowPatch(
                        pos[edge["source"]],
                        pos[edge["target"]],
                        arrowstyle="-|>",
                        mutation_scale=6,
                        shrinkA=9,
                        shrinkB=9,
                        linewidth=width,
                        color=color,
                        alpha=alpha,
                        linestyle=style,
                        zorder=1,
                    )
                )

            # 理论/观察各画自身节点，差异列画并集；三位数字只表示物品进度。
            panel_nodes = set(nodes) if panel == 0 else visited if panel == 1 else set(nodes) | visited
            for node in sorted(panel_nodes):
                x, y = pos[node]
                ax.scatter(x, y, s=250, facecolor="white", edgecolor="#444444", linewidth=0.65, zorder=2)
                ax.text(x, y, node, ha="center", va="center", fontsize=7.5, color="black", zorder=3)
            extent = max((abs(x) for x, _ in pos.values()), default=0) + 0.65
            ax.set_xlim(-extent, extent)
            ax.set_ylim(-0.45, 6.45)
            ax.set_aspect("equal")
            ax.axis("off")

        counts = [
            f"{len(nodes)} nodes · {len(edges)} edges",
            f"{len(visited)} nodes · {len(observed)} edges",
            f"Missing {len(missing)} · Extra {len(extra)}",
        ]
        for label, title, count, ax in zip("abc", ("Theory", "Observed", "Difference"), counts, axes):
            ax.text(0.0, 1.1, label, transform=ax.transAxes, fontsize=9, fontweight="bold", va="baseline")
            ax.set_title(title, fontsize=9, pad=21)
            ax.text(0.5, 1.025, count, transform=ax.transAxes, ha="center", fontsize=7.5, color="#555555")

        fig.legend(
            handles=[
                Line2D([], [], color=COLLECT, label="CollectItem"),
                Line2D([], [], color=DELIVER, label="DeliverItem"),
                Line2D([], [], color="#D8DEE5", label="Matched"),
                Line2D([], [], color=MISSING, linewidth=1.4, linestyle="--", label="Missing"),
                Line2D([], [], color=EXTRA, linewidth=1.4, label="Extra"),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.025),
            ncol=5,
            frameon=False,
            handlelength=1.3,
            handletextpad=0.5,
            columnspacing=1.6,
        )
        return fig


def plot_results(data_dir, figure_dir):
    """只读summary.json并保存认知图，不改写数据或其他示例图。"""
    summary = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure = plot_comparison(summary)
    figure.savefig(figure_dir / "cognitive_map.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"认知图已保存：{figure_dir / 'cognitive_map.png'}")


def main():
    """选择摘要目录和独立图目录，生成Basic进度认知图。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/basic_agent/cognitive_map")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/basic_agent")
    args = parser.parse_args()
    plot_results(args.data_dir, args.figure_dir)


if __name__ == "__main__":
    main()

"""步骤6：只读取重建结果和原始日志，绘制认知图与首题首局轨迹。"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from copy import deepcopy
import gzip

from cognitivemap.delivery import Action, DeliveryEnv, Domain, Problem, RoomMap, StepRecord
from cognitivemap.delivery.task import Operation
from cognitivemap.delivery.visualization import plot_delivery

from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch


STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "svg.fonttype": "none",
}
COLLECT = "#0072B2"
DELIVER = "#E69F00"
MISSING = "#8E6BB0"
EXTRA = "#C44E52"


def _edge_key(edge):
    return edge["source"], edge["target"], edge["program"], edge["item"]


def _positions(nodes, edges):
    """按进度总和向上分层，同层按逆字典序排列以匹配文档参考图。"""
    layers = defaultdict(list)
    for node in sorted(nodes, reverse=True):
        layers[sum(map(int, node))].append(node)
    return {
        node: (index - (len(layer) - 1) / 2, rank) for rank, layer in layers.items() for index, node in enumerate(layer)
    }


def plot_comparison(summary):
    """三列依次显示理论、实际观察与二者的边集合差异。"""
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
        fig, axes = plt.subplots(1, 3, figsize=(10, 4.5))
        fig.subplots_adjust(left=0.035, right=0.985, top=0.82, bottom=0.16, wspace=0.1)

        for panel, ax in enumerate(axes):
            panel_edges = list(observed.values()) if panel == 1 else edges
            if panel == 2:
                panel_edges = [*edges, *(observed[key] for key in sorted(extra))]
            for edge in panel_edges:
                key = _edge_key(edge)
                color = COLLECT if edge["program"] == "CollectItem" else DELIVER
                width, alpha, style = 0.75, 0.75, "-"
                if panel == 1:
                    width = 0.55 + 1.65 * observed[key]["frequency"]
                    alpha = 0.8
                elif panel == 2:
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

            panel_nodes = set(nodes) if panel == 0 else visited if panel == 1 else set(nodes) | visited
            for node in sorted(panel_nodes):
                x, y = pos[node]
                ax.scatter(
                    x,
                    y,
                    s=250,
                    facecolor="white",
                    edgecolor="#444444",
                    linewidth=0.65,
                    zorder=2,
                )
                ax.text(
                    x,
                    y,
                    node,
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="black",
                    zorder=3,
                )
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
            ax.text(
                0.0,
                1.1,
                label,
                transform=ax.transAxes,
                fontsize=9,
                fontweight="bold",
                va="baseline",
            )
            ax.set_title(title, fontsize=9, pad=21)
            ax.text(
                0.5,
                1.025,
                count,
                transform=ax.transAxes,
                ha="center",
                fontsize=7.5,
                color="#555555",
            )

        legend_ax = fig.add_axes((0.035, 0.025, 0.95, 0.075))
        legend_ax.axis("off")
        legend_ax.legend(
            handles=[
                Line2D([], [], color=COLLECT, label="Collect"),
                Line2D([], [], color=DELIVER, label="Deliver"),
                Line2D([], [], color="#D8DEE5", label="Matched"),
                Line2D([], [], color=MISSING, linewidth=1.4, linestyle="--", label="Missing"),
                Line2D([], [], color=EXTRA, linewidth=1.4, label="Extra"),
            ],
            loc="center",
            bbox_to_anchor=(0.5, 0.5),
            ncol=5,
            frameon=False,
            handlelength=1.3,
            handletextpad=0.5,
            columnspacing=1.6,
        )
        return fig


def plot_reference_trajectory(data_dir, figure_dir):
    """还原首条已保存的真实轨迹，不调用Agent或重新执行环境动作。"""
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    with gzip.open(data_dir / "trials.jsonl.gz", "rt", encoding="utf-8") as trial_file:
        trial = json.loads(next(trial_file))
    with (data_dir / "tasks.jsonl").open(encoding="utf-8") as task_file:
        problem = next(
            Problem(**payload) for payload in map(json.loads, task_file) if payload["name"] == trial["task_id"]
        )
    settings = shared["configuration"]
    env = DeliveryEnv(
        RoomMap(shared["layout"]),
        Domain(shared["matches"]),
        problem,
        step_cost=settings["step_cost"],
        item_cost=settings["item_cost"],
    )
    for payload in trial["steps"]:
        record = payload.copy()
        record.pop("execution_inputs")
        record["action"] = Action[record["action"]]
        operation = record["operation"]
        record["operation"] = Operation(operation["name"], tuple(operation["args"]))
        env.history.append(StepRecord(**record))
    env.state = deepcopy(env.history[-1].next_state)
    env.total_cost, env.total_reward = trial["total_cost"], trial["total_reward"]
    figure = plot_delivery(env, agent_label=f"Basic · {trial['task_id']} · trial {trial['repeat'] + 1}")
    figure.savefig(figure_dir / "task_trajectory.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_results(data_dir, figure_dir):
    """从已保存的摘要和日志画两图，保持分析和执行数据只读。"""
    summary = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure = plot_comparison(summary)
    figure.savefig(figure_dir / "cognitive_map.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    plot_reference_trajectory(data_dir, figure_dir)
    print(f"两张结果图已保存：{figure_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/basic_cognitive_map")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/basic_agent")
    args = parser.parse_args()
    plot_results(args.data_dir, args.figure_dir)


if __name__ == "__main__":
    main()

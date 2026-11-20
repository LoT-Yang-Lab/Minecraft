"""按完整／文档压缩两种显示，比较 Object 理论图、执行图及实际差异。"""

from __future__ import annotations

import argparse
from copy import deepcopy
import gzip
import json

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.delivery import Action, DeliveryEnv, Domain, Operation, Problem, RoomMap, StepRecord
from cognitivemap.delivery.visualization import plot_delivery

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from script.basic_agent.step6_plot import STYLE, _positions


SCHEMA_COLORS = {"Package": "#E69F00", "Batch": "#009E73"}
OBSERVED = "#D8DEE5"
MISSING = "#8E6BB0"
EXTRA = "#C44E52"


def _edge_key(edge):
    return edge["schema"], edge["source"], edge["target"]


def _draw_graph(ax, nodes, edges, positions, parallel, panel, theory, observed):
    """三列共用坐标与曲率；数据列的节点和边仅来自实际观察。"""
    for edge in edges:
        key = _edge_key(edge)
        color, width, style = SCHEMA_COLORS[edge["schema"]], 0.7, "-"
        if panel == 1:
            width = 0.55 + 1.65 * edge["frequency"]
        elif panel == 2:
            if key not in theory:
                color, width = EXTRA, 1.1
            elif key not in observed:
                color, width, style = MISSING, 1.1, "--"
            else:
                color, width = OBSERVED, 0.7
        curvature = 0.0
        if (edge["source"], edge["target"]) in parallel:
            curvature = 0.15 if edge["schema"] == "Package" else -0.15
        ax.add_patch(
            FancyArrowPatch(
                positions[edge["source"]],
                positions[edge["target"]],
                arrowstyle="-|>",
                connectionstyle=f"arc3,rad={curvature}",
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
    extent = max(abs(x) for x, _ in positions.values()) + 0.65
    ranks = [y for _, y in positions.values()]
    ax.set(xlim=(-extent, extent), ylim=(min(ranks) - 0.45, max(ranks) + 0.45), aspect="equal")
    ax.axis("off")


def plot_comparison(displays):
    """两行分别为完整图与文档压缩图，三列为理论、实际数据与集合差异。"""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(10, 8))
        fig.subplots_adjust(left=0.085, right=0.99, top=0.92, bottom=0.09, hspace=0.18, wspace=0.12)
        for row, (name, label) in enumerate((("full", "Full"), ("compressed", "Compressed"))):
            projection = displays[name]
            theory = {_edge_key(edge): edge for edge in projection["theoretical_edges"]}
            observed = {_edge_key(edge): edge for edge in projection["observed_edges"]}
            combined = {**theory, **observed}
            nodes = sorted(set(projection["theoretical_nodes"]) | set(projection["observed_nodes"]))
            positions = _positions(nodes, combined.values())
            pairs = {
                schema: {(edge["source"], edge["target"]) for edge in combined.values() if edge["schema"] == schema}
                for schema in SCHEMA_COLORS
            }
            parallel = pairs["Package"] & pairs["Batch"]
            missing, extra = theory.keys() - observed.keys(), observed.keys() - theory.keys()
            panels = (
                (
                    projection["theoretical_nodes"],
                    theory,
                    f"{len(projection['theoretical_nodes'])} nodes · {len(theory)} edges",
                ),
                (
                    projection["observed_nodes"],
                    observed,
                    f"{len(projection['observed_nodes'])} nodes · {len(observed)} edges",
                ),
                (nodes, combined, f"Missing {len(missing)} · Extra {len(extra)}"),
            )
            for panel, (panel_nodes, edges, statistics) in enumerate(panels):
                ax = axes[row, panel]
                _draw_graph(ax, panel_nodes, edges.values(), positions, parallel, panel, theory, observed)
                ax.text(
                    0.5,
                    1.01,
                    statistics,
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color="#555555",
                )
                ax.text(
                    0.0,
                    1.01,
                    chr(ord("a") + row * 3 + panel),
                    transform=ax.transAxes,
                    ha="left",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )
                if row == 0:
                    ax.set_title(("Theory", "Observed", "Difference")[panel], fontsize=9, pad=20)
            bounds = axes[row, 0].get_position()
            fig.text(
                0.028,
                bounds.y0 + bounds.height / 2,
                label,
                rotation=90,
                ha="center",
                va="center",
                fontsize=9,
            )
        fig.legend(
            handles=[
                Line2D([], [], color=SCHEMA_COLORS["Package"], linewidth=1, label="Package"),
                Line2D([], [], color=SCHEMA_COLORS["Batch"], linewidth=1, label="Batch"),
                Line2D([], [], color=OBSERVED, linewidth=1, label="Matched"),
                Line2D([], [], color=MISSING, linewidth=1.1, linestyle="--", label="Missing"),
                Line2D([], [], color=EXTRA, linewidth=1.1, label="Extra"),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.025),
            ncol=5,
            frameon=False,
            fontsize=8,
            handlelength=2,
            columnspacing=1.8,
        )
        return fig


def plot_reference_trajectory(data_dir, figure_dir):
    """只还原首题首局已经保存的真实步骤，不运行Agent、不重新规划路线。"""
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    with (data_dir / "tasks.jsonl").open(encoding="utf-8") as task_file:
        problem = Problem(**json.loads(next(task_file)))
    with gzip.open(data_dir / "trials.jsonl.gz", "rt", encoding="utf-8") as trial_file:
        trial = json.loads(next(trial_file))
    assert trial["task_id"] == problem.name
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
    figure = plot_delivery(
        env, agent_label=f"Object · {trial['recorded_schema']} · example {problem.name.removeprefix('task_')}"
    )
    figure.savefig(figure_dir / "task_trajectory.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_results(data_dir, figure_dir):
    """只读取已保存分析与日志，保存认知图和首题首局真实轨迹。"""
    displays = json.loads((data_dir / "display_projections.json").read_text(encoding="utf-8"))
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure = plot_comparison(displays)
    figure.savefig(figure_dir / "cognitive_map.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    plot_reference_trajectory(data_dir, figure_dir)
    print(f"Object图片已保存：{figure_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/object_cognitive_map")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/object_agent")
    args = parser.parse_args()
    plot_results(args.data_dir, args.figure_dir)


if __name__ == "__main__":
    main()

"""按交互进度／区域调用两种显示，对照位置导向Agent的理论图和行为图。"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from script.basic_agent.step6_plot import STYLE
from cognitivemap.delivery import Action, DeliveryEnv, Domain, Operation, Problem, RoomMap, StepRecord
from cognitivemap.delivery.visualization import plot_delivery

# 与文档参考图一致：R1绿色、R2蓝色、R3橙色，节点保持白底。
REGION_COLORS = {"R1": "#009E73", "R2": "#0072B2", "R3": "#E69F00"}
MATCHED = "#D8DEE5"
MISSING = "#8E6BB0"
EXTRA = "#C44E52"


def _edge_key(edge):
    return edge["region"], edge["source"], edge["target"]


def _positions(nodes):
    """进度向上增加，同层从左到右升序；位置导向文档图与Basic图左右相反。"""
    layers = defaultdict(list)
    for node in sorted(nodes):
        layers[sum(map(int, node))].append(node)
    return {
        node: (index - (len(layer) - 1) / 2, rank) for rank, layer in layers.items() for index, node in enumerate(layer)
    }


def _curvatures(positions, edges):
    """同端点的区域边对称展开；长边选小弧度，避免穿过其他白色节点。"""
    parallels = defaultdict(list)
    for edge in edges:
        parallels[edge["source"], edge["target"]].append(_edge_key(edge))
    result = {}
    t = np.linspace(0.08, 0.92, 31)[:, None]
    for (source, target), keys in parallels.items():
        start, end = np.array(positions[source]), np.array(positions[target])
        offsets = (np.arange(len(keys)) - (len(keys) - 1) / 2) * 0.22
        base = 0.0
        if end[1] - start[1] > 1 and len(positions) > 2:
            blockers = np.array([position for node, position in positions.items() if node not in (source, target)])
            normal = np.array([end[1] - start[1], start[0] - end[0]])
            scores = []
            for candidate in (0.0, -0.2, 0.2, -0.38, 0.38):
                clearance = np.inf
                for offset in offsets:
                    control = (start + end) / 2 + (candidate + offset) * normal
                    points = (1 - t) ** 2 * start + 2 * (1 - t) * t * control + t**2 * end
                    clearance = min(clearance, np.linalg.norm(points[:, None] - blockers, axis=2).min())
                scores.append(min(clearance, 0.45) - 0.05 * abs(candidate))
            base = (0.0, -0.2, 0.2, -0.38, 0.38)[int(np.argmax(scores))]
        result.update((key, float(base + offset)) for key, offset in zip(sorted(keys), offsets))
    return result


def _draw_graph(ax, nodes, edges, positions, curvature, panel, theory, observed):
    """三列共享坐标和边弧度；差异严格按理论／观察集合计算。"""
    for edge in edges:
        key = _edge_key(edge)
        color, width, style = REGION_COLORS[edge["region"]], 0.7, "-"
        if panel == 1:
            width = 0.55 + 1.65 * edge["frequency"]
        elif panel == 2:
            if key not in theory:
                color, width = EXTRA, 1.1
            elif key not in observed:
                color, width, style = MISSING, 1.1, "--"
            else:
                color, width = MATCHED, 0.7
        ax.add_patch(
            FancyArrowPatch(
                positions[edge["source"]],
                positions[edge["target"]],
                arrowstyle="-|>",
                connectionstyle=f"arc3,rad={curvature[key]}",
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
    """两行分别展示逐交互进度与完整区域调用，节点和边数全部读取实际分析。"""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(10, 8))
        fig.subplots_adjust(left=0.085, right=0.99, top=0.89, bottom=0.09, hspace=0.18, wspace=0.12)
        if displays.get("scope") == "cyclic_task_family":
            fig.text(
                0.54,
                0.985,
                f"{displays['task_count']:,} cyclic tasks · {displays['trial_count']:,} trials",
                ha="center",
                va="top",
                fontsize=8,
            )
        for row, (name, label) in enumerate((("full", "Interactions"), ("compressed", "Regional calls"))):
            projection = displays[name]
            theory = {_edge_key(edge): edge for edge in projection["theoretical_edges"]}
            observed = {_edge_key(edge): edge for edge in projection["observed_edges"]}
            combined = {**theory, **observed}
            nodes = sorted(set(projection["theoretical_nodes"]) | set(projection["observed_nodes"]))
            positions = _positions(nodes)
            curvature = _curvatures(positions, combined.values())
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
                _draw_graph(ax, panel_nodes, edges.values(), positions, curvature, panel, theory, observed)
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
            fig.text(0.028, bounds.y0 + bounds.height / 2, label, rotation=90, ha="center", va="center", fontsize=9)
        fig.legend(
            handles=[
                *(Line2D([], [], color=color, linewidth=1, label=region) for region, color in REGION_COLORS.items()),
                Line2D([], [], color=MATCHED, linewidth=1, label="Matched"),
                Line2D([], [], color=MISSING, linewidth=1.1, linestyle="--", label="Missing"),
                Line2D([], [], color=EXTRA, linewidth=1.1, label="Extra"),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.025),
            ncol=6,
            frameon=False,
            fontsize=8,
            handlelength=2,
            columnspacing=1.6,
        )
        return fig


def plot_reference_trajectory(data_dir, figure_dir):
    """只还原代表任务已经记录的真实步骤，不调用Agent，也不重新选择路线。"""
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    reference = json.loads((data_dir / "reference_trial.json").read_text(encoding="utf-8"))
    trial, settings = reference["trial"], shared["configuration"]
    env = DeliveryEnv(
        RoomMap(shared["layout"]),
        Domain(shared["matches"]),
        Problem(**reference["problem"]),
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
    task_id = trial["task_id"].removeprefix("cycle_")
    figure = plot_delivery(env, agent_label=f"Location · example {task_id} · trial {trial['repeat'] + 1}")
    figure.savefig(figure_dir / "task_trajectory.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_results(data_dir, figure_dir):
    """显示 JSON 和代表轨迹均来自 step5，不调用 Agent 或重建认知地图。"""
    displays = json.loads((data_dir / "display_projections.json").read_text(encoding="utf-8"))
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure = plot_comparison(displays)
    figure.savefig(figure_dir / "cognitive_map.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    plot_reference_trajectory(data_dir, figure_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/location_cognitive_map/cyclic")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/location_agent")
    args = parser.parse_args()
    plot_results(args.data_dir, args.figure_dir)
    print("两张结果图已保存：", args.figure_dir)


if __name__ == "__main__":
    main()

"""第6步：读取第5步保存的统计结果，绘制认知地图对照和单局轨迹两张图。

认知图输入为 display_projections.json：两行是交互/区域调用两种尺度，三列是
理论/观察/差异，范围是本批全部循环任务的共同进度投影。轨迹输入为
reference_trial.json：只展示首题首局的已记录执行，两张图的统计范围不同。
只负责显示，不调用 Agent、不再采样任务、不改变认知地图节点或边。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys

import matplotlib

# 使用不需要桌面窗口的后端；在服务器上运行也能直接保存图片。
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
    """保留区域标签来识别边，避免同端点的不同区域边在显示或比较中被覆盖。"""
    return edge["region"], edge["source"], edge["target"]


def _positions(nodes):
    """按总进度分层、同层字符串升序居中排布，返回所有面板共用的节点坐标。

    例如第一层从左到右是001、010、100。这个方向与位置导向文档图一致，
    不能直接复用 Basic 图同层左右相反的排布。进度相同不代表空间位置相同。
    """
    layers = defaultdict(list)
    for node in sorted(nodes):
        layers[sum(map(int, node))].append(node)
    return {
        node: (index - (len(layer) - 1) / 2, rank) for rank, layer in layers.items() for index, node in enumerate(layer)
    }


def _curvatures(positions, edges):
    """为共同边集计算固定弧度，让并行区域边可分辨，尽量避开中间节点。

    同起终点的多条边先对称分开；跨层长边在若干候选弧度中选择与其他节点
    净空较大的方案，并略偏好较小弯曲。结果被三列复用，不影响图的实际连通关系。
    """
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
                    # 用二次贝塞尔曲线上的采样点估算避让距离，仅用于排版而非导航或图推断。
                    control = (start + end) / 2 + (candidate + offset) * normal
                    points = (1 - t) ** 2 * start + 2 * (1 - t) * t * control + t**2 * end
                    clearance = min(clearance, np.linalg.norm(points[:, None] - blockers, axis=2).min())
                scores.append(min(clearance, 0.45) - 0.05 * abs(candidate))
            base = (0.0, -0.2, 0.2, -0.38, 0.38)[int(np.argmax(scores))]
        result.update((key, float(base + offset)) for key, offset in zip(sorted(keys), offsets))
    return result


def _draw_graph(ax, nodes, edges, positions, curvature, panel, theory, observed):
    """在一个面板画已给定的图，不为缺失数据生成补充节点或边。

    panel=0 理论边按区域着色；panel=1 观察边按源节点条件频率改变线宽；
    panel=2 共同边灰色、理论有但未见的边紫色虚线、观察到但理论没有的边红色。
    三列坐标和弧度共享，因此观察图缺点/缺边时也不会把剩余节点重新挪位。
    """
    for edge in edges:
        key = _edge_key(edge)
        color, width, style = REGION_COLORS[edge["region"]], 0.7, "-"
        if panel == 1:
            # frequency 是实际出边次数占比，不是理论选择概率，也不是跨任务成功率。
            width = 0.55 + 1.65 * edge["frequency"]
        elif panel == 2:
            # 差异按带 region 的精确边集合判断；灰边是匹配，彩色差异才表示结构未对齐。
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
    """生成2×3认知地图对照图，返回 Figure；显示计数均由分析结果实际计算。

    每行先对理论/观察取节点与边的并集，用它统一确定三列排版。
    图中并集只用于坐标和差异显示，观察列仍只画真实观察集合，不因排版补边。
    """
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
            # 先取共同显示范围再分列绘制，便于直观看到相同位置上的缺失或额外结构。
            combined = {**theory, **observed}
            nodes = sorted(set(projection["theoretical_nodes"]) | set(projection["observed_nodes"]))
            positions = _positions(nodes)
            curvature = _curvatures(positions, combined.values())
            missing, extra = theory.keys() - observed.keys(), observed.keys() - theory.keys()
            # 理论/观察各自使用自己的节点边集合；只有差异列显示两者并集。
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
    """把首题首局日志装回用于绘图的环境对象，保存 task_trajectory.png。

    JSON 中枚举和操作已被转为字符串/字典，这里还原为 StepRecord 所需类型。
    直接载入 history 和末状态，既不调用 env.step 重演，也不调用 Agent 重新决策。
    """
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
        # execution_inputs 是采集时额外保存的解释信息，不属于 StepRecord 构造字段。
        record = payload.copy()
        record.pop("execution_inputs")
        record["action"] = Action[record["action"]]
        operation = record["operation"]
        record["operation"] = Operation(operation["name"], tuple(operation["args"]))
        env.history.append(StepRecord(**record))
    # 末状态和总反馈也来自同一条真实日志，与已装入的轨迹保持一致。
    env.state = deepcopy(env.history[-1].next_state)
    env.total_cost, env.total_reward = trial["total_cost"], trial["total_reward"]
    task_id = trial["task_id"].removeprefix("cycle_")
    figure = plot_delivery(env, agent_label=f"Location · example {task_id} · trial {trial['repeat'] + 1}")
    figure.savefig(figure_dir / "task_trajectory.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_results(data_dir, figure_dir):
    """读取第5步派生数据并保存两张正式图，绘图不修改原始任务或执行日志。"""
    displays = json.loads((data_dir / "display_projections.json").read_text(encoding="utf-8"))
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure = plot_comparison(displays)
    figure.savefig(figure_dir / "cognitive_map.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    plot_reference_trajectory(data_dir, figure_dir)


def main():
    """从指定数据目录生成两张图；默认使用 Location 独立循环任务的分析结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/location_cognitive_map/cyclic")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/location_agent")
    args = parser.parse_args()
    plot_results(args.data_dir, args.figure_dir)
    print("两张结果图已保存：", args.figure_dir)


if __name__ == "__main__":
    main()

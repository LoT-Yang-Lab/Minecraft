"""步骤6：把步骤5的认知图比较和步骤4的真实示例轨迹绘制为两张图。

读取 display_projections.json，绘制完整/压缩两行、理论/观察/差异三列；
读取 configuration.json、tasks.jsonl、trials.jsonl.gz，仅还原首题首局轨迹。
写入 figures/object_agent/cognitive_map.png、task_trajectory.png；不修改数据，
不重新运行 Agent 或理论搜索。首次批量依赖顺序为3→2→4→5→6。

这里“Full”仍是完整的进度显示，不是跨题合并的完整物理状态图；每题完整态
比较结果另存于步骤5的文件。图上英文简短标签用于保证版面清晰。
"""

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


# 颜色编码程序身份：Package 为橙、Batch 为绿；差异列改用匹配/缺失/额外三色。
SCHEMA_COLORS = {"Package": "#E69F00", "Batch": "#009E73"}
OBSERVED = "#D8DEE5"
MISSING = "#8E6BB0"
EXTRA = "#C44E52"


def _edge_key(edge):
    """显示边按程序与两端进度识别；同端点的两种程序仍是两条不同边。"""
    return edge["schema"], edge["source"], edge["target"]


def _draw_graph(ax, nodes, edges, positions, parallel, panel, theory, observed):
    """在一个子图中按给定节点、边画图，不创造任何未观察的经验连接。

    panel=0 显示全部理论边；panel=1 仅显示观察边，线宽映射经验频率；
    panel=2 比较两边集合，灰色为匹配、紫色虚线为缺失、红色为额外。
    坐标与平行边曲率由外层统一传入，避免不同列的排布变化干扰比较。
    """
    for edge in edges:
        key = _edge_key(edge)
        color, width, style = SCHEMA_COLORS[edge["schema"]], 0.7, "-"
        if panel == 1:
            # 最小线宽保证稀有边可见；增量与同源进度的真实出边频率成正比。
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
            # 两种程序可共享同一对进度端点，向相反方向弯曲使两条边都能看到。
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
    # 坐标范围使用全部共享 positions，而非只按该列观察到的节点重新缩放。
    # 因此缺失节点保留其空位，理论和数据可以逐位置直接比较。
    extent = max(abs(x) for x, _ in positions.values()) + 0.65
    ranks = [y for _, y in positions.values()]
    ax.set(xlim=(-extent, extent), ylim=(min(ranks) - 0.45, max(ranks) + 0.45), aspect="equal")
    ax.axis("off")


def plot_comparison(displays):
    """返回六面板 Figure：两种显示尺度，每种均比较理论、观察与实际差异。

    输入已经在步骤5完成投影与频率统计，此函数只排版。每行从理论和经验
    的并集确定同一坐标，差异数量按带程序身份的边做集合差，而非比较线条外观。
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(10, 8))
        fig.subplots_adjust(left=0.085, right=0.99, top=0.92, bottom=0.09, hspace=0.18, wspace=0.12)
        for row, (name, label) in enumerate((("full", "Full"), ("compressed", "Compressed"))):
            projection = displays[name]
            theory = {_edge_key(edge): edge for edge in projection["theoretical_edges"]}
            observed = {_edge_key(edge): edge for edge in projection["observed_edges"]}
            combined = {**theory, **observed}
            # 同一行三列共用理论/观察并集坐标；不会因数据列缺点而把其余节点重排。
            nodes = sorted(set(projection["theoretical_nodes"]) | set(projection["observed_nodes"]))
            positions = _positions(nodes, combined.values())
            pairs = {
                schema: {(edge["source"], edge["target"]) for edge in combined.values() if edge["schema"] == schema}
                for schema in SCHEMA_COLORS
            }
            parallel = pairs["Package"] & pairs["Batch"]
            # 理论有而观察无才叫 Missing；观察有而理论无才叫 Extra。
            # 不把“当前贪心策略不支持但理论合法”的边直接删除来美化覆盖结果。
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
    """从首题首局的逐步日志恢复绘图所需环境，保存 task_trajectory.png。

    原始 JSON 中动作/操作是字符串和字典，先恢复枚举与 StepRecord 再交给
    plot_delivery。这里不调用 env.step 或 agent.act，因此图和原日志完全同源。
    这张单局示例图的范围不同于汇总全部任务的认知图。
    """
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
    # execution_inputs 是采集时附加的诊断信息，不属于 StepRecord 构造字段。
    # 去掉它不会改变状态、动作、reward 或轨迹，只是恢复原来的记录类型。
    for payload in trial["steps"]:
        record = payload.copy()
        record.pop("execution_inputs")
        record["action"] = Action[record["action"]]
        operation = record["operation"]
        record["operation"] = Operation(operation["name"], tuple(operation["args"]))
        env.history.append(StepRecord(**record))
    # 采用最后一条日志的真实终态及本局真实成本；不是再次模拟得到的新终态。
    env.state = deepcopy(env.history[-1].next_state)
    env.total_cost, env.total_reward = trial["total_cost"], trial["total_reward"]
    figure = plot_delivery(
        env, agent_label=f"Object · {trial['recorded_schema']} · example {problem.name.removeprefix('task_')}"
    )
    figure.savefig(figure_dir / "task_trajectory.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_results(data_dir, figure_dir):
    """仅读已有分析与日志，写出认知图和示例轨迹两张 PNG，然后关闭图对象。"""
    displays = json.loads((data_dir / "display_projections.json").read_text(encoding="utf-8"))
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure = plot_comparison(displays)
    figure.savefig(figure_dir / "cognitive_map.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    plot_reference_trajectory(data_dir, figure_dir)
    print(f"Object图片已保存：{figure_dir}")


def main():
    """指定输入数据目录与输出图片目录；批量分析数据需要先完成步骤3、2、4、5。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/object_cognitive_map")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/object_agent")
    args = parser.parse_args()
    plot_results(args.data_dir, args.figure_dir)


if __name__ == "__main__":
    main()

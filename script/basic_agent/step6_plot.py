"""步骤6：只读取重建结果和原始日志，绘制认知图与首题首局轨迹。

输入为步骤5的 summary.json，以及步骤3/4的配置、任务与真实日志。
输出仅两张图：cognitive_map.png展示跨任务的进度投影，
task_trajectory.png展示第一条日志对应的单次真实轨迹。这里不重新运行
Agent，不产生新行为数据，也不将理论边补到观察图中。
"""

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

# 批量绘图不打开交互窗口，适合在服务器或编辑器中直接执行。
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
# 取件和送件固定配色；差异图另用紫色表示缺失、红色表示额外观测。
COLLECT = "#0072B2"
DELIVER = "#E69F00"
MISSING = "#8E6BB0"
EXTRA = "#C44E52"


def _edge_key(edge):
    """以进度端点、程序和物品识别一条投影边，不把不同操作混在一起。"""
    return edge["source"], edge["target"], edge["program"], edge["item"]


def _positions(nodes, edges):
    """返回进度节点的固定二维坐标，供三个面板共同使用。

    三位进度的总和决定纵层0至6；同层逆字典序左右排列、整体居中，
    与Basic文档参考图一致。使用理论/观测节点并集定位，避免观察缺点时
    改变剩余节点的位置；横向距离只用于排版，不代表物理距离或成本。
    """
    layers = defaultdict(list)
    for node in sorted(nodes, reverse=True):
        layers[sum(map(int, node))].append(node)
    return {
        node: (index - (len(layer) - 1) / 2, rank) for rank, layer in layers.items() for index, node in enumerate(layer)
    }


def plot_comparison(summary):
    """根据步骤5摘要创建理论、观察、差异三列图，返回Matplotlib图对象。

    此处读取的是跨任务共同进度投影，不是每道任务各自的完整状态图。
    理论列含全部合法边；观察列只含真实执行出现的边；差异列高亮两者
    集合差。少量重复下未观测到理论边是覆盖不足，不等同于发生非法行为。
    """
    projection = summary["projection"]
    nodes = projection["theoretical_nodes"]
    edges = projection["theoretical_edges"]
    observed = {_edge_key(edge): edge for edge in projection["observed_edges"]}
    visited = set(projection["observed_nodes"])
    theoretical = {_edge_key(edge) for edge in edges}
    # 先统一布局再画三列；差异只由边集合计算，不用线宽或成本近似判断。
    pos = _positions(set(nodes) | visited, edges)
    missing = theoretical - observed.keys()
    extra = observed.keys() - theoretical

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(10, 4.5))
        fig.subplots_adjust(left=0.035, right=0.985, top=0.82, bottom=0.16, wspace=0.1)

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
                    # frequency为该进度源节点所有出边中的出现比例；越粗越常见，
                    # 并非reward更高、路径更短或在每个完整状态都更可能。
                    width = 0.55 + 1.65 * observed[key]["frequency"]
                    alpha = 0.8
                elif panel == 2:
                    # 红实线=数据多出的非法投影边；灰线=匹配；紫虚线=未观测。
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

            # 理论/观察各画自身节点，差异列画并集；白色节点中的三位数字
            # 按固定物品顺序表示0未取、1携带、2送达，不表示所在房间。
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

        # 计数反映当前进度投影集合规模，不能解释成每题完整图的覆盖率。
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
    """读取第一局真实日志，将其轨迹图保存到 figure_dir。

    data_dir须包含配置、任务和步骤4日志。创建环境仅用于复用已有绘图
    接口：后面直接恢复StepRecord、最终盘面与总收益，不调用Agent、
    env.start或env.step，因而不会受新一次随机选择影响而画出另一条路径。
    """
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    with gzip.open(data_dir / "trials.jsonl.gz", "rt", encoding="utf-8") as trial_file:
        trial = json.loads(next(trial_file))
    with (data_dir / "tasks.jsonl").open(encoding="utf-8") as task_file:
        # 根据日志task_id找对应初态，不假定“文件第一题”永远等于“首局”。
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
        # JSON中枚举和操作被写成名称/字典，这里只恢复绘图所需的Python类型。
        # execution_inputs是核对用扩展信息，不属于StepRecord构造参数。
        record = payload.copy()
        record.pop("execution_inputs")
        record["action"] = Action[record["action"]]
        operation = record["operation"]
        record["operation"] = Operation(operation["name"], tuple(operation["args"]))
        env.history.append(StepRecord(**record))
    # 所有物理历史仍来自原日志；用末条next_state设置绘图时显示的最终状态。
    env.state = deepcopy(env.history[-1].next_state)
    env.total_cost, env.total_reward = trial["total_cost"], trial["total_reward"]
    figure = plot_delivery(env, agent_label=f"Basic · {trial['task_id']} · trial {trial['repeat'] + 1}")
    figure.savefig(figure_dir / "task_trajectory.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_results(data_dir, figure_dir):
    """读取 data_dir 的摘要/日志，在 figure_dir 保存两张300dpi图。

    认知图汇总全部已处理任务，轨迹图仅显示首局，两图统计范围不同。
    保存后关闭图对象以释放绘图资源；此步不改写任务、原日志或数值摘要。
    """
    summary = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure = plot_comparison(summary)
    figure.savefig(figure_dir / "cognitive_map.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    plot_reference_trajectory(data_dir, figure_dir)
    print(f"两张结果图已保存：{figure_dir}")


def main():
    """选择数值数据目录和独立图目录，生成当前Basic分析的两张结果图。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/basic_cognitive_map")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/basic_agent")
    args = parser.parse_args()
    plot_results(args.data_dir, args.figure_dir)


if __name__ == "__main__":
    main()

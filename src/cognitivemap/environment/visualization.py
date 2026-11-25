"""根据初始盘面与逐步执行记录绘制配送任务，不重建导航路径。

首列固定展示本局初态，其余列叠加实际移动和取送编号，下方分别列出按物理步计时的交互事件。
同色门边线表示配对门，细虚线只表明一步传送关系，跨过的空白区域没有可行走格子。
绘图不调用Agent、SR或env.step，因而重画不会改变本局行为或产生新的随机路径。
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle


if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from .env import DeliveryEnv


def plot_delivery(env: DeliveryEnv, agent_label: str = "", comparison_env: DeliveryEnv | None = None) -> Figure:
    """返回初始任务、真实执行路线和交互时间线组成的 Figure。

    只读取 problem.initial_state 与 history；每支路线箭头都直接使用一次
    真实移动的起点和落点。门之间的展示空白不表示可行走的走廊。
    comparison_env给定时，env为B=1、comparison_env为同题B=10的真实执行；
    三列依次为任务、B=1轨迹、B=10轨迹，两次执行各有独立时间线。省略时保留双列。
    agent_label用于标记Agent或样本范围。返回Figure由调用者决定文件路径、
    分辨率以及何时关闭；本函数本身不写入data或figures目录。
    """
    room_map = env.map
    initial = env.problem.initial_state
    if comparison_env is not None:
        if comparison_env.map.layout != room_map.layout:
            raise ValueError("对照轨迹必须使用同一张地图")
        if comparison_env.problem.to_dict() != env.problem.to_dict():
            raise ValueError("对照轨迹必须使用同一个任务")
        runs = [env, comparison_env]
    else:
        runs = [env]
    pickup, dropoff, path, ink = "#0072B2", "#E69F00", "#4d4d4d", "#262626"
    # 门颜色只标识配对，不表示区域或取送类型；顺序与固定地图的 doors 一致。
    portal_colors = (
        "#3366A4",
        "#A63E70",
        "#42864F",
        "#D47A26",
        "#7863A8",
        "#258C96",
        "#BE4B45",
        "#8F7D25",
        "#5796BE",
        "#809B3C",
        "#BF65A0",
        "#4B4A88",
        "#976341",
        "#587E76",
        "#C59A32",
    )
    offsets = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}
    portals = []
    for index, door in enumerate(room_map.layout["doors"]):
        color = portal_colors[index % len(portal_colors)]
        endpoints, edges = [], []
        for position, action in ((door["from"], door["action"]), (door["to"], door["reverse_action"])):
            row, col = position
            dr, dc = offsets[action]
            # 门是格子朝出门方向的一条外边，不是连接线与房间边框的交点。
            x, y = col + dc * 0.5, row + dr * 0.5
            edges.append(([x + dr * 0.5, x - dr * 0.5], [y - dc * 0.5, y + dc * 0.5]))
            endpoints.append(((x, y), (x + dc * 0.4, y + dr * 0.4)))
        # 短引线先沿实际出门方向伸出，随后连接另一端；不增加走廊或物理移动。
        route = (endpoints[0][0], endpoints[0][1], endpoints[1][1], endpoints[1][0])
        portals.append((color, route, edges))

    def xy(position):
        """把全局格子编号转为绘图(x,y)；地图的(row,col)须交换成(col,row)。"""
        row, col = room_map.cells[position]
        return float(col), float(row)

    def draw_map(ax):
        """绘制一个面板的固定房间、门和比例，不放本局对象也不画执行路线。"""
        # 先画配对关系，再用房间底色覆盖；空白处仅保留细虚线。
        for color, route, _ in portals:
            xs, ys = zip(*route)
            ax.plot(
                xs,
                ys,
                color=color,
                alpha=0.45,
                linewidth=0.6,
                linestyle=(0, (3, 3)),
                zorder=0,
            )
        for room, (row, col) in room_map.layout["rooms"].items():
            ax.add_patch(
                Rectangle(
                    (col - 1.5, row - 1.5),
                    3,
                    3,
                    facecolor="white",
                    edgecolor="#92989d",
                    linewidth=0.65,
                    zorder=1,
                )
            )
            for delta in (-0.5, 0.5):
                ax.plot([col - 1.5, col + 1.5], [row + delta] * 2, color="#e2e5e7", linewidth=0.45, zorder=2)
                ax.plot([col + delta] * 2, [row - 1.5, row + 1.5], color="#e2e5e7", linewidth=0.45, zorder=2)
            ax.text(
                col,
                row - 2.15,
                room,
                color=ink,
                fontsize=7.5,
                ha="center",
                va="center",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4},
                zorder=8,
            )
        # 只描门格的外侧边；白底隔开房间轮廓，保留格子内部给本局物品与轨迹。
        for color, _, edges in portals:
            for xs, ys in edges:
                ax.plot(xs, ys, color="white", linewidth=3.0, solid_capstyle="butt", zorder=3)
                ax.plot(xs, ys, color=color, linewidth=2.0, solid_capstyle="butt", zorder=3)
        rows, cols = room_map.cells.T
        ax.set_xlim(float(cols.min()) - 2.8, float(cols.max()) + 2.8)
        ax.set_ylim(float(rows.max()) + 1.9, float(rows.min()) - 2.6)
        # y轴反向，让图像行号向下增长，与地图JSON及实际格子坐标一致。
        ax.set_aspect("equal")
        ax.set_axis_off()

    def draw_initial_symbols(ax):
        """按初态放取件圆点、目的地方块和起点星号，全部面板使用同一盘面。

        背包内物品位置为None，已送达物品位置保留在目的地；这里只绘制progress=0
        的取件点。目的地始终单独显示，其位置独立于物品当前进度。
        """
        for item, position in sorted(initial["item_positions"].items()):
            if position is not None and initial["progress"][item] == 0:
                x, y = xy(position)
                ax.scatter(x, y, s=64, marker="o", color=pickup, edgecolor="white", linewidth=0.5, zorder=6)
                ax.text(
                    x, y, item.upper(), color="white", fontsize=6.5, weight="bold", ha="center", va="center", zorder=7
                )
        for destination, position in sorted(initial["target_positions"].items()):
            x, y = xy(position)
            label = destination[4:].upper() if destination.lower().startswith("goal") else destination
            ax.scatter(x, y, s=60, marker="s", color=dropoff, edgecolor="white", linewidth=0.5, zorder=6)
            ax.text(x, y, label, color=ink, fontsize=6.5, weight="bold", ha="center", va="center", zorder=7)
        x, y = xy(initial["player_pos"])
        ax.scatter(x, y, s=100, marker="*", color=ink, edgecolor="white", linewidth=0.5, zorder=8)

    def draw_trajectory(ax, trial):
        """只画一局日志中的真实转移、终点和交互编号，并返回其时间线事件。"""
        moves = [record for record in trial.history if record.action.kind in ("UP", "DOWN", "LEFT", "RIGHT")]
        events = [
            record
            for record in trial.history
            if record.action.kind in ("PICKUP", "DELIVER")
            and record.state["progress"][record.action.item] + 1 == record.next_state["progress"][record.action.item]
        ]
        # 重复经过同一条真实边时轻微弯曲，箭头端点仍落在原始格子中心。
        visits = Counter()
        for record in moves:
            source, target = record.state["player_pos"], record.next_state["player_pos"]
            edge = tuple(sorted((source, target)))
            occurrence = visits[edge]
            visits[edge] += 1
            teleport = room_map.cell_rooms[source] != room_map.cell_rooms[target]
            # 同一无向边反复经过时，交替弯向两侧；半径变化只为区分重复轨迹，不改变数据。
            bend = 0 if occurrence == 0 else (1 if occurrence % 2 else -1) * ((occurrence + 1) // 2)
            radius = bend * (0.027 if teleport else 0.19)
            if source > target:
                radius = -radius
            arrow = FancyArrowPatch(
                xy(source),
                xy(target),
                arrowstyle="-|>",
                mutation_scale=5.8,
                linewidth=0.95,
                color=path,
                alpha=0.9,
                linestyle=(0, (4, 3)) if teleport else "solid",
                connectionstyle=f"arc3,rad={radius}",
                shrinkA=0,
                shrinkB=0,
                zorder=4,
            )
            ax.add_patch(arrow)
        # 空日志也能显示初始任务：此时终点与起点相同，时间线显示No events。
        final_position = trial.history[-1].next_state["player_pos"] if trial.history else initial["player_pos"]
        final_x, final_y = xy(final_position)
        ax.scatter(final_x, final_y, s=116, marker="o", facecolors="none", edgecolors=ink, linewidth=0.8, zorder=8)
        interaction_visits = Counter()
        for number, record in enumerate(events, start=1):
            # 编号来自实际取送动作出现顺序，与底部时间线一一对应，而非规划时的预期顺序。
            occurrence = interaction_visits[record.state["player_pos"]]
            interaction_visits[record.state["player_pos"]] += 1
            # 固定放在格子右下方，避开房间上方标签；重复交互再向下错开。
            offset = (16, -8 - 15 * occurrence)
            color = pickup if record.action.kind == "PICKUP" else dropoff
            ax.annotate(
                str(number),
                xy(record.state["player_pos"]),
                xytext=offset,
                textcoords="offset points",
                color=ink,
                fontsize=6.5,
                weight="bold",
                ha="center",
                va="center",
                bbox={"boxstyle": "circle,pad=0.25", "facecolor": "white", "edgecolor": color, "linewidth": 0.8},
                arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.65, "shrinkA": 2, "shrinkB": 5},
                zorder=10,
            )

        return events

    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "axes.unicode_minus": False}):
        # 局部绘图样式只在这个with内生效，避免修改Notebook其他图片的全局字体设置。
        compare = comparison_env is not None
        columns = 3 if compare else 2
        fig = plt.figure(figsize=(13.8, 6.8) if compare else (9.2, 5.6), facecolor="white")
        grid = fig.add_gridspec(
            1 + len(runs),
            columns,
            height_ratios=(5.4, 0.7, 0.7) if compare else (5.4, 0.8),
            left=0.035,
            right=0.965,
            top=0.86,
            bottom=0.055,
            hspace=0.25 if compare else 0.16,
            wspace=0.08,
        )
        axes = [fig.add_subplot(grid[0, index]) for index in range(columns)]
        for ax in axes:
            draw_map(ax)
        axes[0].set_title("a  Task", loc="left", fontsize=9, weight="bold", color=ink, pad=8)
        axes[1].set_title(
            f"b  Trajectory · B=1 · {len(env.history)} steps" if compare else "b  Trajectory",
            loc="left",
            fontsize=9,
            weight="bold",
            color=ink,
            pad=8,
        )
        if compare:
            axes[2].set_title(
                f"c  Trajectory · B=10 · {len(comparison_env.history)} steps",
                loc="left",
                fontsize=9,
                weight="bold",
                color=ink,
                pad=8,
            )

        # 每个轨迹面板只读对应束宽自己的日志，物品初态在所有面板上保持一致。
        for ax in axes:
            draw_initial_symbols(ax)
        events_by_run = []
        for index, trial in enumerate(runs, start=1):
            events_by_run.append(draw_trajectory(axes[index], trial))

        if agent_label:
            fig.text(0.5, 0.985, agent_label, ha="center", va="top", color=ink, fontsize=9)
        legend = [
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                markerfacecolor=pickup,
                markeredgecolor="none",
                markersize=5,
                label="Pick-up",
            ),
            Line2D(
                [],
                [],
                marker="s",
                linestyle="none",
                markerfacecolor=dropoff,
                markeredgecolor="none",
                markersize=5,
                label="Drop-off",
            ),
            Line2D([], [], marker="*", linestyle="none", color=ink, markersize=8, label="Start"),
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="none", color=ink, markersize=6, label="End"),
            Line2D([], [], color=path, linewidth=1.0, label="Path"),
            Line2D([], [], color=portal_colors[0], linewidth=2.0, label="Paired doors"),
        ]
        fig.legend(
            handles=legend,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.955),
            ncol=6,
            frameon=False,
            fontsize=8,
            handlelength=1.5,
            columnspacing=1.8,
        )

        for index, events in enumerate(events_by_run, start=1):
            timeline = fig.add_subplot(grid[index, :])
            # 时间线横向位置按事件次序排列；t来自物理步index+1，不是认知决策次数。
            timeline.set_xlim(-0.45, max(len(events) - 0.55, 0.45))
            timeline.set_ylim(-0.05, 1.0)
            timeline.set_axis_off()
            timeline.set_title(
                f"Events · B={1 if index == 1 else 10}" if compare else "Events",
                loc="left",
                fontsize=8,
                weight="bold",
                color=ink,
                pad=4,
            )
            if events:
                timeline.plot([0, len(events) - 1], [0.72, 0.72], color="#d9dde0", linewidth=0.65, zorder=0)
            for number, record in enumerate(events, start=1):
                x = number - 1
                color = pickup if record.action.kind == "PICKUP" else dropoff
                timeline.text(
                    x,
                    0.72,
                    str(number),
                    color=ink,
                    fontsize=6.5,
                    weight="bold",
                    ha="center",
                    va="center",
                    bbox={"boxstyle": "circle,pad=0.25", "facecolor": "white", "edgecolor": color, "linewidth": 0.8},
                )
                verb = "Pick-up" if record.action.kind == "PICKUP" else "Drop-off"
                timeline.text(
                    x, 0.29, f"{verb} {record.action.item.upper()}", color=ink, fontsize=8, ha="center", va="center"
                )
                timeline.text(
                    x, -0.01, f"t = {record.index + 1}", color="#666666", fontsize=7, ha="center", va="center"
                )
            if not events:
                timeline.text(0, 0.4, "No events", color="#666666", fontsize=8, ha="center")
    return fig

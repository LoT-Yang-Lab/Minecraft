"""根据初始盘面与逐步执行记录绘制配送任务，不重建导航路径。

左图固定展示本局初态，右图叠加实际移动和取送编号，下方列出按物理步计时的交互事件。
门的虚线只表明一步传送关系，线条跨过的空白区域没有可行走格子。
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


def plot_delivery(env: DeliveryEnv, agent_label: str = "") -> Figure:
    """返回初始任务、真实执行路线和交互时间线组成的 Figure。

    只读取 problem.initial_state 与 history；每支路线箭头都直接使用一次
    真实移动的起点和落点。门之间的展示空白不表示可行走的走廊。
    agent_label可选，用于标记Agent或样本范围。返回Figure由调用者决定文件路径、
    分辨率以及何时关闭；本函数本身不写入data或figures目录。
    """
    room_map = env.map
    initial = env.problem.initial_state
    moves = [record for record in env.history if record.action.kind in ("UP", "DOWN", "LEFT", "RIGHT")]
    events = [
        record
        for record in env.history
        if record.action.kind in ("PICKUP", "DELIVER")
        and record.state["progress"][record.action.item] + 1 == record.next_state["progress"][record.action.item]
    ]
    pickup, dropoff, path, ink = "#0072B2", "#E69F00", "#4d4d4d", "#262626"

    def xy(position):
        """把全局格子编号转为绘图(x,y)；地图的(row,col)须交换成(col,row)。"""
        row, col = room_map.cells[position]
        return float(col), float(row)

    def draw_map(ax):
        """绘制一个面板的固定房间、门和比例，不放本局对象也不画执行路线。"""
        # 先画配对关系，再用房间底色覆盖；空白处仅保留细虚线。
        for door in room_map.layout["doors"]:
            row, col = door["from"]
            next_row, next_col = door["to"]
            ax.plot(
                [col, next_col],
                [row, next_row],
                color="#c7ccd0",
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
        door_positions = {tuple(door[end]) for door in room_map.layout["doors"] for end in ("from", "to")}
        # 两个方向共享同一对门端点，集合去重后每个门格只画一个灰点。
        for row, col in door_positions:
            ax.scatter(col, row, s=5, color="#afb6bb", linewidths=0, zorder=3)
        rows, cols = room_map.cells.T
        ax.set_xlim(float(cols.min()) - 2.8, float(cols.max()) + 2.8)
        ax.set_ylim(float(rows.max()) + 1.9, float(rows.min()) - 2.6)
        # y轴反向，让图像行号向下增长，与地图JSON及实际格子坐标一致。
        ax.set_aspect("equal")
        ax.set_axis_off()

    def draw_initial_symbols(ax):
        """按初态放取件圆点、目的地方块和起点星号，两个面板使用同一盘面。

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

    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "axes.unicode_minus": False}):
        # 局部绘图样式只在这个with内生效，避免修改Notebook其他图片的全局字体设置。
        fig = plt.figure(figsize=(9.2, 5.6), facecolor="white")
        grid = fig.add_gridspec(
            2, 2, height_ratios=(5.4, 0.8), left=0.035, right=0.965, top=0.86, bottom=0.055, hspace=0.16, wspace=0.08
        )
        axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
        for ax in axes:
            draw_map(ax)
        axes[0].set_title("a  Task", loc="left", fontsize=9, weight="bold", color=ink, pad=8)
        axes[1].set_title("b  Trajectory", loc="left", fontsize=9, weight="bold", color=ink, pad=8)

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
            axes[1].add_patch(arrow)
        for ax in axes:
            draw_initial_symbols(ax)

        # 空日志也能显示初始任务：此时终点与起点相同，时间线显示No events。
        final_position = env.history[-1].next_state["player_pos"] if env.history else initial["player_pos"]
        final_x, final_y = xy(final_position)
        axes[1].scatter(final_x, final_y, s=116, marker="o", facecolors="none", edgecolors=ink, linewidth=0.8, zorder=8)
        interaction_visits = Counter()
        for number, record in enumerate(events, start=1):
            # 编号来自实际取送动作出现顺序，与底部时间线一一对应，而非规划时的预期顺序。
            occurrence = interaction_visits[record.state["player_pos"]]
            interaction_visits[record.state["player_pos"]] += 1
            # 固定放在格子右下方，避开房间上方标签；重复交互再向下错开。
            offset = (16, -8 - 15 * occurrence)
            color = pickup if record.action.kind == "PICKUP" else dropoff
            axes[1].annotate(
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
            Line2D([], [], color="#969ea5", linewidth=0.8, linestyle=(0, (3, 3)), label="Portal"),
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

        timeline = fig.add_subplot(grid[1, :])
        # 时间线横向位置按事件次序排列；t来自物理步index+1，不是认知决策次数。
        timeline.set_xlim(-0.45, max(len(events) - 0.55, 0.45))
        timeline.set_ylim(-0.05, 1.0)
        timeline.set_axis_off()
        timeline.set_title("Events", loc="left", fontsize=8, weight="bold", color=ink, pad=4)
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
            timeline.text(x, -0.01, f"t = {record.index + 1}", color="#666666", fontsize=7, ha="center", va="center")
        if not events:
            timeline.text(0, 0.4, "No events", color="#666666", fontsize=8, ha="center")
    return fig

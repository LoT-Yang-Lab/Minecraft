"""根据初始盘面与逐步执行记录绘制配送任务，不重建导航路径。

首列固定展示本局初态，其余列叠加实际移动和取送编号，下方分别列出按物理步计时的交互事件。
底图与 λ 题库共用三角房间布局。房内保留真实格子方向，跨门的虚线箭头表示一步。
绘图不调用Agent、SR或env.step，因而重画不会改变本局行为或产生新的随机路径。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.path import Path as PlotPath
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from .env import DeliveryEnv, RoomMap


PLAYER = "#46585B"
PAIR_COLORS = {"A": "#246DCE", "B": "#8645AB", "C": "#008873"}
# 参考图从上到下的四排房间。只平移整间房，房间内每格仍占一个坐标单位。
ROOM_ROWS = (("L3",), ("L1", "L2"), ("L8", "L0", "L4"), ("L9", "L7", "L5", "L6"))
ROOM_CENTERS = {
    room: ((col - row / 2) * 5.9, row * 5.05)
    for row, rooms in enumerate(ROOM_ROWS) for col, room in enumerate(rooms)
}
# L0 起点棋子的局部坐标中，正 y 朝上。
MEEPLE = PlotPath([
    (-.12, .25), (-.18, .34), (-.17, .44), (-.09, .51), (.09, .51), (.17, .44),
    (.18, .34), (.12, .25), (.32, .22), (.49, .02), (.46, -.08), (.36, -.10),
    (.24, -.04), (.33, -.40), (.27, -.48), (.12, -.48), (0, -.27), (-.12, -.48),
    (-.27, -.48), (-.33, -.40), (-.24, -.04), (-.36, -.10), (-.46, -.08),
    (-.49, .02), (-.32, .22), (-.12, .25),
], closed=True)


def display_room_centers(room_map: RoomMap):
    """十房间图采用 λ 题库的四行排布，其他地图按各自的房间中心展示。"""
    rooms = room_map.layout["rooms"]
    if rooms.keys() == ROOM_CENTERS.keys():
        return ROOM_CENTERS
    return {room: (col, row) for room, (row, col) in rooms.items()}


def cell_xy(room_map: RoomMap, centers, position):
    """把格子平移到房间在图上的位置，保留其上下左右方向和房内偏移。"""
    room = room_map.cell_rooms[position]
    row, col = room_map.cells[position]
    center_row, center_col = room_map.layout["rooms"][room]
    x, y = centers[room]
    return x + (col - center_col), y + (row - center_row)


def draw_room_layout(ax, centers, regions, edges, *, grid=False):
    """题库概览和逐格轨迹共用同一底图，可在每间房内添加九宫格和房间名。"""
    for region, rooms in regions.items():
        ax.add_patch(Polygon([centers[room] for room in rooms], closed=True, facecolor="#EEF2F4",
                             edgecolor="none", gid=f"region-{region}", zorder=0))
    ax.add_collection(LineCollection(edges, colors="#8B9FA8", linewidths=.85, zorder=1))
    half_size = 1.5 if grid else 1.47
    for room, (x, y) in centers.items():
        border = "#71878E" if room == "L0" else "#A7B7BE"
        ax.add_patch(FancyBboxPatch((x - half_size, y - half_size), 2 * half_size, 2 * half_size,
                                   boxstyle="round,pad=0,rounding_size=.35", facecolor="white",
                                   edgecolor=border, linewidth=.95, gid=f"room-{room}", zorder=2))
        if grid:
            for offset in (-.5, .5):
                ax.plot([x - 1.5, x + 1.5], [y + offset] * 2, color="#CED9DD", linewidth=.55, zorder=3)
                ax.plot([x + offset] * 2, [y - 1.5, y + 1.5], color="#CED9DD", linewidth=.55, zorder=3)
            ax.text(x, y - 1.66, room, ha="center", va="bottom", color="#43555D", fontsize=7,
                    gid=f"label-{room}", zorder=8,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": .15})
    xs, ys = zip(*centers.values())
    top_margin = 2.7 if grid else 2.1
    ax.set(xlim=(min(xs) - 2.05, max(xs) + 2.05), ylim=(max(ys) + 2.1, min(ys) - top_margin),
           aspect="equal")
    ax.set_axis_off()


def draw_pair_endpoint(ax, xy, letter, color, *, pickup, grid=False):
    """同字母同色，实心方块取件、圆环投放。格子图内每个符号只占一格。"""
    x, y = xy
    radius = .43 if grid else .97
    if pickup:
        marker = Rectangle((x - radius, y - radius), 2 * radius, 2 * radius, facecolor=color,
                           edgecolor="none", zorder=6)
        text_color = "white"
    else:
        marker = Circle((x, y), .43 if grid else .99, facecolor="white", edgecolor=color, linewidth=1.35, zorder=6)
        text_color = color
    ax.add_patch(marker)
    ax.text(x, y, letter, color=text_color, ha="center", va="center",
            fontsize=6 if grid else 7.5, weight="bold", zorder=7)


def plot_delivery(env: DeliveryEnv, agent_label: str = "", comparison_env: DeliveryEnv | None = None) -> Figure:
    """绘制单次执行，或并列展示同题在 B=1 和 B=10 下的实际轨迹。"""
    if comparison_env is None:
        return plot_delivery_routes([("", env)], agent_label)
    return plot_delivery_routes([("B=1", env), ("B=10", comparison_env)], agent_label)


def plot_delivery_routes(routes: Sequence[tuple[str, DeliveryEnv]], agent_label: str = "") -> Figure:
    """首列是初始盘面，后续每列是一个有名称的环境回放，并配一条取送时间线。

    箭头端点取自实际动作前后的格子。展示坐标间的空白不增加跨门步数。
    此处只读各局的初态与历史，不调用 Agent 或规划算法。
    """
    if not routes:
        raise ValueError("至少需要一条轨迹")
    labels, runs = zip(*routes)
    env = runs[0]
    room_map = env.map
    initial = env.problem.initial_state
    for trial in runs[1:]:
        if trial.map.layout != room_map.layout:
            raise ValueError("对照轨迹必须使用同一张地图")
        if trial.problem.to_dict() != env.problem.to_dict():
            raise ValueError("对照轨迹必须使用同一个任务")
    path, ink = "#46585B", "#26363C"
    centers = display_room_centers(room_map)
    edges = []
    for door in room_map.layout["doors"]:
        start = room_map.cell_ids[tuple(door["from"])]
        end = room_map.cell_ids[tuple(door["to"])]
        edges.append((centers[room_map.cell_rooms[start]], centers[room_map.cell_rooms[end]]))

    def xy(position):
        return cell_xy(room_map, centers, position)

    def draw_initial_symbols(ax):
        """按任务中的配对关系着色，物品和目标即使名称不同也共享同一标记。"""
        for item, destination in sorted(env.problem.matches.items()):
            letter = item.upper()
            color = PAIR_COLORS.get(letter, "#586971")
            position = initial["item_positions"][item]
            if position is not None and initial["progress"][item] == 0:
                draw_pair_endpoint(ax, xy(position), letter, color, pickup=True, grid=True)
            draw_pair_endpoint(ax, xy(initial["target_positions"][destination]), letter, color, pickup=False, grid=True)
        ax.plot(*xy(initial["player_pos"]), marker=MEEPLE, markersize=9, markeredgewidth=0,
                color=PLAYER, linestyle="none", zorder=8)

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
            color = PAIR_COLORS.get(record.action.item.upper(), "#586971")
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
        compare = len(runs) > 1
        columns = 1 + len(runs)
        height = 6.8 + 0.75 * (len(runs) - 2) if compare else 5.6
        fig = plt.figure(figsize=(4.6 * columns, height), facecolor="white")
        grid = fig.add_gridspec(
            1 + len(runs),
            columns,
            height_ratios=(5.4, *([0.7] * len(runs))) if compare else (5.4, 0.8),
            left=0.035,
            right=0.965,
            top=0.86,
            bottom=0.055,
            hspace=0.25 if compare else 0.16,
            wspace=0.08,
        )
        axes = [fig.add_subplot(grid[0, index]) for index in range(columns)]
        for ax in axes:
            draw_room_layout(ax, centers, room_map.layout["regions"], edges, grid=True)
        axes[0].set_title("a  Task", loc="left", fontsize=9, weight="bold", color=ink, pad=8)
        # 每个轨迹面板只读该次执行的记录，物品初态在所有面板上保持一致。
        for ax in axes:
            draw_initial_symbols(ax)
        events_by_run = []
        for index, trial in enumerate(runs, start=1):
            title = f"{chr(ord('a') + index)}  Trajectory"
            if labels[index - 1]:
                title += f" · {labels[index - 1]} · {len(trial.history)} steps"
            axes[index].set_title(title, loc="left", fontsize=9, weight="bold", color=ink, pad=8)
            events_by_run.append(draw_trajectory(axes[index], trial))

        if agent_label:
            fig.text(0.5, 0.985, agent_label, ha="center", va="top", color=ink, fontsize=9)
        legend = [
            Line2D([], [], marker="s", linestyle="none", color=ink, markersize=5, label="Pick-up"),
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", color=ink,
                   markersize=5, label="Drop-off"),
            Line2D([], [], marker=MEEPLE, linestyle="none", color=PLAYER, markersize=8, label="Start"),
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="none", color=ink, markersize=6, label="End"),
            Line2D([], [], color=path, linewidth=1, label="Within room"),
            Line2D([], [], color=path, linewidth=1, linestyle=(0, (4, 3)), label="Through door"),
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
                f"Events · {labels[index - 1]}" if labels[index - 1] else "Events",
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
                color = PAIR_COLORS.get(record.action.item.upper(), "#586971")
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

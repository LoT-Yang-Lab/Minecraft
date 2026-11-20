"""房间地图的实际移动规则：房内四邻接移动、配对门与区域动作域。

整数格子编号用于环境状态；行列坐标只负责展示地图和判断房内邻接。
跨房间的连接必须由门显式声明，经过一对门只计一个物理步。

本模块只描述“某格可以按哪些键、按下后落在哪格”。它不保存本局玩家或物品位置，
也不决定取送次序。Agent和环境都查询同一份RoomMap，避免导航预测与实际移动使用不同拓扑。
"""

from collections import deque
from enum import IntEnum

import numpy as np


class Action(IntEnum):
    """四个方向依次编号0—3，INTERACT编号4；导航概率数组只包含前四项。

    使用枚举既可在日志中保存UP等可读名字，也可把方向编号作为NumPy数组索引。
    INTERACT由环境处理，RoomMap的合法移动不包含它。
    """

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    INTERACT = 4


class RoomMap:
    """保存固定空间结构、归属、门连接和最短距离，查询合法移动及确定落点。

    cells把整数格子编号映射为展示坐标；cell_ids做反向映射；cell_rooms、room_cells
    表示格子与房间归属，room_regions、region_cells表示外围区域归属。
    展示坐标之间相隔很远的门仍可一步到达，不能用直线或曼哈顿展示距离替代实际图距离。
    """

    def __init__(self, layout: dict):
        """从布局JSON建立只依赖地图的查询表；构造后可跨多个具体任务复用。

        layout中的size是展示网格大小，rooms给每个3×3房间的中心坐标，
        regions给房间分组，doors给门两端位置及各自的触发方向。
        """
        self.layout = layout

        # 1. 按布局中的中心坐标铺设每个 3×3 房间，空白展示位置保留 -1。
        # 格子按行、列排序编号，因而同一布局始终产生相同的整数位置。
        self.grid = np.full(layout["size"], -1, dtype=int)
        for room, (row, col) in layout["rooms"].items():
            self.grid[row - 1 : row + 2, col - 1 : col + 2] = int(room[1:])
        self.cells = np.argwhere(self.grid >= 0)
        self.cell_ids = {tuple(cell): position for position, cell in enumerate(self.cells)}
        self.room_cells = {
            room: tuple(
                self.cell_ids[row, col]
                for row in range(center_row - 1, center_row + 2)
                for col in range(center_col - 1, center_col + 2)
            )
            for room, (center_row, center_col) in layout["rooms"].items()
        }
        self.cell_rooms = {position: room for room, positions in self.room_cells.items() for position in positions}

        # 2. 保存固定的格子、房间、区域对应关系。中央 L0 不属于外围区域，
        # 但仍然参与全图移动和最短距离；区域只在具体查询时限制可用动作。
        self.room_regions = {room: region for region, rooms in layout["regions"].items() for room in rooms}
        self.region_cells = {
            region: tuple(sorted(position for room in rooms for position in self.room_cells[room]))
            for region, rooms in layout["regions"].items()
        }

        # 3. 先建立同房间的上下左右移动。即使两个房间的展示坐标紧邻，
        # 也不增加跨房边；跨房移动只能来自后面逐对登记的门。
        offsets = {
            Action.UP: (-1, 0),
            Action.DOWN: (1, 0),
            Action.LEFT: (0, -1),
            Action.RIGHT: (0, 1),
        }
        moves = [
            {
                action: self.cell_ids[row + dr, col + dc]
                for action, (dr, dc) in offsets.items()
                if (row + dr, col + dc) in self.cell_ids
                and self.cell_rooms[self.cell_ids[row + dr, col + dc]] == self.cell_rooms[position]
            }
            for position, (row, col) in enumerate(self.cells)
        ]
        # 门两端分别声明自己的方向键；按键后的落点直接是配对门格子，
        # 不经过两个房间之间的展示空白，也不要求两端方向键互为反向。
        for door in layout["doors"]:
            position = self.cell_ids[tuple(door["from"])]
            landing = self.cell_ids[tuple(door["to"])]
            moves[position][Action[door["action"]]] = landing
            moves[landing][Action[door["reverse_action"]]] = position
        # 按方向编号排序，使相同地图的动作顺序稳定；邻居表用于图距离计算。
        self._moves = tuple(dict(sorted(mapping.items())) for mapping in moves)
        self.neighbors = tuple(tuple(mapping.values()) for mapping in self._moves)

        # 4. 从每个格子各做一次 BFS，沿实际一步移动累计最短步数。
        # 门的展示距离不参与计算；断连位置保持 -1，自身距离为 0。
        # 距离矩阵只读，防止调用者意外改变全图共用的空间度量。
        size = len(self.cells)
        self.distances = np.full((size, size), -1, dtype=np.int64)
        for start in range(size):
            self.distances[start, start] = 0
            queue = deque([start])
            while queue:
                position = queue.popleft()
                for landing in self.neighbors[position]:
                    if self.distances[start, landing] == -1:
                        self.distances[start, landing] = self.distances[start, position] + 1
                        queue.append(landing)
        self.distances.flags.writeable = False

    def actions(self, position: int, region: str = "all") -> tuple[Action, ...]:
        """按方向编号返回当前位置可用动作元组；不执行动作、不更新任何状态。

        region="all"表示全图；指定区域时，当前位置与落点均须在域内。
        从区域外接近的调用者应先查询all；何时切换到区域域由环境或SR导航器处理。
        """
        if not 0 <= position < len(self.cells):
            raise ValueError(f"未知网格位置：{position}")
        moves = self._moves[position]
        if region == "all":
            return tuple(moves)
        if region not in self.region_cells:
            raise ValueError(f"未知区域：{region}")
        positions = self.region_cells[region]
        if position not in positions:
            raise ValueError(f"位置 {position} 不在区域 {region} 内")
        # 只过滤本次查询，不修改门连接、邻居表或全图距离。
        return tuple(action for action, landing in moves.items() if landing in positions)

    def move(self, position: int, action: Action, region: str = "all") -> int:
        """返回按一次键后的格子编号；房内移动和门传送都只映射为一次转移。

        这是纯落点查询，不会改变玩家位置；DeliveryEnv.step才负责把落点写入盘面。
        非法动作、位置和区域抛出ValueError，不把撞墙当作原地等待动作。
        """
        action = Action(action)
        if action not in self.actions(position, region):
            raise ValueError(f"位置 {position} 无法执行 {action.name}")
        return self._moves[position][action]

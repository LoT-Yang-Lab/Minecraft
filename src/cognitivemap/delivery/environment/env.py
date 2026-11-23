"""配送环境的完整定义：物理动作与记录、固定地图、具体任务和执行反馈。

RoomMap 描述格子、房间和门；Problem 保存本局初态、配对和目标。
DeliveryEnv 接收六种物理动作，维护真实状态、逐步奖励和历史记录。
状态中的物品进度为 0/1/2；背包物品的地图位置为 None。
跨房间通过配对门一步到达，展示坐标之间的距离不计入步数。
"""

import json
from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


State = dict


@dataclass(frozen=True)
class Action:
    """一个物理动作：四个方向或 PICKUP、DELIVER；取送动作通过 item 指定物品。"""

    kind: str
    item: str | None = None


@dataclass(frozen=True)
class StepRecord:
    """保存一次真实动作的前后盘面、成本、收益和结束结果；index 从 0 开始。"""

    index: int
    state: State
    action: Action
    next_state: State
    cost: float
    reward: float
    terminated: bool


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
        # 但仍然参与全图移动和最短距离；区域归属不会过滤任何移动。
        self.room_regions = {room: region for region, rooms in layout["regions"].items() for room in rooms}
        self.region_cells = {
            region: tuple(sorted(position for room in rooms for position in self.room_cells[room]))
            for region, rooms in layout["regions"].items()
        }

        # 3. 先建立同房间的上下左右移动。即使两个房间的展示坐标紧邻，
        # 也不增加跨房边；跨房移动只能来自后面逐对登记的门。
        offsets = {
            "UP": (-1, 0),
            "DOWN": (1, 0),
            "LEFT": (0, -1),
            "RIGHT": (0, 1),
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
            moves[position][door["action"]] = landing
            moves[landing][door["reverse_action"]] = position
        # 始终按上、下、左、右排序；邻居表用于图距离计算。
        self._moves = tuple({action: mapping[action] for action in offsets if action in mapping} for mapping in moves)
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

    def actions(self, position: int) -> tuple[str, ...]:
        """按上、下、左、右的顺序返回合法方向；房间与区域边界均以实际门连接为准。"""
        if not 0 <= position < len(self.cells):
            raise ValueError(f"未知网格位置：{position}")
        return tuple(self._moves[position])

    def move(self, position: int, action: str) -> int:
        """返回按一次键后的格子编号；房内移动和门传送都只映射为一次转移。

        这是纯落点查询，不会改变玩家位置；DeliveryEnv.step才负责把落点写入盘面。
        非法移动抛出 ValueError，不把撞墙当作原地等待动作。
        """
        if action not in self.actions(position):
            raise ValueError(f"位置 {position} 无法执行 {action}")
        return self._moves[position][action]


class Problem:
    """保存一份独立初态、结束目标与物品配对，不保存地图或执行过程。"""

    def __init__(
        self,
        initial_state: State,
        goal: dict[str, int] | None = None,
        name: str = "delivery-task",
        matches: dict[str, str] | None = None,
    ):
        """复制所有输入；默认要求每件物品送达，默认配对为 a/goala、b/goalb、c/goalc。"""
        self.name = name
        self.initial_state = deepcopy(initial_state)
        self.goal = {item: 2 for item in self.initial_state["progress"]} if goal is None else deepcopy(goal)
        self.matches = {"a": "goala", "b": "goalb", "c": "goalc"} if matches is None else matches.copy()

    @classmethod
    def from_file(cls, path: str | Path) -> "Problem":
        """读取问题 JSON；省略目标或配对时使用构造方法的默认值。"""
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict:
        """返回可独立修改、保存及重建问题的字典。"""
        return deepcopy(
            {"name": self.name, "initial_state": self.initial_state, "goal": self.goal, "matches": self.matches}
        )


class DeliveryEnv:
    """根据外部给定的物理动作推进任务，不选择取送顺序或移动方向。"""

    def __init__(self, room_map: RoomMap, step_cost=0.1, item_cost=0.0):
        """保存地图与成本参数；每个合法动作按动作前携带件数计费。"""
        self.map = room_map
        self.step_cost = step_cost
        self.item_cost = item_cost

    @property
    def player_pos(self):
        """直接读取当前盘面的玩家格子编号。"""
        return self.state["player_pos"]

    @property
    def progress(self):
        """按物品名称排序返回进度元组，便于展示。"""
        return tuple(self.state["progress"][item] for item in sorted(self.problem.matches))

    @property
    def terminated(self):
        """目标指定的所有进度条件满足即结束，空目标立即成立。"""
        return all(self.state["progress"][item] == progress for item, progress in self.problem.goal.items())

    def reset(self, problem: Problem):
        """检查问题初态，复制为当前盘面，并清空历史与累计反馈。"""
        state, matches = problem.initial_state, problem.matches
        if set(state["item_positions"]) != set(matches) or set(state["progress"]) != set(matches):
            raise ValueError("初态必须给出每件物品的位置和进度")
        if set(state["target_positions"]) != set(matches.values()):
            raise ValueError("初态必须给出每个匹配目的地的位置")
        if self.map.cell_rooms.get(state["player_pos"]) != "L0":
            raise ValueError("玩家必须从中央房间 L0 开始")
        for position in state["target_positions"].values():
            if self.map.cell_rooms.get(position) in (None, "L0"):
                raise ValueError("目的地必须位于外围房间")
        for item, position in state["item_positions"].items():
            progress = state["progress"][item]
            if progress not in (0, 1, 2):
                raise ValueError("物品进度必须为 0、1 或 2")
            if progress == 1:
                if position is not None:
                    raise ValueError("背包中物品的地图位置必须为 None")
            elif self.map.cell_rooms.get(position) in (None, "L0"):
                raise ValueError("地面物品必须位于外围房间")
            if progress == 2 and position != state["target_positions"][matches[item]]:
                raise ValueError("送达物品必须位于匹配目的地")
        self.problem = problem
        self.state = deepcopy(state)
        self.history = []
        self.total_reward = 0.0
        self.total_cost = 0.0
        return deepcopy(self.state)

    def step(self, action: Action):
        """执行一次移动或指定物品的取送，返回独立状态、收益、结束标志与记录。

        每次成功取件或送件奖励 1 分，再扣本步成本；移动只扣成本。
        所有合法动作按动作前负载计费，非法动作在提交状态与计费前抛出异常。
        """
        if self.terminated:
            raise ValueError("任务已经结束")
        state, position = self.state, self.player_pos
        next_state = deepcopy(state)
        if action.kind in ("UP", "DOWN", "LEFT", "RIGHT"):
            next_state["player_pos"] = self.map.move(position, action.kind)
        elif action.kind == "PICKUP":
            item = action.item
            if state["progress"][item] != 0 or state["item_positions"][item] != position:
                raise ValueError(f"当前位置无法取件：{item}")
            next_state["progress"][item] = 1
            next_state["item_positions"][item] = None
        elif action.kind == "DELIVER":
            item = action.item
            destination = self.problem.matches[item]
            if state["progress"][item] != 1 or state["target_positions"][destination] != position:
                raise ValueError(f"当前位置无法送件：{item}")
            next_state["progress"][item] = 2
            next_state["item_positions"][item] = state["target_positions"][destination]
        else:
            raise ValueError(f"未知动作：{action.kind!r}")

        # 取件尚未增加负载、送件尚未减少负载，因此两种交互也读取动作前盘面。
        load = sum(progress == 1 for progress in state["progress"].values())
        cost = self.step_cost + self.item_cost * load
        reward = float(action.kind in ("PICKUP", "DELIVER")) - cost
        terminated = all(next_state["progress"][item] == progress for item, progress in self.problem.goal.items())
        record = StepRecord(
            index=len(self.history),
            state=deepcopy(state),
            action=action,
            next_state=deepcopy(next_state),
            cost=cost,
            reward=reward,
            terminated=terminated,
        )
        self.state = next_state
        self.history.append(record)
        self.total_cost += cost
        self.total_reward += reward
        return deepcopy(self.state), reward, terminated, {"record": deepcopy(record)}

    def save(self, directory):
        """保存地图、问题及真实逐步日志三份 JSON；不重新执行动作。"""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        payloads = {
            "grid_layout.json": self.map.layout,
            "problem.json": self.problem.to_dict(),
            "trace.json": {
                "matches": self.problem.matches,
                "initial_state": self.problem.initial_state,
                "goal": self.problem.goal,
                "parameters": {"step_cost": self.step_cost, "item_cost": self.item_cost},
                "total_reward": self.total_reward,
                "total_cost": self.total_cost,
                "terminated": self.terminated,
                "steps": [asdict(record) for record in self.history],
            },
        }
        for filename, payload in payloads.items():
            (directory / filename).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

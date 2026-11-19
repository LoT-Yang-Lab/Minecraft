"""配送任务的规则、初始状态和固定操作。

状态直接保存玩家位置、物品地图位置、目的地位置和物品进度；背包内物品的位置为 None。
地图负责空间信息，Domain 保存跨 trial 不变的配对与动作规则，
Problem 只保存一份初态及目标，不依赖地图。
"""

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path


State = dict


@dataclass(frozen=True)
class Operation:
    """固定动作名称及其参数，不保存模型或执行上下文。

    名称只使用 Navigate、Collect、Deliver；格子参数使用 cN 字符串。
    参数合法性由环境入口检查，动作前提由 Domain 判断。
    """

    name: str
    args: tuple[str, ...]

    def __str__(self) -> str:
        return f"{self.name}({','.join(self.args)})"

    __repr__ = __str__


class Domain:
    """配送的三种固定规则，以及跨 trial 不变的物品与目的地配对。"""

    name = "delivery"

    def __init__(self, matches: dict[str, str] | None = None):
        self.matches = {"a": "goala", "b": "goalb", "c": "goalc"} if matches is None else matches.copy()

    def applicable(self, state: State, operation: Operation) -> bool:
        """直接检查当前位置和物品进度是否满足动作前提。"""
        player_pos = state["player_pos"]
        if operation.name == "Navigate":
            source, _ = operation.args
            return source == f"c{player_pos}"
        if operation.name == "Collect":
            item, cell = operation.args
            progress = state["progress"][item]
            item_pos = state["item_positions"][item]
            return progress == 0 and item_pos == player_pos and cell == f"c{player_pos}"
        if operation.name == "Deliver":
            item, destination, cell = operation.args
            progress = state["progress"][item]
            matched_destination = self.matches[item]
            target_pos = state["target_positions"][destination]
            return (
                progress == 1
                and matched_destination == destination
                and target_pos == player_pos
                and cell == f"c{player_pos}"
            )
        raise ValueError(f"未知操作：{operation.name!r}")

    def apply(self, state: State, operation: Operation) -> State:
        """完整操作结束时应用一次效果，返回独立新状态，不执行或计费物理动作。

        前提已在环境 start 时检查；导航完成时传入的是实际到达后的盘面，
        因此不再用原始起点重新检查前提，也不处理导航途中每一步的移动。
        """
        successor = deepcopy(state)
        if operation.name == "Navigate":
            _, target = operation.args
            successor["player_pos"] = int(target[1:])
        elif operation.name == "Collect":
            item, _ = operation.args
            successor["progress"][item] = 1
            # 物品移入背包，从地图消失；携带身份直接由 progress=1 表示。
            successor["item_positions"][item] = None
        elif operation.name == "Deliver":
            item, destination, _ = operation.args
            successor["progress"][item] = 2
            successor["item_positions"][item] = successor["target_positions"][destination]
        else:
            raise ValueError(f"未知操作：{operation.name!r}")
        return successor

    def is_goal(self, state: State, goal: dict[str, int]) -> bool:
        """目标中的每件物品都必须处于指定进度；空目标自然成立。"""
        return all(state["progress"][item] == progress for item, progress in goal.items())


class Problem:
    """一份独立的问题初态与目标，不保存地图、配对或运行中的状态。"""

    def __init__(
        self,
        initial_state: State,
        goal: dict[str, int] | None = None,
        name: str = "delivery-task",
    ):
        self.name = name
        self.initial_state = deepcopy(initial_state)
        self.goal = {item: 2 for item in self.initial_state["progress"]} if goal is None else deepcopy(goal)

    @classmethod
    def from_file(cls, path: str | Path) -> "Problem":
        """读取包含一份初态和可选目标的问题 JSON。"""
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict:
        """返回独立的可序列化配置，修改导出结果不会影响问题。"""
        return deepcopy({"name": self.name, "initial_state": self.initial_state, "goal": self.goal})

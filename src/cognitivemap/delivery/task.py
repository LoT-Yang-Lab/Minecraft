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
    例如Navigate("c40", "c19")绑定起点和终点，Collect("a", "c19")绑定物品和格子。
    frozen只防止重新给name/args赋值，操作本身不保存执行进度或物理路线。
    """

    name: str
    args: tuple[str, ...]

    def __str__(self) -> str:
        """把操作显示为Navigate(c40,c19)形式，便于终端输出和人工核对。"""
        return f"{self.name}({','.join(self.args)})"

    __repr__ = __str__


class Domain:
    """配送的三种固定规则，以及跨trial不变的物品与目的地配对。

    只表达合法前提和完成后的状态效果；不搜索路径、不计算步数或reward。
    参数中的cN是格子名，具体格子是否属于地图由环境入口检查。
    """

    name = "delivery"

    def __init__(self, matches: dict[str, str] | None = None):
        """保存物品→目的地配对，例如a→goala；复制输入，避免被外部字典改写。"""
        self.matches = {"a": "goala", "b": "goalb", "c": "goalc"} if matches is None else matches.copy()

    def applicable(self, state: State, operation: Operation) -> bool:
        """检查一次给定逻辑操作是否可在state启动，不改变state。

        Navigate要求声明起点等于玩家当前位置；Collect要求未取件且人在物品格；
        Deliver要求正在携带、目的地匹配且人在目的地格。导航终点的空间合法性
        由DeliveryEnv.start检查，物理移动可行性由RoomMap检查。
        """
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
        返回状态是deepcopy，输入盘面保持不变。进度0/1/2分别表示未取件、背包中、
        已送达；已送达物品位置记在目的地，背包内物品位置为None。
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
        """目标中指定的每件物品都须达到要求进度；允许goal只包含部分物品。

        默认Problem要求三件都为2；空goal按all的语义成立。不要求玩家回到起点。
        """
        return all(state["progress"][item] == progress for item, progress in goal.items())


class Problem:
    """一份独立的问题初态与目标，不保存地图、配对或运行中的状态。

    initial_state给出player_pos、item_positions、target_positions、progress；
    goal给出结束所需的物品进度。固定地图另交给RoomMap，具体取送规则另交给Domain。
    """

    def __init__(
        self,
        initial_state: State,
        goal: dict[str, int] | None = None,
        name: str = "delivery-task",
    ):
        """复制初态和目标；省略goal时要求初态列出的每件物品最终都送达。"""
        self.name = name
        self.initial_state = deepcopy(initial_state)
        self.goal = {item: 2 for item in self.initial_state["progress"]} if goal is None else deepcopy(goal)

    @classmethod
    def from_file(cls, path: str | Path) -> "Problem":
        """读取问题JSON，并把name、initial_state、可选goal交给构造方法。

        文件不需要包含地图或Domain规则，环境装配时再检查它们是否相互一致。
        """
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict:
        """返回name、initial_state、goal组成的独立字典，用于JSON保存或重建。

        返回值中的嵌套字典也是副本，修改导出结果不会改变本Problem的初态。
        """
        return deepcopy({"name": self.name, "initial_state": self.initial_state, "goal": self.goal})

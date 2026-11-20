"""配送环境：组合地图、规则与问题，执行动作并维护完整当前盘面。

RoomMap 描述固定空间；Domain 描述取送规则；Problem 保存初态与完成条件。
state 直接包含玩家位置、物品地图位置、目的地位置和进度，背包内物品没有地图位置。
导航与区域调用的执行上下文独立保存，避免和盘面状态混淆。

最小调用流程：env.start(Operation(...)) 绑定一个逻辑操作，随后反复调用
env.step(Action...) 执行它需要的物理步。导航最后一步或交互完成时，环境调用
一次 Domain.apply 应用逻辑效果，再清空当前操作；中间移动不会反复应用逻辑效果。
"""

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from .map import Action, RoomMap
from .task import Domain, Operation, Problem, State


@dataclass(frozen=True)
class StepRecord:
    """一个物理步的独立快照；后续动作和reset不会改写已经保存的盘面。

    index从0开始；position/next_position是全局格子编号，state/next_state是动作前后
    的完整盘面。operation是start绑定的逻辑操作，导航途中多步共享同一操作描述。
    load是动作前背包件数；cost和reward是本物理步的费用与真实收益。
    region标记当前区域程序，movement_region标记实际移动范围：接近阶段可分别为R1/all。
    operation_completed指本次逻辑操作结束，terminated指整局问题目标成立，两者分别记录。
    """

    index: int
    position: int
    action: Action
    next_position: int
    state: State
    operation: Operation
    next_state: State
    load: int
    cost: float
    reward: float
    region: str
    movement_region: str
    operation_completed: bool
    terminated: bool


class DeliveryEnv:
    """直接持有地图、规则和问题，start启动操作，step执行一个物理动作。

    环境执行外部给定的操作与动作，不决定先取哪件物品、进入哪个区域或朝哪个方向走。
    state保存player_pos、item_positions、target_positions、progress；地图固定拓扑
    只保存在map中。history保留实际发生的每一步，是经验认知地图的原始数据来源。
    """

    def __init__(self, room_map: RoomMap, domain: Domain, problem: Problem, step_cost=0.1, item_cost=0.0):
        """组合地图、规则和问题，检查初态，然后复制初态作为当前运行盘面。

        step_cost对每个物理步计费；item_cost按动作前携带件数另计负载费用。
        配对身份以domain.matches为准，具体位置和初始进度来自problem。
        """
        self.map = room_map
        self.domain = domain
        self.problem = problem
        self.step_cost = step_cost
        self.item_cost = item_cost

        # Problem 不依赖地图。装配成环境时，才检查初态是否符合实际空间和配送规则。
        state = problem.initial_state
        if set(state["item_positions"]) != set(domain.matches) or set(state["progress"]) != set(domain.matches):
            raise ValueError("初态必须给出每件物品的位置和进度")
        if set(state["target_positions"]) != set(domain.matches.values()):
            raise ValueError("初态必须给出每个匹配目的地的位置")
        if room_map.cell_rooms.get(state["player_pos"]) != "L0":
            raise ValueError("玩家必须从中央房间 L0 开始")
        for position in state["target_positions"].values():
            if room_map.cell_rooms.get(position) in (None, "L0"):
                raise ValueError("目的地必须位于外围房间")
        for item, position in state["item_positions"].items():
            progress = state["progress"][item]
            if progress not in (0, 1, 2):
                raise ValueError("物品进度必须为 0、1 或 2")
            if progress == 1:
                if position is not None:
                    raise ValueError("背包中物品的地图位置必须为 None")
            elif room_map.cell_rooms.get(position) in (None, "L0"):
                raise ValueError("地面物品必须位于外围房间")
            if progress == 2 and position != state["target_positions"][domain.matches[item]]:
                raise ValueError("送达物品必须位于匹配目的地")
        self.reset()

    @property
    def player_pos(self):
        """直接读取当前盘面的玩家格子编号，不另存一份可能不同步的位置。"""
        return self.state["player_pos"]

    @property
    def progress(self):
        """用于展示的进度元组；实际进度只保存在 state 中。"""
        return tuple(self.state["progress"][item] for item in sorted(self.domain.matches))

    @property
    def terminated(self):
        """问题goal中的所有进度条件满足即结束；不依靠另一个完成标记缓存。"""
        return self.domain.is_goal(self.state, self.problem.goal)

    @property
    def operation_completed(self):
        """没有正在执行的操作即为True，包括尚未start及刚完成操作两种情形。"""
        return self.operation is None

    @property
    def movement_region(self):
        """返回本步实际动作域：全图all，或已进入的绑定区域。

        region记录外部选择的区域程序，接近该区域时可仍用全图移动；当前位置
        进入区域后只允许落在该区域内。房间/单次操作结束不解除区域，直到end_region。
        """
        if self.region != "all" and self.player_pos in self.map.region_cells[self.region]:
            return self.region
        return "all"

    def reset(self):
        """从问题初态独立复制当前盘面，清空执行上下文、history和累计反馈。

        地图、规则、Problem和成本参数保持原样；返回值也是独立副本。
        因为history对象被替换，使用同一环境继续运行时也需要同步重置Agent。
        """
        self.state = deepcopy(self.problem.initial_state)
        self.operation = None
        self.region = "all"
        self.history = []
        self.total_reward = 0.0
        self.total_cost = 0.0
        return deepcopy(self.state)

    def available_operations(self, name=None):
        """列出当前可启动的逻辑操作，可按name筛选，返回排序后的Operation元组。

        正在执行或任务已结束时返回空元组。Navigate可指向允许范围中的格子，
        包含当前位置；Collect/Deliver要求玩家此刻就在对应格子。
        这里提供候选查询，不启动、不计费；正式执行前仍由start统一检查操作前提。
        """
        if self.terminated or not self.operation_completed:
            return ()
        if name not in (None, "Navigate", "Collect", "Deliver"):
            raise ValueError(f"未知操作：{name!r}")
        state, cell = self.state, f"c{self.player_pos}"
        candidates = []
        if name in (None, "Navigate"):
            positions = range(len(self.map.cells)) if self.region == "all" else self.map.region_cells[self.region]
            candidates.extend(Operation("Navigate", (cell, f"c{position}")) for position in positions)
        for item, destination in self.domain.matches.items():
            if (
                name in (None, "Collect")
                and state["progress"][item] == 0
                and state["item_positions"][item] == self.player_pos
            ):
                candidates.append(Operation("Collect", (item, cell)))
            if (
                name in (None, "Deliver")
                and state["progress"][item] == 1
                and state["target_positions"][destination] == self.player_pos
            ):
                candidates.append(Operation("Deliver", (item, destination, cell)))
        return tuple(sorted(candidates, key=lambda op: (op.name, op.args)))

    def begin_region(self, region):
        """绑定一个区域调用，不改变盘面、不产生物理步或费用。

        必须先完成当前操作且没有另一个区域绑定。绑定后导航终点限在该区域，
        但从区域外接近时仍允许使用全图；实际活动域由movement_region按位置决定。
        """
        if self.terminated:
            raise ValueError("任务已经结束")
        if not self.operation_completed or self.region != "all":
            raise ValueError("先完成当前操作与区域调用")
        if region not in self.map.region_cells:
            raise ValueError(f"未知区域：{region}")
        self.region = region

    def end_region(self):
        """当前操作完成后显式释放区域限制；无物理步、无费用、无Q更新。

        环境不自行判断“区域有无工作”，该程序结束条件由LocationAgent维护。
        """
        if not self.operation_completed:
            raise ValueError("当前操作尚未完成")
        self.region = "all"

    def start(self, operation: Operation):
        """检查一次参数和前提，绑定逻辑操作；返回该操作是否已经完成。

        普通操作保存到self.operation并返回False，随后由step推进。
        同格Navigate无需物理移动，立即应用一次逻辑效果并返回True，不写物理步日志。
        start不负责选方向，也不会替调用者自动完成Collect/Deliver交互。
        """
        if self.terminated:
            raise ValueError("任务已经结束")
        if not self.operation_completed:
            raise ValueError("当前操作尚未完成")
        if operation.name == "Navigate":
            source, target = operation.args
            cells = (source, target)
        elif operation.name == "Collect":
            _, cell = operation.args
            cells = (cell,)
        elif operation.name == "Deliver":
            _, _, cell = operation.args
            cells = (cell,)
        else:
            raise ValueError(f"未知操作：{operation.name!r}")
        for cell in cells:
            # 地图负责“格子是否存在”，Domain负责“当前逻辑状态是否允许该操作”。
            position = int(cell[1:])
            if cell != f"c{position}" or position not in self.map.cell_rooms:
                raise ValueError(f"未知格子：{cell!r}")
        if not self.domain.applicable(self.state, operation):
            raise ValueError(f"操作前置条件不满足：{operation}")
        if operation.name == "Navigate":
            if self.region != "all" and int(target[1:]) not in self.map.region_cells[self.region]:
                raise ValueError("导航目标不在当前区域调用的范围内")
            if source == target:
                # 已在终点，立即完成一次逻辑操作，不产生物理步或费用。
                self.state = self.domain.apply(self.state, operation)
                return True
        self.operation = operation
        return False

    def step(self, action):
        """集中完成一次真实转移、奖励计算、结束判断和轨迹记录。

        返回 (state, reward, terminated, info)。返回值和记录均是独立盘面快照，
        修改观察结果不会改变环境；非法调用在提交状态和计费之前抛错。
        info包含本操作完成标志和本步StepRecord；导航到达只结束Navigate，
        调用者还需另行start对应取送操作，并用INTERACT完成那一步。
        """
        if self.terminated:
            raise ValueError("任务已经结束")
        if self.operation_completed:
            raise ValueError("先使用 start 启动一个操作")
        operation, state, position = self.operation, self.state, self.player_pos
        action = Action(action)
        movement_region = self.movement_region
        # 交互这一拍按动作前负载计费，取件尚未加重、交付尚未减重。
        load = sum(progress == 1 for progress in state["progress"].values())
        cost = self.step_cost + self.item_cost * load
        if operation.name == "Navigate":
            next_position = self.map.move(position, action, movement_region)
            # 物理层逐步维护真实盘面；中间移动不生成新的 Navigate，也不调用 Domain。
            next_state = deepcopy(state)
            next_state["player_pos"] = next_position
            completed = next_position == int(operation.args[1][1:])
        else:
            if action != Action.INTERACT:
                raise ValueError("Collect 和 Deliver 必须执行 INTERACT")
            next_position = position
            next_state = state
            completed = True
        if completed:
            # 完成最后一个物理动作后，对 start 绑定的原始操作只应用一次逻辑效果。
            # 导航此时已经到达终点；应用效果不会再移动一步或重复计费。
            next_state = self.domain.apply(next_state, operation)
        # 每次成功Collect/Deliver给1分；所有物理步都扣成本，导航到达不另发奖金。
        # SR导航器的arrival_reward属于内部动作评分，不参与这里的真实reward。
        reward = float(operation.name in ("Collect", "Deliver")) - cost
        terminated = self.domain.is_goal(next_state, self.problem.goal)
        # 在更新self.state之前保存前后副本，避免之后的取送或reset改写历史。
        record = StepRecord(
            len(self.history),
            position,
            action,
            next_position,
            deepcopy(state),
            operation,
            deepcopy(next_state),
            load,
            cost,
            reward,
            self.region,
            movement_region,
            completed,
            terminated,
        )
        self.state = next_state
        self.history.append(record)
        self.total_reward += reward
        self.total_cost += cost
        if completed:
            # 解除的是本次逻辑操作；区域绑定仍保留，交给区域程序显式释放。
            self.operation = None
        return deepcopy(self.state), reward, terminated, {"operation_completed": completed, "record": deepcopy(record)}

    def save(self, directory):
        """创建目录并保存三份JSON，全部来自当前环境，不重新执行动作。

        grid_layout.json保存空间定义；problem.json保存原始问题；trace.json保存
        配对、初态、目标、成本参数、累计反馈及每个物理步的完整快照。
        固定的格子归属由地图重建，不作为每一步重复维护的逻辑事实集合。
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        payloads = {
            "grid_layout.json": self.map.layout,
            "problem.json": self.problem.to_dict(),
            "trace.json": {
                "domain": {"name": self.domain.name, "matches": self.domain.matches},
                "initial_state": self.problem.initial_state,
                "goal": self.problem.goal,
                "parameters": {"step_cost": self.step_cost, "item_cost": self.item_cost},
                "total_reward": self.total_reward,
                "total_cost": self.total_cost,
                "terminated": self.terminated,
                "steps": [
                    {
                        "index": r.index,
                        "position": r.position,
                        "action": r.action.name,
                        "next_position": r.next_position,
                        "state": r.state,
                        "operation": {"name": r.operation.name, "args": r.operation.args},
                        "next_state": r.next_state,
                        "load": r.load,
                        "cost": r.cost,
                        "reward": r.reward,
                        "region": r.region,
                        "movement_region": r.movement_region,
                        "operation_completed": r.operation_completed,
                        "terminated": r.terminated,
                    }
                    for r in self.history
                ],
            },
        }
        for filename, payload in payloads.items():
            (directory / filename).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

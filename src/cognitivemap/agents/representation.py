"""Agent 的内部表征：显式 PDDL 事实、三个动作模板与空间 MDP 的 SR 读出。

Domain 只检查或预测符号状态；SpatialMDP 只预测导航与成本。
两者均不执行环境动作，不写入真实盘面，也不产生真实 reward。
"""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from ..environment import RoomMap, State

DIRECTIONS = ("UP", "DOWN", "LEFT", "RIGHT")


@dataclass(frozen=True)
class ActionSchema:
    """未绑定的动作规则：参数、前提、增加事实与删除事实。

    元组首项是谓词名，后续项是常量或以 ? 开头的变量。这里只使用当前任务
    所需的正前提与增加/删除效果，不引入通用 PDDL 解析器或变量求解器。
    """

    name: str
    parameters: tuple[str, ...]
    preconditions: frozenset[tuple[str, ...]]
    add_effects: frozenset[tuple[str, ...]]
    delete_effects: frozenset[tuple[str, ...]]

    def ground(self, *args, **constants):
        """用常量替换全部变量；补充常量由任务知识确定，不进行搜索。

        例如 Deliver 的 destination 由 Domain 根据物品配对提供，因此公共调用
        仍为 Deliver(item, cell)，绑定后的所有条件和效果中都不再含变量。
        """
        bindings = dict(zip(self.parameters, args, strict=True))
        bindings.update({f"?{name}": value for name, value in constants.items()})

        def substitute(facts):
            return frozenset(tuple(bindings[term] if term.startswith("?") else term for term in fact) for fact in facts)

        return GroundAction(
            self.name,
            args,
            substitute(self.preconditions),
            substitute(self.add_effects),
            substitute(self.delete_effects),
        )


@dataclass(frozen=True)
class GroundAction:
    """完成参数绑定的符号动作，保存同一次绑定得到的前提与效果。

    Navigate 参数为 (c起点,c终点)；Pickup/Deliver 为 (物品,c交互格)。
    通过 Domain.ground 创建；执行器检查这里的前提，理论推演读取这里的效果。
    """

    name: str
    args: tuple[str, ...]
    preconditions: frozenset[tuple[str, ...]]
    add_effects: frozenset[tuple[str, ...]]
    delete_effects: frozenset[tuple[str, ...]]

    def __str__(self):
        """按名称及绑定参数显示，供程序日志和人工检查使用。"""
        return f"{self.name}({','.join(self.args)})"

    __repr__ = __str__


class Domain:
    """保存三个动作模板与固定事实，按同一套规则检查条件及推演效果。"""

    def __init__(self, matches, room_map: RoomMap | None = None):
        """复制配对与可选地图归属；不保存环境或可变的真实状态引用。

        独立讨论取送逻辑时可省略地图；Representation 会提供地图，使 In 事实
        包含格子到房间、房间到区域，以及格子到区域的传递闭包。
        """
        self.matches = dict(matches)
        static = {("Matched", item, destination) for item, destination in self.matches.items()}
        if room_map is not None:
            static.update(("In", f"c{cell}", room) for cell, room in room_map.cell_rooms.items())
            static.update(("In", room, region) for room, region in room_map.room_regions.items())
            static.update(
                ("In", f"c{cell}", region) for region, cells in room_map.region_cells.items() for cell in cells
            )
        self._static_facts = frozenset(static)

        # 三个模板是前提和效果的唯一来源；不再为每种动作分别手写检查/更新分支。
        self.schemas = {
            "Navigate": ActionSchema(
                "Navigate",
                ("?from", "?to"),
                frozenset({("At", "agent", "?from")}),
                frozenset({("At", "agent", "?to")}),
                frozenset({("At", "agent", "?from")}),
            ),
            "Pickup": ActionSchema(
                "Pickup",
                ("?item", "?cell"),
                frozenset({("Uncollected", "?item"), ("At", "agent", "?cell"), ("At", "?item", "?cell")}),
                frozenset({("Carrying", "?item")}),
                frozenset({("Uncollected", "?item"), ("At", "?item", "?cell")}),
            ),
            "Deliver": ActionSchema(
                "Deliver",
                ("?item", "?cell"),
                frozenset(
                    {
                        ("Carrying", "?item"),
                        ("Matched", "?item", "?destination"),
                        ("At", "agent", "?cell"),
                        ("At", "?destination", "?cell"),
                    }
                ),
                frozenset({("Delivered", "?item"), ("At", "?item", "?cell")}),
                frozenset({("Carrying", "?item")}),
            ),
        }

    def ground(self, name, *args):
        """绑定基础动作；Deliver 的目的地是已知配对的确定值，不是待选参数。

        Navigate 的区域和负载仍属于调用上下文：Agent 筛选区域内目标，空间
        模型执行相应范围的导航。它们不增加为符号动作的位置参数或新谓词。
        """
        constants = {"destination": self.matches[args[0]]} if name == "Deliver" else {}
        return self.schemas[name].ground(*args, **constants)

    def facts(self, state: State):
        """从当前盘面生成不可变符号视图；不保存第二份可变状态。

        背包物品没有地图位置；每件物品恰有一个进度事实。At 也包含固定目标
        的位置，Matched 与 In 等固定事实始终保留，未出现的事实视为假。
        """
        facts = set(self._static_facts)
        facts.add(("At", "agent", f"c{state['player_pos']}"))
        for target, position in state["target_positions"].items():
            facts.add(("At", target, f"c{position}"))
        stages = ("Uncollected", "Carrying", "Delivered")
        for item, progress in state["progress"].items():
            facts.add((stages[progress], item))
            if progress != 1:
                facts.add(("At", item, f"c{state['item_positions'][item]}"))
        return frozenset(facts)

    def is_applicable(self, state: State, action: GroundAction):
        """按绑定动作的前提检查当前事实；执行器只在动作开始时调用一次。"""
        return action.preconditions <= self.facts(state)

    def result(self, state: State, action: GroundAction):
        """以 (facts − delete) ∪ add 推演，再还原独立盘面供理论分析使用。

        调用方负责动作开始时的前提检查，这里不重复检查。增加效果在删除后
        生效，因此原地 Navigate 仍保留玩家位置。此方法不执行任何环境动作，
        不计算真实奖励，也不会在每个物理步之后自动调用。
        """
        successor = (self.facts(state) - action.delete_effects) | action.add_effects
        positions = {fact[1]: int(fact[2][1:]) for fact in successor if fact[0] == "At"}
        result = deepcopy(state)
        result["player_pos"] = positions["agent"]
        result["target_positions"] = {target: positions[target] for target in state["target_positions"]}
        stages = ("Uncollected", "Carrying", "Delivered")
        for item in state["progress"]:
            result["progress"][item] = next(value for value, stage in enumerate(stages) if (stage, item) in successor)
            result["item_positions"][item] = positions.get(item)
        return result

    def candidate_interactions(self, state):
        """按进度枚举下一次取送的绑定动作，顺序按物品名称排列。

        候选允许位于远处，需要先导航到交互格再检查 is_applicable；这里不定义
        CollectItem、Package 等高层程序，也不按成本或价值筛选动作。
        """
        result = []
        for item, destination in sorted(self.matches.items()):
            progress = state["progress"][item]
            if progress == 0:
                name, target = "Pickup", state["item_positions"][item]
            elif progress == 1:
                name, target = "Deliver", state["target_positions"][destination]
            else:
                continue
            result.append(self.ground(name, item, f"c{target}"))
        return result

    def is_goal(self, state, goal):
        """Agent 根据已知目标判断预测状态是否完成；不替环境设置终止状态。"""
        facts = self.facts(state)
        stages = ("Uncollected", "Carrying", "Delivered")
        return all((stages[value], item) in facts for item, value in goal.items())


class SpatialMDP:
    """共享全图与区域 SR，按目标读出动作价值并评估实际导航策略。

    参考策略是“在合法方向中均匀随机移动”，T 的行、列对应当前格子和下一格子，
    M = (I - gamma*T)^(-1) 为这一参考策略的后继表示。执行时从 M 读取首次到达
    目标的折扣值，再选择分数最高的方向；实际执行策略与参考随机游走分别计算。
    """

    def __init__(self, room_map: RoomMap, gamma=0.9, arrival_reward=1.0, *, fixed_ties=False):
        """按固定地图构造全图 T、M；区域矩阵和目标步数在首次查询时缓存。"""
        if not 0 < gamma < 1:
            raise ValueError("gamma 必须在 0 与 1 之间")
        if not arrival_reward > 0:
            raise ValueError("到达奖励必须大于 0")
        self.map = room_map
        self._fixed_ties = fixed_ties
        self.gamma = gamma
        self.arrival_reward = arrival_reward

        size = len(room_map.cells)
        self.transition_matrix = np.zeros((size, size), dtype=np.float64)
        for position in range(size):
            actions = room_map.actions(position)
            for action in actions:
                landing = room_map.move(position, action)
                # 参考策略均匀选择方向；不同方向落在同格时累加概率。
                self.transition_matrix[position, landing] += 1.0 / len(actions)
        # 解线性方程得到逆矩阵的作用；不需要对每个目标重新构造参考策略。
        self.sr_matrix = np.linalg.solve(np.eye(size) - gamma * self.transition_matrix, np.eye(size))
        # 区域参考策略只在本区域格子上定义；需要时再构造并跨任务复用。
        self._regional_matrices = {}
        self._regional_indices = {}
        self._expected_steps_cache = {}

    @property
    def fixed_ties(self):
        """静态筛选固定并列顺序；同一 MDP 始终使用相同策略以保证成本缓存有效。"""
        return self._fixed_ties

    def _actions(self, position, region):
        """在物理合法方向上施加程序的区域约束，不修改地图本身的通路。"""
        cells = self.map.region_cells[region]
        return tuple(a for a in self.map.actions(position) if self.map.move(position, a) in cells)

    def reference_matrices(self, region="all"):
        """返回 (T, M)；全图使用全局格子编号，区域使用区域内的局部编号。

        例如每个区域有27格，则区域矩阵为27×27，行列顺序与 region_cells 一致。
        _regional_indices 把全局格子编号映射到这个局部行列位置。
        """
        if region == "all":
            return self.transition_matrix, self.sr_matrix
        if region not in self._regional_matrices:
            cells = self.map.region_cells[region]
            indices = {cell: index for index, cell in enumerate(cells)}
            transition = np.zeros((len(cells), len(cells)), dtype=np.float64)
            for position in cells:
                actions = self._actions(position, region)
                for action in actions:
                    landing = self.map.move(position, action)
                    transition[indices[position], indices[landing]] += 1.0 / len(actions)
            identity = np.eye(len(cells))
            sr = np.linalg.solve(identity - self.gamma * transition, identity)
            self._regional_matrices[region] = transition, sr
            self._regional_indices[region] = indices
        return self._regional_matrices[region]

    def _first_arrival(self, position, target, region):
        """返回合法方向及各方向落点的首次到达读出 h，两数组按位置一一对应。

        h(z', g) = M[z', g] / M[g, g]，用目标对角项消除目标处重复访问的贡献。
        从落点直接到达目标时 h=1。绑定区域但尚在区域外时使用全图 SR；
        一旦进入区域，使用区域 SR 和只允许落在该区域内的动作。
        """
        if region != "all" and position in self.map.region_cells[region]:
            _, sr = self.reference_matrices(region)
            indices = self._regional_indices[region]
            actions = np.array([DIRECTIONS.index(a) for a in self._actions(position, region)], dtype=int)
            landings = [indices[self.map.move(position, DIRECTIONS[action])] for action in actions]
            target_index = indices[target]
            h = sr[landings, target_index] / sr[target_index, target_index]
        else:
            actions = np.array([DIRECTIONS.index(a) for a in self.map.actions(position)], dtype=int)
            landings = [self.map.move(position, DIRECTIONS[action]) for action in actions]
            h = self.sr_matrix[landings, target] / self.sr_matrix[target, target]
        return actions, h

    def action_values(self, position, target, step_cost=0.1, item_cost=0.0, load=0, region="all"):
        """返回长度4的导航动作分数，顺序为 UP、DOWN、LEFT、RIGHT。

        每步移动成本 c = step_cost + item_cost*load；h 衡量落点到目标的折扣可达性。
        分数由内部到达读出奖励减去折扣移动成本组成，非法方向保持负无穷。
        此接口供查询和解释 Q 值；实际方向选择直接比较 h，避免共同成本项
        引起的数值抵消。内部到达奖励不写入环境的真实收益。
        """
        values = np.full(4, -np.inf, dtype=np.float64)
        cost = step_cost + item_cost * load
        actions, h = self._first_arrival(position, target, region)
        values[actions] = self.arrival_reward * h - cost * (1 - self.gamma * h) / (1 - self.gamma)
        return values

    def action_probabilities(self, position, target, region="all"):
        """返回四方向的实际选择概率。并列时默认均分，静态筛选取方向表中的首项。

        到达目标时返回全零数组，调用者应转入交互阶段，而不是继续抽样移动。
        在正到达奖励、非负成本下，最大 Q 与最大 h 的方向相同，因此不接收
        成本或负载参数。只有最大值方向能被选中。
        """
        probabilities = np.zeros(4, dtype=np.float64)
        if position == target:
            return probabilities
        actions, h = self._first_arrival(position, target, region)
        # q = [r_* + cost*gamma/(1-gamma)]*h - cost/(1-gamma)，系数为正。
        # 在 h 的相对尺度上找最大项，避免共同成本偏置淹没远目标的微小差异。
        best = np.isclose(h, h.max(), rtol=1e-12, atol=0)
        if self.fixed_ties:
            # 方向编号与 DIRECTIONS 顺序一致，区域和全图使用相同的并列规则。
            probabilities[actions[best].min()] = 1.0
        else:
            probabilities[actions[best]] = 1.0 / np.count_nonzero(best)
        return probabilities

    def expected_steps(self, target, region="all"):
        """返回从每个全局格子到 target 的实际策略期望移动步数数组。

        先用 action_probabilities 组装真实执行策略的转移矩阵，再以目标为终点
        解 t(z)=1+sum(P(z,z')*t(z'))，并令 t(target)=0。并列方向的随机性也计入
        期望；包含区域外接近及入域后的切换。结果不含末尾取送交互的那一步。
        同一目标和范围的步数与成本、负载无关，缓存可在不同成本设置下复用。
        """
        key = (target, region)
        if key not in self._expected_steps_cache:
            size = len(self.map.cells)
            transient = np.arange(size) != target
            policy_matrix = np.zeros((size, size), dtype=np.float64)
            for position in np.flatnonzero(transient):
                probabilities = self.action_probabilities(position, target, region=region)
                for action in self.map.actions(position):
                    landing = self.map.move(position, action)
                    policy_matrix[position, landing] += probabilities[DIRECTIONS.index(action)]

            # 目标为吸收终点；其余格满足 t(z) = 1 + Σ π(a|z)t(z')。
            steps = np.zeros(size, dtype=np.float64)
            # 删除终点行列后只剩尚未到达目标的状态，解 (I-P_remaining)*t=1。
            remaining = policy_matrix[np.ix_(transient, transient)]
            steps[transient] = np.linalg.solve(np.eye(size - 1) - remaining, np.ones(size - 1))
            steps.flags.writeable = False
            self._expected_steps_cache[key] = steps
        return self._expected_steps_cache[key]

    def expected_cost(self, position, target, step_cost=0.1, item_cost=0.0, load=0, region="all", interaction_steps=0):
        """预测实际 SR 策略从 position 到 target 的未折扣执行成本。

        导航期间负载不变，每步成本为 step_cost + item_cost*load。调用方可用
        interaction_steps 加上到达后的物理交互步；Basic 的宏边传入 1，并按
        交互前负载计费。本方法不加入取送奖励或导航内部到达奖励，也不把
        折扣的动作价值当成规划成本。区域限制与 expected_steps 完全一致。
        """
        movement = self.expected_steps(target, region=region)[position]
        return float((step_cost + item_cost * load) * (movement + interaction_steps))


class Representation:
    """Agent 共同拥有的 PDDL 与空间 MDP 表征，不保存决策或执行过程。

    domain 解释三个基础动作的逻辑前提和预测效果；mdp 保存已知空间转移、
    SR 与导航价值读出。problem 提供本局已知初态、配对和目标，实际当前状态
    由调用者传入查询，不在这里维护另一份环境盘面。
    """

    def __init__(self, room_map: RoomMap, gamma=0.9, arrival_reward=1.0, *, fixed_ties=False):
        """建立可跨任务复用的空间知识；首次 reset 时再绑定具体任务事实。"""
        self.problem = None
        self.domain = None
        self.mdp = SpatialMDP(room_map, gamma, arrival_reward, fixed_ties=fixed_ties)

    def set_problem(self, problem):
        """绑定本局任务与独立配对副本，保留原有 MDP、SR 和空间查询缓存。

        这一步只更新已知任务事实，不清空 Agent 日志、不改变学习参数，
        也不执行、预测任何动作。执行上下文由 Agent 自己重置。
        """
        self.problem = problem
        self.domain = Domain(problem.matches, self.mdp.map)

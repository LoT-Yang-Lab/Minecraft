"""Agent 的内部表征：三个基础 action schema，以及空间 MDP 的 SR 读出。

Domain 只检查或预测符号状态；SpatialMDP 只预测导航与成本。
两者均不执行环境动作，不写入真实盘面，也不产生真实 reward。
"""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from ...environment import RoomMap, State

DIRECTIONS = ("UP", "DOWN", "LEFT", "RIGHT")


@dataclass(frozen=True)
class ActionSchema:
    """一个绑定后的 action schema；name 为 Navigate、Pickup 或 Deliver。

    Navigate 参数为 (c起点,c终点)；Pickup/Deliver 为 (物品,c交互格)。
    物品的匹配目的地由任务配对查询，不在动作中重复指定。
    """

    name: str
    args: tuple[str, ...]

    def __str__(self):
        """按名称及绑定参数显示，供程序日志和人工检查使用。"""
        return f"{self.name}({','.join(self.args)})"

    __repr__ = __str__


class Domain:
    """Agent 对三种基础 schema 的认识，配对来自当前 Problem 的任务事实。"""

    def __init__(self, matches):
        """复制已知配对，不保存环境或可变的真实状态引用。"""
        self.matches = dict(matches)

    def applicable(self, state: State, action_schema: ActionSchema):
        """检查符号前提；实际物理执行仍由环境独立裁定。"""
        if action_schema.name == "Navigate":
            source, _ = action_schema.args
            return source == f"c{state['player_pos']}"
        item, cell = action_schema.args
        if action_schema.name == "Pickup":
            return (
                state["progress"][item] == 0
                and state["item_positions"][item] == state["player_pos"]
                and cell == f"c{state['player_pos']}"
            )
        if action_schema.name == "Deliver":
            return (
                state["progress"][item] == 1
                and state["target_positions"][self.matches[item]] == state["player_pos"]
                and cell == f"c{state['player_pos']}"
            )
        raise ValueError(f"未知 action schema：{action_schema.name}")

    def predict(self, state: State, action_schema: ActionSchema):
        """在独立副本上预测完整 schema 成功后的效果，只供规划与理论图展开。

        调用方先检查前提。导航预测跳到终点，不代表真实环境能瞬移，
        路上实际动作数、成本由空间模型计算，真实状态只从反馈读取。
        """
        result = deepcopy(state)
        if action_schema.name == "Navigate":
            result["player_pos"] = int(action_schema.args[1][1:])
        elif action_schema.name == "Pickup":
            item, _ = action_schema.args
            result["progress"][item] = 1
            result["item_positions"][item] = None
        elif action_schema.name == "Deliver":
            item, _ = action_schema.args
            result["progress"][item] = 2
            result["item_positions"][item] = result["target_positions"][self.matches[item]]
        else:
            raise ValueError(f"未知 action schema：{action_schema.name}")
        return result

    def targets(self, state):
        """按物品编号列出当前取送工作；允许目标在远处，交互前仍须导航。"""
        result = []
        for item, destination in sorted(self.matches.items()):
            progress = state["progress"][item]
            if progress == 0:
                program, target = "CollectItem", state["item_positions"][item]
            elif progress == 1:
                program, target = "DeliverItem", state["target_positions"][destination]
            else:
                continue
            result.append(dict(program=program, item=item, target=int(target)))
        return result

    def is_goal(self, state, goal):
        """Agent 根据已知目标判断预测状态是否完成；不替环境设置终止状态。"""
        return all(state["progress"][item] == value for item, value in goal.items())


class SpatialMDP:
    """共享全图与区域 SR，按目标读出动作价值并评估实际导航策略。

    参考策略是“在合法方向中均匀随机移动”，T 的行、列对应当前格子和下一格子，
    M = (I - gamma*T)^(-1) 为这一参考策略的后继表示。执行时从 M 读取首次到达
    目标的折扣值，再选择分数最高的方向；实际执行策略与参考随机游走分别计算。
    """

    def __init__(self, room_map: RoomMap, gamma=0.9, arrival_reward=1.0):
        """按固定地图构造全图 T、M；区域矩阵和目标步数在首次查询时缓存。"""
        if not 0 < gamma < 1:
            raise ValueError("gamma 必须在 0 与 1 之间")
        if not arrival_reward > 0:
            raise ValueError("到达奖励必须大于 0")
        self.map = room_map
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
        这里仅评估四方向移动，也不把内部到达奖励写入环境的真实收益。
        """
        values = np.full(4, -np.inf, dtype=np.float64)
        cost = step_cost + item_cost * load
        actions, h = self._first_arrival(position, target, region)
        values[actions] = self.arrival_reward * h - cost * (1 - self.gamma * h) / (1 - self.gamma)
        return values

    def action_probabilities(self, position, target, step_cost=0.1, item_cost=0.0, load=0, region="all"):
        """返回四方向的实际选择概率：最大值并列时均分，其余方向概率为0。

        到达目标时返回全零数组，调用者应转入交互阶段，而不是继续抽样移动。
        这是带并列随机的最大分数选择，不是对四方向做 softmax。
        """
        probabilities = np.zeros(4, dtype=np.float64)
        if position == target:
            return probabilities
        actions, h = self._first_arrival(position, target, region)
        # q = [r_* + cost*gamma/(1-gamma)]*h - cost/(1-gamma)，系数为正。
        # 在 h 的相对尺度上找最大项，避免共同成本偏置淹没远目标的微小差异。
        best = np.isclose(h, h.max(), rtol=1e-12, atol=0)
        probabilities[actions[best]] = 1.0 / np.count_nonzero(best)
        return probabilities

    def expected_steps(self, target, step_cost=0.1, item_cost=0.0, load=0, region="all"):
        """返回从每个全局格子到 target 的实际策略期望移动步数数组。

        先用 action_probabilities 组装真实执行策略的转移矩阵，再以目标为终点
        解 t(z)=1+sum(P(z,z')*t(z'))，并令 t(target)=0。并列方向的随机性也计入
        期望；包含区域外接近及入域后的切换。结果不含末尾取送交互的那一步。
        """
        key = (target, step_cost, item_cost, load, region)
        if key not in self._expected_steps_cache:
            size = len(self.map.cells)
            transient = np.arange(size) != target
            policy_matrix = np.zeros((size, size), dtype=np.float64)
            for position in np.flatnonzero(transient):
                probabilities = self.action_probabilities(position, target, step_cost, item_cost, load, region)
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

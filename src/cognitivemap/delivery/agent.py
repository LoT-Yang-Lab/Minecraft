"""Basic 与物品导向 Agent，以及各 Agent 共用的 SR 导航和策略成本预测。"""

import numpy as np

from .map import Action, RoomMap
from .task import Operation


class SRNavigator:
    """共享全图与区域 SR，按目标读出动作价值并评估实际导航策略。"""

    def __init__(self, room_map: RoomMap, gamma=0.9, arrival_reward=1.0):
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
        self.sr_matrix = np.linalg.solve(np.eye(size) - gamma * self.transition_matrix, np.eye(size))
        # 区域参考策略只在本区域格子上定义；需要时再构造并跨任务复用。
        self._regional_matrices = {}
        self._regional_indices = {}
        self._expected_steps_cache = {}

    def reference_matrices(self, region="all"):
        """返回指定动作域的参考转移矩阵与 SR；区域矩阵按 region_cells 排序。"""
        if region == "all":
            return self.transition_matrix, self.sr_matrix
        if region not in self._regional_matrices:
            cells = self.map.region_cells[region]
            indices = {cell: index for index, cell in enumerate(cells)}
            transition = np.zeros((len(cells), len(cells)), dtype=np.float64)
            for position in cells:
                actions = self.map.actions(position, region)
                for action in actions:
                    landing = self.map.move(position, action, region)
                    transition[indices[position], indices[landing]] += 1.0 / len(actions)
            identity = np.eye(len(cells))
            sr = np.linalg.solve(identity - self.gamma * transition, identity)
            self._regional_matrices[region] = transition, sr
            self._regional_indices[region] = indices
        return self._regional_matrices[region]

    def _first_arrival(self, position, target, region):
        """在当前活动域读取合法方向及首次到达值；区域外仍使用全图。"""
        if region != "all" and position in self.map.region_cells[region]:
            _, sr = self.reference_matrices(region)
            indices = self._regional_indices[region]
            actions = np.array(self.map.actions(position, region), dtype=int)
            landings = [indices[self.map.move(position, action, region)] for action in actions]
            target_index = indices[target]
            h = sr[landings, target_index] / sr[target_index, target_index]
        else:
            actions = np.array(self.map.actions(position), dtype=int)
            landings = [self.map.move(position, action) for action in actions]
            h = self.sr_matrix[landings, target] / self.sr_matrix[target, target]
        return actions, h

    def action_values(self, position, target, step_cost=0.1, item_cost=0.0, load=0, region="all"):
        """按首次到达 SR 读出四个移动方向的价值，非法方向为负无穷。"""
        values = np.full(4, -np.inf, dtype=np.float64)
        cost = step_cost + item_cost * load
        actions, h = self._first_arrival(position, target, region)
        values[actions] = self.arrival_reward * h - cost * (1 - self.gamma * h) / (1 - self.gamma)
        return values

    def action_probabilities(self, position, target, step_cost=0.1, item_cost=0.0, load=0, region="all"):
        """只在最高价值的合法方向间均匀选择；已经到达时不再移动。"""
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
        """解实际策略吸收链，包含全图接近与进入绑定区域后的 SR 切换。"""
        key = (target, step_cost, item_cost, load, region)
        if key not in self._expected_steps_cache:
            size = len(self.map.cells)
            transient = np.arange(size) != target
            policy_matrix = np.zeros((size, size), dtype=np.float64)
            for position in np.flatnonzero(transient):
                probabilities = self.action_probabilities(position, target, step_cost, item_cost, load, region)
                for action in self.map.actions(position):
                    landing = self.map.move(position, action)
                    policy_matrix[position, landing] += probabilities[action]

            # 目标为吸收终点；其余格满足 t(z) = 1 + Σ π(a|z)t(z')。
            steps = np.zeros(size, dtype=np.float64)
            remaining = policy_matrix[np.ix_(transient, transient)]
            steps[transient] = np.linalg.solve(np.eye(size - 1) - remaining, np.ones(size - 1))
            steps.flags.writeable = False
            self._expected_steps_cache[key] = steps
        return self._expected_steps_cache[key]


class BasicAgent:
    """按默认 B=1 选择下一段取送工作，完成一次交互后重新决策。

    Agent 负责选择与启动逻辑操作，act 返回一个物理动作；实际状态和
    reward 由外部的 env.step 更新。Basic 不保存或学习程序 Q。
    """

    def __init__(self, room_map: RoomMap, gamma=0.9, arrival_reward=1.0, seed=0):
        self.navigator = SRNavigator(room_map, gamma, arrival_reward)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        """清空当前执行与决策记录，继续保留 SR 缓存和当前随机数流。"""
        self.program = None
        self.target = None
        self.interaction = None
        self.phase = None
        self.decisions = []

    def act(self, env):
        """在交互边界选择工作，在已绑定目标内执行导航或一次 INTERACT。"""
        if env.terminated:
            raise ValueError("任务已经结束")
        state = env.state
        load = sum(progress == 1 for progress in state["progress"].values())

        # 只在开局或上一次交互完成后选择。到达目标本身不释放物品绑定。
        if self.phase is None or (self.phase == "interact" and env.operation_completed):
            candidates = []
            for item, destination in sorted(env.domain.matches.items()):
                progress = state["progress"][item]
                if progress == 0:
                    program, target = "CollectItem", state["item_positions"][item]
                elif progress == 1:
                    program, target = "DeliverItem", state["target_positions"][destination]
                else:
                    continue
                steps = self.navigator.expected_steps(target, env.step_cost, env.item_cost, load)
                # 导航期间负载不变，末尾一次交互仍按交互前负载计费。
                cost = (env.step_cost + env.item_cost * load) * (steps[env.player_pos] + 1)
                candidates.append({"program": program, "item": item, "target": int(target), "cost": float(cost)})

            costs = np.array([candidate["cost"] for candidate in candidates])
            best = np.flatnonzero(np.isclose(costs, costs.min(), rtol=1e-12, atol=0))
            selected = candidates[int(self.rng.choice(best))]
            self.program, self.target = selected["program"], selected["target"]
            item, cell = selected["item"], f"c{self.target}"
            self.interaction = (
                Operation("Collect", (item, cell))
                if self.program == "CollectItem"
                else Operation("Deliver", (item, env.domain.matches[item], cell))
            )
            self.phase = "navigate"
            self.decisions.append(
                {
                    "step": len(env.history),
                    "player_pos": env.player_pos,
                    "progress": state["progress"].copy(),
                    "load": load,
                    "candidates": candidates,
                    "selected": selected.copy(),
                }
            )
            env.start(Operation("Navigate", (f"c{env.player_pos}", cell)))

        if self.phase == "navigate":
            if env.operation_completed:
                # 同格导航也会走到这里：导航零步，取送交互仍单独执行一步。
                env.start(self.interaction)
                self.phase = "interact"
            else:
                probabilities = self.navigator.action_probabilities(
                    env.player_pos, self.target, env.step_cost, env.item_cost, load
                )
                return Action(self.rng.choice(4, p=probabilities))
        return Action.INTERACT


class ObjectAgent:
    """开局选择 Package 或 Batch，程序内部使用默认 B=1 的成本贪心选择。

    两个共享 Q 跨任务保留；选中的顶层程序与本局 Q 在整局内冻结。
    act 只选择物品、启动逻辑操作并返回动作，物理执行与真实反馈仍由环境负责。
    成功结束后，调用 finish_trial 才会对本局使用的程序结算一次学习。
    """

    PROGRAMS = ("Package", "Batch")

    def __init__(self, room_map: RoomMap, gamma=0.9, arrival_reward=1.0, alpha=0.1, beta=1.0, seed=0):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha 必须在 0 与 1 之间")
        if not np.isfinite(beta) or beta < 0:
            raise ValueError("beta 必须是有限非负值")
        self.navigator = SRNavigator(room_map, gamma, arrival_reward)
        self.alpha = alpha
        self.beta = beta
        self.q = np.zeros(2, dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        """清空单局执行与结算记录；保留 Q、共享 SR 缓存和随机数流。"""
        self.schema = None
        self.stage = None
        self.item = None
        self.program = None
        self.target = None
        self.interaction = None
        self.phase = None
        self.decisions = []
        self.selection = None
        self.learning = None
        self._env = None
        self._history = None
        self._start_step = None
        self._trial_q = None

    def program_probabilities(self):
        """局内使用冻结 Q；结算后显示更新 Q 对下一局的 softmax 概率。"""
        values = self._trial_q if self._trial_q is not None and self.learning is None else self.q
        logits = self.beta * (values - values.max())
        probabilities = np.exp(logits)
        return probabilities / probabilities.sum()

    def act(self, env):
        """只在开局选择顶层程序；每次取送完成后推进其内部阶段。"""
        if env.terminated:
            raise ValueError("任务已经结束")
        if self._env is None:
            self._env = env
            self._history = env.history
            self._start_step = len(env.history)
            self._trial_q = self.q.copy()
            probabilities = self.program_probabilities()
            self.schema = self.PROGRAMS[int(self.rng.choice(2, p=probabilities))]
            self.selection = {
                "step": self._start_step,
                "q": self._trial_q.tolist(),
                "probabilities": probabilities.tolist(),
                "selected": self.schema,
            }
        elif env is not self._env or env.history is not self._history:
            raise ValueError("切换任务前需要 reset Agent")

        state = env.state
        progress = state["progress"]
        load = sum(value == 1 for value in progress.values())
        if self.phase is None or (self.phase == "interact" and env.operation_completed):
            uncollected = [item for item in sorted(env.domain.matches) if progress[item] == 0]
            carrying = [item for item in sorted(env.domain.matches) if progress[item] == 1]
            if self.schema == "Package":
                # 取到的物品必须先送达，才能释放绑定并选择下一件。
                if self.item is not None and progress[self.item] == 2:
                    self.item = None
                if self.item is not None:
                    self.stage = "deliver"
                    items = [self.item]
                else:
                    self.stage, items = "collect", uncollected
            else:
                # CollectAll 与 DeliverAll 只是 Batch 内部阶段，不重新选择 schema。
                self.stage = "collect" if uncollected else "deliver"
                items = uncollected if uncollected else carrying

            candidates = []
            for item in items:
                destination = env.domain.matches[item]
                if self.stage == "collect":
                    program, target = "CollectItem", state["item_positions"][item]
                else:
                    program, target = "DeliverItem", state["target_positions"][destination]
                steps = self.navigator.expected_steps(target, env.step_cost, env.item_cost, load)
                # B=1 仅比较下一条导航与交互边；Package 不提前把配送成本加到取件上。
                cost = (env.step_cost + env.item_cost * load) * (steps[env.player_pos] + 1)
                candidates.append({"program": program, "item": item, "target": int(target), "cost": float(cost)})

            costs = np.array([candidate["cost"] for candidate in candidates])
            best = np.flatnonzero(np.isclose(costs, costs.min(), rtol=1e-12, atol=0))
            selected = candidates[int(self.rng.choice(best))]
            self.item = selected["item"]
            self.program, self.target = selected["program"], selected["target"]
            cell = f"c{self.target}"
            self.interaction = (
                Operation("Collect", (self.item, cell))
                if self.stage == "collect"
                else Operation("Deliver", (self.item, env.domain.matches[self.item], cell))
            )
            self.phase = "navigate"
            self.decisions.append(
                {
                    "step": len(env.history),
                    "player_pos": env.player_pos,
                    "progress": progress.copy(),
                    "load": load,
                    "schema": self.schema,
                    "stage": self.stage,
                    "candidates": candidates,
                    "selected": selected.copy(),
                }
            )
            env.start(Operation("Navigate", (f"c{env.player_pos}", cell)))

        if self.phase == "navigate":
            if env.operation_completed:
                env.start(self.interaction)
                self.phase = "interact"
            else:
                probabilities = self.navigator.action_probabilities(
                    env.player_pos, self.target, env.step_cost, env.item_cost, load
                )
                return Action(self.rng.choice(4, p=probabilities))
        return Action.INTERACT

    def finish_trial(self, env, learn=True):
        """成功后用真实整局反馈更新一次；测试、中断与重复结算不产生学习。"""
        if env is not self._env or env.history is not self._history or not env.terminated or self.schema is None:
            return None
        if self.learning is not None:
            return self.learning
        # 不使用 SR 内部到达奖励；只累加本 Agent 启动后真正执行的环境反馈。
        total_return = float(sum(record.reward for record in env.history[self._start_step :]))
        index = self.PROGRAMS.index(self.schema)
        if learn:
            self.q[index] = self._trial_q[index] + self.alpha * (total_return - self._trial_q[index])
        self.learning = {
            "program": self.schema,
            "return": total_return,
            "q_before": self._trial_q.tolist(),
            "q_after": self.q.tolist(),
            "updated": bool(learn),
            "completed": True,
        }
        return self.learning

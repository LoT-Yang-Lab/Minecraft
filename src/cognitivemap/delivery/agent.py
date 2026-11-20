"""Basic、物品导向 Agent，以及三类 Agent 共用的 SR 导航器。

阅读顺序：SRNavigator 计算给定目标下的移动策略和预计步数；BasicAgent 在每次
交互后选择下一目标；ObjectAgent 先选择整局程序，再按该程序限定候选目标。
act(env) 只启动逻辑操作并返回一个物理动作，调用者通过 env.step(action)
完成真实执行。SR 的内部到达奖励用于导航读出，环境的真实反馈用于终局学习。
"""

import numpy as np

from .map import Action, RoomMap
from .task import Operation


class SRNavigator:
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
        """返回合法方向及各方向落点的首次到达读出 h，两数组按位置一一对应。

        h(z', g) = M[z', g] / M[g, g]，用目标对角项消除目标处重复访问的贡献。
        从落点直接到达目标时 h=1。绑定区域但尚在区域外时使用全图 SR；
        一旦进入区域，使用区域 SR 和只允许落在该区域内的动作。
        """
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
        """返回长度4的导航动作分数，顺序为 UP、DOWN、LEFT、RIGHT。

        每步移动成本 c = step_cost + item_cost*load；h 衡量落点到目标的折扣可达性。
        分数由内部到达读出奖励减去折扣移动成本组成，非法方向保持负无穷。
        这里没有 INTERACT，也不把内部到达奖励写入环境的真实收益。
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
                    policy_matrix[position, landing] += probabilities[action]

            # 目标为吸收终点；其余格满足 t(z) = 1 + Σ π(a|z)t(z')。
            steps = np.zeros(size, dtype=np.float64)
            # 删除终点行列后只剩尚未到达目标的状态，解 (I-P_remaining)*t=1。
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
        """创建导航器及随机数流；随机性只用于最优方向或目标的并列选择。"""
        self.navigator = SRNavigator(room_map, gamma, arrival_reward)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        """清空当前执行与决策记录，继续保留 SR 缓存和当前随机数流。

        phase 为 None/navigate/interact，表示尚未选择、正在导航、正在交互。
        target 和 interaction 保存已绑定的终点与取送操作，导航途中不更换目标。
        此方法只重置 Agent；环境初态由调用者另行 env.reset()。
        """
        self.program = None
        self.target = None
        self.interaction = None
        self.phase = None
        self.decisions = []

    def act(self, env):
        """返回下一次 Action，并按需通过 env.start 启动导航或交互。

        一次调用不推进物理步；调用者必须把返回动作交给 env.step。只有成功
        交互后才重新比较下一目标，从而把“选择目标”和“到达该目标”分开。
        """
        if env.terminated:
            raise ValueError("任务已经结束")
        state = env.state
        load = sum(progress == 1 for progress in state["progress"].values())

        # 只在开局或上一次交互完成后选择。到达目标本身不释放物品绑定。
        if self.phase is None or (self.phase == "interact" and env.operation_completed):
            candidates = []
            for item, destination in sorted(env.domain.matches.items()):
                # 进度0只允许去取件，进度1只允许去匹配目的地，进度2不再产生候选。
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
            # 文档默认 B=1 对应下一条“导航+交互”边的最小成本选择；不累计全局剩余路线。
            # 用相对容差识别浮点并列，并均匀抽样，避免物品编号决定平手结果。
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
            # 决策记录是诊断信息；经验认知地图仍应从环境实际 steps 独立重建。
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
        """Q按 PROGRAMS 顺序保存两个共享标量；alpha 控制学习，beta 控制选择敏感度。"""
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
        """清空单局执行与结算记录；保留 Q、共享 SR 缓存和随机数流。

        schema 是整局 Package/Batch；stage 是该程序的取件/送件阶段；
        phase 是单次操作的导航/交互阶段。三者的时间尺度不同。
        _trial_q 保存开局快照，_start_step 界定本 Agent 要结算的真实日志范围。
        """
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
        """按 PROGRAMS 顺序返回两个概率；局内读冻结Q，结算后读更新后的Q。

        概率正比于 exp(beta*Q)。先减最大Q避免指数溢出，不改变归一化结果；
        初始Q均为0时两个程序各为1/2，beta=0时也始终均匀。
        """
        values = self._trial_q if self._trial_q is not None and self.learning is None else self.q
        logits = self.beta * (values - values.max())
        probabilities = np.exp(logits)
        return probabilities / probabilities.sum()

    def act(self, env):
        """只在开局选择顶层程序；每次取送完成后推进其内部阶段。"""
        if env.terminated:
            raise ValueError("任务已经结束")
        if self._env is None:
            # 第一次 act 才绑定本局环境并选择程序。后续物品和阶段切换不会重选程序。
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
            # env.reset 会换一份 history，因此复用同一个环境对象也必须同步 reset Agent。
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
                # 顶层程序已限定 items；此处仅按当前阶段给每个可用物品绑定交互位置。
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
            # Package 会跨取件、送件保持 item；Batch 在当前阶段的候选中逐次重选。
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
        """成功终局后返回结算记录，并按 learn 决定是否更新本局选中的Q。

        R为本局真实环境reward之和，更新 Q <- Q_start + alpha*(R-Q_start)，
        另一程序的Q不变；没有后续状态的bootstrap。第一次结算的结果会被缓存，
        重复调用直接返回同一记录；learn=False适用于测试和认知地图采集。
        """
        if env is not self._env or env.history is not self._history or not env.terminated or self.schema is None:
            return None
        if self.learning is not None:
            return self.learning
        # 不使用 SR 内部到达奖励；只累加本 Agent 启动后真正执行的环境反馈。
        total_return = float(sum(record.reward for record in env.history[self._start_step :]))
        index = self.PROGRAMS.index(self.schema)
        if learn:
            # 只在成功终局更新一次，整局执行过程始终使用 _trial_q 的冻结偏好。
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

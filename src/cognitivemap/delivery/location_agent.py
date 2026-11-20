"""位置导向 Agent：选择区域，逐个房间完成当前工作，整局结束后学习区域价值。

三个决策尺度：区域边界按Q选区域；在区域/房间约束下按下一段成本选取送目标；
目标确定后由共享SR给出物理移动。首次交互建立房间承诺，房间清空后才能换房间，
区域清空后才能换区域。Agent不直接修改盘面，所有真实效果和费用由环境执行。
"""

from copy import deepcopy

import numpy as np

from .agent import SRNavigator
from .map import Action, RoomMap
from .task import Operation


class LocationAgent:
    """用三个共享 Q 选择区域，区域内部使用默认 B=1 的下一段成本贪心。

    HasWork 从当前盘面派生，不写入环境状态。WorkInRoom 只是区域程序的
    内部承诺：第一次成功交互后绑定房间，清完这个房间才选择下一个。
    Agent 只启动操作与返回动作；盘面变化和真实反馈仍由 env.step 负责。
    """

    PROGRAMS = ("R1", "R2", "R3")

    def __init__(self, room_map: RoomMap, gamma=0.9, arrival_reward=1.0, alpha=0.1, beta=1.0, seed=0):
        """初始化三个共享区域Q；它们跨任务保留，不以布局特征为索引。

        alpha 是终局更新学习率，beta 是区域softmax的选择敏感度；
        gamma 和 arrival_reward 只传给底层SR导航器。
        """
        if not 0 <= alpha <= 1:
            raise ValueError("alpha 必须在 0 与 1 之间")
        if not np.isfinite(beta) or beta < 0:
            raise ValueError("beta 必须是有限非负值")
        self.navigator = SRNavigator(room_map, gamma, arrival_reward)
        self.alpha = alpha
        self.beta = beta
        self.q = np.zeros(3, dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        """清空单局承诺和结算记录，保留 Q、共享 SR 缓存与随机数流。

        region/room 是当前区域与房间承诺；program/target/interaction 是单次取送绑定；
        phase 是导航或交互阶段。selections记顶层选区，decisions记内部选目标，
        region_calls记每次区域调用区间，learning只在成功终局结算后产生。
        _previous_region只限制刚返回的区域，不会永久禁止回访更早的区域。
        """
        self.region = None
        self.room = None
        self.program = None
        self.target = None
        self.interaction = None
        self.phase = None
        self.decisions = []
        self.selections = []
        self.region_calls = []
        self.learning = None
        self._previous_region = None
        self._env = None
        self._history = None
        self._start_step = None
        self._trial_q = None

    def work_targets(self, env):
        """返回盘面上当前可执行的取送目标；未取物品的目的地尚不算工作。

        此处不使用玩家位置，也不缓存 HasWork。一次 Collect 可以使另一房间
        或之前清过的区域重新出现送件工作，因此每个交互边界都重新读取盘面。
        每条返回记录同时带目标格子、所属房间和区域，后续用这些归属筛选候选。
        这里“可执行”表示逻辑上可取或可送，允许先导航到目标，并非要求当前就在目标格。
        """
        state = env.state
        targets = []
        for item, destination in sorted(env.domain.matches.items()):
            progress = state["progress"][item]
            if progress == 0:
                program, target = "CollectItem", state["item_positions"][item]
            elif progress == 1:
                program, target = "DeliverItem", state["target_positions"][destination]
            else:
                continue
            room = env.map.cell_rooms[target]
            targets.append(
                {
                    "program": program,
                    "item": item,
                    "target": int(target),
                    "room": room,
                    "region": env.map.room_regions[room],
                }
            )
        return targets

    def program_probabilities(self, available=None):
        """按R1/R2/R3顺序返回长度3的概率数组，只在available内归一化。

        概率正比于exp(beta*Q)，其余区域概率为0。act传入当前有工作的区域；
        Q在整局内冻结，所以局中概率变化来自候选区域变化，而非中途学习。
        available省略时仅查询三者的未屏蔽偏好，不负责判断某盘面是否有工作。
        """
        if available is None:
            available = self.PROGRAMS
        indices = [self.PROGRAMS.index(region) for region in available]
        values = self._trial_q if self._trial_q is not None and self.learning is None else self.q
        selected = values[indices]
        weights = np.exp(self.beta * (selected - selected.max()))
        probabilities = np.zeros(3, dtype=np.float64)
        probabilities[indices] = weights / weights.sum()
        return probabilities

    def act(self, env):
        """启动所需逻辑操作并返回一个物理动作，调用者随后执行env.step。

        本方法按“恢复上下文→维护房间/区域承诺→必要时选区域→选目标→执行”推进。
        新目标只在开局或成功交互后选择；导航途中反复调用只会继续当前目标。
        """
        if env.terminated:
            raise ValueError("任务已经结束")
        if self._env is None:
            # 首次调用保存环境、日志对象和Q快照，供本局统一结算；不会在每次选区重置Q。
            self._env = env
            self._history = env.history
            self._start_step = len(env.history)
            self._trial_q = self.q.copy()
        elif env is not self._env or env.history is not self._history:
            raise ValueError("切换任务前需要 reset Agent")

        state = env.state
        load = sum(value == 1 for value in state["progress"].values())
        if self.phase is None or (self.phase == "interact" and env.operation_completed):
            # 使用交互后的最新盘面重新计算工作。例如取走a后，其目的地才成为送件工作。
            targets = self.work_targets(env)
            if self.phase == "interact":
                # 导航到达不建立房间承诺，实际交互成功后才承诺该目标所属房间。
                self.room = self.room or env.map.cell_rooms[self.target]
                # 判断当前工作是否清空，而不是判断该房间是否再也不会有工作。
                # 将来在别处取到物品，仍可能使这个房间重新出现合法送件目标。
                if not any(target["room"] == self.room for target in targets):
                    self.room = None

            if self.region is not None and not any(target["region"] == self.region for target in targets):
                # 区域返回不消耗物理步，也不更新 Q；只释放限制并记录调用结束。
                call = self.region_calls[-1]
                call["end_step"], call["end_state"] = len(env.history), deepcopy(state)
                self._previous_region = self.region
                env.end_region()
                self.region, self.room = None, None

            if self.region is None:
                # 只选择有工作且不是刚返回的区域。区域调用结束时本就已清空，
                # 排除刚返回区域与文档边界规则一致；清空其他区域后仍可回访先前区域。
                available = [
                    region
                    for region in self.PROGRAMS
                    if region != self._previous_region and any(target["region"] == region for target in targets)
                ]
                probabilities = self.program_probabilities(available)
                self.region = self.PROGRAMS[int(self.rng.choice(3, p=probabilities))]
                self.selections.append(
                    {
                        "step": len(env.history),
                        "q": self._trial_q.tolist(),
                        "available": available,
                        "probabilities": probabilities.tolist(),
                        "selected": self.region,
                    }
                )
                env.begin_region(self.region)
                # 调用起点在接近区域之前记录，因此接近期间的移动反馈也属于所选区域。
                self.region_calls.append(
                    {
                        "region": self.region,
                        "start_step": len(env.history),
                        "end_step": None,
                        "start_state": deepcopy(state),
                        "end_state": None,
                    }
                )

            candidates = []
            for target in targets:
                # 尚未承诺房间时比较整个区域；已承诺房间时只保留该房间的取送目标。
                # 这是交互目标限制，具体导航仍使用父区域允许的移动范围。
                if target["region"] != self.region or (self.room is not None and target["room"] != self.room):
                    continue
                steps = self.navigator.expected_steps(
                    target["target"], env.step_cost, env.item_cost, load, region=self.region
                )
                # B=1 比较下一条导航加交互边。区域外接近和区域内执行使用同一
                # 实际切换策略的期望步数，末尾交互按动作前的当前负载计费。
                cost = (env.step_cost + env.item_cost * load) * (steps[env.player_pos] + 1)
                candidates.append({**target, "cost": float(cost)})

            costs = np.array([candidate["cost"] for candidate in candidates])
            # 当前实现对应默认B=1：最小化下一条边的成本，平手均匀随机。
            # 没有另一个“房间价值”参数；第一个选中目标所属房间决定先去哪个房间。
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
            # 下面记录只用于检查候选和成本；经验图应从env.history的真实效果独立恢复。
            self.decisions.append(
                {
                    "step": len(env.history),
                    "player_pos": env.player_pos,
                    "progress": state["progress"].copy(),
                    "load": load,
                    "region": self.region,
                    "room": self.room,
                    "candidates": candidates,
                    "selected": selected.copy(),
                }
            )
            env.start(Operation("Navigate", (f"c{env.player_pos}", cell)))

        if self.phase == "navigate":
            if env.operation_completed:
                # 到达后启动已绑定的Collect/Deliver；同格导航也能直接进入这一分支。
                env.start(self.interaction)
                self.phase = "interact"
            else:
                # SR内部根据当前位置决定活动域：区域外用全图，进入后用区域SR。
                # 每次只返回一个方向，真正移动、计费和完成判定均由env.step负责。
                probabilities = self.navigator.action_probabilities(
                    env.player_pos, self.target, env.step_cost, env.item_cost, load, region=self.region
                )
                return Action(self.rng.choice(4, p=probabilities))
        return Action.INTERACT

    def finish_trial(self, env, learn=True):
        """成功终局后按区域汇总真实反馈；同一区域多次回访也只更新一次。

        对每个用过的区域累计其全部调用的真实reward，按
        Q_new(R)=Q_start(R)+alpha*(累计反馈(R)-Q_start(R))更新。
        未调用区域保留原Q，没有bootstrap；learn=False只结算不学习。
        返回记录缓存到learning，重复调用不会重复累计或更新。
        """
        if env is not self._env or env.history is not self._history or not env.terminated or not self.region_calls:
            return None
        if self.learning is not None:
            return self.learning
        # 最后一次交互直接完成全局目标，外部不会再调用 act，故在这里关闭调用。
        call = self.region_calls[-1]
        call["end_step"], call["end_state"] = len(env.history), deepcopy(env.state)
        env.end_region()
        self.region, self.room = None, None
        used = {call["region"] for call in self.region_calls}
        # 集合去重的是区域更新次数，而不是删除某次调用的反馈：反馈仍逐物理步全部累加。
        returns = {region: 0.0 for region in self.PROGRAMS if region in used}
        for record in env.history[self._start_step :]:
            # StepRecord.region 保存当前区域程序，接近阶段虽然使用全图移动，
            # 反馈仍属于已选择的区域；每个物理步只进入一个区域的累计收益。
            returns[record.region] += record.reward
        if learn:
            # 所有区域都从开局冻结值出发结算，区域返回或房间完成不会触发中途更新。
            for region, total_return in returns.items():
                index = self.PROGRAMS.index(region)
                self.q[index] = self._trial_q[index] + self.alpha * (total_return - self._trial_q[index])
        self.learning = {
            "programs": list(returns),
            "returns": returns,
            "return": float(sum(returns.values())),
            "q_before": self._trial_q.tolist(),
            "q_after": self.q.tolist(),
            "updated": bool(learn),
            "completed": True,
        }
        return self.learning

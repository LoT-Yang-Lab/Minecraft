"""位置导向 Agent：选择区域，逐个房间完成当前工作，整局结束后学习区域价值。"""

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
        """清空单局承诺和结算记录，保留 Q、共享 SR 缓存与随机数流。"""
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
        """只在可用区域间做 softmax，禁选区域概率为零；局内使用冻结 Q。"""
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
        """在区域边界选区域，在交互边界推进房间，导航途中保持目标绑定。"""
        if env.terminated:
            raise ValueError("任务已经结束")
        if self._env is None:
            self._env = env
            self._history = env.history
            self._start_step = len(env.history)
            self._trial_q = self.q.copy()
        elif env is not self._env or env.history is not self._history:
            raise ValueError("切换任务前需要 reset Agent")

        state = env.state
        load = sum(value == 1 for value in state["progress"].values())
        if self.phase is None or (self.phase == "interact" and env.operation_completed):
            targets = self.work_targets(env)
            if self.phase == "interact":
                # 导航到达不建立房间承诺，实际交互成功后才承诺该目标所属房间。
                self.room = self.room or env.map.cell_rooms[self.target]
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
                    "region": self.region,
                    "room": self.room,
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
                    env.player_pos, self.target, env.step_cost, env.item_cost, load, region=self.region
                )
                return Action(self.rng.choice(4, p=probabilities))
        return Action.INTERACT

    def finish_trial(self, env, learn=True):
        """成功整局后按区域汇总真实反馈；同一区域多次回访也只更新一次。"""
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
        returns = {region: 0.0 for region in self.PROGRAMS if region in used}
        for record in env.history[self._start_step :]:
            # StepRecord.region 保存当前区域程序，接近阶段虽然使用全图移动，
            # 反馈仍属于已选择的区域；每个物理步只进入一个区域的累计收益。
            returns[record.region] += record.reward
        if learn:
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

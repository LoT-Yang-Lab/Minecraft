"""位置导向Agent：区域和房间承诺属于Agent，环境只执行普通物理动作。"""

from copy import deepcopy

import numpy as np

from . import execution
from .representation import Representation


class LocationAgent:
    """按共享Q选择区域，逐房间处理当前工作，区域返回后允许重新选择。"""

    PROGRAMS = ("R1", "R2", "R3")

    def __init__(
        self, room_map, gamma=0.9, arrival_reward=1.0, alpha=0.1, beta=1.0, seed=0, step_cost=0.1, item_cost=0.0
    ):
        """复用三基础schema和SR，额外维护三个跨任务区域价值。"""
        self.representation = Representation(room_map, gamma, arrival_reward)
        self.step_cost, self.item_cost = step_cost, item_cost
        self.rng = np.random.default_rng(seed)
        if not 0 <= alpha <= 1 or not np.isfinite(beta) or beta < 0:
            raise ValueError("alpha须在0到1之间，beta须为有限非负值")
        self.alpha, self.beta = alpha, beta
        self.q = np.zeros(3, dtype=np.float64)
        self._trial_q = None
        self.learning = None

    def reset(self, problem):
        """清空本局区域、房间、调用区间与结算，保留Q和空间模型。"""
        execution.reset(self, problem)
        self.room = None
        self.selections = []
        self.region_calls = []
        self._previous_region = None
        self._processed_interaction = -1
        self._trial_q = None

    def work_targets(self, state):
        """当前进度产生合法取送目标，给每个目标附加静态房间与区域归属。"""
        targets = []
        for target in execution.work_targets(self, state):
            room = self.representation.mdp.map.cell_rooms[target["target"]]
            targets.append({**target, "room": room, "region": self.representation.mdp.map.room_regions[room]})
        return targets

    def program_probabilities(self, available=None):
        """只在当前有工作的候选区域中softmax；未参与的区域概率为零。"""
        available = self.PROGRAMS if available is None else available
        indices = [self.PROGRAMS.index(region) for region in available]
        values = self._trial_q if self._trial_q is not None and self.learning is None else self.q
        selected = values[indices]
        weights = np.exp(self.beta * (selected - selected.max()))
        probabilities = np.zeros(3, dtype=np.float64)
        probabilities[indices] = weights / weights.sum()
        return probabilities

    def _normalized_context(self, targets, context=None):
        """纯查询交互后的有效承诺：建立房间承诺，释放已清空房间或区域。

        默认读取尚未处理的实际交互；显式 context 用于独立的理论状态。
        这里只返回上下文，调用日志、随机流和 Agent 当前承诺均不改变。
        """
        if context is None:
            region, room, previous = self.region, self.room, self._previous_region
            if self.last_interaction is not None and self.last_interaction["step"] > self._processed_interaction:
                room = room or self.representation.mdp.map.cell_rooms[self.last_interaction["target"]]
        else:
            region, room, previous = context.get("region"), context.get("room"), context.get("previous_region")
        if room is not None and not any(target["room"] == room for target in targets):
            room = None
        if region is not None and not any(target["region"] == region for target in targets):
            previous, region, room = region, None, None
        return region, room, previous

    def refinements(self, state, context=None):
        """枚举指定区域/房间承诺下的展开，不把贪心执行偏好当成合法性约束。"""
        targets = self.work_targets(state)
        region, room, previous = self._normalized_context(targets, context)
        targets = [
            t
            for t in targets
            if (t["region"] != previous if region is None else t["region"] == region)
            and (room is None or t["room"] == room)
        ]
        return [
            [
                self.representation.domain.ground("Navigate", f"c{state['player_pos']}", f"c{t['target']}"),
                self.representation.domain.ground(
                    "Pickup" if t["program"] == "CollectItem" else "Deliver", t["item"], f"c{t['target']}"
                ),
            ]
            for t in targets
        ]

    def _plan(self, state):
        """交互边界维护房间/区域承诺，再在允许目标中按下一段成本选择。"""
        if self._trial_q is None:
            self._trial_q = self.q.copy()
        targets = self.work_targets(state)
        region, room, previous = self._normalized_context(targets)
        if self.last_interaction is not None and self.last_interaction["step"] > self._processed_interaction:
            self._processed_interaction = self.last_interaction["step"]
        if self.region is not None and region is None:
            call = self.region_calls[-1]
            call["end_step"], call["end_state"] = len(self.records), deepcopy(state)
        self.region, self.room, self._previous_region = region, room, previous
        if self.region is None:
            available = [
                region
                for region in self.PROGRAMS
                if region != self._previous_region and any(t["region"] == region for t in targets)
            ]
            probabilities = self.program_probabilities(available)
            self.region = self.PROGRAMS[int(self.rng.choice(3, p=probabilities))]
            self.selections.append(
                dict(
                    step=len(self.records),
                    q=self._trial_q.tolist(),
                    available=available,
                    probabilities=probabilities.tolist(),
                    selected=self.region,
                )
            )
            # 调用从接近区域之前开始，区间内每个真实物理步均归该区域。
            self.region_calls.append(
                dict(
                    region=self.region,
                    start_step=len(self.records),
                    end_step=None,
                    start_state=deepcopy(state),
                    end_state=None,
                )
            )
        candidates = [
            t for t in targets if t["region"] == self.region and (self.room is None or t["room"] == self.room)
        ]
        plan = execution.choose_target(self, state, candidates, region=self.region)
        self.decisions[-1].update(region=self.region, room=self.room)
        return plan

    def act(self, state):
        """按当前程序输出一个物理动作，等待真实反馈后再继续。"""
        return execution.act(self, state)

    def observe(self, record):
        """接收真实执行结果，推进本局动作与调用记录。"""
        execution.observe(self, record)

    def finish_trial(self, learn=True):
        """按实际调用区间累计奖励，每个使用区域只在终局更新一次Q。

        最后一次交互已由observe接收，这里关闭最后调用。区间是[start,end)，
        包含区域外接近；重复回访累加，不按持续时间平均，不重复计入子schema。
        """
        if not self.terminated or not self.region_calls:
            return None
        if self.learning is not None:
            return self.learning
        call = self.region_calls[-1]
        call["end_step"], call["end_state"] = len(self.records), deepcopy(self._last_state)
        self.region, self.room = None, None
        used = {call["region"] for call in self.region_calls}
        returns = {region: 0.0 for region in self.PROGRAMS if region in used}
        for call in self.region_calls:
            # 按每步原顺序累加，保持与逐物理步归属的旧数值结果一致。
            for record in self.records[call["start_step"] : call["end_step"]]:
                returns[call["region"]] += record.reward
        if learn:
            for region, total_return in returns.items():
                index = self.PROGRAMS.index(region)
                self.q[index] = self._trial_q[index] + self.alpha * (total_return - self._trial_q[index])
        self.learning = dict(
            programs=list(returns),
            returns=returns,
            q_before=self._trial_q.tolist(),
            q_after=self.q.tolist(),
            updated=bool(learn),
            completed=True,
        )
        self.learning["return"] = float(sum(returns.values()))
        return self.learning

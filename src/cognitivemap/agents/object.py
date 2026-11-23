"""物品导向 Agent：用两个共享Q选择整局Package或Batch，复用基础schema执行器。"""

import numpy as np

from . import execution
from .representation import Representation


class ObjectAgent:
    """顶层程序整局保持；内部按默认B=1选择下一次取送，成功终局更新一次。"""

    PROGRAMS = ("Package", "Batch")

    def __init__(
        self, room_map, gamma=0.9, arrival_reward=1.0, alpha=0.1, beta=1.0, seed=0, step_cost=0.1, item_cost=0.0
    ):
        """独立持有表征与随机流，程序Q跨任务共享。"""
        self.representation = Representation(room_map, gamma, arrival_reward)
        self.step_cost, self.item_cost = step_cost, item_cost
        self.rng = np.random.default_rng(seed)
        if not 0 <= alpha <= 1 or not np.isfinite(beta) or beta < 0:
            raise ValueError("alpha须在0到1之间，beta须为有限非负值")
        self.alpha, self.beta = alpha, beta
        self.q = np.zeros(2, dtype=np.float64)
        self._trial_q = None
        self.learning = None

    def reset(self, problem):
        """清空当局程序、物品承诺和学习记录，保留Q与随机流。"""
        execution.reset(self, problem)
        self.schema = self.stage = self.item = None
        self.selection = None
        self._trial_q = None

    def program_probabilities(self):
        """返回Package/Batch的softmax概率；当局使用开局冻结的Q。"""
        values = self._trial_q if self._trial_q is not None and self.learning is None else self.q
        logits = self.beta * (values - values.max())
        probabilities = np.exp(logits)
        return probabilities / probabilities.sum()

    def _targets(self, state, context):
        """按给定程序与物品承诺筛取送目标，纯查询供执行和理论展开共同使用。"""
        targets = execution.work_targets(self, state)
        schema, item = context.get("schema"), context.get("item")
        if schema == "Package":
            if item is not None and state["progress"][item] != 2:
                return [t for t in targets if t["item"] == item]
            uncollected = [t for t in targets if t["program"] == "CollectItem"]
            return uncollected or targets
        if schema == "Batch":
            uncollected = [t for t in targets if t["program"] == "CollectItem"]
            return uncollected or targets
        return targets

    def refinements(self, state, context=None):
        """列出指定程序当前允许的所有导航与交互展开，不进行Q抽样或成本剪枝。"""
        context = dict(schema=self.schema, item=self.item) if context is None else context
        return [
            [
                self.representation.domain.ground("Navigate", f"c{state['player_pos']}", f"c{t['target']}"),
                self.representation.domain.ground(
                    "Pickup" if t["program"] == "CollectItem" else "Deliver", t["item"], f"c{t['target']}"
                ),
            ]
            for t in self._targets(state, context)
        ]

    def _plan(self, state):
        """首次选择整局程序，随后只推进其内部阶段并选择下一段工作。"""
        if self.schema is None:
            self._trial_q = self.q.copy()
            probabilities = self.program_probabilities()
            self.schema = self.PROGRAMS[int(self.rng.choice(2, p=probabilities))]
            self.selection = dict(
                step=len(self.records),
                q=self._trial_q.tolist(),
                probabilities=probabilities.tolist(),
                selected=self.schema,
            )
        if self.item is not None and state["progress"][self.item] == 2:
            self.item = None
        targets = self._targets(state, dict(schema=self.schema, item=self.item))
        plan = execution.choose_target(self, state, targets)
        self.item = self.decisions[-1]["selected"]["item"]
        self.stage = "collect" if plan[-1].name == "Pickup" else "deliver"
        self.decisions[-1].update(schema=self.schema, stage=self.stage)
        return plan

    def act(self, state):
        """按当前程序输出一个物理动作，等待真实反馈后再继续。"""
        return execution.act(self, state)

    def observe(self, record):
        """接收真实执行结果，推进本局动作与调用记录。"""
        execution.observe(self, record)

    def finish_trial(self, learn=True):
        """汇总整局真实反馈；只更新选中程序，重复结算或测试不会再学习。"""
        if not self.terminated or self.schema is None:
            return None
        if self.learning is not None:
            return self.learning
        total_return = float(sum(record.reward for record in self.records))
        index = self.PROGRAMS.index(self.schema)
        if learn:
            self.q[index] = self._trial_q[index] + self.alpha * (total_return - self._trial_q[index])
        self.learning = dict(
            program=self.schema,
            q_before=self._trial_q.tolist(),
            q_after=self.q.tolist(),
            updated=bool(learn),
            completed=True,
        )
        self.learning["return"] = total_return
        return self.learning

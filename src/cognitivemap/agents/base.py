"""Agent 的公共基类：持有表征，执行绑定的基础动作并接收真实反馈。

Representation 保存 PDDL 规则与空间知识；BaseAgent 保存本局执行状态、
成本参数和随机流。它只解释表征中的 Navigate、Pickup、Deliver，不定义取送
程序及其展开。具体 Agent 通过 _plan 提供绑定动作；环境执行六种物理动作。
"""

from copy import deepcopy

import numpy as np

from .representation import DIRECTIONS, Representation
from ..environment import Action


class BaseAgent:
    """复用共同执行机制；下一段做什么由子类的 _plan 明确决定。"""

    def __init__(self, room_map, gamma=0.9, arrival_reward=1.0, seed=0, step_cost=0.1, item_cost=0.0):
        """每个实例拥有独立表征与随机流，空间知识可跨该实例的多局任务复用。"""
        self.representation = Representation(room_map, gamma, arrival_reward)
        self.step_cost, self.item_cost = step_cost, item_cost
        self.rng = np.random.default_rng(seed)

    def reset(self, problem):
        """接收任务事实并清空当局上下文，保留空间模型、随机流与 Agent 已学参数。"""
        self.representation.set_problem(problem)
        self.ground_action = None
        self._plan_queue = []
        self._pending_action = None
        self._last_state = deepcopy(problem.initial_state)
        self.terminated = self.representation.domain.is_goal(self._last_state, problem.goal)
        self.phase = None
        self.region = None
        self.last_interaction = None
        self.records = []
        # 保留 action_schemas 日志字段：每条记录表示一次 schema 的绑定调用。
        self.action_schemas = []
        self.learning = None

    def act(self, state):
        """推进内部展开并返回一个物理动作；重复调用直到observe前返回同一动作。

        同格Navigate在内部零步完成，随后可继续执行列表中的下一绑定动作。
        不会自动给任意Navigate补取送操作；列表由具体Agent明确提供。
        """
        if self.terminated:
            raise ValueError("任务已经结束")
        if self._pending_action is not None:
            return self._pending_action
        while self.ground_action is None:
            if not self._plan_queue:
                self._plan_queue = list(self._plan(state))
            self.ground_action = self._plan_queue.pop(0)
            if not self.representation.domain.is_applicable(state, self.ground_action):
                raise ValueError(f"绑定动作前提不满足：{self.ground_action}")
            self.action_schemas.append(
                dict(
                    name=self.ground_action.name,
                    args=self.ground_action.args,
                    start_step=len(self.records),
                    end_step=None,
                    region=self.region or "all",
                )
            )
            if self.ground_action.name == "Navigate" and state["player_pos"] == int(self.ground_action.args[1][1:]):
                self.action_schemas[-1]["end_step"] = len(self.records)
                self.ground_action = None
        if self.ground_action.name == "Navigate":
            self.phase = "navigate"
            target = int(self.ground_action.args[1][1:])
            probabilities = self.representation.mdp.action_probabilities(
                state["player_pos"], target, region=self.region or "all"
            )
            self._pending_action = Action(DIRECTIONS[int(self.rng.choice(4, p=probabilities))])
        else:
            self.phase = "interact"
            kind = {"Pickup": "PICKUP", "Deliver": "DELIVER"}[self.ground_action.name]
            self._pending_action = Action(kind, item=self.ground_action.args[0])
        return self._pending_action

    def observe(self, record):
        """依据真实位置和进度确认schema完成，保存每一物理步，包括末次交付。

        反馈只消费一次，不能把发出取送指令当成成功。符号推演result不在这里调用。
        程序收益稍后按这些真实记录结算；内部到达奖励不会进入本记录。
        """
        if record.index != len(self.records) or record.action != self._pending_action:
            raise ValueError("反馈与当前待执行动作或物理步编号不一致")
        self.records.append(deepcopy(record))
        self._last_state = deepcopy(record.next_state)
        self.terminated = record.terminated
        current = self.ground_action
        if current.name == "Navigate":
            completed = record.next_state["player_pos"] == int(current.args[1][1:])
        else:
            item = current.args[0]
            expected = 1 if current.name == "Pickup" else 2
            completed = record.next_state["progress"][item] == expected
            if completed:
                self.last_interaction = dict(
                    name=current.name, item=item, target=record.next_state["player_pos"], step=record.index
                )
        if completed:
            self.action_schemas[-1]["end_step"] = len(self.records)
            self.ground_action = None
        self._pending_action = None

    def _plan(self, state):
        """由子类返回下一段 GroundAction 列表；基类不预设任务选择策略。"""
        raise NotImplementedError("具体 Agent 必须实现 _plan，明确下一段绑定动作")

    def finish_trial(self, learn=True):
        """默认仅结算真实回报；有学习规则的子类自行实现程序收益归属及更新。"""
        if not self.terminated:
            return None
        if self.learning is None:
            self.learning = {
                "return": float(sum(record.reward for record in self.records)),
                "updated": False,
                "completed": True,
            }
        return self.learning

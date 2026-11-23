"""三类 Agent 共用的基础 action schema 执行器。

Agent 只接收任务、观察和物理反馈；不保存或调用环境对象。
基类执行子类给出的基础 schema 列表，程序如何展开由各子类定义。
"""

from copy import deepcopy

import numpy as np

from .model import ActionSchema, DIRECTIONS, Domain, SpatialMDP
from ...environment import Action


class BaseAgent:
    """共用三种 schema 与空间模型；自主选择规则由子类的 _plan 提供。

    act只产生一个物理动作，observe只接收真实反馈。导航目标、操作完成、
    程序承诺和学习均属于Agent；环境不需要知道这些内部上下文。
    """

    def __init__(self, room_map, gamma=0.9, arrival_reward=1.0, seed=0, step_cost=0.1, item_cost=0.0):
        """构建已知空间模型与独立随机流；成本参数是Agent对环境成本的认识。"""
        self.mdp = SpatialMDP(room_map, gamma, arrival_reward)
        self.step_cost, self.item_cost = step_cost, item_cost
        self.rng = np.random.default_rng(seed)
        self.problem = None

    def reset(self, problem):
        """接收任务事实并清空当局上下文，保留空间模型、随机流与子类已学参数。"""
        self.problem = problem
        self.domain = Domain(problem.matches)
        self.action_schema = None
        self._plan_queue = []
        self._pending_action = None
        self._last_state = deepcopy(problem.initial_state)
        self.terminated = self.domain.is_goal(self._last_state, problem.goal)
        self.program = self.target = self.interaction = self.phase = None
        self.region = None
        self.last_interaction = None
        self.records = []
        self.action_schemas = []
        self.decisions = []
        self.learning = None

    def refinements(self, state, context=None):
        """列出当前允许的下一步展开；子类提供程序约束，枚举本身不抽样。"""
        raise NotImplementedError

    def _plan(self, state):
        """选择一个展开并返回基础schema列表；基类不额外规定选择偏好。"""
        raise NotImplementedError

    def choose_target(self, state, candidates, region="all"):
        """共享B=1成本比较：下一次导航加一次交互，最小成本并列时均匀抽样。

        同时保存候选成本，供子类添加程序上下文。这里不执行实际动作，
        也不累计预测奖励到真实学习回报中。
        """
        load = sum(value == 1 for value in state["progress"].values())
        scored = []
        for target in candidates:
            if region == "all":
                steps = self.mdp.expected_steps(target["target"], self.step_cost, self.item_cost, load)
            else:
                steps = self.mdp.expected_steps(target["target"], self.step_cost, self.item_cost, load, region=region)
            cost = (self.step_cost + self.item_cost * load) * (steps[state["player_pos"]] + 1)
            scored.append({**target, "cost": float(cost)})
        costs = np.array([candidate["cost"] for candidate in scored])
        best = np.flatnonzero(np.isclose(costs, costs.min(), rtol=1e-12, atol=0))
        selected = scored[int(self.rng.choice(best))]
        self.program, self.target = selected["program"], selected["target"]
        item, cell = selected["item"], f"c{self.target}"
        name = "Pickup" if self.program == "CollectItem" else "Deliver"
        self.interaction = ActionSchema(name, (item, cell))
        self.decisions.append(
            dict(
                step=len(self.records),
                player_pos=state["player_pos"],
                progress=state["progress"].copy(),
                load=load,
                candidates=scored,
                selected=selected.copy(),
            )
        )
        return [ActionSchema("Navigate", (f"c{state['player_pos']}", cell)), self.interaction]

    def act(self, state):
        """推进内部展开并返回一个物理动作；重复调用直到observe前返回同一动作。

        同格Navigate在内部零步完成，随后可继续执行列表中的下一schema。
        基类不会自动给任意Navigate补取送操作；列表由子类明确提供。
        """
        if self.terminated:
            raise ValueError("任务已经结束")
        if self._pending_action is not None:
            return self._pending_action
        while self.action_schema is None:
            if not self._plan_queue:
                self._plan_queue = list(self._plan(state))
            self.action_schema = self._plan_queue.pop(0)
            if not self.domain.applicable(state, self.action_schema):
                raise ValueError(f"action schema前提不满足：{self.action_schema}")
            self.action_schemas.append(
                dict(
                    name=self.action_schema.name,
                    args=self.action_schema.args,
                    start_step=len(self.records),
                    end_step=None,
                    region=self.region or "all",
                )
            )
            if self.action_schema.name == "Navigate" and state["player_pos"] == int(self.action_schema.args[1][1:]):
                self.action_schemas[-1]["end_step"] = len(self.records)
                self.action_schema = None
        if self.action_schema.name == "Navigate":
            self.phase = "navigate"
            target = int(self.action_schema.args[1][1:])
            load = sum(value == 1 for value in state["progress"].values())
            probabilities = self.mdp.action_probabilities(
                state["player_pos"], target, self.step_cost, self.item_cost, load, region=self.region or "all"
            )
            self._pending_action = Action(DIRECTIONS[int(self.rng.choice(4, p=probabilities))])
        else:
            self.phase = "interact"
            self._pending_action = Action(
                "PICKUP" if self.action_schema.name == "Pickup" else "DELIVER", item=self.action_schema.args[0]
            )
        return self._pending_action

    def observe(self, record):
        """依据真实位置和进度确认schema完成，保存每一物理步，包括末次交付。

        反馈只消费一次，不能把发出取送指令当成成功。预测模型predict不在这里调用。
        程序收益稍后按这些真实记录结算；内部到达奖励不会进入本记录。
        """
        if record.index != len(self.records) or record.action != self._pending_action:
            raise ValueError("反馈与当前待执行动作或物理步编号不一致")
        self.records.append(deepcopy(record))
        self._last_state = deepcopy(record.next_state)
        self.terminated = record.terminated
        current = self.action_schema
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
            self.action_schema = None
        self._pending_action = None

    def finish_trial(self, learn=True):
        """基类只结算真实反馈；Basic无学习，学习型子类在终局实现各自Q更新。"""
        if not self.terminated:
            return None
        if self.learning is None:
            self.learning = {
                "return": float(sum(record.reward for record in self.records)),
                "updated": False,
                "completed": True,
            }
        return self.learning

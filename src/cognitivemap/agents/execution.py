"""三个 Agent 共用的工作绑定、物理动作执行与真实反馈处理。

表征对象只保存规则和空间模型；这里的函数显式操作传入 Agent 的执行状态。
三个具体 Agent 自行决定程序和候选目标，再复用这些函数完成同一段工作。
没有公共 Agent 基类，也不额外创建执行状态对象。
"""

from copy import deepcopy

import numpy as np

from .representation import DIRECTIONS
from ..environment import Action


def reset(agent, problem):
    """接收任务事实并清空当局上下文，保留空间模型、随机流与 Agent 已学参数。"""
    agent.representation.set_problem(problem)
    agent.ground_action = None
    agent._plan_queue = []
    agent._pending_action = None
    agent._last_state = deepcopy(problem.initial_state)
    agent.terminated = agent.representation.domain.is_goal(agent._last_state, problem.goal)
    agent.program = agent.target = agent.interaction = agent.phase = None
    agent.region = None
    agent.last_interaction = None
    agent.records = []
    # 保留 action_schemas 日志字段：每条记录表示一次 schema 的绑定调用。
    agent.action_schemas = []
    agent.decisions = []
    agent.learning = None


def work_targets(agent, state):
    """将基础交互候选组织成 Agent 的取送工作；程序名称不进入 PDDL 规则。"""
    return [
        dict(
            program="CollectItem" if schema.name == "Pickup" else "DeliverItem",
            item=schema.args[0],
            target=int(schema.args[1][1:]),
        )
        for schema in agent.representation.domain.candidate_interactions(state)
    ]


def choose_target(agent, state, candidates, region="all"):
    """共享B=1成本比较：下一次导航加一次交互，最小成本并列时均匀抽样。

    同时保存候选成本，供各 Agent 添加程序上下文。这里不执行实际动作，
    也不累计预测奖励到真实学习回报中。
    """
    load = sum(value == 1 for value in state["progress"].values())
    scored = []
    for target in candidates:
        steps = agent.representation.mdp.expected_steps(target["target"], region=region)
        cost = (agent.step_cost + agent.item_cost * load) * (steps[state["player_pos"]] + 1)
        scored.append({**target, "cost": float(cost)})
    costs = np.array([candidate["cost"] for candidate in scored])
    best = np.flatnonzero(np.isclose(costs, costs.min(), rtol=1e-12, atol=0))
    selected = scored[int(agent.rng.choice(best))]
    agent.program, agent.target = selected["program"], selected["target"]
    item, cell = selected["item"], f"c{agent.target}"
    name = "Pickup" if agent.program == "CollectItem" else "Deliver"
    agent.interaction = agent.representation.domain.ground(name, item, cell)
    agent.decisions.append(
        dict(
            step=len(agent.records),
            player_pos=state["player_pos"],
            progress=state["progress"].copy(),
            load=load,
            candidates=scored,
            selected=selected.copy(),
        )
    )
    return [agent.representation.domain.ground("Navigate", f"c{state['player_pos']}", cell), agent.interaction]


def act(agent, state):
    """推进内部展开并返回一个物理动作；重复调用直到observe前返回同一动作。

    同格Navigate在内部零步完成，随后可继续执行列表中的下一绑定动作。
    不会自动给任意Navigate补取送操作；列表由具体Agent明确提供。
    """
    if agent.terminated:
        raise ValueError("任务已经结束")
    if agent._pending_action is not None:
        return agent._pending_action
    while agent.ground_action is None:
        if not agent._plan_queue:
            agent._plan_queue = list(agent._plan(state))
        agent.ground_action = agent._plan_queue.pop(0)
        if not agent.representation.domain.is_applicable(state, agent.ground_action):
            raise ValueError(f"绑定动作前提不满足：{agent.ground_action}")
        agent.action_schemas.append(
            dict(
                name=agent.ground_action.name,
                args=agent.ground_action.args,
                start_step=len(agent.records),
                end_step=None,
                region=agent.region or "all",
            )
        )
        if agent.ground_action.name == "Navigate" and state["player_pos"] == int(agent.ground_action.args[1][1:]):
            agent.action_schemas[-1]["end_step"] = len(agent.records)
            agent.ground_action = None
    if agent.ground_action.name == "Navigate":
        agent.phase = "navigate"
        target = int(agent.ground_action.args[1][1:])
        probabilities = agent.representation.mdp.action_probabilities(
            state["player_pos"], target, region=agent.region or "all"
        )
        agent._pending_action = Action(DIRECTIONS[int(agent.rng.choice(4, p=probabilities))])
    else:
        agent.phase = "interact"
        agent._pending_action = Action(
            "PICKUP" if agent.ground_action.name == "Pickup" else "DELIVER", item=agent.ground_action.args[0]
        )
    return agent._pending_action


def observe(agent, record):
    """依据真实位置和进度确认schema完成，保存每一物理步，包括末次交付。

    反馈只消费一次，不能把发出取送指令当成成功。符号推演result不在这里调用。
    程序收益稍后按这些真实记录结算；内部到达奖励不会进入本记录。
    """
    if record.index != len(agent.records) or record.action != agent._pending_action:
        raise ValueError("反馈与当前待执行动作或物理步编号不一致")
    agent.records.append(deepcopy(record))
    agent._last_state = deepcopy(record.next_state)
    agent.terminated = record.terminated
    current = agent.ground_action
    if current.name == "Navigate":
        completed = record.next_state["player_pos"] == int(current.args[1][1:])
    else:
        item = current.args[0]
        expected = 1 if current.name == "Pickup" else 2
        completed = record.next_state["progress"][item] == expected
        if completed:
            agent.last_interaction = dict(
                name=current.name, item=item, target=record.next_state["player_pos"], step=record.index
            )
    if completed:
        agent.action_schemas[-1]["end_step"] = len(agent.records)
        agent.ground_action = None
    agent._pending_action = None

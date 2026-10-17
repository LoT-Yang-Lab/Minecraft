"""固定 SR 执行规则下的精确剩余任务价值。"""

from itertools import product

import numpy as np

from .schemas import SCHEMAS, eligible_goals


def build_navigation_steps(sr):
    """求每个起点到目标的期望移动步数，不包含交互。"""
    count = len(sr.neighbors)
    steps = np.zeros((count, count), dtype=np.float64)
    for goal in range(count):
        transition = np.zeros((count, count), dtype=np.float64)
        for pos, neighbors in enumerate(sr.neighbors):
            if pos != goal:
                transition[pos, list(neighbors)] = sr.get_action_probs(pos, goal)
        remaining = np.asarray([pos for pos in range(count) if pos != goal])
        steps[remaining, goal] = np.linalg.solve(
            np.eye(count - 1) - transition[np.ix_(remaining, remaining)],
            np.ones(count - 1),
        )
    return steps


def build_normative_values(env, sr, navigation_steps, schema_cost=0.0):
    """计算入口 schema 的完整剩余收益，内部选择 SR 价值最大的合法目标。"""
    count = len(sr.neighbors)
    values = np.zeros((count, 27, len(SCHEMAS)), dtype=np.float64)
    states = sorted(product(range(3), repeat=3), key=sum, reverse=True)

    for progress in states:
        index = 9 * progress[0] + 3 * progress[1] + progress[2]
        if index == 26:
            continue
        for pos in range(count):
            for schema_index, schema in enumerate(SCHEMAS):
                goals = eligible_goals(schema, progress)
                scores = sr.get_goal_values(pos, [env.targets[goal] for goal in goals])
                ties = np.flatnonzero(np.isclose(scores, scores.max(), rtol=0, atol=1e-10))
                returns = []
                for tie in ties:
                    goal = goals[tie]
                    package = int(goal[1]) - 1
                    target = env.targets[goal]
                    steps = navigation_steps[pos, target] + 1
                    next_progress = list(progress)
                    next_progress[package] += 1
                    if schema == "Package-all" and progress[package] == 0:
                        delivery = env.targets[f"B{package + 1}"]
                        steps += navigation_steps[target, delivery] + 1
                        target = delivery
                        next_progress[package] = 2
                    next_index = 9 * next_progress[0] + 3 * next_progress[1] + next_progress[2]
                    reward = -env.step_cost * steps
                    if next_index == 26:
                        reward += env.completion_bonus
                    returns.append(reward + values[target, next_index, schema_index])
                values[pos, index, schema_index] = np.mean(returns)
    # 递归表只含环境收益，入口成本在完整剩余价值上扣一次。
    values[:, :26] -= schema_cost
    return values

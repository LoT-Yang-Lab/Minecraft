"""历史单目标执行模型：固定 SR 执行规则下的精确剩余任务价值。"""

from itertools import product
from functools import lru_cache

import numpy as np

from .schemas import SCHEMAS, SCHEMA_UNITS, eligible_goals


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


def build_normative_values(env, sr, navigation_steps, cognitive_cost=0.02):
    """按 SR 规则计算剩余收益，每次非终态入口扣一次该模式的固定认知成本。"""
    count = len(sr.neighbors)
    values = np.zeros((count, 27, len(SCHEMAS)), dtype=np.float64)
    states = sorted(product(range(3), repeat=3), key=sum, reverse=True)

    for progress in states:
        index = 9 * progress[0] + 3 * progress[1] + progress[2]
        if index == 26:
            continue
        for schema_index, schema in enumerate(SCHEMAS):
            goals = eligible_goals(schema, progress)
            targets = [env.targets[goal] for goal in goals]
            scores = sr.get_goal_values(slice(None), targets)
            ties = np.isclose(scores, scores.max(axis=1, keepdims=True), rtol=0, atol=1e-10)
            returns = []
            for goal, target in zip(goals, targets):
                package = int(goal[1]) - 1
                steps = navigation_steps[:, target] + 1
                next_progress = list(progress)
                next_progress[package] += 1
                if schema == "Package-all" and progress[package] == 0:
                    delivery = env.targets[f"B{package + 1}"]
                    steps = steps + navigation_steps[target, delivery] + 1
                    target = delivery
                    next_progress[package] = 2
                next_index = 9 * next_progress[0] + 3 * next_progress[1] + next_progress[2]
                reward = -env.step_cost * steps
                if next_index == 26:
                    reward = reward + env.completion_bonus
                returns.append(reward + values[target, next_index, schema_index])
            # 各起点独立按相同规则选择目标，同时计算以免逐格重复递归。
            values[:, index, schema_index] = (np.stack(returns, axis=1) * ties).sum(axis=1) / ties.sum(axis=1)
    # 递归表只含环境收益，入口成本在完整剩余价值上扣一次。
    penalties = np.asarray([SCHEMA_UNITS[schema] for schema in SCHEMAS]) * cognitive_cost
    values[:, :26] -= penalties
    return values


def build_initial_steps(env, sr, navigation_steps):
    """求初始状态三模式的期望总步数，含交互，不依赖收益或认知成本。"""
    @lru_cache(None)
    def remaining_steps(pos, progress, schema):
        if progress == (2, 2, 2):
            return 0.0
        goals = eligible_goals(schema, progress)
        scores = sr.get_goal_values(pos, [env.targets[goal] for goal in goals])
        best = np.isclose(scores, scores.max(), rtol=0, atol=1e-10)
        costs = []
        for goal, selected in zip(goals, best):
            if not selected:
                continue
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
            costs.append(steps + remaining_steps(target, tuple(next_progress), schema))
        return float(np.mean(costs))

    return np.asarray([remaining_steps(env.start_pos, (0, 0, 0), schema) for schema in SCHEMAS])


def build_initial_values(env, sr, navigation_steps, cognitive_cost=0.02):
    """由实际执行期望步数计算净收益，固定认知单元只扣费一次。"""
    steps = build_initial_steps(env, sr, navigation_steps)
    penalties = np.asarray([SCHEMA_UNITS[schema] for schema in SCHEMAS]) * cognitive_cost
    return env.completion_bonus - env.step_cost * steps - penalties

"""固定 SR 执行规则下的精确剩余任务价值。"""

from itertools import product

import numpy as np

from .options import eligible_goals, legal_options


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


def build_normative_values(env, sr, options, navigation_steps, option_cost=1.0):
    """按进度逆序计算期望收益，每启动一个 option 扣一次成本。"""
    count = len(sr.neighbors)
    values = np.full((count, 27, len(options)), -np.inf, dtype=np.float64)
    best = np.zeros((count, 27), dtype=np.float64)
    batch = np.zeros((count, 27), dtype=np.float64)
    states = sorted(product(range(3), repeat=3), key=sum, reverse=True)

    for progress in states:
        index = 9 * progress[0] + 3 * progress[1] + progress[2]
        if index == 26:
            continue
        legal = legal_options(options, progress)
        for pos in range(count):
            for option_index, option in enumerate(options):
                if option not in legal:
                    continue
                if option == "Batch":
                    goals = eligible_goals(option, progress)
                    distances = np.asarray([env.distances[pos, env.targets[goal]] for goal in goals])
                    ties = np.flatnonzero(distances == distances.min())
                    returns = []
                    for tie in ties:
                        goal = goals[tie]
                        target = env.targets[goal]
                        next_progress = list(progress)
                        next_progress[int(goal[1]) - 1] += 1
                        next_index = 9 * next_progress[0] + 3 * next_progress[1] + next_progress[2]
                        reward = -env.step_cost * (navigation_steps[pos, target] + 1)
                        if next_index == 26:
                            reward += env.completion_bonus
                        returns.append(reward + batch[target, next_index])
                    batch[pos, index] = np.mean(returns)
                    # batch 表仅保存内部事件收益，内部换目标不再启动 option。
                    values[pos, index, option_index] = batch[pos, index] - option_cost
                else:
                    package = int(option[1]) - 1
                    next_progress = list(progress)
                    if option.startswith("P"):
                        pickup = env.targets[f"A{package + 1}"]
                        target = env.targets[f"B{package + 1}"]
                        steps = navigation_steps[pos, pickup] + navigation_steps[pickup, target] + 2
                        next_progress[package] = 2
                    else:
                        target = env.targets[option]
                        steps = navigation_steps[pos, target] + 1
                        next_progress[package] += 1
                    next_index = 9 * next_progress[0] + 3 * next_progress[1] + next_progress[2]
                    reward = -env.step_cost * steps
                    if next_index == 26:
                        reward += env.completion_bonus
                    values[pos, index, option_index] = reward - option_cost + best[target, next_index]
            best[pos, index] = values[pos, index].max()
    return values

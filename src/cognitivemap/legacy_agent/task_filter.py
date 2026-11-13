"""历史单目标执行模型：按固定模式的 SR 期望收益和全部贪心分支筛选基础任务。"""

from functools import lru_cache

import numpy as np

from cognitivemap.task.optimal import CLASSES, EVENT_SEQUENCES, sequence_type

from .normative import build_initial_steps
from .schemas import SCHEMAS, SCHEMA_UNITS, eligible_goals


def greedy_sequences(sr, start_pos, targets, schema):
    """枚举全部目标价值并列分支；Package 对已取包裹保持交付承诺。"""
    @lru_cache(None)
    def remaining(pos, progress, package=None):
        if progress == (2, 2, 2):
            return ((),)
        goals = eligible_goals(schema, progress, package)
        scores = sr.get_goal_values(pos, [targets[goal] for goal in goals])
        best = np.isclose(scores, scores.max(), rtol=0, atol=1e-10)
        sequences = []
        for goal, selected in zip(goals, best):
            if not selected:
                continue
            item = int(goal[1]) - 1
            following = list(progress)
            following[item] += 1
            committed = item if schema == "Package-all" and following[item] == 1 else None
            sequences.extend(
                (goal,) + suffix
                for suffix in remaining(targets[goal], tuple(following), committed)
            )
        return tuple(sequences)

    return remaining(start_pos, (0, 0, 0))


def classify_execution(env, sr, navigation_steps, optimal_class, cognitive_cost=0.02):
    """保留唯一收益最优模式及其全部执行序列均与全局类别一致的任务。"""
    steps = build_initial_steps(env, sr, navigation_steps)
    units = np.asarray([SCHEMA_UNITS[schema] for schema in SCHEMAS])
    rewards = env.completion_bonus - env.step_cost * steps - cognitive_cost * units
    best = np.flatnonzero(np.isclose(rewards, rewards.max(), rtol=0, atol=1e-10))
    result = {
        "greedy_best_mode": "mixed",
        "greedy_sequence_ids": (),
        "greedy_types": (),
        "greedy_sequence_count": 0,
        "greedy_margin": float(np.sort(rewards)[-1] - np.sort(rewards)[-2]),
        **{f"greedy_steps_{name}": float(steps[i]) for i, name in enumerate(CLASSES)},
        **{f"greedy_reward_{name}": float(rewards[i]) for i, name in enumerate(CLASSES)},
        "accepted": 0,
        "class": "excluded",
        "exclusion_reason": "greedy_tie",
    }
    if len(best) != 1:
        return result

    winner = int(best[0])
    mode = CLASSES[winner]
    sequences = greedy_sequences(sr, env.start_pos, env.targets, SCHEMAS[winner])
    types = {sequence_type(sequence) for sequence in sequences}
    result.update(
        greedy_best_mode=mode,
        greedy_sequence_ids=tuple(sorted(EVENT_SEQUENCES.index(sequence) + 1 for sequence in sequences)),
        greedy_types=tuple(name for name in CLASSES if name in types),
        greedy_sequence_count=len(sequences),
    )
    if mode != optimal_class:
        result["exclusion_reason"] = "greedy_mode_mismatch"
    elif types != {optimal_class}:
        result["exclusion_reason"] = "greedy_structure_mismatch"
    else:
        result.update(accepted=1, **{"class": optimal_class}, exclusion_reason="")
    return result

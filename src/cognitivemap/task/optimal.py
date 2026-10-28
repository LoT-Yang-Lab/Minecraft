"""枚举合法事件顺序，并按全部最优顺序判定任务的结构类别。"""

from itertools import permutations

import numpy as np


EVENTS = ("A1", "A2", "A3", "B1", "B2", "B3")
CLASSES = ("package", "batch", "free")
EVENT_SEQUENCES = tuple(
    sequence
    for sequence in permutations(EVENTS)
    if all(sequence.index(f"A{i}") < sequence.index(f"B{i}") for i in range(1, 4))
)


def sequence_type(sequence):
    """把合法顺序划为三个相邻配对块、先取后送或其余结构。"""
    if all(sequence[i].startswith("A") and sequence[i + 1] == f"B{sequence[i][1]}" for i in (0, 2, 4)):
        return "package"
    if all(event.startswith("A") for event in sequence[:3]):
        return "batch"
    return "free"


SEQUENCE_TYPES = tuple(sequence_type(sequence) for sequence in EVENT_SEQUENCES)
SEQUENCE_INDICES = np.array([[EVENTS.index(event) for event in sequence] for sequence in EVENT_SEQUENCES])
TYPE_MASKS = {name: np.array([kind == name for kind in SEQUENCE_TYPES]) for name in CLASSES}


def sequence_moves(distances, start, targets):
    """返回全部90个顺序从起点到六目标的最短移动数，不含交互。"""
    positions = np.array([targets[event] for event in EVENTS])
    routes = positions[SEQUENCE_INDICES]
    return distances[start, routes[:, 0]] + distances[routes[:, :-1], routes[:, 1:]].sum(axis=1)


def classify_task(distances, start, targets):
    """保留全部最优事件顺序；只有其类型唯一时才归入对应纯类。"""
    moves = sequence_moves(distances, start, targets)
    minimum = int(moves.min())
    best_indices = np.flatnonzero(moves == minimum)
    optimal_types = tuple(name for name in CLASSES if any(TYPE_MASKS[name][best_indices]))
    return {
        "min_moves": minimum,
        "total_steps": minimum + len(EVENTS),
        **{f"min_{name}": int(moves[TYPE_MASKS[name]].min()) for name in CLASSES},
        "optimal_count": len(best_indices),
        "optimal_types": optimal_types,
        "class": optimal_types[0] if len(optimal_types) == 1 else "mixed",
        "optimal_sequence_ids": tuple(int(index) + 1 for index in best_indices),
    }


def classify_costs(distances, start, targets, step_cost=0.1, cognitive_cost=0.16):
    """各模式内部精确规划后比较总成本；Free可使用全部90条合法顺序。"""
    moves = sequence_moves(distances, start, targets)
    masks = (TYPE_MASKS["package"], TYPE_MASKS["batch"], np.ones(len(moves), dtype=bool))
    minima = np.asarray([moves[mask].min() for mask in masks])
    steps = minima + len(EVENTS)
    costs = step_cost * steps + cognitive_cost * np.asarray([3, 2, 6])
    best = np.isclose(costs, costs.min(), rtol=0, atol=1e-10)
    modes = tuple(name for name, selected in zip(CLASSES, best) if selected)
    sequences = [tuple(int(i) + 1 for i in np.flatnonzero(mask & (moves == minimum)))
                 for mask, minimum in zip(masks, minima)]
    return {
        "optimal_mode": modes[0] if len(modes) == 1 else "mixed",
        "optimal_modes": modes,
        **{f"mode_{name}_steps": int(steps[i]) for i, name in enumerate(CLASSES)},
        **{f"mode_{name}_cost": float(costs[i]) for i, name in enumerate(CLASSES)},
        **{f"mode_{name}_sequence_ids": sequences[i] for i, name in enumerate(CLASSES)},
        "cost_optimal_sequence_ids": tuple(sorted({index for ids, selected in zip(sequences, best)
                                                   if selected for index in ids})),
        "mode_margin": float(np.sort(costs)[1] - costs.min()),
    }


def classify_cost_interval(distances, start, targets, step_cost=0.1, cost_range=(0.0, 0.1)):
    """保留整个认知费区间均严格占优的序列结构；Free指其余48种结构。"""
    result = classify_task(distances, start, targets)
    steps = np.asarray([result[f"min_{kind}"] + len(EVENTS) for kind in CLASSES])
    costs = step_cost * steps + np.asarray(cost_range)[:, None] * np.asarray([3, 2, 6])
    best = np.isclose(costs, costs.min(axis=1, keepdims=True), rtol=0, atol=1e-10)
    winners = costs.argmin(axis=1)
    unique = best.sum(axis=1) == 1
    accepted = bool(unique.all() and winners[0] == winners[1])
    kind = CLASSES[winners[0]] if accepted else "excluded"
    # 与每个竞争结构的成本差是仿射函数，区间内最小领先差在端点取得。
    gaps = costs - costs[:, winners[0], None]
    margin = float(np.delete(gaps, winners[0], axis=1).min())
    return {
        **result,
        "structure_class": result["class"],
        "class": kind,
        "robust_class": kind,
        "accepted": int(accepted),
        "exclusion_reason": "" if accepted else ("endpoint_tie" if not unique.all() else "class_switch"),
        "interval_lower_class": CLASSES[winners[0]] if unique[0] else "mixed",
        "interval_upper_class": CLASSES[winners[1]] if unique[1] else "mixed",
        "interval_min_margin": margin,
        **{f"lower_cost_{name}": float(costs[0, i]) for i, name in enumerate(CLASSES)},
        **{f"upper_cost_{name}": float(costs[1, i]) for i, name in enumerate(CLASSES)},
    }

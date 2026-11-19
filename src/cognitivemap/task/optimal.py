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



def sequence_costs(distances, starts, positions):
    """批量枚举90条合法顺序，返回三类最短移动数与相对其他类的优势。

    三个互斥类别依次含6、36、48条顺序。内部 free 标签表示其余48条
    Mixed结构，不表示可覆盖全部90条顺序的旧Free程序。
    """
    routes = np.asarray(positions)[:, SEQUENCE_INDICES]
    starts = np.asarray(starts).reshape(-1, 1)
    moves = distances[starts, routes[:, :, 0]] + distances[routes[:, :, :-1], routes[:, :, 1:]].sum(axis=2)
    costs = np.column_stack([moves[:, TYPE_MASKS[name]].min(axis=1) for name in CLASSES])
    deltas = np.column_stack([np.delete(costs, i, axis=1).min(axis=1) - costs[:, i] for i in range(3)])
    return costs, deltas

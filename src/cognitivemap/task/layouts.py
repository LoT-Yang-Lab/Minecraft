"""外围九房间的占位布局和配对布局枚举；中央 L10 固定为起点。"""

from itertools import combinations, permutations

from .optimal import EVENTS


def enumerate_layouts():
    """枚举 1680 个互异 A、B、空房间占位布局，编号从一开始。"""
    layouts = []
    rooms = tuple(range(9))
    for a_rooms in combinations(rooms, 3):
        remaining = tuple(room for room in rooms if room not in a_rooms)
        for b_rooms in combinations(remaining, 3):
            layouts.append({
                "layout_id": len(layouts) + 1,
                "a_rooms": a_rooms,
                "b_rooms": b_rooms,
                "empty_rooms": tuple(room for room in remaining if room not in b_rooms),
            })
    return layouts


def enumerate_trials(layouts=None):
    """每个占位布局按排序后的 A 和六种 B 配对生成具体布局。"""
    if layouts is None:
        layouts = enumerate_layouts()
    trial_id = 0
    for layout in layouts:
        for pairing_id, b_rooms in enumerate(permutations(layout["b_rooms"]), 1):
            targets = dict(zip(EVENTS, (*layout["a_rooms"], *b_rooms)))
            trial_id += 1
            yield {
                "layout_id": layout["layout_id"],
                "pairing_id": pairing_id,
                "trial_id": trial_id,
                "player": 9,
                **targets,
            }

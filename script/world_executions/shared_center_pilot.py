"""仅用于复现实验档案 invalid_pilot_shared_center_cell 的房间中心摆放方式。"""

from cognitivemap.environment import Problem, RoomMap
from script.world_executions.worlds import CELL_FIELDS


def make_shared_center_pilot_problem(row: dict, room_map: RoomMap) -> Problem:
    """由历史排程重建任务。同一房间的不同端点使用同一个中心格。"""
    centers = {room: room_map.cell_ids[tuple(xy)] for room, xy in room_map.layout["rooms"].items()}
    for field in CELL_FIELDS:
        room = row[field.removeprefix("cell_")]
        if field in row and row[field] != centers[room]:
            raise ValueError("历史同中心格试跑无法重放含非中心交互格的排程")
    state = {
        "player_pos": centers["L0"],
        "progress": {"a": 0, "b": 0, "c": 0},
        "item_positions": {item: centers[row[f"p_{item}"]] for item in "abc"},
        "target_positions": {f"goal{item}": centers[row[f"d_{item}"]] for item in "abc"},
    }
    return Problem(state, name=f"world_{row['world_id']}")

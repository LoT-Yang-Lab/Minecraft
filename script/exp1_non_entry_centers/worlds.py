"""实验一入口留空题库的固定地图、六个取送点和执行初态。"""

import json
from itertools import combinations
from typing import NamedTuple

from cognitivemap.environment import DEFAULT_MAP_PATH, Problem, RoomMap


CELL_FIELDS = tuple(f"cell_{kind}_{item}" for kind in ("p", "d") for item in "abc")


class World(NamedTuple):
    """rooms 依次为物品 a、b、c 的取件房间和对应三个送达房间。"""

    world_id: int
    rooms: tuple[str, ...]
    cells: tuple[int, ...] | None = None


def room_neighbors(room_map: RoomMap) -> dict[str, set[str]]:
    """从环境的真实格子动作读取所有可直接跨门到达的房间。"""
    neighbors = {room: set() for room in room_map.room_cells}
    for cell, room in room_map.cell_rooms.items():
        for action in room_map.actions(cell):
            target = room_map.cell_rooms[room_map.move(cell, action)]
            if target != room:
                neighbors[room].add(target)
    return neighbors


def load_map() -> RoomMap:
    """加载实验专用地图，确认区域内、中心和跨区的 15 对门都可双向通行。"""
    room_map = RoomMap(json.loads(DEFAULT_MAP_PATH.read_text(encoding="utf-8")))
    regions = {"R1": ["L1", "L2", "L3"], "R2": ["L4", "L5", "L6"], "R3": ["L7", "L8", "L9"]}
    if room_map.layout["player_room"] != "L0" or room_map.layout["regions"] != regions:
        raise ValueError("实验一要求起点为 L0，三区依次为 L1–L3、L4–L6、L7–L9")

    edges = [("L0", "L1"), ("L0", "L4"), ("L0", "L7"), ("L2", "L4"), ("L5", "L7"), ("L8", "L1")]
    for rooms in regions.values():
        edges.extend(combinations(rooms, 2))
    expected = {room: set() for room in ("L0", *room_map.room_regions)}
    for a, b in edges:
        expected[a].add(b)
        expected[b].add(a)
    if room_neighbors(room_map) != expected:
        raise ValueError(f"实验一地图的房间连接与指定的 15 对门不一致：{DEFAULT_MAP_PATH}")
    return room_map


def make_problem(world: World, room_map: RoomMap) -> Problem:
    """从保存的六个格子建立任务。只给出房间时按各房中心格还原。"""
    centers = room_map.layout["rooms"]
    cells = world.cells
    if cells is None:
        cells = tuple(room_map.cell_ids[tuple(centers[room])] for room in world.rooms)
    if len(cells) != 6 or len(set(cells)) != 6:
        raise ValueError("三个取件点与三个送达点必须分别占六个不同格子")
    if any(room_map.cell_rooms.get(cell) != room for room, cell in zip(world.rooms, cells, strict=True)):
        raise ValueError("交互格必须位于为该端点指定的房间")
    state = {
        "player_pos": room_map.cell_ids[tuple(centers["L0"])],
        "progress": {"a": 0, "b": 0, "c": 0},
        "item_positions": dict(zip(("a", "b", "c"), cells[:3], strict=True)),
        "target_positions": dict(zip(("goala", "goalb", "goalc"), cells[3:], strict=True)),
    }
    return Problem(state, name=f"world_{world.world_id}")

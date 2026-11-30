"""实验一的格子地图。布局生成、理论房间距离和实际执行共用同一组物理门。"""

import json
from itertools import combinations
from pathlib import Path

from cognitivemap.environment import RoomMap


MAP_PATH = Path(__file__).resolve().parents[2] / "data/maps/exp1/grid_layout.json"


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
    room_map = RoomMap(json.loads(MAP_PATH.read_text(encoding="utf-8")))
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
        raise ValueError(f"实验一地图的房间连接与指定的 15 对门不一致：{MAP_PATH}")
    return room_map

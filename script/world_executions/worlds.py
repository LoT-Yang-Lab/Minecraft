"""按六个有身份的取送点枚举布局，并将每个布局绑定到固定地图上的六个不同格子。"""

from collections.abc import Iterator
from itertools import permutations, product
import json
from random import Random
from pathlib import Path
from typing import NamedTuple

from cognitivemap.environment import Problem, RoomMap


MAP_PATH = Path(__file__).resolve().parents[2] / "data/maps/rooms_pddl_001/grid_layout.json"


PLACEMENT_SEED = 20261126
CELL_FIELDS = tuple(f"cell_{kind}_{item}" for kind in ("p", "d") for item in "abc")


class World(NamedTuple):
    """rooms 依次为物品 a、b、c 的取件房间和对应三个送达房间。"""

    world_id: int
    rooms: tuple[str, ...]
    cells: tuple[int, ...] | None = None


def load_map() -> RoomMap:
    """直接读取本实验共用的固定地图，独立于以往采样产生的数据集。"""
    return RoomMap(json.loads(MAP_PATH.read_text(encoding="utf-8")))


def cells_from_record(row, centers) -> tuple[int, ...]:
    """从题单读取三个取件点再三个送达点；旧的单房单点题可以由中心格恢复。"""
    if any(field in row for field in CELL_FIELDS):
        cells = tuple(int(row[field]) for field in CELL_FIELDS)
    else:
        cells = tuple(centers[row[field.removeprefix("cell_")]] for field in CELL_FIELDS)
    if len(set(cells)) != 6:
        raise ValueError("题单必须能确定六个不同的交互格；同房端点须有各自的实际格子")
    return cells


def enumerate_worlds(
    room_map: RoomMap, max_per_room: int = 1, *, region_counts: tuple[int, int, int] = (2, 2, 2)
) -> Iterator[World]:
    """按六个房间编号的字典序枚举。三区端点数只规定组合，不指定哪一区多或少。"""
    if max_per_room not in (1, 2):
        raise ValueError("每房容量应为 1 或 2")
    if sorted(region_counts) not in ([2, 2, 2], [1, 2, 3]):
        raise ValueError("三区端点数须为 2–2–2 或 3–2–1")
    allowed_region_counts = set(permutations(region_counts))
    outside = sorted(room_map.room_regions, key=lambda room: int(room[1:]))
    centers = {room: room_map.cell_ids[tuple(room_map.layout["rooms"][room])] for room in outside}
    world_id = 0
    assignments = permutations(outside, 6) if max_per_room == 1 else product(outside, repeat=6)
    for rooms in assignments:
        regions = tuple(room_map.room_regions[room] for room in rooms)
        if (regions.count("R1"), regions.count("R2"), regions.count("R3")) not in allowed_region_counts:
            continue
        if max_per_room == 2 and any(rooms.count(r) > 2 for r in rooms):
            continue
        cells = [centers[r] for r in rooms]
        if len(set(rooms)) < 6:
            # 每种有编号房间分配独立采样一次。两个端点无放回取格，包含取件与送达的任意组合。
            rng = Random((PLACEMENT_SEED << 32) + world_id)
            for room in dict.fromkeys(rooms):
                indices = [i for i, r in enumerate(rooms) if r == room]
                if len(indices) == 2:
                    cells[indices[0]], cells[indices[1]] = rng.sample(sorted(room_map.room_cells[room]), 2)
        yield World(world_id, rooms, tuple(cells))
        world_id += 1


def make_problem(world: World, room_map: RoomMap) -> Problem:
    """从保存的六个格子建立任务。旧版不同房任务可由各房中心唯一还原。"""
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

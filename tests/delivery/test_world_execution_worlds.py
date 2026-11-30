"""规范筛选中的布局总数、标签身份与固定格子。"""

from collections import Counter
from itertools import permutations

import pytest

from script.world_executions.worlds import World, enumerate_worlds, load_map, make_problem


def test_enumerate_all_labelled_balanced_worlds():
    room_map = load_map()
    worlds = list(enumerate_worlds(room_map))
    rooms = [world.rooms for world in worlds]
    assert len(worlds) == len(set(rooms)) == 19_440
    assert [world.world_id for world in worlds] == list(range(len(worlds)))
    assert rooms == sorted(rooms)
    for six in rooms:
        assert "L0" not in six and len(set(six)) == 6
        assert Counter(room_map.room_regions[r] for r in six) == {"R1": 2, "R2": 2, "R3": 2}


def test_document_example_uses_fixed_room_centers_and_preserves_pairing():
    room_map = load_map()
    rooms = ("L1", "L4", "L7", "L5", "L2", "L8")  # task-design 图 2
    problem = make_problem(World(17, rooms), room_map)
    state = problem.initial_state
    assert state["progress"] == {"a": 0, "b": 0, "c": 0}
    assert state["player_pos"] == room_map.room_cells["L0"][4]
    for i, item in enumerate(("a", "b", "c")):
        assert state["item_positions"][item] == room_map.room_cells[rooms[i]][4]
        assert state["target_positions"][problem.matches[item]] == room_map.room_cells[rooms[i + 3]][4]


def test_balanced_assignments_allow_two_endpoints_per_room():
    room_map = load_map()
    worlds = list(enumerate_worlds(room_map, max_per_room=2))
    assert len(worlds) == len({world.rooms for world in worlds}) == 65_610
    assert Counter(6 - len(set(world.rooms)) for world in worlds) == {
        0: 19_440, 1: 29_160, 2: 14_580, 3: 2_430,
    }
    for world in worlds:
        assert Counter(room_map.room_regions[r] for r in world.rooms) == {"R1": 2, "R2": 2, "R3": 2}
        assert len(set(world.cells)) == 6
        for room, cell in zip(world.rooms, world.cells, strict=True):
            assert cell in room_map.room_cells[room]
            if world.rooms.count(room) == 1:
                assert cell == room_map.cell_ids[tuple(room_map.layout["rooms"][room])]


def test_shared_pickup_delivery_cell_is_rejected():
    room_map = load_map()
    rooms = ("L1", "L4", "L7", "L1", "L5", "L8")
    centers = tuple(room_map.room_cells[room][4] for room in rooms)
    with pytest.raises(ValueError, match="六个不同格子"):
        make_problem(World(0, rooms, centers), room_map)
    with pytest.raises(ValueError, match="六个不同格子"):
        make_problem(World(0, rooms), room_map)


def test_worlds_with_three_two_one_region_counts_are_distinct_and_balanced_across_rotations():
    room_map = load_map()
    counts = Counter()
    last_rooms = ()
    for i, world in enumerate(enumerate_worlds(room_map, max_per_room=2, region_counts=(3, 2, 1))):
        assert world.world_id == i and world.rooms > last_rooms
        last_rooms = world.rooms
        regions = [room_map.room_regions[r] for r in world.rooms]
        counts[tuple(regions.count(r) for r in ("R1", "R2", "R3"))] += 1
        assert max(Counter(world.rooms).values()) <= 2
        assert len(set(world.cells)) == 6
        for room, cell in zip(world.rooms, world.cells, strict=True):
            assert room_map.cell_rooms[cell] == room
            if world.rooms.count(room) == 1:
                assert cell == room_map.room_cells[room][4]
    assert counts == {order: 38_880 for order in permutations((3, 2, 1))}

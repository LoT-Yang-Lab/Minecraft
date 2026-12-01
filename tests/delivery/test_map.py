"""核对房间地图的房内移动、配对门、静态区域归属与路线连通性。"""

from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pytest

from cognitivemap.environment import DEFAULT_MAP_PATH, RoomMap
from script.basic_agent.step1_example import example_state

from tests.delivery.navigation import shortest_directions


def test_official_map_has_exp1_portals_central_start_and_ninety_connected_cells():
    """正式地图的 15 对门连接指定房间，三个入口各有四条边，全部真实格子互通。"""
    assert DEFAULT_MAP_PATH == Path(__file__).resolve().parents[2] / "data/environment/grid_layout.json"
    official = json.loads(DEFAULT_MAP_PATH.read_text())
    room_map = RoomMap(official)
    assert official["size"] == [29, 35]
    assert official["rooms"]["L0"] == [20, 17]
    assert len(room_map.cells) == 90
    assert all(len(cells) == 9 for cells in room_map.room_cells.values())

    expected = {frozenset(pair) for rooms in official["regions"].values() for pair in combinations(rooms, 2)}
    expected.update(
        frozenset(pair) for pair in (("L0", "L1"), ("L0", "L4"), ("L0", "L7"), ("L2", "L4"), ("L5", "L7"), ("L8", "L1"))
    )
    edges, endpoints, degrees = set(), set(), Counter()
    for door in official["doors"]:
        source = room_map.cell_ids[tuple(door["from"])]
        target = room_map.cell_ids[tuple(door["to"])]
        rooms = (room_map.cell_rooms[source], room_map.cell_rooms[target])
        edges.add(frozenset(rooms))
        degrees.update(rooms)
        endpoints.update((source, target))
        assert room_map.move(source, door["action"]) == target
        assert room_map.move(target, door["reverse_action"]) == source
    assert len(official["doors"]) == len(edges) == 15
    assert len(endpoints) == 30
    assert edges == expected
    assert degrees == {"L0": 3, "L1": 4, "L2": 3, "L3": 2, "L4": 4, "L5": 3, "L6": 2, "L7": 4, "L8": 3, "L9": 2}

    centers = {room: room_map.cell_ids[tuple(center)] for room, center in official["rooms"].items()}
    start = centers["L0"]
    problem = json.loads(DEFAULT_MAP_PATH.with_name("problem.json").read_text())
    initial = problem["initial_state"]
    assert initial["player_pos"] == start
    for item, pickup, destination in (("a", "L1", "L2"), ("b", "L4", "L5"), ("c", "L7", "L8")):
        assert initial["item_positions"][item] == centers[pickup]
        assert initial["target_positions"][problem["matches"][item]] == centers[destination]
    for target in range(90):
        current = start
        for direction in shortest_directions(room_map, start, target):
            current = room_map.move(current, direction)
        assert current == target


@pytest.fixture(scope="module")
def layout():
    """十房间门地图；L0/L1 的展示坐标贴邻，仍仅经配对门连通。"""
    return {
        "size": [17, 20],
        "rooms": {
            "L0": [2, 2],
            "L1": [2, 5],
            "L2": [2, 11],
            "L3": [2, 17],
            "L4": [8, 2],
            "L5": [8, 8],
            "L6": [8, 14],
            "L7": [14, 2],
            "L8": [14, 8],
            "L9": [14, 14],
        },
        "regions": {"R1": ["L1", "L2", "L3"], "R2": ["L4", "L5", "L6"], "R3": ["L7", "L8", "L9"]},
        "doors": [
            {"from": [3, 2], "action": "DOWN", "to": [1, 5], "reverse_action": "UP"},
            {"from": [2, 6], "action": "RIGHT", "to": [2, 10], "reverse_action": "LEFT"},
            {"from": [2, 12], "action": "RIGHT", "to": [2, 16], "reverse_action": "LEFT"},
            {"from": [3, 17], "action": "DOWN", "to": [7, 2], "reverse_action": "UP"},
            {"from": [8, 3], "action": "RIGHT", "to": [8, 7], "reverse_action": "LEFT"},
            {"from": [8, 9], "action": "RIGHT", "to": [8, 13], "reverse_action": "LEFT"},
            {"from": [9, 14], "action": "DOWN", "to": [13, 2], "reverse_action": "UP"},
            {"from": [14, 3], "action": "RIGHT", "to": [14, 7], "reverse_action": "LEFT"},
            {"from": [14, 9], "action": "RIGHT", "to": [14, 13], "reverse_action": "LEFT"},
        ],
    }


@pytest.fixture(scope="module")
def room_map(layout):
    """从固定布局建立可复用地图。"""
    return RoomMap(layout)


def test_shared_agent_example_uses_room_offsets_on_a_custom_map(room_map):
    """自定义布局使用另一套格号，示例的七个位置应落在指定房间的相同偏移。"""
    state = example_state(room_map)
    cells = room_map.cell_ids
    assert state["player_pos"] == cells[2, 2]
    assert state["item_positions"] == {"a": cells[14, 15], "b": cells[1, 18], "c": cells[14, 8]}
    assert state["target_positions"] == {"goala": cells[13, 2], "goalb": cells[8, 15], "goalc": cells[7, 3]}


def test_all_ninety_cells_belong_to_rooms_and_regions_have_twenty_seven_cells(layout, room_map):
    """所有格子、房间及静态区域归属均由布局准确重建。"""
    assert room_map.layout is layout
    assert len(room_map.cells) == len(room_map.cell_rooms) == 90
    assert set(room_map.room_cells) == {f"L{number}" for number in range(10)}
    expected_coordinates = set()
    for room, (row, col) in layout["rooms"].items():
        coordinates = {(row + dr, col + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)}
        expected_coordinates.update(coordinates)
        positions = {room_map.cell_ids[coordinate] for coordinate in coordinates}
        assert len(room_map.room_cells[room]) == 9
        assert set(room_map.room_cells[room]) == positions
        assert all(room_map.cell_rooms[position] == room for position in positions)
        assert all(room_map.grid[coordinate] == int(room[1:]) for coordinate in coordinates)
    np.testing.assert_array_equal(room_map.cells, sorted(expected_coordinates))
    assert np.count_nonzero(room_map.grid >= 0) == 90
    assert np.count_nonzero(room_map.grid == 0) == 9
    assert room_map.room_regions == {room: region for region, rooms in layout["regions"].items() for room in rooms}
    for region, rooms in layout["regions"].items():
        assert len(room_map.region_cells[region]) == 27
        assert set(room_map.region_cells[region]) == {
            position for room in rooms for position in room_map.room_cells[room]
        }
    assert "L0" not in room_map.room_regions
    assert not set(room_map.room_cells["L0"]) & set().union(*(set(cells) for cells in room_map.region_cells.values()))


def test_within_room_actions_move_one_cell_and_adjacent_rooms_do_not_connect(layout, room_map):
    """房内四邻接移动正常，展示上贴邻的不同房间不能直接跨越。"""
    offsets = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}
    for room, (row, col) in layout["rooms"].items():
        position = room_map.cell_ids[row, col]
        assert room_map.actions(position) == ("UP", "DOWN", "LEFT", "RIGHT")
        for action, (dr, dc) in offsets.items():
            assert room_map.move(position, action) == room_map.cell_ids[row + dr, col + dc]
        for position in room_map.room_cells[room]:
            assert "PICKUP" not in room_map.actions(position)
            with pytest.raises(ValueError):
                room_map.move(position, "PICKUP")

    # 两个展示坐标确实相邻，缺少声明门的边界仍不可跨越。
    first, second = room_map.cell_ids[2, 3], room_map.cell_ids[2, 4]
    assert room_map.cell_rooms[first] == "L0"
    assert room_map.cell_rooms[second] == "L1"
    assert "RIGHT" not in room_map.actions(first)
    assert "LEFT" not in room_map.actions(second)
    with pytest.raises(ValueError):
        room_map.move(first, "RIGHT")
    with pytest.raises(ValueError):
        room_map.move(second, "LEFT")


def test_paired_doors_transfer_in_both_directions_in_one_step(layout, room_map):
    """每对门的两个方向都只消耗一个物理步。"""
    for door in layout["doors"]:
        position = room_map.cell_ids[tuple(door["from"])]
        landing = room_map.cell_ids[tuple(door["to"])]
        forward, reverse = door["action"], door["reverse_action"]
        assert room_map.cell_rooms[position] != room_map.cell_rooms[landing]
        assert np.abs(room_map.cells[position] - room_map.cells[landing]).sum() > 1
        assert room_map.move(position, forward) == landing
        assert room_map.move(landing, reverse) == position


def test_routes_reach_all_rooms_and_detour_through_doors(layout, room_map):
    """真实移动可到达所有房间，展示上贴邻的跨房格也必须绕门。"""
    start = room_map.cell_ids[2, 2]
    for center in layout["rooms"].values():
        target = room_map.cell_ids[tuple(center)]
        position = start
        for direction in shortest_directions(room_map, start, target):
            position = room_map.move(position, direction)
        assert position == target

    position, target = room_map.cell_ids[2, 3], room_map.cell_ids[2, 4]
    directions = shortest_directions(room_map, position, target)
    assert len(directions) == 5
    for direction in directions:
        position = room_map.move(position, direction)
    assert position == target


def test_region_metadata_never_blocks_cross_region_doors(room_map):
    """跨区域以及返回中央房间的门始终可用。"""
    internal_door = room_map.cell_ids[2, 6]
    assert room_map.move(internal_door, "RIGHT") == room_map.cell_ids[2, 10]
    cross_region_door = room_map.cell_ids[3, 17]
    landing = room_map.cell_ids[7, 2]
    assert cross_region_door in room_map.region_cells["R1"]
    assert landing in room_map.region_cells["R2"]
    assert "DOWN" in room_map.actions(cross_region_door)
    assert room_map.move(cross_region_door, "DOWN") == landing
    return_to_l0 = room_map.cell_ids[1, 5]
    assert "UP" in room_map.actions(return_to_l0)
    assert room_map.move(return_to_l0, "UP") == room_map.cell_ids[3, 2]


def test_actions_always_follow_up_down_left_right_order(room_map):
    """包括新增门方向的边界格也使用稳定方向顺序。"""
    order = ("UP", "DOWN", "LEFT", "RIGHT")
    for position in range(len(room_map.cells)):
        actions = room_map.actions(position)
        assert isinstance(actions, tuple)
        assert actions == tuple(kind for kind in order if kind in actions)


def test_invalid_position_or_blocked_direction_raises_value_error(room_map):
    """无效格子与不可执行方向不会生成伪造落点。"""
    for position in (-1, len(room_map.cells)):
        with pytest.raises(ValueError, match="未知网格位置"):
            room_map.actions(position)
        with pytest.raises(ValueError):
            room_map.move(position, "UP")
    position = room_map.cell_ids[2, 5]
    for action in ("PICKUP", "DELIVER", "WAIT", "up"):
        with pytest.raises(ValueError):
            room_map.move(position, action)

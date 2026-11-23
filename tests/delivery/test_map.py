"""核对房间地图的房内移动、配对门、静态区域归属与实际最短距离。"""

import numpy as np
import pytest

from cognitivemap.delivery.environment import RoomMap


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
            assert room_map.neighbors[position] == tuple(
                room_map.move(position, action) for action in room_map.actions(position)
            )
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
        assert room_map.distances[position, landing] == room_map.distances[landing, position] == 1


def test_distances_follow_doors_instead_of_display_coordinates(room_map):
    """最短距离只沿真实房内边和门边累计。"""
    assert room_map.distances.shape == (90, 90)
    assert (room_map.distances >= 0).all()
    np.testing.assert_array_equal(np.diag(room_map.distances), np.zeros(90))
    np.testing.assert_array_equal(room_map.distances, room_map.distances.T)
    l0, l1, l2, l3 = (room_map.cell_ids[coordinate] for coordinate in ((2, 2), (2, 5), (2, 11), (2, 17)))
    assert room_map.distances[l0, l1] == 3
    assert room_map.distances[l0, l2] == 6
    assert room_map.distances[l1, l3] == 6
    # 展示图的两个贴邻格必须绕过门，物理距离并非一格。
    assert room_map.distances[room_map.cell_ids[2, 3], room_map.cell_ids[2, 4]] == 5
    assert not room_map.distances.flags.writeable
    with pytest.raises(ValueError):
        room_map.distances[l0, l1] = 99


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

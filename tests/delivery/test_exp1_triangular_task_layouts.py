"""核对参考图的房间排列，以及真实格子在房间内的绘制位置。"""

from itertools import product

import pytest

from script.exp1_cell_task_selection.plot_selected_step_gap_layouts import ROOM_CENTERS, display_cell
from script.exp1_task_selection.experiment_map import load_map


def test_triangular_rooms_and_all_cell_offsets():
    expected_rows = [("L3",), ("L1", "L2"), ("L8", "L0", "L4"), ("L9", "L7", "L5", "L6")]
    levels = sorted({y for x, y in ROOM_CENTERS.values()})
    assert len(levels) == len(expected_rows)
    for y, expected in zip(levels, expected_rows, strict=True):
        row = sorted((x, room) for room, (x, room_y) in ROOM_CENTERS.items() if room_y == y)
        assert tuple(room for x, room in row) == expected
        assert len({x for x, room in row}) == len(expected)

    room_map = load_map()
    assert len(room_map.cells) == 90
    for room, (row, col) in room_map.layout["rooms"].items():
        x, y = ROOM_CENTERS[room]
        for dr, dc in product((-1, 0, 1), repeat=2):
            cell = room_map.cell_ids[row + dr, col + dc]
            assert display_cell(room_map, cell) == pytest.approx((x + dc, y + dr))

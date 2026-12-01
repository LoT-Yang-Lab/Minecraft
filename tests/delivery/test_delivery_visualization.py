"""核对配送图的房间排列、真实格子位置和跨门轨迹。"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from cognitivemap.environment import DEFAULT_MAP_PATH, Action, DeliveryEnv, Problem, RoomMap, plot_delivery
from cognitivemap.environment import visualization
from script.exp1_non_entry_centers.step5b_plot_lambda_layouts import ROOM_CENTERS


@pytest.fixture(scope="module")
def replay():
    room_map = RoomMap(json.loads(DEFAULT_MAP_PATH.read_text()))
    cells = room_map.room_cells
    initial = {
        "player_pos": cells["L0"][4],
        "item_positions": {"a": cells["L9"][2]},
        "target_positions": {"goala": cells["L5"][6]},
        "progress": {"a": 0},
    }
    env = DeliveryEnv(room_map)
    env.reset(Problem(initial, matches={"a": "goala"}))
    env.step(Action("UP"))
    env.step(Action("UP"))
    fig = plot_delivery(env)
    try:
        fig.canvas.draw()
        yield room_map, fig.axes[0], fig.axes[1]
    finally:
        plt.close(fig)


def test_default_board_matches_the_four_lambda_rows_and_preserves_every_cell(replay):
    room_map, board, _ = replay
    centers = visualization.display_room_centers(room_map)
    assert centers == ROOM_CENTERS
    rows = (("L3",), ("L1", "L2"), ("L8", "L0", "L4"), ("L9", "L7", "L5", "L6"))
    levels = sorted({y for x, y in centers.values()})
    assert board.yaxis_inverted()
    assert len(levels) == len(rows)
    for level, row in zip(levels, rows):
        same_level = [room for room, (_, y) in centers.items() if y == level]
        assert sorted(same_level, key=lambda room: centers[room][0]) == list(row)

    segments = [line.get_xydata() for line in board.lines]
    for collection in board.collections:
        if isinstance(collection, LineCollection):
            segments.extend(collection.get_segments())
    horizontal, vertical = set(), set()
    for points in segments:
        if len(points) == 2:
            dx, dy = np.ptp(points, axis=0)
            midpoint = tuple(np.round(points.mean(axis=0), 5))
            if dx > 2 and dy == 0:
                horizontal.add(midpoint)
            if dy > 2 and dx == 0:
                vertical.add(midpoint)
    for room, (x, y) in centers.items():
        for offset in (-0.5, 0.5):
            assert (round(x, 5), round(y + offset, 5)) in horizontal
            assert (round(x + offset, 5), round(y, 5)) in vertical
        for index, cell in enumerate(room_map.room_cells[room]):
            dr, dc = divmod(index, 3)
            assert visualization.cell_xy(room_map, centers, cell) == pytest.approx((x + dc - 1, y + dr - 1))


def test_off_center_pickup_and_dropoff_use_paired_square_and_ring(replay):
    _, board, _ = replay
    (pickup,) = (patch for patch in board.patches if isinstance(patch, Rectangle))
    (dropoff,) = (patch for patch in board.patches if isinstance(patch, Circle))
    assert pickup.get_width() == pytest.approx(pickup.get_height())
    assert pickup.get_center() == pytest.approx(np.add(ROOM_CENTERS["L9"], (1, -1)))
    assert dropoff.center == pytest.approx(np.add(ROOM_CENTERS["L5"], (-1, 1)))
    assert pickup.get_facecolor() == pytest.approx(dropoff.get_edgecolor())
    assert pickup.get_facecolor()[-1] > 0
    assert dropoff.get_facecolor()[-1] == 0 or dropoff.get_facecolor() == pytest.approx((1, 1, 1, 1))


def test_recorded_moves_use_the_room_cell_and_both_door_cells(replay):
    _, _, trajectory = replay
    arrows = [patch for patch in trajectory.patches if isinstance(patch, FancyArrowPatch)]
    assert len(arrows) == 2
    # L0 中心向上一格，再按 UP 才到 L1 下门格。全程应出现两支箭头。
    start = ROOM_CENTERS["L0"]
    departure = np.add(start, (0, -1))
    landing = np.add(ROOM_CENTERS["L1"], (0, 1))
    for arrow, (source, target) in zip(arrows, ((start, departure), (departure, landing))):
        vertices = arrow.get_transform().transform(arrow.get_path().vertices)
        np.testing.assert_allclose(vertices[0], trajectory.transData.transform(source), atol=2)
        # Matplotlib 会按线宽把箭尖缩进几个像素。
        assert np.min(np.linalg.norm(vertices - trajectory.transData.transform(target), axis=1)) < 3


def test_custom_map_uses_its_own_room_center_and_cell_offsets():
    room_map = RoomMap({"size": [9, 12], "rooms": {"L10": [3, 7]}, "regions": {}, "doors": []})
    centers = visualization.display_room_centers(room_map)
    assert centers == {"L10": (7, 3)}
    assert visualization.cell_xy(room_map, centers, room_map.cell_ids[2, 8]) == (8, 2)

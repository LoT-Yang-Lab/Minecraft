"""同一取送占位允许两类各自换号；只画已有记录。"""
import pandas as pd
import pytest

from script.task_screening.step1_generate_tasks import cell_distances
from script.world_executions.step7_plot_raw_layouts import order_layouts
from script.world_executions.step8_plot_structure_members import occupancy_groups
from script.world_executions.worlds import CELL_FIELDS, load_map


def test_independent_relabeling_and_role_change():
    table = pd.DataFrame([
        (5, "L2", "L1", "L3", "L4", "L5", "L6"),  # 只换两个取件点编号
        (3, "L1", "L2", "L3", "L5", "L4", "L6"),  # 只换两个送达点编号
        (7, "L4", "L2", "L3", "L1", "L5", "L6"),  # 一个房间改为放另一类端点
        (1, "L1", "L2", "L3", "L4", "L5", "L6"),
    ], columns="world_id p_a p_b p_c d_a d_b d_c".split())
    groups = occupancy_groups(table)
    assert [[row.world_id for row in group] for group in groups.values()] == [[1, 3, 5], [7]]


def test_room_shared_by_two_endpoints_uses_their_distinct_cells():
    room_map = load_map()
    centers = {room: room_map.cell_ids[tuple(xy)] for room, xy in room_map.layout["rooms"].items()}
    rooms = ("L1", "L1", "L4", "L5", "L7", "L9")
    row = dict(zip("p_a p_b p_c d_a d_b d_c".split(), rooms), world_id=1)
    distances = cell_distances(room_map)
    with pytest.raises(ValueError, match="实际格子"):
        order_layouts([row], centers, distances)
    cells = [centers[r] for r in rooms]
    cells[1] = next(c for c in room_map.room_cells["L1"] if c != centers["L1"])
    row.update(zip(CELL_FIELDS, cells))
    second = dict(row, world_id=2, cell_p_b=next(c for c in room_map.room_cells["L1"] if c not in cells))
    result = order_layouts([row, second], centers, distances).set_index("task_id")
    assert result.loc[1, "A2"] == cells[1]
    assert result.loc[2, "A2"] == second["cell_p_b"]
    assert result.loc[1, "template"] != result.loc[2, "template"]

"""核对固定地图的房间、分岔、四邻接通路和实际移动距离。"""

from collections import Counter, deque
import json
from pathlib import Path

import numpy as np
import pytest

from script.build_room_grid import build_grid, main, measure_grid


ROOT = Path(__file__).resolve().parents[2]
MAP_DIR = ROOT / "data/maps/rooms_center_001"
OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1))


@pytest.fixture
def layout():
    """读取当前正式布局。"""
    return json.loads((MAP_DIR / "grid_layout.json").read_text(encoding="utf-8"))


def distances(cells, start):
    """独立按真实四邻接格子计算距离。"""
    result = {start: 0}
    pending = deque([start])
    while pending:
        row, col = pending.popleft()
        for dr, dc in OFFSETS:
            neighbor = (row + dr, col + dc)
            if neighbor in cells and neighbor not in result:
                result[neighbor] = result[(row, col)] + 1
                pending.append(neighbor)
    return result


def corridor_cells(corridor):
    """将折线展开为有序格子。"""
    cells = [tuple(corridor["waypoints"][0])]
    for start, end in zip(corridor["waypoints"], corridor["waypoints"][1:]):
        row1, col1 = start
        row2, col2 = end
        assert row1 == row2 or col1 == col2
        dr, dc = int(np.sign(row2 - row1)), int(np.sign(col2 - col1))
        length = abs(row2 - row1) + abs(col2 - col1)
        cells.extend((row1 + step * dr, col1 + step * dc) for step in range(1, length + 1))
    return cells


def test_rooms_walls_and_walkable_area_match_the_fixed_map(layout):
    grid = build_grid(layout)
    assert grid.shape == tuple(layout["size"]) == (29, 35)
    assert set(layout["rooms"]) == {f"L{room}" for room in range(1, 11)}
    assert set(np.unique(grid)) == {-1, 0, *range(1, 11)}
    for room, (row, col) in layout["rooms"].items():
        number = int(room[1:])
        assert np.count_nonzero(grid == number) == 9
        np.testing.assert_array_equal(grid[row - 1 : row + 2, col - 1 : col + 2], np.full((3, 3), number))
    assert np.count_nonzero(grid > 0) == 90
    assert np.count_nonzero(grid == 0) == 118
    assert np.all(grid[[0, -1], :] == -1)
    assert np.all(grid[:, [0, -1]] == -1)
    floor = set(zip(*np.where(grid >= 0)))
    assert len(distances(floor, tuple(layout["rooms"]["L10"]))) == len(floor) == 208
    for first, second in ((grid[:-1, :], grid[1:, :]), (grid[:, :-1], grid[:, 1:])):
        touching = (first > 0) & (second > 0)
        assert np.all(first[touching] == second[touching])


def test_nineteen_segments_join_only_at_declared_junctions_and_room_doors(layout):
    grid = build_grid(layout)
    junctions = {name: tuple(cell) for name, cell in layout["junctions"].items()}
    assert set(junctions) == {"J_A", "J_B", "J_C", "J0"}
    assert len(layout["corridors"]) == 19
    degrees = Counter(node for corridor in layout["corridors"] for node in corridor["nodes"])
    expected_doors = {f"L{room}": 2 if room in (2, 5, 8, 10) else 3 for room in range(1, 11)}
    assert {room: degrees[room] for room in layout["rooms"]} == expected_doors
    assert all(degrees[name] == 3 for name in junctions)
    assert len(degrees) == 14

    edges = set()
    segments = {}
    doors = {room: set() for room in layout["rooms"]}
    for index, corridor in enumerate(layout["corridors"]):
        cells = corridor_cells(corridor)
        assert len(set(cells)) == len(cells)
        for node, endpoint in zip(corridor["nodes"], (cells[0], cells[-1])):
            if node in junctions:
                assert endpoint == junctions[node]
            else:
                center = layout["rooms"][node]
                assert sum(abs(value - middle) for value, middle in zip(endpoint, center)) == 1
                assert grid[endpoint] == int(node[1:])
                doors[node].add(endpoint)
        assert all(grid[cell] == 0 for cell in cells[1:-1])
        assert not set(cells[1:-1]) & set(junctions.values())
        edges.update(frozenset((first, second)) for first, second in zip(cells, cells[1:]))
        for cell in cells:
            if grid[cell] == 0:
                segments.setdefault(cell, set()).add(index)

    assert {room: len(cells) for room, cells in doors.items()} == expected_doors
    floor = set(zip(*np.where(grid >= 0)))
    assert set(segments) == set(zip(*np.where(grid == 0)))
    for cell, owners in segments.items():
        neighbors = {(cell[0] + dr, cell[1] + dc) for dr, dc in OFFSETS} & floor
        if cell in junctions.values():
            assert len(owners) == len(neighbors) == 3
        else:
            assert len(owners) == 1
            assert len(neighbors) == 2
        # 任意真实邻接都必须来自一条声明路径，排除拐弯贴邻或意外连通。
        assert all(frozenset((cell, neighbor)) in edges for neighbor in neighbors)


def test_actual_room_distances_and_inner_shortcut_match_the_map(layout):
    grid = build_grid(layout)
    floor = set(zip(*np.where(grid >= 0)))
    centers = {room: tuple(cell) for room, cell in layout["rooms"].items()}
    actual = {room: distances(floor, cell) for room, cell in centers.items()}
    internal = [(f"L{base + first}", f"L{base + second}") for base in (0, 3, 6) for first, second in ((1, 2), (1, 3), (2, 3))]
    assert [actual[first][centers[second]] for first, second in internal] == [9, 6, 9] * 3
    assert [actual["L10"][centers[f"L{room}"]] for room in range(1, 11)] == [15, 24, 15, 15, 24, 15, 15, 24, 15, 0]
    assert centers["L10"] == (20, 17)
    assert {name: actual["L10"][tuple(cell)] for name, cell in layout["junctions"].items()} == {"J_A": 12, "J_B": 12, "J_C": 12, "J0": 3}

    outer = [corridor for corridor in layout["corridors"] if corridor["kind"] == "outer"]
    assert {frozenset(corridor["nodes"]) for corridor in outer} == {frozenset(pair) for pair in (("L1", "L4"), ("L6", "L7"), ("L9", "L3"))}
    inner_floor = floor - {cell for corridor in outer for cell in corridor_cells(corridor)[1:-1]}
    pairs = (("L1", "L4"), ("L6", "L7"), ("L9", "L3"))
    assert [actual[first][centers[second]] for first, second in pairs] == [18, 18, 18]
    assert [distances(inner_floor, centers[first])[centers[second]] for first, second in pairs] == [30, 24, 30]
    # B/C 团块通过 J0 相连，无需绕进 S 房间。
    without_start = inner_floor - set(zip(*np.where(grid == 10)))
    assert distances(without_start, centers["L6"])[centers["L7"]] == 24
    assert 24 < actual["L10"][centers["L6"]] + actual["L10"][centers["L7"]]

    advantages = []
    for corridor in outer:
        first, second = corridor["nodes"]
        first_room = set(zip(*np.where(grid == int(first[1:]))))
        second_room = set(zip(*np.where(grid == int(second[1:]))))
        direct_floor = first_room | second_room | set(corridor_cells(corridor))
        for start in first_room:
            direct = distances(direct_floor, start)
            inner = distances(inner_floor, start)
            advantages.extend(inner[end] - direct[end] for end in second_room)
    assert len(advantages) == 243
    assert min(advantages) == 2

    metrics = measure_grid(layout, grid)
    assert metrics["internal"]["distances"] == [9, 6, 9] * 3
    assert metrics["outer"]["distances"] == [18, 18, 18]
    assert metrics["outer"]["via_inner_distances"] == [30, 24, 30]
    assert metrics["outer"]["outside_shorter_count"] == 3
    assert metrics["outer"]["min_advantage"] == 6
    assert metrics["outer_cells"] == {"count": 243, "outside_shorter_count": 243, "min_advantage": 2}
    assert metrics["start"]["to_junctions"] == {"J_A": 12, "J_B": 12, "J_C": 12, "J0": 3}
    assert metrics["graph"] == {"room_count": 10, "junction_count": 4, "node_count": 14, "edge_count": 19}


def test_build_grid_rejects_diagonal_waypoint_segments():
    layout = {"size": [7, 7], "rooms": {}, "corridors": [{"waypoints": [[1, 1], [3, 3]]}]}
    with pytest.raises(ValueError, match="同一行或同一列"):
        build_grid(layout)


def test_main_exports_grid_metrics_and_figure(layout, tmp_path):
    layout_path = tmp_path / "grid_layout.json"
    figure_path = tmp_path / "continuous_grid.png"
    layout_path.write_text(json.dumps(layout), encoding="utf-8")
    main(["--layout-path", str(layout_path), "--figure-path", str(figure_path)])
    lines = (tmp_path / "grid.txt").read_text(encoding="utf-8").splitlines()
    grid = build_grid(layout)
    characters = np.array([list(line) for line in lines])
    assert characters.shape == tuple(layout["size"])
    assert np.count_nonzero(characters == "S") == 1
    assert characters[tuple(layout["rooms"][layout["player_room"]])] == "S"
    np.testing.assert_array_equal(characters == "#", grid == -1)
    np.testing.assert_array_equal(characters != "#", grid >= 0)
    assert figure_path.stat().st_size > 0
    metrics = json.loads((tmp_path / "grid_metrics.json").read_text(encoding="utf-8"))
    assert metrics["grid_shape"] == list(grid.shape)
    assert metrics["room_cells"] == 90
    assert metrics["corridor_cells"] == 118
    assert metrics["walkable_cells"] == 208
    assert metrics["start"]["room"] == "L10"
    assert metrics["start"]["to_rooms"] == [15, 24, 15, 15, 24, 15, 15, 24, 15, 0]
    matrix = np.array(metrics["center_distances"])
    assert matrix.shape == (10, 10)
    np.testing.assert_array_equal(matrix, matrix.T)
    assert np.all(np.diag(matrix) == 0)

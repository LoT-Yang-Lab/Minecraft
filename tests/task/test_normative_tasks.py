"""九房间派生、真实格子成本及任务划分隔离的独立验收。"""

from collections import Counter, deque
from itertools import permutations
import json

import numpy as np
import pandas as pd
import pytest

from cognitivemap.task.grid import build_grid, build_grid_distances
from cognitivemap.task.optimal import EVENTS
from script.build_normative_tasks import (
    CONDITIONS, FEATURES, KINDS, ROOM_EDGES, ROOM_MAPPING, SOURCE_MAP, SOURCES,
    build_datasets, build_layout, build_room_distances, build_room_layouts, sequence_costs,
)


def independent_costs(distances, start, positions):
    costs = dict.fromkeys(KINDS, np.inf)
    for order in permutations(EVENTS):
        if any(order.index(f"A{i}") > order.index(f"B{i}") for i in range(1, 4)):
            continue
        paired = all(order[i][0] == "A" and order[i + 1] == f"B{order[i][1]}" for i in (0, 2, 4))
        kind = "package" if paired else "batch" if all(event[0] == "A" for event in order[:3]) else "mixed"
        route = [start, *(positions[event] for event in order)]
        cost = sum(distances[a, b] for a, b in zip(route, route[1:]))
        costs[kind] = min(costs[kind], cost)
    return [costs[kind] for kind in KINDS]


def test_derived_map_has_documented_twelve_edges_and_no_center():
    source = SOURCE_MAP.read_bytes()
    layout = build_layout()
    original = json.loads(source)
    assert SOURCE_MAP.read_bytes() == source
    assert set(layout["rooms"]) == {f"L{i}" for i in range(1, 10)}
    assert len(layout["corridors"]) == 12
    assert Counter(edge["kind"] for edge in layout["corridors"]) == {"internal": 9, "outer": 3}
    actual = {frozenset(edge["nodes"]) for edge in layout["corridors"]}
    assert actual == {frozenset(edge) for edge in ROOM_EDGES}
    assert not layout["junctions"]
    for old, new in ROOM_MAPPING.items():
        assert layout["rooms"][new] == original["rooms"][old]
    grid = build_grid(layout)
    assert grid[tuple(original["rooms"]["L10"])] == -1
    assert np.count_nonzero(grid > 0) == 81
    cells, distances = build_grid_distances(grid)
    assert len(cells) == 171 and (distances >= 0).all()
    for edge in layout["corridors"]:
        points = np.asarray(edge["waypoints"])
        assert np.all((np.diff(points, axis=0) == 0).any(axis=1))


def test_room_features_use_only_nine_room_graph_and_global_layout_split():
    layout = build_layout()
    expected = np.full((9, 9), -1)
    neighbors = [[] for _ in range(9)]
    for a, b in ROOM_EDGES:
        a, b = int(a[1:]) - 1, int(b[1:]) - 1
        neighbors[a].append(b)
        neighbors[b].append(a)
    for start in range(9):
        expected[start, start] = 0
        queue = deque([start])
        while queue:
            room = queue.popleft()
            for following in neighbors[room]:
                if expected[start, following] == -1:
                    expected[start, following] = expected[start, room] + 1
                    queue.append(following)
    np.testing.assert_array_equal(build_room_distances(layout), expected)
    assert expected.max() == 3
    layouts, split = build_room_layouts(layout)
    assert len(layouts) == 10080 and len(split) == 1680
    assert split.groupby("split").size().to_dict() == {"calibration": 336, "train": 672, "test": 672}
    assert layouts.groupby("layout_id").split.nunique().eq(1).all()
    assert layouts.groupby("layout_id").size().eq(6).all()
    counts = layouts.groupby("condition").size()
    assert {kind: counts[condition] for kind, condition in SOURCES.items()} == {"package": 486, "batch": 558, "mixed": 426}
    for row in layouts.sample(30, random_state=1).itertuples():
        a, b = [getattr(row, f"A{i}") for i in (1, 2, 3)], [getattr(row, f"B{i}") for i in (1, 2, 3)]
        values = [np.mean([expected[group[i], group[j]] for i, j in ((0, 1), (0, 2), (1, 2))]) for group in (a, b)]
        values.append(np.mean([expected[x, y] for x, y in zip(a, b)]))
        np.testing.assert_allclose([getattr(row, name) for name in FEATURES], values)


def test_batched_costs_with_varying_player_match_independent_enumeration():
    cells, distances = build_grid_distances(build_grid(build_layout()))
    rng = np.random.default_rng(7)
    starts = rng.integers(len(cells), size=7)
    positions = np.array([rng.choice(len(cells), 6, replace=False) for _ in starts])
    costs, deltas = sequence_costs(distances, starts, positions)
    for i, start in enumerate(starts):
        expected = independent_costs(distances, start, dict(zip(EVENTS, positions[i])))
        np.testing.assert_array_equal(costs[i], expected)
        np.testing.assert_array_equal(deltas[i], [min(expected[j] for j in range(3) if j != k) - expected[k] for k in range(3)])


@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    path = tmp_path_factory.mktemp("normative_tasks")
    return path, build_datasets(path, samples_per_layout=2, tasks_per_class=5, coverage_per_condition=4)


def test_generated_tasks_have_exact_gaps_empty_room_starts_and_isolated_layouts(datasets):
    path, summary = datasets
    layout = json.loads((path / "grid_layout.json").read_text())
    grid = build_grid(layout)
    cells, distances = build_grid_distances(grid)
    cell_ids = {tuple(cell): i for i, cell in enumerate(cells)}
    frames = {part: pd.read_csv(path / f"{part}.csv") for part in ("calibration", "train", "test")}
    assert summary["total_tasks"] == 15 and summary["sampled_tasks"] == 2940
    sets = [set(frame.layout_id) for frame in frames.values()]
    assert all(not sets[a] & sets[b] for a, b in ((0, 1), (0, 2), (1, 2)))
    together = pd.concat(frames.values())
    assert together.task_id.is_unique
    for name, frame in frames.items():
        assert frame.groupby("source_class").size().to_dict() == dict.fromkeys(KINDS, summary["split_tasks_per_class"][name])
        for _, row in frame.iterrows():
            positions = {event: cell_ids[int(row[f"{event}_row"]), int(row[f"{event}_col"])] for event in EVENTS}
            start = cell_ids[int(row.player_row), int(row.player_col)]
            assert int(grid[tuple(cells[start])]) - 1 == row.player
            assert tuple(cells[start]) == tuple(layout["rooms"][f"L{int(row.player) + 1}"])
            assert int(row.player) not in {row[event] for event in EVENTS}
            assert len(set(positions.values()) | {start}) == 7
            for event, pos in positions.items():
                assert grid[tuple(cells[pos])] == row[event] + 1
            expected = independent_costs(distances, start, positions)
            np.testing.assert_array_equal([row[f"J_{kind}"] for kind in KINDS], expected)
            kind = row.source_class
            assert row[f"delta_{kind}"] >= 2
            assert row.condition == SOURCES[kind]
    conditions = pd.read_csv(path / "conditions.csv")
    assert conditions.groupby("condition").size().to_list() == [50] * 8
    assert set(conditions.split) == {"test"}
    assert not set(conditions.layout_id) & (sets[0] | sets[1])
    assert not pd.concat([together, conditions]).duplicated(["room_trial_id", "position_code", "start_slot"]).any()
    audit = pd.read_csv(path / "layout_sampling.csv")
    assert audit.selected_count.sum() == 15
    assert audit.selected_count.le(audit.eligible_count).all()


def test_coverage_keeps_none_in_denominator_and_cache_is_frozen(datasets):
    path, summary = datasets
    coverage = pd.read_csv(path / "coverage_tasks.csv")
    assert len(coverage) == 32
    assert set(coverage.condition) == set(CONDITIONS)
    for condition, rows in coverage.groupby("condition"):
        expected = {kind: int((rows[f"delta_{kind}"] >= 2).sum()) for kind in KINDS}
        expected["none"] = len(rows) - sum(expected.values())
        assert summary["coverage"][condition]["count"] == expected
        assert sum(summary["coverage"][condition]["rate"].values()) == pytest.approx(1)
        assert summary["coverage"][condition]["total"] == len(rows)
    before = (path / "train.csv").stat().st_mtime_ns
    assert build_datasets(path, samples_per_layout=2, tasks_per_class=5, coverage_per_condition=4) == summary
    assert (path / "train.csv").stat().st_mtime_ns == before
    with pytest.raises(ValueError, match="生成参数"):
        build_datasets(path, samples_per_layout=3, tasks_per_class=5, coverage_per_condition=4)
    original = (path / "test.csv").read_bytes()
    (path / "test.csv").write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="数据文件被修改"):
        build_datasets(path, samples_per_layout=2, tasks_per_class=5, coverage_per_condition=4)
    (path / "test.csv").write_bytes(original)

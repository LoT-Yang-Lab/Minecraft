"""分析8：配对去重、同房不重格、真实路线与全局划分的独立验收。"""

from collections import Counter
from itertools import permutations
import json

import numpy as np
import pandas as pd
import pytest

from cognitivemap.task.grid import build_grid, build_grid_distances
from cognitivemap.task.optimal import EVENTS
from script.build_two_item_tasks import (
    CONDITIONS, FEATURES, KINDS, SOURCES, _positions, build_datasets, build_layout,
    build_room_distances, build_room_layouts, position_count, sequence_costs, source_layouts,
)


@pytest.fixture(scope="module")
def room_layouts():
    return build_room_layouts(build_layout())


def test_occupancy_count_and_distinct_pairings_match_independent_count(room_layouts):
    layouts, splits = room_layouts
    # 每房允许空、A、B、AA、AB、BB；动态计数仅跟踪已放A/B数。
    counts = {(0, 0): 1}
    for _ in range(9):
        following = Counter()
        for (a, b), count in counts.items():
            for x, y in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)):
                if a + x <= 3 and b + y <= 3:
                    following[a + x, b + y] += count
        counts = following
    assert counts[3, 3] == len(splits) == 18648
    assert len(layouts) == 73584
    assert layouts.concrete_id.is_unique
    keys = [tuple(sorted(((row.A1, row.B1), (row.A2, row.B2), (row.A3, row.B3))))
            for row in layouts.itertuples()]
    assert len(set(keys)) == len(layouts)
    for layout_id, group in layouts.groupby("layout_id"):
        if layout_id % 197:
            continue
        row = group.iloc[0]
        a = tuple(row[event] for event in EVENTS[:3])
        b = tuple(row[event] for event in EVENTS[3:])
        independent = {tuple(sorted(zip(a, order))) for order in permutations(b)}
        assert len(group) == len(independent) == row.pairing_count
    assert set(layouts.pairing_count) == {2, 3, 6}


def test_room_features_thresholds_sources_and_global_split(room_layouts):
    layouts, splits = room_layouts
    assert splits.groupby("split").size().to_dict() == {"calibration": 3729, "train": 7458, "test": 7461}
    assert layouts.groupby("layout_id").split.nunique().eq(1).all()
    assert layouts.groupby("condition").size().to_dict() == {
        "": 64854, "near_near_near": 222, "near_near_far": 2796,
        "near_far_near": 87, "near_far_far": 1488, "far_near_near": 87,
        "far_near_far": 1488, "far_far_near": 466, "far_far_far": 2096,
    }
    assert {kind: len(source_layouts(layouts, kind)) for kind in KINDS} == {
        "package": 157, "batch": 2796, "mixed": 2096,
    }
    assert source_layouts(layouts, "package").sum_PD.le(1).all()
    distances = build_room_distances(build_layout())
    for row in layouts.sample(100, random_state=0).itertuples():
        rooms = [getattr(row, event) for event in EVENTS]
        assert max(Counter(rooms).values()) <= 2
        a, b = rooms[:3], rooms[3:]
        expected = [sum(distances[group[i], group[j]] for i, j in ((0, 1), (0, 2), (1, 2))) / 3
                    for group in (a, b)]
        expected.append(sum(distances[x, y] for x, y in zip(a, b)) / 3)
        np.testing.assert_allclose([getattr(row, name) for name in FEATURES], expected)
        assert set(map(int, row.empty_rooms.split())) == set(range(9)) - set(rooms)


def test_mixed_radix_samples_every_ordered_double_room_pair_and_empty_start():
    room = pd.Series({"A1": 0, "A2": 0, "A3": 1, "B1": 2, "B2": 2, "B3": 1,
                      "double_rooms": 3, "empty_rooms": "3 4 5 6 7 8"})
    tiles = np.arange(81).reshape(9, 9)
    centers = tiles[:, 4]
    count = position_count(room)
    assert count == (9 * 8) ** 3
    codes = np.arange(72)
    starts, positions, player_rooms = _positions(codes, room, tiles, centers)
    assert len(set(map(tuple, positions))) == len(codes)
    actual = set(map(tuple, positions[:, :2]))
    assert actual == {(i, j) for i in range(9) for j in range(9) if i != j}
    assert all(len(set(row)) == 6 for row in positions)
    np.testing.assert_array_equal(player_rooms, 3)
    np.testing.assert_array_equal(starts, centers[3])
    starts, positions, player_rooms = _positions(np.arange(6) * count, room, tiles, centers)
    np.testing.assert_array_equal(player_rooms, np.arange(3, 9))
    np.testing.assert_array_equal(starts, centers[3:])
    assert len(set(map(tuple, positions))) == 1


def independent_costs(distances, start, positions):
    costs = dict.fromkeys(KINDS, np.inf)
    for order in permutations(EVENTS):
        if any(order.index(f"A{i}") > order.index(f"B{i}") for i in range(1, 4)):
            continue
        paired = all(order[i][0] == "A" and order[i + 1] == f"B{order[i][1]}" for i in (0, 2, 4))
        kind = "package" if paired else "batch" if all(event[0] == "A" for event in order[:3]) else "mixed"
        path = [start, *(positions[event] for event in order)]
        costs[kind] = min(costs[kind], sum(distances[a, b] for a, b in zip(path, path[1:])))
    return [costs[kind] for kind in KINDS]


@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    path = tmp_path_factory.mktemp("two_item_tasks")
    return path, build_datasets(path, samples_per_layout=2, tasks_per_class=5, coverage_per_condition=8)


def test_generated_tasks_have_distinct_grid_positions_correct_geometry_and_no_split_leakage(datasets):
    path, summary = datasets
    layout = json.loads((path / "grid_layout.json").read_text())
    grid = build_grid(layout)
    cells, distances = build_grid_distances(grid)
    ids = {tuple(cell): i for i, cell in enumerate(cells)}
    frames = {split: pd.read_csv(path / f"{split}.csv") for split in ("calibration", "train", "test")}
    sets = [set(frame.layout_id) for frame in frames.values()]
    assert all(not sets[i] & sets[j] for i, j in ((0, 1), (0, 2), (1, 2)))
    selected = pd.concat(frames.values())
    assert len(selected) == summary["total_tasks"] == 15
    assert summary["sampled_tasks"] == 2 * (157 + 2796 + 2096)
    assert summary["source_layout_counts"] == {"package": 157, "batch": 2796, "mixed": 2096}
    conditions = pd.read_csv(path / "conditions.csv")
    coverage = pd.read_csv(path / "coverage_tasks.csv")
    all_tasks = pd.concat([selected, conditions, coverage], ignore_index=True)
    assert all_tasks.task_id.is_unique
    assert conditions.groupby("condition").size().tolist() == [50] * 8
    assert set(conditions.split) == {"test"}
    assert not set(conditions.layout_id) & (sets[0] | sets[1])
    assert not pd.concat([selected, conditions]).duplicated(["room_trial_id", "position_code", "start_slot"]).any()
    for name, frame in frames.items():
        assert frame.groupby("source_class").size().to_dict() == dict.fromkeys(KINDS, summary["split_tasks_per_class"][name])
    for _, row in all_tasks.iterrows():
        coordinates = [(int(row[f"{event}_row"]), int(row[f"{event}_col"])) for event in EVENTS]
        assert len(set(coordinates)) == 6
        rooms = [int(row[event]) for event in EVENTS]
        assert max(Counter(rooms).values()) <= 2
        assert int(row.player) not in rooms
        assert (row.player_row, row.player_col) == tuple(layout["rooms"][f"L{int(row.player) + 1}"])
        for event, xy in zip(EVENTS, coordinates):
            assert grid[xy] == int(row[event]) + 1
    for _, row in selected.iterrows():
        positions = {event: ids[int(row[f"{event}_row"]), int(row[f"{event}_col"])] for event in EVENTS}
        start = ids[int(row.player_row), int(row.player_col)]
        expected = independent_costs(distances, start, positions)
        np.testing.assert_array_equal([row[f"J_{kind}"] for kind in KINDS], expected)
        assert row[f"delta_{row.source_class}"] >= 2
        assert row.condition == SOURCES[row.source_class]
        if row.source_class == "package":
            assert row.sum_PD <= 1
    audit = pd.read_csv(path / "layout_sampling.csv")
    assert audit.selected_count.sum() == 15
    assert audit.selected_count.le(audit.eligible_count).all()


def test_coverage_is_unfiltered_includes_none_and_cache_detects_changed_inputs_or_outputs(datasets):
    path, summary = datasets
    coverage = pd.read_csv(path / "coverage_tasks.csv")
    assert len(coverage) == 8 * 8
    assert set(coverage.condition) == set(CONDITIONS)
    assert (coverage.dominant_class == "none").any()
    # 远远近的覆盖率仍采用整个条件；PD≤1/3只限制强Package训练来源。
    assert coverage.loc[coverage.condition.eq("far_far_near"), "sum_PD"].eq(2).any()
    for condition, rows in coverage.groupby("condition"):
        expected = {kind: int((rows[f"delta_{kind}"] >= 2).sum()) for kind in KINDS}
        expected["none"] = len(rows) - sum(expected.values())
        assert summary["coverage"][condition]["count"] == expected
        assert sum(summary["coverage"][condition]["rate"].values()) == pytest.approx(1)
    stamp = (path / "train.csv").stat().st_mtime_ns
    assert build_datasets(path, samples_per_layout=2, tasks_per_class=5, coverage_per_condition=8) == summary
    assert (path / "train.csv").stat().st_mtime_ns == stamp
    with pytest.raises(ValueError, match="生成参数"):
        build_datasets(path, samples_per_layout=3, tasks_per_class=5, coverage_per_condition=8)
    original = (path / "test.csv").read_bytes()
    (path / "test.csv").write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="数据文件被修改"):
        build_datasets(path, samples_per_layout=2, tasks_per_class=5, coverage_per_condition=8)
    (path / "test.csv").write_bytes(original)

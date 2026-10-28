"""核对房间路线结构分类的枚举、成本和并列处理。"""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from cognitivemap.task.grid import build_grid, build_grid_distances, measure_grid
from cognitivemap.task.optimal import (
    EVENTS,
    EVENT_SEQUENCES,
    SEQUENCE_TYPES,
    classify_task,
    sequence_moves,
)
from script.classify_room_tasks import (
    enumerate_layouts,
    enumerate_trials,
    generate_datasets,
)


LAYOUT_PATH = Path(__file__).resolve().parents[2] / "data/maps/rooms_center_001/grid_layout.json"


def load_center_distances():
    layout = json.loads(LAYOUT_PATH.read_text(encoding="utf-8"))
    metrics = measure_grid(layout, build_grid(layout))
    return metrics, np.asarray(metrics["center_distances"])


def test_fixed_grid_has_ten_rooms_four_junctions_and_nineteen_segments():
    metrics, distances = load_center_distances()
    assert metrics["room_order"] == [f"L{i}" for i in range(1, 11)]
    assert {key: metrics["graph"][key] for key in ("room_count", "junction_count", "node_count", "edge_count")} == {
        "room_count": 10, "junction_count": 4, "node_count": 14, "edge_count": 19,
    }
    assert distances.shape == (10, 10)
    np.testing.assert_array_equal(distances, distances.T)
    np.testing.assert_array_equal(distances[9], [15, 24, 15, 15, 24, 15, 15, 24, 15, 0])
    assert [distances[a, b] for a, b in ((0, 3), (5, 6), (8, 2))] == [18, 18, 18]
    assert (distances[0, 2], distances[0, 1], distances[1, 2]) == (6, 9, 9)


def test_all_walkable_grid_distances_include_corridors_and_match_room_centers():
    layout = json.loads(LAYOUT_PATH.read_text(encoding="utf-8"))
    grid = build_grid(layout)
    cells, distances = build_grid_distances(grid)
    assert cells.shape == (208, 2)
    assert list(map(tuple, cells)) == sorted((r, c) for r in range(grid.shape[0]) for c in range(grid.shape[1]) if grid[r, c] >= 0)
    assert distances.shape == (208, 208)
    assert np.issubdtype(distances.dtype, np.integer)
    assert np.all(distances >= 0)
    np.testing.assert_array_equal(np.diag(distances), np.zeros(208, dtype=int))
    np.testing.assert_array_equal(distances, distances.T)
    cell_ids = {tuple(cell): i for i, cell in enumerate(cells)}
    centers = [cell_ids[tuple(layout["rooms"][f"L{i}"])] for i in range(1, 11)]
    metrics = measure_grid(layout, grid)
    np.testing.assert_array_equal(distances[np.ix_(centers, centers)], metrics["center_distances"])
    start = cell_ids[tuple(layout["rooms"]["L10"])]
    assert sum(grid[tuple(cell)] == 0 for cell in cells) == 118
    assert {name: int(distances[start, cell_ids[tuple(pos)]]) for name, pos in layout["junctions"].items()} == metrics["start"]["to_junctions"]


def test_layout_and_trial_enumeration_is_complete_and_unique():
    layouts = enumerate_layouts()
    assert len(layouts) == 1680
    keys = [(layout["a_rooms"], layout["b_rooms"]) for layout in layouts]
    assert len(set(keys)) == 1680
    assert [layout["layout_id"] for layout in layouts] == list(range(1, 1681))
    for layout in layouts:
        assert len(layout["a_rooms"]) == len(layout["b_rooms"]) == len(layout["empty_rooms"]) == 3
        assert set((*layout["a_rooms"], *layout["b_rooms"], *layout["empty_rooms"])) == set(range(9))
    # 同一小三角中的三个 A 房间没有被旧任务生成约束排除。
    assert any(layout["a_rooms"] == (0, 1, 2) for layout in layouts)

    trials = list(enumerate_trials(layouts))
    assert len(trials) == 10080
    assert len({(trial["player"], *(trial[event] for event in EVENTS)) for trial in trials}) == 10080
    assert [trial["trial_id"] for trial in trials] == list(range(1, 10081))
    assert set(Counter(trial["layout_id"] for trial in trials).values()) == {6}
    assert set(Counter((trial["layout_id"], trial["pairing_id"]) for trial in trials).values()) == {1}
    for trial in trials:
        assert trial["A1"] < trial["A2"] < trial["A3"]
        assert trial["player"] == 9
        assert len({trial[event] for event in EVENTS}) == 6
        assert all(0 <= trial[event] < 9 for event in EVENTS)


def test_legal_sequences_have_three_disjoint_structure_types():
    assert len(EVENT_SEQUENCES) == len(set(EVENT_SEQUENCES)) == 90
    assert Counter(SEQUENCE_TYPES) == {"package": 6, "batch": 36, "free": 48}
    for sequence in EVENT_SEQUENCES:
        assert all(sequence.index(f"A{i}") < sequence.index(f"B{i}") for i in range(1, 4))


def test_center_target_batch_example_has_expected_grid_costs():
    _, distances = load_center_distances()
    targets = dict(zip(EVENTS, (0, 1, 2, 3, 4, 5)))
    result = classify_task(distances, 9, targets)
    assert (result["min_package"], result["min_batch"], result["min_free"]) == (150, 66, 108)
    assert result["min_moves"] == 66
    assert result["total_steps"] == 72
    assert result["class"] == "batch"
    assert result["optimal_types"] == ("batch",)
    assert result["optimal_count"] == len(result["optimal_sequence_ids"]) == 1
    assert {EVENT_SEQUENCES[index - 1] for index in result["optimal_sequence_ids"]} == {
        ("A3", "A2", "A1", "B1", "B3", "B2"),
    }


def test_pure_package_and_free_examples_have_unique_global_optima():
    _, distances = load_center_distances()
    cases = (
        ((0, 1, 6, 3, 2, 8), "package", (81, 105, 87), ("A3", "B3", "A2", "B2", "A1", "B1")),
        ((0, 1, 3, 2, 6, 4), "free", (96, 102, 90), ("A1", "A2", "B1", "B2", "A3", "B3")),
    )
    for positions, kind, minima, best in cases:
        result = classify_task(distances, 9, dict(zip(EVENTS, positions)))
        assert result["class"] == kind
        assert result["optimal_types"] == (kind,)
        assert tuple(result[f"min_{name}"] for name in ("package", "batch", "free")) == minima
        assert result["optimal_count"] == 1
        assert EVENT_SEQUENCES[result["optimal_sequence_ids"][0] - 1] == best


def test_fixed_grid_cross_type_optimal_ties_keep_every_sequence():
    _, distances = load_center_distances()
    result = classify_task(distances, 9, dict(zip(EVENTS, (0, 1, 4, 3, 2, 5))))
    assert result["class"] == "mixed"
    assert result["optimal_types"] == ("package", "free")
    assert result["optimal_count"] == 2
    assert result["optimal_sequence_ids"] == (12, 57)
    assert (result["min_package"], result["min_batch"], result["min_free"]) == (75, 99, 75)


def test_cross_type_optimal_ties_remain_mixed_and_keep_every_sequence():
    distances = np.ones((10, 10), dtype=int) - np.eye(10, dtype=int)
    result = classify_task(distances, 9, dict(zip(EVENTS, range(6))))
    assert result["class"] == "mixed"
    assert result["optimal_types"] == ("package", "batch", "free")
    assert result["optimal_count"] == 90
    assert result["optimal_sequence_ids"] == tuple(range(1, 91))
    assert result["min_moves"] == 6
    assert result["total_steps"] == 12


def test_start_distance_and_six_interactions_are_counted_separately():
    _, distances = load_center_distances()
    targets = dict(zip(EVENTS, (0, 1, 2, 6, 7, 8)))
    costs_from_l4 = sequence_moves(distances, 3, targets)
    costs_from_l5 = sequence_moves(distances, 4, targets)
    first_rooms = np.array([targets[sequence[0]] for sequence in EVENT_SEQUENCES])
    np.testing.assert_array_equal(costs_from_l4 - costs_from_l5, distances[3, first_rooms] - distances[4, first_rooms])
    assert np.any(costs_from_l4 != costs_from_l5)
    for start in (3, 4, 5):
        result = classify_task(distances, start, targets)
        assert result["total_steps"] - result["min_moves"] == 6


def test_export_keeps_complete_trial_and_optimal_sequence_relations(tmp_path):
    summary = generate_datasets(LAYOUT_PATH, tmp_path)
    assert summary["layout_count"] == 1680
    assert summary["room_count"] == 10
    assert summary["graph"]["node_count"] == 14
    assert summary["graph"]["junction_count"] == 4
    assert summary["graph"]["edge_count"] == 19
    assert summary["layout_path"] == str(LAYOUT_PATH)
    assert summary["layout_sha256"] == hashlib.sha256(LAYOUT_PATH.read_bytes()).hexdigest()
    assert summary["room_order"] == [f"L{i}" for i in range(1, 11)]
    assert summary["center_distances"][9] == [15, 24, 15, 15, 24, 15, 15, 24, 15, 0]
    assert summary["player_room"] == "L10"
    assert summary["target_rooms"] == [f"L{i}" for i in range(1, 10)]
    assert summary["trial_count"] == 10080
    assert summary["class_counts"] == {"package": 690, "batch": 2264, "free": 5744, "mixed": 1382}
    assert summary["mixed_type_counts"] == {
        "package+free": 770,
        "batch+free": 566,
        "package+batch+free": 46,
    }
    assert summary["uniform_layout_counts"] == {"package": 0, "batch": 262, "free": 386}
    assert summary["optimal_sequence_records"] == 16822
    assert (tmp_path / "grid_layout.json").read_bytes() == LAYOUT_PATH.read_bytes()
    with (tmp_path / "trials.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    with (tmp_path / "optimal_sequences.csv").open(encoding="utf-8", newline="") as file:
        optimal_counts = Counter(row["trial_id"] for row in csv.DictReader(file))
    assert len(rows) == len(optimal_counts) == 10080
    for row in rows:
        assert int(row["optimal_count"]) == optimal_counts[row["trial_id"]]
        assert int(row["total_steps"]) == int(row["min_moves"]) + 6
        assert all(row[name].startswith("L") for name in ("player", *EVENTS))
        assert row["player"] == "L10"
        assert all(row[name] in {f"L{i}" for i in range(1, 10)} for name in EVENTS)
        types = row["optimal_types"].split("+")
        assert row["class"] == (types[0] if len(types) == 1 else "mixed")
    counts = Counter(row["class"] for row in rows)
    for name in ("package", "batch", "free", "mixed"):
        with (tmp_path / f"{name}.csv").open(encoding="utf-8", newline="") as file:
            split = list(csv.DictReader(file))
        assert len(split) == counts[name]
        assert {row["trial_id"] for row in split} == {row["trial_id"] for row in rows if row["class"] == name}
    with (tmp_path / "layout_summary.csv").open(encoding="utf-8", newline="") as file:
        layouts = list(csv.DictReader(file))
    assert len(layouts) == 1680
    for layout in layouts:
        assert int(layout["trial_count"]) == 6
        assert sum(int(layout[f"{name}_count"]) for name in ("package", "batch", "free", "mixed")) == 6
        if layout["uniform_class"]:
            assert int(layout[f"{layout['uniform_class']}_count"]) == 6

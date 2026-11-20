"""独立核对无权图、序列类别、拓扑优势和概率密度。"""

from collections import deque
from copy import deepcopy
from itertools import permutations
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from script.task_analysis.analyze_room_topology_advantages import (
    EVENTS, KINDS, SOURCE_MAP, build_analysis, plot_distribution, plot_topology, topology_distances,
)


@pytest.fixture(scope="module")
def analysis(tmp_path_factory):
    path = tmp_path_factory.mktemp("room_topology")
    summary = build_analysis(path)
    return path, summary


def bfs_distances(layout):
    nodes = list(layout["rooms"]) + list(layout["junctions"])
    neighbors = {node: [] for node in nodes}
    for corridor in layout["corridors"]:
        left, right = corridor["nodes"]
        neighbors[left].append(right)
        neighbors[right].append(left)
    result = np.zeros((len(nodes), len(nodes)), dtype=int)
    for i, source in enumerate(nodes):
        reached, queue = {source: 0}, deque([source])
        while queue:
            current = queue.popleft()
            for target in neighbors[current]:
                if target not in reached:
                    reached[target] = reached[current] + 1
                    queue.append(target)
        result[i] = [reached[node] for node in nodes]
    return nodes, result


def test_graph_matches_independent_bfs_and_ignores_grid_geometry(analysis):
    path, summary = analysis
    layout = json.loads(SOURCE_MAP.read_text())
    nodes, expected = bfs_distances(layout)
    np.testing.assert_array_equal(np.load(path / "distances.npy"), expected)
    np.testing.assert_array_equal(np.load(path / "room_distances.npy"), expected[:10, :10])
    edges = pd.read_csv(path / "edges.csv")
    assert (summary["room_count"], summary["junction_count"], len(edges)) == (10, 4, 19)
    assert edges.weight.eq(1).all() and summary["topology_diameter"] == 4
    assert expected[nodes.index("L10"), nodes.index("L1")] == 2
    altered = deepcopy(layout)
    altered["rooms"] = {node: [r * 11, c * 7] for node, (r, c) in layout["rooms"].items()}
    altered["junctions"] = {node: [-99, 999] for node in layout["junctions"]}
    for corridor in altered["corridors"]:
        corridor["waypoints"] = [[1000, 1000], [0, 0]]
    actual_nodes, actual = topology_distances(altered)
    assert actual_nodes == nodes
    np.testing.assert_array_equal(actual, expected)


def test_every_pairing_is_evaluated_once_and_only_cross_class_ties_are_excluded(analysis):
    path, summary = analysis
    trials = pd.read_csv(path / "room_trials.csv")
    assert len(trials) == 10080 and trials.room_trial_id.is_unique
    assert trials.groupby("layout_id").size().eq(6).all()
    assert trials.player.eq(9).all()
    assert trials[list(EVENTS)].apply(lambda row: len(set(row)) == 6 and max(row) < 9, axis=1).all()
    costs = trials[[f"J_{kind}" for kind in KINDS]].to_numpy()
    ordered = np.sort(costs, axis=1)
    np.testing.assert_array_equal(trials.advantage, ordered[:, 1] - ordered[:, 0])
    np.testing.assert_array_equal(trials["class"].eq("tie"), trials.advantage.eq(0))
    assert summary["class_counts"] == {"package": 514, "batch": 2298, "mixed": 5530}
    assert summary["retained_tasks"] == 8342 and summary["tied_tasks"] == 1738
    assert pd.read_csv(path / "tie_summary.csv")["count"].sum() == 1738
    has_internal_tie = False
    for index, kind in enumerate(KINDS):
        with np.load(path / f"{kind}.npz") as pool:
            rows = trials.set_index("room_trial_id").loc[pool["room_trial_id"]]
            assert rows["class"].eq(kind).all()
            np.testing.assert_array_equal(pool["positions"], rows[list(EVENTS)])
            np.testing.assert_array_equal(pool["costs"], rows[[f"J_{name}" for name in KINDS]])
            assert (pool["advantage"] > 0).all()
            has_internal_tie |= (pool["optimal_sequence_counts"][:, index] > 1).any()
    assert has_internal_tie


def test_sequence_steps_and_best_ids_match_independent_event_permutations(analysis):
    path, summary = analysis
    layout = json.loads((path / "layout.json").read_text())
    nodes, distances = bfs_distances(layout)
    sequences = [seq for seq in permutations(EVENTS)
                 if all(seq.index(f"A{i}") < seq.index(f"B{i}") for i in (1, 2, 3))]
    kinds = []
    for seq in sequences:
        package = all(seq[i].startswith("A") and seq[i + 1] == "B" + seq[i][1] for i in (0, 2, 4))
        kinds.append("package" if package else "batch" if all(e.startswith("A") for e in seq[:3]) else "mixed")
    assert {kind: kinds.count(kind) for kind in KINDS} == summary["sequence_counts"]
    trials = pd.read_csv(path / "room_trials.csv")
    steps = np.load(path / "sequence_steps.npy")
    assert steps.shape == (10080, 90)
    for row_index in np.linspace(0, len(trials) - 1, 40, dtype=int):
        row = trials.iloc[row_index]
        expected = []
        for sequence in sequences:
            positions = [nodes.index("L10")] + [int(row[event]) for event in sequence]
            expected.append(sum(distances[left, right] for left, right in zip(positions, positions[1:])))
        np.testing.assert_array_equal(steps[row_index], expected)
        for kind in KINDS:
            ids = np.flatnonzero(np.array(kinds) == kind)
            minimum = min(expected[i] for i in ids)
            assert row[f"J_{kind}"] == minimum
            assert row[f"best_{kind}_sequence_id"] == next(i + 1 for i in ids if expected[i] == minimum)


def test_distribution_and_density_use_class_denominators_and_topological_units(analysis):
    path, summary = analysis
    distribution = pd.read_csv(path / "distribution.csv")
    fig = plot_distribution(path, path / "figures")
    assert fig.axes[0].get_xlabel() == "优势 Δ（拓扑步）"
    assert not fig.axes[0].get_title()
    for kind, line in zip(KINDS, fig.axes[0].lines):
        rows = distribution.loc[distribution.kind == kind]
        assert rows["count"].sum() == summary["class_counts"][kind]
        assert rows.proportion.sum() == pytest.approx(1)
        with np.load(path / f"{kind}.npz") as pool:
            np.testing.assert_array_equal(rows["count"], np.bincount(pool["advantage"], minlength=len(rows)))
        x, density = line.get_data()
        assert (x >= 0).all() and (density >= 0).all()
        assert np.trapz(density, x) == pytest.approx(1, abs=1e-6)
    plt.close(fig)
    fig = plot_topology(path, path / "figures")
    assert len(fig.axes[0].lines) == 19 and len(fig.axes[0].collections) == 14
    assert (path / "figures/advantage_distribution.png").is_file()
    assert (path / "figures/room_topology.png").is_file()
    plt.close(fig)

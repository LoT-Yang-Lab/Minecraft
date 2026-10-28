"""区分物理最短结构和含认知成本的理想模式最优。"""

from itertools import permutations

import numpy as np
import pytest

from cognitivemap.task.optimal import EVENTS, classify_costs, classify_task, sequence_type


def line_task(order):
    distances = np.abs(np.arange(7)[:, None] - np.arange(7))
    return distances, {event: i for i, event in enumerate(order, 1)}


def test_free_mode_includes_package_and_batch_sequences():
    distances, targets = line_task(("A1", "A2", "A3", "B1", "B2", "B3"))
    structure = classify_task(distances, 0, targets)
    result = classify_costs(distances, 0, targets)
    assert structure["class"] == "batch"
    assert result["mode_free_steps"] == result["mode_batch_steps"] == 12
    assert result["mode_free_steps"] < structure["min_free"] + 6
    assert result["mode_free_sequence_ids"] == result["mode_batch_sequence_ids"]
    assert result["optimal_mode"] == "batch"


def test_cognitive_cost_can_change_mode_without_changing_physical_structure():
    distances, targets = line_task(("A1", "B1", "A2", "B2", "A3", "B3"))
    assert classify_task(distances, 0, targets)["class"] == "package"
    before = classify_costs(distances, 0, targets, step_cost=0.1, cognitive_cost=0.16)
    after = classify_costs(distances, 0, targets, step_cost=0.1, cognitive_cost=1.0)
    assert before["optimal_mode"] == "package"
    assert after["optimal_mode"] == "batch"
    assert before["mode_package_steps"] == after["mode_package_steps"] == 12
    assert before["mode_batch_steps"] == after["mode_batch_steps"] == 16
    assert before["mode_package_cost"] == pytest.approx(1.2 + 3 * 0.16)
    assert before["mode_batch_cost"] == pytest.approx(1.6 + 2 * 0.16)
    assert before["mode_free_cost"] == pytest.approx(1.2 + 6 * 0.16)


def test_zero_cognitive_cost_retains_overlapping_mode_ties():
    distances, targets = line_task(("A1", "B1", "A2", "B2", "A3", "B3"))
    result = classify_costs(distances, 0, targets, cognitive_cost=0)
    assert result["optimal_mode"] == "mixed"
    assert result["optimal_modes"] == ("package", "free")
    assert result["mode_margin"] == pytest.approx(0)


def test_each_mode_matches_independent_full_sequence_enumeration():
    distances, targets = line_task(("A1", "A2", "B1", "A3", "B2", "B3"))
    result = classify_costs(distances, 0, targets, step_cost=0.3, cognitive_cost=0.7)
    candidates = {name: [] for name in ("package", "batch", "free")}
    for sequence in permutations(EVENTS):
        if any(sequence.index(f"A{i}") > sequence.index(f"B{i}") for i in (1, 2, 3)):
            continue
        route = [0, *[targets[event] for event in sequence]]
        steps = sum(int(distances[a, b]) for a, b in zip(route, route[1:])) + 6
        kind = sequence_type(sequence)
        if kind in ("package", "batch"):
            candidates[kind].append(steps)
        candidates["free"].append(steps)
    for kind, units in (("package", 3), ("batch", 2), ("free", 6)):
        assert result[f"mode_{kind}_steps"] == min(candidates[kind])
        assert result[f"mode_{kind}_cost"] == pytest.approx(0.3 * min(candidates[kind]) + 0.7 * units)

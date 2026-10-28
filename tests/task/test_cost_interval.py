"""验证认知费整个闭区间的最优结构，而非单点最优模式。"""

import numpy as np
import pytest

from cognitivemap.task.optimal import EVENTS, classify_cost_interval


def line_task(order):
    distances = np.abs(np.arange(7)[:, None] - np.arange(7))
    return distances, {event: i for i, event in enumerate(order, 1)}


@pytest.mark.parametrize("order,expected", [
    (("A1", "B1", "A2", "B2", "A3", "B3"), "package"),
    (("A1", "A2", "A3", "B1", "B2", "B3"), "batch"),
])
def test_same_structure_wins_at_both_endpoints(order, expected):
    distances, targets = line_task(order)
    result = classify_cost_interval(distances, 0, targets)
    assert result["class"] == result["robust_class"] == result["structure_class"] == expected
    assert result["accepted"] == 1
    assert result["interval_lower_class"] == result["interval_upper_class"] == expected
    assert result["interval_min_margin"] > 0


def test_physical_free_is_excluded_when_cost_changes_winning_structure():
    distances, targets = line_task(("A1", "A2", "B1", "A3", "B2", "B3"))
    result = classify_cost_interval(distances, 0, targets)
    assert result["structure_class"] == "free"
    assert result["interval_lower_class"] == "free"
    assert result["interval_upper_class"] == "batch"
    assert result["class"] == result["robust_class"] == "excluded"
    assert result["accepted"] == 0
    assert result["exclusion_reason"] == "class_switch"
    assert result["interval_min_margin"] < 0
    assert classify_cost_interval(distances, 0, targets, cost_range=(0, 0.01))["class"] == "free"


def test_cross_structure_tie_at_upper_endpoint_is_excluded():
    distances, targets = line_task(("A1", "A2", "B1", "A3", "B2", "B3"))
    result = classify_cost_interval(distances, 0, targets, cost_range=(0, 0.05))
    assert result["lower_cost_free"] < result["lower_cost_batch"]
    assert result["upper_cost_free"] == pytest.approx(result["upper_cost_batch"])
    assert result["interval_upper_class"] == "mixed"
    assert result["class"] == "excluded"
    assert result["exclusion_reason"] == "endpoint_tie"
    assert result["interval_min_margin"] == pytest.approx(0)


def test_multiple_optimal_orders_within_one_structure_are_allowed():
    # 三条取送支路：三个AB块任意排列均最优，拆开某个AB块会绕路。
    distances = np.full((7, 7), 20, dtype=int)
    np.fill_diagonal(distances, 0)
    for a, b in ((0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6)):
        distances[a, b] = distances[b, a] = 1
    for k in range(7):
        distances = np.minimum(distances, distances[:, k, None] + distances[None, k, :])
    result = classify_cost_interval(distances, 0, dict(zip(EVENTS, range(1, 7))))
    assert result["class"] == "package"
    assert result["optimal_count"] == 6
    assert len(result["optimal_sequence_ids"]) == 6

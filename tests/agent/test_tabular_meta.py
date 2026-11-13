"""历史单目标模型回归测试（legacy_agent）。"""

import numpy as np
import pytest

from cognitivemap.legacy_agent import MetaController
from cognitivemap.legacy_agent.features import (
    ROOM_FEATURE_NAMES, build_room_distance_features, build_schema_features,
)


def test_room_features_use_three_raw_means_and_only_matched_delivery_pairs():
    # 六个房间位于直线上，非匹配取送距离均值与匹配均值不同。
    rooms = np.array([0, 2, 7, 1, 8, 11])
    distances = np.abs(rooms[:, None] - rooms[None, :])
    targets = dict(zip(("A1", "A2", "A3", "B1", "B2", "B3"), range(6)))
    expected = [14 / 3, 20 / 3, 11 / 3]
    features = build_room_distance_features(distances, targets)
    np.testing.assert_allclose(features, expected)
    assert features.shape == (3,) and features.dtype == np.float64
    assert ROOM_FEATURE_NAMES == ("d_PP", "d_DD", "d_PD")
    for progress in ((0, 0, 0), (2, 1, 0)):
        np.testing.assert_array_equal(
            build_schema_features(distances, targets, progress, 99, feature_set="room3"), features)


@pytest.mark.parametrize("value_model", ["linear", "tabular"])
def test_room_update_changes_only_selected_schema_with_its_exact_rule(value_model):
    meta = MetaController(value_model=value_model, feature_set="room3", alpha=.2, initial_value=-3)
    features = np.array([2., 3., 4.])
    if value_model == "linear":
        assert not hasattr(meta, "q_table")
        assert meta.weights.shape == (3, 3)
        meta.weights[:] = np.arange(9).reshape(3, 3) / 10
        before = meta.weights.copy()
        reward = before[1] @ features + 5
    else:
        assert not hasattr(meta, "weights")
        before = np.full(3, -3.)
        reward = 2
    assert meta.feature_names == ROOM_FEATURE_NAMES
    assert meta.update("Batch", features, reward) == pytest.approx(5)
    if value_model == "linear":
        expected = before.copy()
        expected[1] += .2 * 5 * features
        np.testing.assert_allclose(meta.weights, expected)
    else:
        expected = before.copy()
        expected[1] += .2 * 5
        np.testing.assert_array_equal(meta.q_table[tuple(features)], expected)
    np.testing.assert_array_equal(meta.counts, [0, 1, 0])


def test_tabular_reuses_actual_tuple_and_keeps_distinct_tuples_separate():
    meta = MetaController(value_model="tabular", feature_set="room3", alpha=.5)
    features = np.array([2., 3., 4.])
    other = np.array([2., 3., 4.0001])
    assert meta.update("Free", features, -10) == -10
    assert meta.update("Free", [2, 3, 4], -10) == -5
    assert len(meta.q_table) == 1
    assert meta.get_values(features)[2] == -7.5
    np.testing.assert_array_equal(meta.get_values(other), [0, 0, 0])
    assert len(meta.q_table) == 1
    meta.update("Package-all", other, -2)
    assert len(meta.q_table) == 2
    np.testing.assert_array_equal(meta.get_values(features), [0, 0, -7.5])
    np.testing.assert_array_equal(meta.get_values(other), [-1, 0, 0])
    np.testing.assert_array_equal(meta.counts, [1, 0, 2])


def test_tabular_csv_and_recomputed_means_share_the_same_entry():
    meta = MetaController(value_model="tabular", feature_set="room3", alpha=.5)
    csv_features = [2.333333333333333, 4., 3.]
    recomputed = [7 / 3, 4., 3.]
    meta.update("Free", csv_features, -10)
    np.testing.assert_array_equal(meta.get_values(recomputed), [0, 0, -5])
    assert meta.update("Free", recomputed, -10) == -5
    assert len(meta.q_table) == 1
    np.testing.assert_array_equal(meta.get_values(csv_features), [0, 0, -7.5])


@pytest.mark.parametrize("policy", ["argmax", "epsilon_greedy", "softmax", "ucb"])
def test_tabular_initial_and_batch_queries_are_read_only_even_when_returned_values_change(policy):
    meta = MetaController(value_model="tabular", feature_set="room3", initial_value=-7,
                          selection_policy=policy, rng=np.random.default_rng(2))
    tasks = np.array([[2., 3., 4.], [3., 4., 5.]])
    np.testing.assert_array_equal(meta.get_values(tasks), np.full((2, 3), -7.))
    np.testing.assert_array_equal(meta.get_values(tasks[0]), [-7, -7, -7])
    assert meta.get_values(tasks[:0]).shape == (0, 3)
    assert meta.get_schema_probs(tasks[:0]).shape == (0, 3)
    np.testing.assert_allclose(meta.get_schema_probs(tasks), np.full((2, 3), 1 / 3))
    assert meta.select_schema(tasks[0]) in meta.schemas
    assert not meta.q_table and not meta.counts.any()
    meta.update("Free", tasks[0], -10)
    stored = meta.q_table[tuple(tasks[0])].copy()
    counts = meta.counts.copy()
    values = meta.get_values(tasks)
    values[0] = 100
    meta.get_schema_probs(tasks)
    meta.select_schema(tasks[0])
    np.testing.assert_array_equal(meta.q_table[tuple(tasks[0])], stored)
    np.testing.assert_array_equal(meta.counts, counts)
    assert len(meta.q_table) == 1


def test_linear_and_tabular_share_stable_softmax_probabilities_and_sampling():
    features = np.array([[2., 3., 4.], [3., 4., 5.]])
    weights = np.array([[1000., 2., 0.], [1000., 0., 1.], [1000., 1., 1.]])
    linear = MetaController(value_model="linear", feature_set="room3", weights=weights,
                            selection_policy="softmax", temperature=.5, rng=np.random.default_rng(7))
    tabular = MetaController(value_model="tabular", feature_set="room3",
                             selection_policy="softmax", temperature=.5, rng=np.random.default_rng(7))
    values = features @ weights.T
    tabular.q_table.update((tuple(row), value.copy()) for row, value in zip(features, values))
    expected = np.exp((values - values.max(axis=1, keepdims=True)) / .5)
    expected /= expected.sum(axis=1, keepdims=True)
    for meta in (linear, tabular):
        np.testing.assert_allclose(meta.get_schema_probs(features), expected)
        np.testing.assert_allclose(meta.get_schema_probs(features[0]), expected[0])
        assert meta.get_schema_probs(features[:0]).shape == (0, 3)
    for _ in range(20):
        assert linear.select_schema(features[0]) == tabular.select_schema(features[0])


@pytest.mark.parametrize("value_model", ["linear", "tabular"])
@pytest.mark.parametrize("policy", ["argmax", "epsilon_greedy", "ucb"])
def test_schema_probabilities_match_ties_exploration_and_ucb(value_model, policy):
    meta = MetaController(value_model=value_model, feature_set="room3", selection_policy=policy,
                          epsilon=.3, beta=2.)
    features = np.array([1., 0., 0.])
    values = np.array([2., 2. + 1e-12, 0.])
    if value_model == "linear":
        meta.weights[:, 0] = values
    else:
        meta.q_table[tuple(features)] = values.copy()
    if policy == "ucb":
        meta.counts[:] = [20, 0, 20]
        expected = [.1, .8, .1]
    elif policy == "epsilon_greedy":
        expected = [.45, .45, .1]
    else:
        expected = [.5, .5, 0]
    np.testing.assert_allclose(meta.get_schema_probs(features), expected)
    np.testing.assert_allclose(meta.get_values(features), values)

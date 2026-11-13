"""历史单目标模型回归测试（legacy_agent）。"""

import pickle

import numpy as np
import pytest

from cognitivemap.legacy_agent import MetaController


def test_fixed_rbf_encoding_matches_gaussian_formula_and_batch_values():
    centers = np.array([[0.] * 9, [1.] * 9])
    meta = MetaController(feature_set="relations9", rbf_centers=centers, rbf_width=2.)
    x = np.array([[1., *([0.] * 9)], [1., *([.5] * 9)]])
    expected = np.column_stack((x, [[1., np.exp(-9 / 8)],
                                  [np.exp(-2.25 / 8), np.exp(-2.25 / 8)]]))
    np.testing.assert_allclose(meta.encode_features(x), expected, atol=1e-15)
    np.testing.assert_allclose(meta.encode_features(x[1]), expected[1], atol=1e-15)
    # 偏置不参与中心距离，且原始九项仍保留在编码前部。
    changed_bias = x[0].copy()
    changed_bias[0] = 17
    np.testing.assert_array_equal(meta.encode_features(changed_bias)[-2:], expected[0, -2:])
    assert meta.weights.shape == (3, 12)
    assert meta.feature_names[-2:] == ("RBF_1", "RBF_2")
    meta.weights[:] = np.arange(36).reshape(3, 12) / 10
    np.testing.assert_allclose(meta.get_values(x), expected @ meta.weights.T)
    np.testing.assert_allclose(meta.get_values(x[0]), (expected @ meta.weights.T)[0])


def test_rbf_feedback_updates_only_chosen_row_and_never_centers():
    centers = np.arange(72, dtype=float).reshape(8, 9) / 20
    meta = MetaController(feature_set="relations9", rbf_centers=centers,
                          rbf_width=.8, alpha=.03)
    centers_before = centers.copy()
    centers[:] = -99
    np.testing.assert_array_equal(meta.rbf_centers, centers_before)
    x = np.array([1., *np.linspace(-1., 1., 9)])
    meta.weights[:] = np.arange(54).reshape(3, 18) / 50
    before = meta.weights.copy()
    encoded = meta.encode_features(x)
    reward = float(before[1] @ encoded + 7.)
    error = meta.update("Batch", x, reward)
    assert error == pytest.approx(7.)
    expected = before.copy()
    expected[1] += .03 * error * encoded
    np.testing.assert_allclose(meta.weights, expected, atol=1e-15)
    np.testing.assert_array_equal(meta.weights[[0, 2]], before[[0, 2]])
    np.testing.assert_array_equal(meta.counts, [0, 1, 0])
    np.testing.assert_array_equal(meta.rbf_centers, centers_before)
    assert meta.rbf_width == .8
    assert meta.get_values(x)[1] - before[1] @ encoded == pytest.approx(
        .03 * error * (encoded @ encoded))


@pytest.mark.parametrize("feature_set,size", [("aggregate3", 5), ("spatial3", 4),
                                              ("relations9", 10)])
@pytest.mark.parametrize("policy", ["argmax", "epsilon_greedy", "softmax", "ucb"])
def test_no_rbf_preserves_previous_linear_values_updates_and_rng(feature_set, size, policy):
    seed = 25
    rng = np.random.default_rng(seed)
    old_rng = np.random.default_rng(seed)
    meta = MetaController(feature_set=feature_set, selection_policy=policy,
                          epsilon=.5, beta=2., temperature=.9, rng=rng, alpha=.03)
    old_weights = np.zeros((3, size))
    old_counts = np.zeros(3, dtype=np.int64)
    tasks = np.random.default_rng(6).normal(size=(12, size))
    tasks[:, 0] = 1
    for trial, x in enumerate(tasks):
        np.testing.assert_array_equal(meta.get_values(x), x @ old_weights.T)
        values = x @ old_weights.T
        if policy == "ucb":
            values += 2. * np.sqrt(np.log1p(old_counts.sum()) / (1 + old_counts))
        if policy == "softmax":
            probs = np.exp((values - values.max()) / .9)
            index = old_rng.choice(3, p=probs / probs.sum())
        elif policy in ("epsilon_greedy", "ucb") and old_rng.random() < .5:
            index = old_rng.choice(3)
        else:
            best = np.flatnonzero(np.isclose(values, values.max(), rtol=0, atol=1e-10))
            index = old_rng.choice(best)
        schema = meta.select_schema(x)
        assert schema == meta.schemas[index]
        reward = float(20 + trial)
        error = float(reward - (x @ old_weights.T)[index])
        old_weights[index] += .03 * error * x
        old_counts[index] += 1
        assert meta.update(schema, x, reward) == error
        assert meta.weights.tobytes() == old_weights.tobytes()
        assert meta.counts.tobytes() == old_counts.tobytes()
        assert rng.bit_generator.state == old_rng.bit_generator.state
    assert meta.rbf_centers is None
    assert meta.encode_features(tasks) is tasks
    assert meta.get_values(tasks).tobytes() == (tasks @ old_weights.T).tobytes()


def test_fixed_rbf_can_express_curvature_and_survives_serialization():
    centers = np.zeros((8, 9))
    meta = MetaController(feature_set="relations9", rbf_centers=centers,
                          rbf_width=1., rng=np.random.default_rng(9), alpha=.01)
    meta.weights[0, 10] = 1
    x = np.array([[1., *([-1.] * 9)], [1., *([0.] * 9)], [1., *([1.] * 9)]])
    values = meta.get_values(x)
    assert values[1, 0] > (values[0, 0] + values[2, 0]) / 2
    meta.update(meta.schemas[0], x[1], 3.)
    restored = pickle.loads(pickle.dumps(meta))
    np.testing.assert_array_equal(restored.get_values(x), meta.get_values(x))
    np.testing.assert_array_equal(restored.rbf_centers, meta.rbf_centers)
    np.testing.assert_array_equal(restored.counts, meta.counts)
    assert restored.feature_names == meta.feature_names
    assert restored.rbf_width == meta.rbf_width
    assert restored.select_schema(x[0]) == meta.select_schema(x[0])
    assert restored.update("Free", x[2], -2.) == meta.update("Free", x[2], -2.)
    np.testing.assert_array_equal(restored.weights, meta.weights)

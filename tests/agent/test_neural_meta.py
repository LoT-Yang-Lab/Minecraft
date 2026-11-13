"""历史单目标模型回归测试（legacy_agent）。"""

"""九维小网络的精确梯度、逐反馈学习、初始化及保存恢复。"""

import copy
import pickle

import numpy as np
import pytest

from cognitivemap.legacy_agent import NeuralMetaController


def make_meta(**kwargs):
    return NeuralMetaController(init_rng=np.random.default_rng(4), **kwargs)


def test_initial_predictions_parameter_count_and_independent_initialization_rng():
    rng = np.random.default_rng(19)
    before = copy.deepcopy(rng.bit_generator.state)
    meta = make_meta(rng=rng)
    assert rng.bit_generator.state == before
    assert meta.weights.shape == (3, 45)
    assert len(meta.feature_names) == 45
    assert meta.feature_set == "relations9"
    assert meta.rbf_centers is None
    x = np.column_stack((np.ones(7), np.random.default_rng(2).normal(size=(7, 9))))
    np.testing.assert_array_equal(meta.get_values(x), np.full((7, 3), 30.))
    np.testing.assert_array_equal(meta.get_values(x[0]), [30., 30., 30.])
    w, b, v, output_bias = meta._parameters()
    assert np.max(np.abs(w)) <= np.sqrt(6 / 13)
    assert not np.array_equal(w[0], w[1])
    np.testing.assert_array_equal(b, 0)
    np.testing.assert_array_equal(v, 0)
    np.testing.assert_array_equal(output_bias, 30)
    np.testing.assert_array_equal(make_meta().weights, meta.weights)


def test_update_gradient_matches_finite_differences_for_all_parameters():
    rng = np.random.default_rng(2)
    meta = make_meta(alpha=.04)
    meta.weights[:] = rng.normal(scale=.2, size=meta.weights.shape)
    x = np.r_[1., rng.normal(size=9)]
    index = 1
    before = meta.weights.copy()
    prediction = meta.get_values(x)[index]
    numeric = np.empty(45)
    step = 1e-6
    for column in range(45):
        meta.weights[index, column] += step
        upper = meta.get_values(x)[index]
        meta.weights[index, column] -= 2 * step
        lower = meta.get_values(x)[index]
        numeric[column] = (upper - lower) / (2 * step)
        meta.weights[index, column] = before[index, column]
    error = meta.update(meta.schemas[index], x, prediction + 2.)
    assert error == pytest.approx(2.)
    actual = (meta.weights[index] - before[index]) / (meta.alpha * error)
    np.testing.assert_allclose(actual, numeric, rtol=1e-6, atol=1e-9)
    np.testing.assert_array_equal(meta.weights[[0, 2]], before[[0, 2]])
    np.testing.assert_array_equal(meta.counts, [0, 1, 0])


def test_one_feedback_uses_old_parameters_then_hidden_layer_learns_on_next_feedback():
    meta = make_meta(alpha=.02)
    x = np.r_[1., np.linspace(-.4, .8, 9)]
    before = meta.weights.copy()
    hidden = np.tanh(before[0, :36].reshape(4, 9) @ x[1:])
    error = meta.update(meta.schemas[0], x, 35.)
    expected = before.copy()
    # 初始输出权重为零，所以第一次隐藏层梯度为零；输出权重与偏置仍然学习。
    expected[0, 40:44] += .02 * 5 * hidden
    expected[0, -1] += .02 * 5
    assert error == 5
    np.testing.assert_allclose(meta.weights, expected, atol=1e-15)
    np.testing.assert_array_equal(meta.weights[0, :40], before[0, :40])
    before_second = meta.weights.copy()
    meta.update(meta.schemas[0], x, 35.)
    assert np.any(meta.weights[0, :36] != before_second[0, :36])
    assert np.any(meta.weights[0, 36:40] != before_second[0, 36:40])
    np.testing.assert_array_equal(meta.weights[1:], before[1:])
    np.testing.assert_array_equal(meta.counts, [2, 0, 0])


def test_batch_predictions_ignore_bias_and_match_manual_network():
    meta = make_meta()
    meta.weights[:] = np.random.default_rng(3).normal(size=meta.weights.shape)
    x = np.random.default_rng(5).normal(size=(5, 10))
    expected = []
    for features in x:
        row = []
        for parameters in meta.weights:
            hidden = np.tanh(parameters[:36].reshape(4, 9) @ features[1:] + parameters[36:40])
            row.append(parameters[40:44] @ hidden + parameters[-1])
        expected.append(row)
    np.testing.assert_allclose(meta.get_values(x), expected, atol=1e-13)
    changed_bias = x.copy()
    changed_bias[:, 0] = 99
    np.testing.assert_array_equal(meta.get_values(changed_bias), meta.get_values(x))
    np.testing.assert_allclose(meta.get_values(x[0]), expected[0], atol=1e-13)


def test_pickle_and_flat_weights_reload_preserve_predictions_and_next_update():
    meta = make_meta(rng=np.random.default_rng(6), epsilon=.5)
    x = np.r_[1., np.linspace(-1., 1., 9)]
    meta.update("Batch", x, 45.)
    restored = pickle.loads(pickle.dumps(meta))
    np.testing.assert_array_equal(restored.get_values(x), meta.get_values(x))
    assert restored.select_schema(x) == meta.select_schema(x)
    assert restored.update("Free", x, -4.) == meta.update("Free", x, -4.)
    np.testing.assert_array_equal(restored.weights, meta.weights)
    np.testing.assert_array_equal(restored.counts, meta.counts)
    weights = meta.weights.copy()
    from_weights = make_meta(weights=weights)
    weights[:] = -99
    np.testing.assert_array_equal(from_weights.weights, meta.weights)
    np.testing.assert_array_equal(from_weights.get_values(x), meta.get_values(x))


@pytest.mark.parametrize("library,count", [("package", 2), ("batch", 2), ("free", 1)])
def test_independent_network_count_follows_available_library(library, count):
    meta = make_meta(library=library, hidden_size=2, selection_policy="argmax",
                     rng=np.random.default_rng(0))
    assert meta.weights.shape == (count, 23)
    x = np.r_[1., np.zeros(9)]
    schema = meta.select_schema(x)
    meta.update(schema, x, 33.)
    assert meta.counts.sum() == 1
    assert meta.get_values(x).shape == (count,)

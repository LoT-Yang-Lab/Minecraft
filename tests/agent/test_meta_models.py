from copy import deepcopy

import numpy as np
import pytest

from cognitivemap.agent.meta_controller import MetaController
from cognitivemap.agent.programs import PROGRAMS


def test_linear_uses_bias_and_updates_only_executed_program():
    weights = np.arange(12, dtype=np.float64).reshape(3, 4) / 10
    before = weights.copy()
    features = np.array([2., 3., 4.])
    encoded = np.r_[1., features]
    meta = MetaController(weights=weights, alpha=.2)
    assert meta.weights.shape == (3, 4)
    assert meta.feature_names == ("bias", "d_PP", "d_DD", "d_PD")
    np.testing.assert_allclose(meta.get_values(features), before @ encoded)
    reward = before[1] @ encoded + 5
    assert meta.update("Batch", reward, features) == pytest.approx(5)
    expected = before.copy()
    expected[1] += .2 * 5 * encoded
    np.testing.assert_allclose(meta.weights, expected)
    np.testing.assert_array_equal(weights, before)
    np.testing.assert_array_equal(meta.counts, [0, 1, 0])


def test_bias_can_learn_when_all_distance_features_are_zero():
    meta = MetaController(alpha=.5)
    meta.update("Package", -8, np.zeros(3))
    np.testing.assert_array_equal(meta.weights[0], [-4, 0, 0, 0])
    np.testing.assert_array_equal(meta.get_values([0, 0, 0]), [-4, 0, 0])


def test_direct_values_are_shared_across_layouts_and_update_one_value():
    meta = MetaController(value_model="direct", alpha=.1, initial_value=-100)
    assert meta.q_values.shape == (3,)
    assert not hasattr(meta, "weights")
    assert meta.update("Package", -80) == 20
    expected = [-98, -100, -100]
    np.testing.assert_array_equal(meta.get_values(), expected)
    np.testing.assert_array_equal(meta.get_values([1, 2, 3]), expected)
    np.testing.assert_array_equal(meta.get_values([20, -5, 99]), expected)
    np.testing.assert_array_equal(meta.counts, [1, 0, 0])


@pytest.mark.parametrize("value_model", ["linear", "direct"])
def test_initial_value_is_the_same_for_every_layout(value_model):
    meta = MetaController(value_model=value_model, initial_value=-7)
    features = np.array([[2., 3., 4.], [3., 4., 5.]])
    np.testing.assert_array_equal(meta.get_values(features), np.full((2, 3), -7))
    assert meta.get_values(features[:0]).shape == (0, 3)
    assert meta.get_program_probs(features[:0]).shape == (0, 3)
    np.testing.assert_allclose(meta.get_program_probs(features), np.full((2, 3), 1 / 3))


def test_weights_and_direct_values_restore_models_without_sharing_input_memory():
    weights = np.arange(12.).reshape(3, 4)
    q_values = np.array([-5., -3., -1.])
    linear = MetaController(weights=weights, initial_value=-99)
    direct = MetaController(value_model="direct", q_values=q_values, initial_value=-99)
    np.testing.assert_array_equal(linear.weights, weights)
    np.testing.assert_array_equal(direct.get_values(), q_values)
    linear.weights[0, 0] = 99
    direct.q_values[0] = 99
    assert weights[0, 0] == 0
    assert q_values[0] == -5


@pytest.mark.parametrize("value_model", ["linear", "direct"])
def test_softmax_uses_inverse_temperature_and_stable_values(value_model):
    values = np.array([10000., 10001., 9999.])
    weights = np.zeros((3, 4))
    weights[:, 0] = values
    meta = MetaController(value_model=value_model, weights=weights,
                          q_values=values, beta=2)
    expected = np.exp(2 * (values - values.max()))
    expected /= expected.sum()
    np.testing.assert_allclose(meta.get_program_probs([2, 3, 4]), expected)
    meta.beta = 0
    np.testing.assert_allclose(meta.get_program_probs([2, 3, 4]), np.full(3, 1 / 3))


@pytest.mark.parametrize("value_model", ["linear", "direct"])
def test_queries_do_not_change_values_counts_or_rng(value_model):
    rng = np.random.default_rng(12)
    meta = MetaController(value_model=value_model, rng=rng)
    features = np.array([[2., 3., 4.], [3., 4., 5.]])
    state = deepcopy(rng.bit_generator.state)
    before = meta.get_values(features)
    values = meta.get_values(features)
    values[:] = 100
    meta.get_program_probs(features)
    np.testing.assert_array_equal(meta.get_values(features), before)
    np.testing.assert_array_equal(meta.counts, [0, 0, 0])
    assert rng.bit_generator.state == state
    assert meta.select_program(features[0]) in PROGRAMS
    assert rng.bit_generator.state != state
    np.testing.assert_array_equal(meta.counts, [0, 0, 0])


def test_linear_queries_vary_with_features():
    weights = np.zeros((3, 4))
    weights[0, 1] = 1
    meta = MetaController(weights=weights)
    assert meta.get_program_probs([1, 0, 0])[0] < meta.get_program_probs([3, 0, 0])[0]

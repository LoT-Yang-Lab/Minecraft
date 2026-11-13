"""历史单目标模型回归测试（legacy_agent）。"""

import numpy as np
import pytest

from cognitivemap.legacy_agent import HRLAgent, MetaController, SCHEMAS, SCHEMA_UNITS, SRController


@pytest.mark.parametrize("alpha", [0.01, 0.2])
@pytest.mark.parametrize("error", [5., -3.])
def test_online_update_changes_only_selected_nonzero_row(alpha, error):
    weights = np.arange(12, dtype=np.float64).reshape(3, 4) / 10
    meta = MetaController(weights=weights, feature_set="spatial3", alpha=alpha)
    x = np.array([1., .25, .5, .75])
    reward = weights[1] @ x + error
    assert meta.update("Batch", x, reward) == pytest.approx(error)
    expected = weights.copy()
    expected[1] += alpha * error * x
    np.testing.assert_allclose(meta.weights, expected, atol=1e-15)
    np.testing.assert_array_equal(meta.counts, [0, 1, 0])
    np.testing.assert_allclose(meta.get_values(x)[1] - weights[1] @ x,
                               alpha * error * (x @ x))


def test_repeated_online_feedback_uses_latest_prediction_at_each_trial():
    meta = MetaController(feature_set="spatial3", alpha=0.1)
    x = np.array([1., 0, 0, 0])
    # 连续相同反馈应逐渐缩小误差；随后负反馈使用第三次更新前的当前预测。
    assert meta.update("Free", x, 10) == pytest.approx(10)
    assert meta.weights[2, 0] == pytest.approx(1)
    assert meta.update("Free", x, 10) == pytest.approx(9)
    assert meta.weights[2, 0] == pytest.approx(1.9)
    assert meta.update("Free", x, -1) == pytest.approx(-2.9)
    assert meta.weights[2, 0] == pytest.approx(1.61)
    np.testing.assert_array_equal(meta.weights[:2], np.zeros((2, 4)))
    np.testing.assert_array_equal(meta.counts, [0, 0, 3])


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("learn", [True, False])
def test_online_agent_updates_once_only_at_learned_episode_end(small_env, monkeypatch, schema, learn):
    env = small_env
    meta = MetaController(feature_set="spatial3", alpha=0.03,
                          selection_policy="argmax", rng=np.random.default_rng(0))
    index = meta.schemas.index(schema)
    meta.weights[index, 0] = 10
    agent = HRLAgent(meta, SRController(rng=np.random.default_rng(1)), cognitive_cost=0.02)
    calls = []
    update = meta.update
    def observed_update(chosen, features, reward):
        calls.append((chosen, features.copy(), reward))
        return update(chosen, features, reward)
    monkeypatch.setattr(meta, "update", observed_update)
    before = meta.weights.copy()
    obs, _ = env.reset()
    agent.reset(env)
    for _ in range(100):
        action = agent.get_action(obs)
        obs, reward, done, _, _ = env.step(action)
        record = agent.update(reward, obs, done, learn=learn)
        if done:
            break
        assert record is None and not calls and not meta.counts.any()
        np.testing.assert_array_equal(meta.weights, before)
    assert done and tuple(obs["progress"]) == (2, 2, 2)
    assert record["schema"] == schema
    expected_reward = 100 - env.step_cost * env.step_count - 0.02 * SCHEMA_UNITS[schema]
    assert record["reward"] == pytest.approx(expected_reward)
    expected = before.copy()
    if learn:
        assert len(calls) == 1 and calls[0][0] == schema
        np.testing.assert_array_equal(calls[0][1], agent.features)
        assert calls[0][2] == record["reward"]
        error = expected_reward - before[index] @ agent.features
        expected[index] += meta.alpha * error * agent.features
        assert record["prediction_error"] == pytest.approx(error)
        assert meta.counts[index] == meta.counts.sum() == 1
    else:
        assert not calls and not meta.counts.any() and record["prediction_error"] is None
    np.testing.assert_allclose(meta.weights, expected, atol=1e-12)

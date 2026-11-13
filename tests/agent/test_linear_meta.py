"""历史单目标模型回归测试（legacy_agent）。"""

import numpy as np
import pytest

from cognitivemap.legacy_agent import (
    SCHEMAS, SCHEMA_UNITS, HRLAgent, MetaController, SRController, build_schema_features,
)


@pytest.mark.parametrize("feature_set,size", [("aggregate3", 5), ("spatial3", 4), ("relations9", 10)])
def test_linear_values_support_single_batch_and_empty_inputs(feature_set, size):
    features = np.column_stack((np.ones(4), np.random.default_rng(2).random((4, size - 1))))
    weights = np.arange(3 * size).reshape(3, size) / 10
    meta = MetaController(weights=weights, feature_set=feature_set)
    np.testing.assert_allclose(meta.get_values(features), features @ weights.T)
    np.testing.assert_allclose(meta.get_values(features[0]), features[0] @ weights.T)
    assert meta.get_values(features[:0]).shape == (0, 3)


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("learn", [False, True])
def test_forced_schema_runs_real_episode_without_policy_selection(schema, learn, monkeypatch, small_env):
    env = small_env
    meta = MetaController(selection_policy="argmax")
    index = meta.schemas.index(schema)
    meta.weights[(index + 1) % len(SCHEMAS), 0] = 1000
    meta.weights[index, 0] = 7
    agent = HRLAgent(meta, SRController(rng=np.random.default_rng(1)))
    monkeypatch.setattr(meta, "select_schema", lambda features: pytest.fail("固定 schema 不应调用策略选择"))
    obs, _ = env.reset()
    agent.reset(env, cognitive_cost=0.7, schema=schema)
    assert agent.schema == schema and agent.features is None
    total = 0.0
    events = []
    for _ in range(100):
        action = agent.get_action(obs)
        assert agent.schema == schema
        obs, reward, done, _, info = env.step(action)
        total += reward
        if info["event"]:
            events.append(info["event"])
        record = agent.update(reward, obs, done, learn=learn)
        if done:
            break
    assert done and tuple(obs["progress"]) == (2, 2, 2)
    assert record["schema"] == schema and record["predicted"] == 7
    assert record["start_pos"] == env.start_pos and record["start_progress"] == (0, 0, 0)
    penalty = 0.7 * SCHEMA_UNITS[schema]
    assert record["cognitive_units"] == SCHEMA_UNITS[schema]
    assert record["cognitive_penalty"] == penalty
    assert record["steps"] == env.step_count
    assert record["reward"] == pytest.approx(total - penalty)
    assert record["reward"] == pytest.approx(env.completion_bonus - env.step_cost * env.step_count - penalty)
    np.testing.assert_array_equal(agent.features,
                                  build_schema_features(env.distances, env.targets, (0, 0, 0), 0.7))
    if schema == "Package-all":
        assert all(a[0] == "A" and b == "B" + a[1] for a, b in zip(events[::2], events[1::2]))
    elif schema == "Batch":
        assert all(event[0] == "A" for event in events[:3])
        assert all(event[0] == "B" for event in events[3:])
    assert meta.counts[index] == meta.counts.sum() == int(learn)
    expected = np.zeros_like(meta.weights)
    expected[(index + 1) % len(SCHEMAS), 0] = 1000
    expected[index, 0] = 7
    if learn:
        error = record["reward"] - 7
        expected[index] += meta.alpha * error * agent.features
    np.testing.assert_allclose(meta.weights, expected)

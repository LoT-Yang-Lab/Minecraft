import numpy as np
import pytest

from cognitivemap.agent import (
    SCHEMAS, SCHEMA_UNITS, HRLAgent, MetaController, SRController,
    build_schema_features, build_value_features,
)


@pytest.mark.parametrize("value_model,size", [("linear", 5), ("rbf", 32)])
def test_value_features_preserve_raw_inputs_and_support_batches(value_model, size):
    features = np.array([[1., 0.25, 0.5, 0.75, 0.2], [1., 0.5, 0.75, 0.25, 0.8]])
    encoded = build_value_features(features, value_model)
    assert encoded.shape == (2, size)
    np.testing.assert_array_equal(encoded[:, :5], features)
    np.testing.assert_array_equal(build_value_features(features[0], value_model), encoded[0])
    assert build_value_features(features[:0], value_model).shape == (0, size)
    meta = MetaController(value_model=value_model)
    assert meta.weights.shape == (3, size)
    assert meta.gram.shape == (3, size, size)
    assert meta.target.shape == (3, size)
    assert len(meta.feature_names) == size
    assert meta.feature_names[:5] == ("bias", "CA", "CB", "CP", "cognitive_cost")
    meta.weights[:] = np.arange(3 * size).reshape(3, size)
    np.testing.assert_allclose(meta.get_values(features), encoded @ meta.weights.T)
    np.testing.assert_allclose(meta.get_values(features[0]), encoded[0] @ meta.weights.T)


def test_rbf_uses_fixed_spatial_centers_and_ignores_cost():
    features = np.array([[1., 0.25, 0.5, 0.75, 0.], [1., 0.25, 0.5, 0.75, 1.]])
    encoded = build_value_features(features, "rbf")
    centers = np.array([(a, b, p) for a in (0.25, 0.5, 0.75)
                        for b in (0.25, 0.5, 0.75) for p in (0.25, 0.5, 0.75)])
    expected = np.exp(-np.sum((features[0, 1:4] - centers) ** 2, axis=1) / (2 * 0.2 ** 2))
    np.testing.assert_allclose(encoded[0, 5:], expected)
    np.testing.assert_array_equal(encoded[0, 5:], encoded[1, 5:])
    assert encoded[0, 5 + 5] == 1


def test_unknown_value_model_is_rejected_explicitly():
    with pytest.raises(ValueError, match="Unknown value model"):
        build_value_features(np.ones(5), "unknown")
    with pytest.raises(ValueError, match="Unknown value model"):
        MetaController(value_model="unknown")


@pytest.mark.parametrize("value_model", ["linear", "rbf"])
def test_value_update_uses_only_the_executed_schema_row(value_model):
    meta = MetaController(value_model=value_model, ridge=0.3, library="package")
    meta.weights[:] = 0.5
    before = meta.weights.copy()
    features = np.array([1., 0.25, 0.5, 0.75, 0.2])
    encoded = build_value_features(features, value_model)
    prediction = meta.get_values(features)[1]
    assert meta.update("Free", features, 8) == pytest.approx(8 - prediction)
    np.testing.assert_array_equal(meta.counts, [0, 1])
    assert not meta.gram[0].any() and not meta.target[0].any()
    assert meta.reward_square[0] == 0
    np.testing.assert_allclose(meta.gram[1], np.outer(encoded, encoded))
    np.testing.assert_allclose(meta.target[1], 8 * encoded)
    np.testing.assert_array_equal(meta.weights, before)
    meta.fit()
    np.testing.assert_array_equal(meta.weights[0], before[0])
    np.testing.assert_allclose(meta.weights[1],
                               np.linalg.solve(np.outer(encoded, encoded) + 0.3 * np.eye(len(encoded)), 8 * encoded))


def test_rbf_cumulative_statistics_match_batch_ridge():
    rng = np.random.default_rng(12)
    raw = np.column_stack((np.ones(83), rng.random((83, 4))))
    encoded = build_value_features(raw, "rbf")
    rows = rng.integers(0, len(SCHEMAS), len(raw))
    rewards = rng.normal(90, 2, size=len(raw))
    meta = MetaController(value_model="rbf", ridge=0.01)
    for end, (row, features, reward) in enumerate(zip(rows, raw, rewards), 1):
        prediction = meta.get_values(features)[row]
        assert meta.update(SCHEMAS[row], features, reward) == pytest.approx(reward - prediction)
        if end not in (1, 29, len(raw)):
            continue
        squared_error = 0.0
        actual_rmse = meta.fit()
        for index in range(len(SCHEMAS)):
            chosen = rows[:end] == index
            if not chosen.any():
                continue
            observed, y = encoded[:end][chosen], rewards[:end][chosen]
            expected = np.linalg.solve(observed.T @ observed + meta.ridge * np.eye(32), observed.T @ y)
            np.testing.assert_allclose(meta.weights[index], expected, atol=1e-9)
            np.testing.assert_allclose(meta.gram[index], observed.T @ observed, atol=1e-12)
            np.testing.assert_allclose(meta.target[index], observed.T @ y, atol=1e-10)
            squared_error += np.sum((y - observed @ expected) ** 2)
        assert actual_rmse == pytest.approx(np.sqrt(squared_error / end), abs=1e-7)


@pytest.mark.parametrize("value_model", ["linear", "rbf"])
@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("learn", [False, True])
def test_forced_schema_runs_real_episode_without_policy_selection(value_model, schema, learn, monkeypatch, small_env):
    env = small_env
    meta = MetaController(value_model=value_model, selection_policy="argmax")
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
    if learn:
        encoded = build_value_features(agent.features, value_model)
        np.testing.assert_allclose(meta.gram[index], np.outer(encoded, encoded))
        np.testing.assert_allclose(meta.target[index], encoded * record["reward"])
    else:
        assert not meta.gram.any() and not meta.target.any()

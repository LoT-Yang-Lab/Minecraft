from pathlib import Path

import numpy as np
import pytest

from cognitivemap.agent import (
    SCHEMAS, build_schema_features, eligible_goals,
    HRLAgent, MetaController, SRController,
)
from cognitivemap.task import DeliveryEnv

DATA = Path(__file__).resolve().parents[2] / "data/maps/rooms_001"


def make_env(task=1):
    return DeliveryEnv(DATA / "map.txt", DATA / "tasks" / f"task_{task:03d}.txt")


def make_agent(schema, cost=0):
    weights = np.zeros((len(SCHEMAS), 4))
    weights[SCHEMAS.index(schema), 0] = 1
    meta = MetaController(weights=weights, selection_policy="argmax", rng=np.random.default_rng(0))
    return HRLAgent(meta, SRController(rng=np.random.default_rng(1)), schema_cost=cost)


@pytest.mark.parametrize("progress,values", [
    ((0, 0, 0), (0.5, 0.5, 2 / 3)),
    ((1, 0, 0), (1, 0.5, 0.5)),
    ((2, 0, 0), (1, 0, 0.5)),
    ((1, 0, 2), (0, 0.5, 0.5)),
    ((1, 1, 2), (0, 0.5, 0)),
    ((2, 2, 2), (0, 0, 0)),
])
def test_schema_features_follow_remaining_targets(progress, values):
    env = make_env(2)
    features = build_schema_features(env.distances, env.targets, progress)
    np.testing.assert_allclose(features, [1, *values])
    assert features.shape == (4,) and features.dtype == np.float64
    assert np.all((0 <= features) & (features <= 1))


def test_schemas_define_choices_and_package_commitment():
    assert SCHEMAS == ("Package-all", "Batch", "Free")
    assert eligible_goals("Package-all", (0, 0, 0)) == ("A1", "A2", "A3")
    assert eligible_goals("Package-all", (1, 0, 0), package=0) == ("B1",)
    assert eligible_goals("Package-all", (2, 0, 1)) == ("A2", "B3")
    assert eligible_goals("Batch", (1, 0, 0)) == ("A2", "A3")
    assert eligible_goals("Batch", (1, 1, 2)) == ("B1", "B2")
    assert eligible_goals("Batch", (2, 2, 2)) == ()
    assert eligible_goals("Free", (1, 0, 2)) == ("B1", "A2")
    assert eligible_goals("Free", (2, 2, 2)) == ()


def test_episode_regression_uses_only_observed_returns_and_defers_fit():
    meta = MetaController(ridge=1)
    meta.weights[:] = 1000
    x = np.array([1., 0, 0, 0])
    before = meta.weights.copy()
    assert meta.update("Package-all", x, 10) == -990
    meta.update("Package-all", x, 10)
    meta.update("Batch", x, 80)
    np.testing.assert_array_equal(meta.weights, before)
    np.testing.assert_array_equal(meta.counts, [2, 1, 0])
    x[0] = 50
    assert meta.samples[0][0][0][0] == 1
    error = meta.fit()
    np.testing.assert_allclose(meta.weights[0], [20 / 3, 0, 0, 0])
    np.testing.assert_allclose(meta.weights[1], [40, 0, 0, 0])
    assert error == pytest.approx((2 * (10 - 20 / 3) + 40) / 3)


def test_unobserved_schema_keeps_its_weights():
    meta = MetaController(ridge=1)
    meta.weights[1] = [4, 3, 2, 1]
    before = meta.weights[1].copy()
    meta.update("Package-all", np.array([1., 0, 0, 0]), 10)
    meta.fit()
    np.testing.assert_array_equal(meta.weights[1], before)


@pytest.mark.parametrize("policy", ["argmax", "epsilon_greedy", "softmax", "ucb"])
def test_schema_policies_choose_higher_value(policy):
    meta = MetaController(selection_policy=policy, epsilon=0, temperature=0.01)
    meta.weights[1, 0] = 1000
    assert meta.select_schema(np.ones(4)) == "Batch"


def test_ties_and_exploration_sample_all_three_schemas():
    x = np.ones(4)
    meta = MetaController(selection_policy="argmax", rng=np.random.default_rng(0))
    meta.weights[0, 0] = 1e-12
    chosen = [meta.select_schema(x) for _ in range(400)]
    assert set(chosen) == set(SCHEMAS)
    assert all(100 < chosen.count(schema) < 170 for schema in SCHEMAS)
    meta.selection_policy = "epsilon_greedy"
    meta.epsilon = 1
    meta.weights[0, 0] = 1000
    assert set(meta.select_schema(x) for _ in range(100)) == set(SCHEMAS)
    meta.selection_policy = "ucb"
    meta.epsilon = 0
    meta.weights[:] = 0
    meta.counts[:] = [100, 1, 100]
    assert meta.select_schema(x) == "Batch"
    meta.beta = 0
    meta.weights[0, 0] = 1
    assert meta.select_schema(x) == "Package-all"


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("cost", [0., 2.5])
@pytest.mark.parametrize("learn", [False, True])
def test_agent_selects_once_and_records_only_at_trial_end(schema, cost, learn, monkeypatch):
    env = make_env(2)
    agent = make_agent(schema, cost)
    obs, _ = env.reset()
    agent.reset(env)
    weights = agent.meta.weights.copy()
    calls, events, records = [], [], []
    select = agent.meta.select_schema
    def selected(features):
        calls.append(features.copy())
        return select(features)
    monkeypatch.setattr(agent.meta, "select_schema", selected)
    total = 0
    for _ in range(100):
        action = agent.get_action(obs)
        assert agent.schema == schema
        obs, reward, done, _, info = env.step(action)
        total += reward
        record = agent.update(reward, obs, done, learn=learn)
        if info["event"]:
            events.append(info["event"])
        if record is not None:
            assert done
            records.append(record)
        if done:
            break
    assert done and len(calls) == len(records) == 1
    record = records[0]
    assert record["schema"] == schema and record["steps"] == env.step_count
    assert record["reward"] == total - cost == 100 - 2 * env.step_count - cost
    np.testing.assert_array_equal(agent.meta.weights, weights)
    assert sum(map(len, agent.meta.samples)) == agent.meta.counts.sum() == int(learn)
    if schema == "Package-all":
        for a, b in zip(events[::2], events[1::2]):
            assert a[0] == "A" and b == "B" + a[1]
    elif schema == "Batch":
        assert all(event[0] == "A" for event in events[:3])
        assert all(event[0] == "B" for event in events[3:])
    counts = agent.meta.counts.copy()
    obs, _ = env.reset()
    agent.reset(env)
    assert agent.schema is agent.goal is agent.package is None
    np.testing.assert_array_equal(agent.meta.weights, weights)
    np.testing.assert_array_equal(agent.meta.counts, counts)


def test_package_all_selects_by_sr_pickup_value_instead_of_total_pair_cost():
    env = make_env()
    env.targets = dict(zip(("A1", "B1", "A2", "B2", "A3", "B3"), (0, 5, 3, 4, 8, 6)))
    obs, _ = env.reset()
    agent = make_agent("Package-all")
    agent.reset(env)
    agent.get_action(obs)
    assert env.distances[env.start_pos, 0] < env.distances[env.start_pos, 3]
    assert (env.distances[env.start_pos, 0] + env.distances[0, 5]
            > env.distances[env.start_pos, 3] + env.distances[3, 4])
    scores = agent.sr.get_goal_values(env.start_pos, [env.targets[f"A{i}"] for i in range(1, 4)])
    assert agent.goal == f"A{scores.argmax() + 1}" and agent.package == scores.argmax()


def test_package_pickup_does_not_reselect_closer_other_package():
    env = make_env()
    env.targets = dict(zip(("A1", "B1", "A2", "B2", "A3", "B3"), (0, 8, 1, 4, 3, 6)))
    env.reset()
    env.player_pos = 0
    obs = env._get_obs()
    agent = make_agent("Package-all")
    agent.reset(env)
    assert agent.get_action(obs) == DeliveryEnv.Action.INTERACT
    obs, reward, done, _, _ = env.step(DeliveryEnv.Action.INTERACT)
    agent.update(reward, obs, done, learn=False)
    assert env.distances[0, env.targets["A2"]] < env.distances[0, env.targets["B1"]]
    agent.get_action(obs)
    assert agent.package == 0 and agent.goal == "B1"


def test_batch_retains_goal_until_interaction_and_schema_until_end():
    env = make_env()
    obs, _ = env.reset()
    agent = make_agent("Batch")
    agent.reset(env)
    action = agent.get_action(obs)
    assert agent.goal == "A1"
    obs, reward, done, _, _ = env.step(action)
    agent.update(reward, obs, done, learn=False)
    np.testing.assert_array_equal(obs["progress"], [0, 0, 0])
    assert agent.goal == "A1"
    assert agent.get_action(obs) == DeliveryEnv.Action.INTERACT
    obs, reward, done, _, _ = env.step(DeliveryEnv.Action.INTERACT)
    agent.update(reward, obs, done, learn=False)
    assert agent.goal is None and agent.schema == "Batch"
    agent.get_action(obs)
    assert agent.goal in ("A2", "A3")


def test_sr_definition_and_action_readout():
    env = make_env()
    sr = SRController(rng=np.random.default_rng(0))
    sr.reset(env.neighbors)
    np.testing.assert_allclose(sr.transition_matrix.sum(axis=1), 1)
    np.testing.assert_allclose(sr.transition_matrix[2, [0, 1]], [0.5, 0.5])
    np.testing.assert_allclose(sr.transition_matrix[0, [1, 2, 7]], [1 / 3] * 3)
    assert not np.diag(sr.transition_matrix).any()
    np.testing.assert_allclose((np.eye(9) - sr.gamma * sr.transition_matrix) @ sr.sr_matrix, np.eye(9), atol=1e-14)

    probs = sr.get_action_probs(2, 0)
    np.testing.assert_array_equal(probs, [1, 0])
    sr.action_cost = 10
    np.testing.assert_allclose(sr.get_action_probs(2, 0), probs)
    assert {sr.get_action({"player_pos": 2}, 0) for _ in range(200)} == {0}

def test_sr_uses_goal_reward_values_and_q(monkeypatch):
    sr = SRController(gamma=0.5, action_cost=0.2, goal_reward=2)
    neighbors = ((1, 2), (0,), (0,))
    # 直接控制价值读出，验证按当前 goal 的奖励列选择，而不是额外偏向目标邻居。
    matrix = np.array([[1, 0, 0], [0, 1, 0], [0, 2, 1]], dtype=float)
    monkeypatch.setattr(np.linalg, "solve", lambda *args: matrix)
    sr.reset(neighbors)
    np.testing.assert_array_equal(sr.get_action_probs(0, 1), [0, 1])
    np.testing.assert_array_equal(sr.get_action_probs(0, 2), [0, 1])
    matrix[1, 2] = 2
    sr.goal_reward = 3
    sr.reset(neighbors)
    np.testing.assert_array_equal(sr.get_action_probs(0, 2), [1, 0])
    np.testing.assert_array_equal(sr.get_action_probs(0, 1), [0, 1])

def test_sr_samples_only_maximum_q_ties(monkeypatch):
    sr = SRController(rng=np.random.default_rng(0))
    neighbors = ((1, 2), (0, 3), (0, 3), (1, 2))
    sr.reset(neighbors)
    matrix = sr.sr_matrix.copy()
    matrix[1, 3] += 1e-12  # 对称图上的浮点误差仍按并列处理。
    monkeypatch.setattr(np.linalg, "solve", lambda *args: matrix)
    sr.action_cost = 0.1
    sr.reset(neighbors)
    np.testing.assert_allclose(sr.get_action_probs(0, 3), [0.5, 0.5])
    chosen = [sr.get_action({"player_pos": 0}, 3) for _ in range(400)]
    assert set(chosen) == {1, 2}
    assert 160 < chosen.count(1) < 240

def test_sr_cached_probabilities_match_direct_readout():
    env = make_env()
    sr = SRController()
    sr.reset(env.neighbors)
    for goal in range(9):
        reward = np.zeros(9)
        reward[goal] = sr.goal_reward
        values = sr.sr_matrix @ reward
        for room, neighbors in enumerate(sr.neighbors):
            q = reward[room] - sr.action_cost + sr.gamma * values[neighbors]
            best = np.isclose(q, q.max(), rtol=0, atol=1e-10)
            np.testing.assert_array_equal(sr.get_action_probs(room, goal), best / best.sum())

def test_sr_reuses_map_and_rebuilds_after_map_or_parameter_changes():
    sr = SRController()
    neighbors = ((1,), (0, 2), (1,))
    sr.reset(neighbors)
    matrix, probs = sr.sr_matrix, sr.action_probs
    sr.reset([list(items) for items in neighbors])
    assert sr.sr_matrix is matrix and sr.action_probs is probs

    sr.reset(((1, 2), (0, 2), (0, 1)))
    assert sr.sr_matrix is not matrix
    np.testing.assert_array_equal(sr.get_action_probs(0, 2), [0, 1])
    matrix = sr.sr_matrix
    sr.gamma = 0.8
    sr.reset(((1, 2), (0, 2), (0, 1)))
    assert sr.sr_matrix is not matrix
    np.testing.assert_allclose((np.eye(3) - sr.gamma * sr.transition_matrix) @ sr.sr_matrix,
                               np.eye(3), atol=1e-14)
    sr.goal_reward = 0
    sr.reset(((1, 2), (0, 2), (0, 1)))
    np.testing.assert_allclose(sr.get_action_probs(0, 2), [0.5, 0.5])
    probs = sr.action_probs
    sr.action_cost = 1
    sr.reset(((1, 2), (0, 2), (0, 1)))
    assert sr.action_probs is not probs


@pytest.mark.parametrize("schema", SCHEMAS)
def test_goal_selection_uses_raw_sr_instead_of_nearest_distance(schema):
    env = make_env()
    env.targets = dict(zip(("A1", "B1", "A2", "B2", "A3", "B3"), (8, 1, 4, 3, 5, 6)))
    env.reset()
    env.player_pos = 0
    obs = env._get_obs()
    agent = make_agent(schema)
    agent.reset(env)
    agent.get_action(obs)
    assert env.distances[0, env.targets["A1"]] < env.distances[0, env.targets["A2"]]
    assert agent.goal == "A2"


def test_goal_values_equal_separate_one_hot_reward_readouts():
    env = make_env()
    sr = SRController(goal_reward=2)
    sr.reset(env.neighbors)
    targets = [0, 4, 8]
    for room in range(9):
        expected = []
        for target in targets:
            reward = np.zeros(9)
            reward[target] = 2
            expected.append((sr.sr_matrix @ reward)[room])
        np.testing.assert_allclose(sr.get_goal_values(room, targets), expected)


def test_goal_value_ties_use_tolerance_and_uniform_sampling(monkeypatch):
    env = make_env()
    agent = make_agent("Free")
    monkeypatch.setattr(agent.sr, "get_goal_values", lambda room, targets: np.array([1., 1. + 5e-11, 0.]))
    chosen = []
    for _ in range(400):
        obs, _ = env.reset()
        agent.reset(env)
        agent.get_action(obs)
        chosen.append(agent.goal)
    assert set(chosen) == {"A1", "A2"}
    assert 160 < chosen.count("A1") < 240


def test_free_reconsiders_both_pickups_and_deliveries_after_interaction(monkeypatch):
    env = make_env()
    env.reset()
    env.player_pos = env.targets["A1"]
    agent = make_agent("Free")
    agent.reset(env)
    assert agent.get_action(env._get_obs()) == DeliveryEnv.Action.INTERACT
    obs, reward, done, _, _ = env.step(DeliveryEnv.Action.INTERACT)
    agent.update(reward, obs, done, learn=False)
    seen = []
    def values(room, targets):
        seen.append(targets)
        return np.array([0., 2., 1.])
    monkeypatch.setattr(agent.sr, "get_goal_values", values)
    agent.get_action(obs)
    assert seen == [[env.targets[label] for label in ("B1", "A2", "A3")]]
    assert agent.goal == "A2" and agent.package is None
    # 移动后保持目标，即使另一个合法事件此时价值更高。
    obs = {"player_pos": env.targets["B1"], "progress": obs["progress"]}
    agent.get_action(obs)
    assert len(seen) == 1 and agent.goal == "A2"

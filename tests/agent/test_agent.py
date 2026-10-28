from types import SimpleNamespace

import numpy as np
import pytest

from cognitivemap.agent import (
    AGENT_SCHEMAS, SCHEMAS, SCHEMA_UNITS, build_schema_features, eligible_goals,
    HRLAgent, MetaController, SRController,
)
from cognitivemap.task import DeliveryEnv


def make_agent(schema, cost=0):
    weights = np.zeros((len(SCHEMAS), 5))
    weights[SCHEMAS.index(schema), 0] = 1
    meta = MetaController(weights=weights, selection_policy="argmax", rng=np.random.default_rng(0))
    return HRLAgent(meta, SRController(rng=np.random.default_rng(1)), cognitive_cost=cost)


@pytest.mark.parametrize("progress,values", [
    ((0, 0, 0), (4 / 9, 2 / 3, 8 / 9)),
    ((1, 0, 0), (0, 2 / 3, 5 / 6)),
    ((2, 0, 0), (0, 1, 5 / 6)),
    ((1, 0, 2), (0, 2 / 3, 1)),
    ((1, 1, 2), (0, 2 / 3, 0)),
    ((2, 2, 2), (0, 0, 0)),
])
def test_schema_features_follow_remaining_targets(progress, values, small_env):
    features = build_schema_features(small_env.distances, small_env.targets, progress, cognitive_cost=0.7)
    np.testing.assert_allclose(features, [1, *values, 0.7])
    assert features.shape == (5,) and features.dtype == np.float64
    assert np.all((0 <= features) & (features <= 1))


def test_schemas_define_choices_and_package_commitment():
    assert SCHEMAS == ("Package-all", "Batch", "Free")
    assert AGENT_SCHEMAS == {
        "free": ("Free",), "package": ("Package-all", "Free"),
        "batch": ("Batch", "Free"), "all": SCHEMAS,
    }
    assert eligible_goals("Package-all", (0, 0, 0)) == ("A1", "A2", "A3")
    assert eligible_goals("Package-all", (1, 0, 0), package=0) == ("B1",)
    assert eligible_goals("Package-all", (2, 0, 1)) == ("A2", "B3")
    assert eligible_goals("Batch", (1, 0, 0)) == ("A2", "A3")
    assert eligible_goals("Batch", (1, 1, 2)) == ("B1", "B2")
    assert eligible_goals("Batch", (2, 2, 2)) == ()
    assert eligible_goals("Free", (1, 0, 2)) == ("B1", "A2")
    assert eligible_goals("Free", (2, 2, 2)) == ()


@pytest.mark.parametrize("library,schemas", AGENT_SCHEMAS.items())
@pytest.mark.parametrize("policy", ["argmax", "epsilon_greedy", "softmax", "ucb"])
def test_agent_libraries_expose_only_available_schemas(library, schemas, policy):
    meta = MetaController(library=library, selection_policy=policy, epsilon=1,
                          rng=np.random.default_rng(0))
    assert meta.library == library and meta.schemas == schemas
    assert meta.weights.shape == (len(schemas), 5)
    assert meta.counts.shape == (len(schemas),)
    assert meta.gram.shape == (len(schemas), 5, 5)
    assert meta.target.shape == (len(schemas), 5)
    choices = {meta.select_schema(np.ones(5)) for _ in range(128)}
    assert choices == set(schemas)


@pytest.mark.parametrize("library,schema", [
    (library, schema) for library, schemas in AGENT_SCHEMAS.items() for schema in schemas
])
def test_restricted_library_maps_selection_and_regression_rows(library, schema):
    meta = MetaController(library=library, selection_policy="argmax", ridge=1)
    index = meta.schemas.index(schema)
    meta.weights[index, 0] = 1
    features = np.array([1., 0, 0, 0, 0])
    assert meta.select_schema(features) == schema
    assert meta.update(schema, features, 10) == 9
    assert meta.counts[index] == 1 and meta.counts.sum() == 1
    assert meta.gram[index, 0, 0] == meta.gram.sum() == 1
    assert meta.target[index, 0] == meta.target.sum() == 10
    meta.fit()
    expected = np.zeros_like(meta.weights)
    expected[index, 0] = 5
    np.testing.assert_array_equal(meta.weights, expected)


def test_agents_do_not_share_weights_counts_or_statistics():
    weights = np.zeros((2, 5))
    first = MetaController(library="package", weights=weights)
    second = MetaController(library="package", weights=weights)
    first.update("Free", np.ones(5), 10)
    first.fit()
    assert first.weights.any() and first.counts.sum() == 1
    np.testing.assert_array_equal(second.weights, weights)
    assert not second.counts.any()
    assert not second.gram.any() and not second.target.any() and not second.reward_square.any()
    assert not np.shares_memory(first.weights, second.weights)
    assert not np.shares_memory(first.weights, weights)


@pytest.mark.parametrize("library,schema", [
    (library, schema) for library, schemas in AGENT_SCHEMAS.items() for schema in schemas
])
def test_restricted_agents_finish_and_preserve_weights_during_evaluation(library, schema, small_env):
    env = small_env
    meta = MetaController(library=library, selection_policy="argmax", rng=np.random.default_rng(0))
    index = meta.schemas.index(schema)
    meta.weights[index, 0] = 10 + index
    agent = HRLAgent(meta, SRController(rng=np.random.default_rng(1)))
    weights = meta.weights.copy()
    obs, _ = env.reset()
    agent.reset(env)
    for _ in range(100):
        action = agent.get_action(obs)
        obs, reward, done, _, _ = env.step(action)
        record = agent.update(reward, obs, done, learn=False)
        if done:
            break
    assert done and tuple(obs["progress"]) == (2, 2, 2)
    assert record["schema"] == schema and record["predicted"] == 10 + index
    assert record["cognitive_units"] == SCHEMA_UNITS[schema]
    np.testing.assert_array_equal(meta.weights, weights)
    assert not meta.counts.any()
    assert not meta.gram.any() and not meta.target.any() and not meta.reward_square.any()
    agent.reset(env)
    assert agent.schema is agent.goal is agent.package is None
    np.testing.assert_array_equal(meta.weights, weights)


def test_episode_regression_uses_only_observed_returns_and_defers_fit():
    meta = MetaController(ridge=1)
    meta.weights[:] = 1000
    x = np.array([1., 0, 0, 0, 0])
    before = meta.weights.copy()
    assert meta.update("Package-all", x, 10) == -990
    meta.update("Package-all", x, 10)
    meta.update("Batch", x, 80)
    np.testing.assert_array_equal(meta.weights, before)
    np.testing.assert_array_equal(meta.counts, [2, 1, 0])
    x[0] = 50
    assert meta.gram[0, 0, 0] == 2 and meta.target[0, 0] == 20
    error = meta.fit()
    np.testing.assert_allclose(meta.weights[0], [20 / 3, 0, 0, 0, 0])
    np.testing.assert_allclose(meta.weights[1], [40, 0, 0, 0, 0])
    assert error == pytest.approx(np.sqrt((2 * (10 - 20 / 3) ** 2 + 40 ** 2) / 3))


def test_cumulative_regression_matches_batch_ridge_at_every_update_boundary():
    rng = np.random.default_rng(4)
    meta = MetaController(ridge=1e-3)
    x = np.column_stack((np.ones(231), rng.random((231, 3)), np.full(231, 0.08)))
    rows = rng.integers(0, 3, len(x))
    truth = rng.normal(size=(3, 5))
    y = np.sum(truth[rows] * x, axis=1) + rng.normal(scale=0.2, size=len(x))
    for end, (row, features, reward) in enumerate(zip(rows, x, y), 1):
        prediction = meta.weights[row] @ features
        assert meta.update(SCHEMAS[row], features, reward) == pytest.approx(reward - prediction)
        if end not in (1, 17, 100, 200, len(x)):
            continue
        squared_error = 0.0
        actual = meta.fit()
        for index in range(3):
            selected = rows[:end] == index
            if not selected.any():
                continue
            observed, rewards = x[:end][selected], y[:end][selected]
            expected = np.linalg.solve(observed.T @ observed + meta.ridge * np.eye(5), observed.T @ rewards)
            np.testing.assert_allclose(meta.weights[index], expected, atol=1e-9)
            np.testing.assert_allclose(meta.gram[index], observed.T @ observed, atol=1e-12)
            np.testing.assert_allclose(meta.target[index], observed.T @ rewards, atol=1e-12)
            squared_error += np.sum((rewards - observed @ expected) ** 2)
        assert actual == pytest.approx(np.sqrt(squared_error / end), abs=1e-9)
        assert meta.counts.sum() == end


def test_unobserved_schema_keeps_its_weights():
    meta = MetaController(ridge=1)
    meta.weights[1] = [4, 3, 2, 1, 0]
    before = meta.weights[1].copy()
    meta.update("Package-all", np.array([1., 0, 0, 0, 0]), 10)
    meta.fit()
    np.testing.assert_array_equal(meta.weights[1], before)


@pytest.mark.parametrize("policy", ["argmax", "epsilon_greedy", "softmax", "ucb"])
def test_schema_policies_choose_higher_value(policy):
    meta = MetaController(selection_policy=policy, epsilon=0, temperature=0.01)
    meta.weights[1, 0] = 1000
    assert meta.select_schema(np.ones(5)) == "Batch"


def test_ties_and_exploration_sample_all_three_schemas():
    x = np.ones(5)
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
@pytest.mark.parametrize("cost", [0., 0.2, 0.5, 0.7, 1.])
@pytest.mark.parametrize("learn", [False, True])
def test_agent_selects_once_and_records_only_at_trial_end(schema, cost, learn, monkeypatch, small_env):
    env = small_env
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
    penalty = {"Package-all": 3, "Batch": 2, "Free": 6}[schema] * cost
    assert record["cognitive_units"] == SCHEMA_UNITS[schema]
    assert record["cognitive_cost"] == cost and record["cognitive_penalty"] == penalty
    assert record["reward"] == pytest.approx(total - penalty)
    assert record["reward"] == pytest.approx(100 - env.step_cost * env.step_count - penalty)
    assert calls[0].shape == (5,) and calls[0][-1] == cost
    if learn:
        index = SCHEMAS.index(schema)
        np.testing.assert_allclose(agent.meta.gram[index], np.outer(calls[0], calls[0]))
        np.testing.assert_allclose(agent.meta.target[index], calls[0] * record["reward"])
        assert agent.meta.reward_square[index] == pytest.approx(record["reward"] ** 2)
    else:
        assert not agent.meta.gram.any() and not agent.meta.target.any()
        assert not agent.meta.reward_square.any()
    np.testing.assert_array_equal(agent.meta.weights, weights)
    assert agent.meta.counts.sum() == int(learn)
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


def test_package_all_compares_pickup_values_without_adding_delivery_cost(monkeypatch, small_env):
    env = small_env
    obs, _ = env.reset()
    agent = make_agent("Package-all")
    agent.reset(env)
    seen = []
    def values(pos, targets):
        seen.append(targets)
        return np.array([1., 2., 0.])
    monkeypatch.setattr(agent.sr, "get_goal_values", values)
    agent.get_action(obs)
    assert seen == [[env.targets[f"A{i}"] for i in range(1, 4)]]
    assert agent.goal == "A2" and agent.package == 1


def test_package_pickup_does_not_reselect_closer_other_package(small_env):
    env = small_env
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


def test_batch_retains_goal_until_interaction_and_schema_until_end(small_env):
    env = small_env
    obs, _ = env.reset()
    agent = make_agent("Batch")
    agent.reset(env)
    action = agent.get_action(obs)
    goal = agent.goal
    assert goal in ("A1", "A2", "A3")
    for _ in range(50):
        obs, reward, done, _, _ = env.step(action)
        agent.update(reward, obs, done, learn=False)
        np.testing.assert_array_equal(obs["progress"], [0, 0, 0])
        assert agent.goal == goal
        action = agent.get_action(obs)
        if action == DeliveryEnv.Action.INTERACT:
            break
    assert action == DeliveryEnv.Action.INTERACT
    obs, reward, done, _, _ = env.step(action)
    agent.update(reward, obs, done, learn=False)
    assert agent.goal is None and agent.schema == "Batch"
    agent.get_action(obs)
    assert agent.goal in set(("A1", "A2", "A3")) - {goal}


def test_sr_definition_and_action_readout(small_env):
    env = small_env
    sr = SRController(rng=np.random.default_rng(0))
    sr.reset(env.neighbors)
    np.testing.assert_allclose(sr.transition_matrix.sum(axis=1), 1)
    np.testing.assert_allclose(sr.transition_matrix[0, [1, 3]], [0.5, 0.5])
    np.testing.assert_allclose(sr.transition_matrix[4, [1, 3, 5, 7]], [1 / 4] * 4)
    assert not np.diag(sr.transition_matrix).any()
    np.testing.assert_allclose((np.eye(len(sr.neighbors)) - sr.gamma * sr.transition_matrix) @ sr.sr_matrix, np.eye(len(sr.neighbors)), atol=1e-14)

    probs = sr.get_action_probs(1, 0)
    np.testing.assert_array_equal(probs, [int(pos == 0) for pos in sr.neighbors[1]])
    sr.action_cost = 10
    np.testing.assert_allclose(sr.get_action_probs(1, 0), probs)
    assert {sr.get_action({"player_pos": 1}, 0) for _ in range(200)} == {0}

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
    sr = SRController(action_cost=1, rng=np.random.default_rng(0))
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

def test_sr_cached_probabilities_match_direct_readout(small_env):
    env = small_env
    sr = SRController()
    sr.reset(env.neighbors)
    for goal in range(len(sr.neighbors)):
        reward = np.zeros(len(sr.neighbors))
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
    sr.action_cost = 2
    sr.reset(((1, 2), (0, 2), (0, 1)))
    assert sr.action_probs is not probs


@pytest.mark.parametrize("schema", SCHEMAS)
def test_goal_selection_uses_raw_sr_instead_of_nearest_distance(schema):
    # 分叉图中，较远但经过次数较多的目标可以具有更大的原始 SR 值。
    neighbors = ((1,), (0, 2, 3), (1,), (1, 4, 5), (3,), (3, 6), (5,))
    distances = np.full((7, 7), 7)
    np.fill_diagonal(distances, 0)
    for pos, adjacent in enumerate(neighbors):
        distances[pos, list(adjacent)] = 1
    for pos in range(7):
        distances = np.minimum(distances, distances[:, pos, None] + distances[None, pos, :])
    env = SimpleNamespace(neighbors=neighbors, distances=distances,
                          targets=dict(zip(("A1", "A2", "A3", "B1", "B2", "B3"), (2, 5, 6, 1, 3, 4))))
    obs = {"player_pos": 0, "progress": np.zeros(3, dtype=int)}
    agent = make_agent(schema)
    agent.reset(env)
    agent.get_action(obs)
    assert env.distances[0, env.targets["A1"]] == 2
    assert env.distances[0, env.targets["A2"]] == 3
    assert agent.sr.get_goal_values(0, [2, 5])[0] < agent.sr.get_goal_values(0, [2, 5])[1]
    assert agent.goal == "A2"


def test_goal_values_equal_separate_one_hot_reward_readouts(small_env):
    env = small_env
    sr = SRController(goal_reward=2)
    sr.reset(env.neighbors)
    targets = [0, 4, 8]
    for room in range(len(sr.neighbors)):
        expected = []
        for target in targets:
            reward = np.zeros(len(sr.neighbors))
            reward[target] = 2
            expected.append((sr.sr_matrix @ reward)[room])
        np.testing.assert_allclose(sr.get_goal_values(room, targets), expected)


def test_goal_value_ties_use_tolerance_and_uniform_sampling(monkeypatch, small_env):
    env = small_env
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


def test_free_reconsiders_both_pickups_and_deliveries_after_interaction(monkeypatch, small_env):
    env = small_env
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



def test_grid_features_use_cell_positions_and_fixed_full_map_diameter(small_env):
    env = small_env
    features = build_schema_features(env.distances, env.targets, (0, 0, 0), cognitive_cost=0.5)
    np.testing.assert_allclose(features, [1, 4 / 9, 2 / 3, 8 / 9, 0.5])
    assert env.distances.max() == 4
    targets = env.targets.copy()
    targets["A1"] = 3  # 从左上移到左中，仍在同一3×3房间。
    changed = build_schema_features(env.distances, targets, (0, 0, 0), cognitive_cost=0.5)
    assert env.grid[tuple(env.cells[targets["A1"]])] == env.grid[tuple(env.cells[env.targets["A1"]])]
    assert not np.allclose(features, changed)
    assert np.all((0 <= changed) & (changed <= 1))


@pytest.mark.parametrize("schema,units", [("Package-all", 3), ("Batch", 2), ("Free", 6)])
def test_default_costs_charge_fixed_schema_units_once(schema, units, small_env):
    env = small_env
    agent = HRLAgent(make_agent(schema).meta, SRController())
    obs, _ = env.reset()
    agent.reset(env)
    agent.get_action(obs)
    before = agent.reward
    # 重复读取动作不产生新的实际动作，也不能再次扣认知费用。
    agent.get_action(obs)
    assert agent.reward == before == pytest.approx(-units * 0.02)
    assert agent.cognitive_cost == 0.02
    assert agent.cognitive_units == units
    assert agent.sr.action_cost == 0.1 and env.step_cost == 0.1


def test_same_layout_changes_schema_with_cost_using_the_same_weights(small_env):
    env = small_env
    weights = np.zeros((3, 5))
    weights[:, 0] = [10, 8.5, 12]
    weights[:, 4] = [-3, -2, -6]
    meta = MetaController(weights=weights, selection_policy="argmax")
    agent = HRLAgent(meta, SRController())
    spatial = None
    for cost, expected in [(0, "Free"), (1, "Package-all"), (0.2, "Free")]:
        obs, _ = env.reset()
        agent.reset(env, cognitive_cost=cost)
        agent.get_action(obs)
        assert agent.schema == expected
        assert agent.features[-1] == cost
        if spatial is None:
            spatial = agent.features[:4].copy()
        np.testing.assert_array_equal(agent.features[:4], spatial)
        np.testing.assert_array_equal(meta.weights, weights)
    assert not meta.counts.any()


def test_cost_is_not_subtracted_again_from_meta_values(small_env):
    env = small_env
    weights = np.zeros((3, 5))
    weights[:, 0] = [10, 9.5, 8]
    agent = HRLAgent(MetaController(weights=weights, selection_policy="argmax"), SRController())
    obs, _ = env.reset()
    agent.reset(env, cognitive_cost=1)
    agent.get_action(obs)
    assert agent.schema == "Package-all" and agent.predicted == 10
    assert agent.reward == -3


def test_cost_coefficient_is_learned_without_a_fixed_schema_slope():
    meta = MetaController(ridge=1e-9)
    for cost in (0., 0.2, 0.5, 0.7, 1.):
        features = np.array([1, 0, 0, 0, cost])
        meta.update("Package-all", features, 20 - 7 * cost)
    meta.fit()
    # 第五列是自由参数：该合成数据应拟合 -7，而非写死的 -3。
    np.testing.assert_allclose(meta.weights[0], [20, 0, 0, 0, -7], atol=1e-7)


def test_all_schemas_finish_current_grid_and_reset_rebuilds_navigation(current_env, current_sr, small_env):
    env = current_env
    assert len(env.cells) == 208
    for schema in SCHEMAS:
        weights = np.zeros((3, 5))
        weights[SCHEMAS.index(schema), 0] = 1
        meta = MetaController(weights=weights, selection_policy="argmax")
        agent = HRLAgent(meta, current_sr, cognitive_cost=0.5)
        current_sr.rng = np.random.default_rng(0)
        obs, _ = env.reset()
        agent.reset(env)
        events = []
        for _ in range(1000):
            action = agent.get_action(obs)
            if action != env.Action.INTERACT:
                assert action in env.neighbors[obs["player_pos"]]
            obs, reward, done, _, info = env.step(action)
            record = agent.update(reward, obs, done, learn=False)
            if info["event"]:
                events.append(info["event"])
            if done:
                break
        assert done and len(events) == 6 and tuple(obs["progress"]) == (2, 2, 2)
        assert record["schema"] == schema
        assert record["reward"] == pytest.approx(100 - env.step_cost * env.step_count - 0.5 * SCHEMA_UNITS[schema])
        np.testing.assert_array_equal(meta.weights, weights)
        assert meta.counts.sum() == 0
        if schema == "Package-all":
            assert all(b == "B" + a[1] for a, b in zip(events[::2], events[1::2]))
        elif schema == "Batch":
            assert all(event.startswith("A") for event in events[:3])
            assert all(event.startswith("B") for event in events[3:])

    matrix = agent.sr.sr_matrix
    agent.reset(small_env)
    assert agent.schema is agent.goal is agent.package is None
    assert agent.sr.sr_matrix.shape == (9, 9) and agent.sr.sr_matrix is not matrix
    np.testing.assert_array_equal(meta.weights, weights)

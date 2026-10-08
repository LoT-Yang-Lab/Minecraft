from pathlib import Path

import numpy as np

from cognitivemap.agent import (
    HRLAgent,
    MetaController,
    PATTERNS,
    SRController,
    build_grid_distance_features,
    grid_diameter,
)
from cognitivemap.task import DeliveryEnv

MAP_DIR = Path(__file__).resolve().parents[2] / "data" / "maps" / "map_001"


def make_env(max_steps=100):
    return DeliveryEnv(MAP_DIR / "map.txt", MAP_DIR / "tasks" / "task_001.txt", 100, 2, max_steps)


def test_grid_distance_features_follow_fixed_order():
    env = make_env()
    distance_scale = grid_diameter(env.grid)
    assert distance_scale == 13
    features = build_grid_distance_features(env.grid, env.start_pos, env.targets)
    explicit = build_grid_distance_features(env.grid, env.start_pos, env.targets, distance_scale)
    distances = (3, 4, 4, 5, 3, 3, 7, 8, 8, 7)
    np.testing.assert_allclose(features, [1, *(distance / distance_scale for distance in distances)])
    np.testing.assert_array_equal(features, explicit)
    assert features.dtype == np.float64


def test_meta_policies_and_goal_progress():
    weights = np.zeros((6, 11))
    weights[2, 0] = 10
    features = np.ones(11)
    meta = MetaController(weights, selection_policy="argmax", rng=np.random.default_rng(0))

    assert meta.select_pattern(features) == PATTERNS[2]
    for progress, goal in [((0, 0), "A1"), ((1, 0), "A2"), ((1, 1), "B1"), ((2, 1), "B2"), ((2, 2), None)]:
        assert meta.get_goal({"progress": progress}) == goal

    ties = MetaController(np.zeros((6, 11)), selection_policy="argmax", rng=np.random.default_rng(0))
    assert len({ties.select_pattern(features) for _ in range(20)}) > 1

    softmax = MetaController(weights, selection_policy="softmax", rng=np.random.default_rng(0))
    assert softmax.select_pattern(features) == PATTERNS[2]

    explore = MetaController(weights, selection_policy="epsilon_greedy", epsilon=1.0, rng=np.random.default_rng(0))
    assert len({explore.select_pattern(features) for _ in range(20)}) > 1


def test_meta_update_pattern_updates_one_row():
    weights = np.zeros((6, 11))
    features = np.arange(1, 12, dtype=np.float64)
    meta = MetaController(weights, selection_policy="argmax", alpha=0.1)

    meta.update_pattern(4, features, 10)

    expected = np.zeros((6, 11))
    expected[4] = 0.1 * 10 * features
    np.testing.assert_allclose(meta.weights, expected)


def test_sr_matrix_and_navigation_actions():
    env = make_env()
    sr = SRController(rng=np.random.default_rng(0))
    sr.reset(env.grid)

    index = sr.state_to_index[(1, 5)]
    assert sr.next_indices[index, DeliveryEnv.Action.RIGHT] == index
    np.testing.assert_allclose(sr.transition_matrix.sum(axis=1), 1)
    identity = np.eye(len(sr.states))
    np.testing.assert_allclose((identity - sr.gamma * sr.transition_matrix) @ sr.sr_matrix, identity, atol=1e-12)

    obs, _ = env.reset()
    action = sr.get_action(obs, env.targets["A1"])
    assert action in (DeliveryEnv.Action.UP, DeliveryEnv.Action.DOWN, DeliveryEnv.Action.LEFT, DeliveryEnv.Action.RIGHT)


def test_agent_executes_pattern_and_resets_on_another_map(tmp_path):
    env = make_env()
    map_path = tmp_path / "map.txt"
    task_path = tmp_path / "task.txt"
    map_path.write_text("########\n#      #\n#  ##  #\n#      #\n########\n", encoding="utf-8")
    task_path.write_text("player 1 1\nA1 1 2\nB1 1 6\nA2 3 2\nB2 3 6\n", encoding="utf-8")
    next_env = DeliveryEnv(map_path, task_path, 100, 2, 100)
    distance_scale = max(grid_diameter(env.grid), grid_diameter(next_env.grid))

    weights = np.zeros((6, 11))
    weights[2, 0] = 1
    meta = MetaController(weights, selection_policy="argmax", rng=np.random.default_rng(0), alpha=0.05)
    sr = SRController(rng=np.random.default_rng(0))
    agent = HRLAgent(meta, sr)

    obs, _ = env.reset()
    features = build_grid_distance_features(env.grid, env.start_pos, env.targets, distance_scale)
    agent.reset(env, features)
    first_size = len(sr.states)
    events = []

    for _ in range(env.max_steps):
        action = agent.get_action(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        if info["event"] is not None:
            events.append(info["event"])
        if terminated or truncated:
            break

    assert events == list(PATTERNS[2])
    assert terminated and not truncated
    assert reward == env.completion_bonus - env.step_cost * info["step_count"]
    assert agent.get_action(obs) is None

    old_weights = meta.weights.copy()
    agent.update(reward)
    expected = old_weights.copy()
    expected[2] += meta.alpha * (reward - old_weights[2] @ features) * features
    np.testing.assert_allclose(meta.weights, expected)

    next_obs, _ = next_env.reset()
    next_features = build_grid_distance_features(next_env.grid, next_env.start_pos, next_env.targets, distance_scale)
    agent.reset(next_env, next_features)

    assert len(sr.states) != first_size
    assert meta.goal_index == 0
    assert agent.targets == next_env.targets
    assert agent.get_action(next_obs) in tuple(DeliveryEnv.Action)

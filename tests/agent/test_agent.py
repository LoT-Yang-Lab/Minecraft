from pathlib import Path

import numpy as np
import pytest

from cognitivemap.agent import (
    OPTIONS,
    HRLAgent,
    MetaController,
    SRController,
    build_room_distance_features,
    eligible_goals,
    legal_options,
)
from cognitivemap.task import DeliveryEnv

MAP_DIR = Path(__file__).resolve().parents[2] / "data" / "maps" / "rooms_001"


def make_env(task_id=1):
    return DeliveryEnv(MAP_DIR / "map.txt", MAP_DIR / "tasks" / f"task_{task_id:03d}.txt")


def test_room_features():
    env = make_env()
    allo = build_room_distance_features(env.distances, env.start_pos, env.targets, (0, 0, 0), "allocentric")
    ego = build_room_distance_features(env.distances, env.start_pos, env.targets, (0, 0, 0))
    np.testing.assert_allclose(allo, [1, 2, 1, 0, 0, 0])
    np.testing.assert_allclose(ego, [1, 1 / 3, 2 / 3, 1, 1 / 3, 1, 2 / 3, 0, 0, 0])
    assert allo.dtype == ego.dtype == np.float64

    moved = build_room_distance_features(env.distances, env.targets["A2"], env.targets, (1, 0, 0))
    assert moved[1] == 2 / 3  # 已完成 A1 的距离仍保留。
    assert moved[2] == 0
    np.testing.assert_allclose(moved[-3:], [0.5, 0, 0])


def test_option_initiation_and_execution():
    assert legal_options(OPTIONS, (1, 0, 2)) == ("A2", "B1", "P2", "Batch")
    assert eligible_goals("P1", (0, 0, 0)) == ("A1",)
    assert eligible_goals("P1", (1, 0, 0)) == ("B1",)
    assert eligible_goals("P1", (2, 0, 0)) == ()
    assert eligible_goals("A1", (1, 0, 0)) == ()
    assert eligible_goals("Batch", (1, 0, 2)) == ("A2",)
    assert eligible_goals("Batch", (1, 1, 2)) == ("B1", "B2")
    assert eligible_goals("Batch", (2, 2, 2)) == ()
    assert legal_options(OPTIONS, (2, 2, 2)) == ()


@pytest.mark.parametrize("library,count", [("event", 6), ("package", 9), ("batch", 10)])
@pytest.mark.parametrize("encoding,size", [("allocentric", 6), ("egocentric", 10)])
def test_meta_weight_shapes(library, count, encoding, size):
    meta = MetaController(library=library, encoding=encoding)
    assert meta.weights.shape == (count, size)
    assert not meta.weights.any()


@pytest.mark.parametrize("policy", ["argmax", "epsilon_greedy", "softmax"])
def test_meta_selects_only_legal_options(policy):
    meta = MetaController(library="package", selection_policy=policy, epsilon=0, temperature=0.01)
    meta.weights[5, 0] = 1e6  # B3 尚不合法，即使分数最高也不能选择。
    meta.weights[6, 0] = 10
    features = np.ones(10)
    assert meta.select_option(features, (0, 0, 0)) == "P1"


def test_meta_exploration_and_uniform_ties():
    features = np.ones(10)
    for policy, epsilon in (("argmax", 0), ("epsilon_greedy", 1)):
        meta = MetaController(library="package", selection_policy=policy, epsilon=epsilon, rng=np.random.default_rng(0))
        # 数值误差范围内的差异按并列处理。
        if policy == "argmax":
            meta.weights[0, 0] = 1e-12
        selected = [meta.select_option(features, (0, 0, 0)) for _ in range(600)]
        legal = legal_options(meta.options, (0, 0, 0))
        assert set(selected) == set(legal)
        assert all(65 < selected.count(option) < 135 for option in legal)


def test_td_update_uses_legal_continuation_and_start_features():
    meta = MetaController(library="package", encoding="allocentric", alpha=0.1)
    meta.weights[0, 0] = 1e6  # A1 已完成，不得用于 bootstrap。
    meta.weights[1, 0] = 10
    meta.weights[6, 0] = 2
    features = np.array([1, 2, 1, 0, 0, 0], dtype=float)
    next_features = np.array([1, 1, 2, 1, 0, 0], dtype=float)
    before = meta.weights.copy()

    error = meta.update("P1", features, -6, next_features, (2, 0, 0), False)
    assert error == 2
    np.testing.assert_allclose(meta.weights[6], before[6] + 0.2 * features)
    np.testing.assert_array_equal(meta.weights[:6], before[:6])
    np.testing.assert_array_equal(meta.weights[7:], before[7:])

    before = meta.weights.copy()
    expected = 98 - before[5] @ features
    assert meta.update("B3", features, 98, None, (2, 2, 2), True) == expected
    np.testing.assert_allclose(meta.weights[5], before[5] + 0.1 * expected * features)
    np.testing.assert_array_equal(meta.weights[6:], before[6:])


def test_sr_definition_and_action_readout():
    env = make_env()
    sr = SRController(temperature=0.2, rng=np.random.default_rng(0))
    sr.reset(env.neighbors)
    np.testing.assert_allclose(sr.transition_matrix.sum(axis=1), 1)
    np.testing.assert_allclose(sr.transition_matrix[2, [0, 1]], [0.5, 0.5])
    np.testing.assert_allclose(sr.transition_matrix[0, [1, 2, 7]], [1 / 3] * 3)
    assert not np.diag(sr.transition_matrix).any()
    np.testing.assert_allclose((np.eye(9) - sr.gamma * sr.transition_matrix) @ sr.sr_matrix, np.eye(9), atol=1e-14)
    np.testing.assert_allclose(np.diag(sr.H), 1)

    probs = sr.get_action_probs(2, 0)
    assert probs.sum() == pytest.approx(1)
    assert probs[0] > probs[1]
    sr.action_cost = 10
    np.testing.assert_allclose(sr.get_action_probs(2, 0), probs)
    assert {sr.get_action({"player_pos": 2}, 0) for _ in range(200)} == {0, 1}


@pytest.mark.parametrize("library,count", [("event", 6), ("package", 3), ("batch", 1)])
def test_agent_completes_task_and_preserves_weights_in_evaluation(library, count):
    env = make_env()
    meta = MetaController(library=library, selection_policy="argmax", rng=np.random.default_rng(0))
    if library == "event":
        for rank, option in enumerate(("A1", "B1", "A2", "B2", "A3", "B3")):
            meta.weights[meta.options.index(option), 0] = 6 - rank
    elif library == "package":
        meta.weights[6:9, 0] = [30, 20, 10]
    else:
        meta.weights[9, 0] = 1
    before = meta.weights.copy()
    agent = HRLAgent(meta, SRController(rng=np.random.default_rng(0)))
    obs, _ = env.reset()
    agent.reset(env)
    segments, events = [], []
    total = 0

    for _ in range(100):
        action = agent.get_action(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        segment = agent.update(reward, obs, terminated, learn=False)
        total += reward
        if info["event"]:
            events.append(info["event"])
        if segment is not None:
            segments.append(segment)
        if terminated:
            break
    assert terminated and not truncated
    assert len(segments) == count
    assert total == env.completion_bonus - env.step_cost * env.step_count
    assert total == sum(segment["reward"] for segment in segments)
    assert env.step_count == sum(segment["steps"] for segment in segments)
    assert set(events) == {"A1", "A2", "A3", "B1", "B2", "B3"}
    assert all(events.index(f"A{i}") < events.index(f"B{i}") for i in range(1, 4))
    if library == "batch":
        assert all(event[0] == "A" for event in events[:3])
    np.testing.assert_array_equal(meta.weights, before)
    assert agent.option is agent.goal is None


def test_batch_locks_goal_until_interaction():
    env = make_env()
    meta = MetaController(library="batch", selection_policy="argmax")
    meta.weights[9, 0] = 1
    agent = HRLAgent(meta, SRController(rng=np.random.default_rng(0)))
    obs, _ = env.reset()
    agent.reset(env)

    action = agent.get_action(obs)
    assert agent.goal == "A1"
    obs, reward, done, _, _ = env.step(action)
    assert agent.update(reward, obs, done, learn=False) is None
    # 到目标后改变其他候选评分，也必须先完成当前目标交互。
    agent.sr.H[obs["player_pos"], env.targets["A2"]] = 2
    assert agent.get_action(obs) == env.Action.INTERACT
    obs, reward, done, _, _ = env.step(env.Action.INTERACT)
    assert agent.update(reward, obs, done, learn=False) is None
    assert agent.option == "Batch" and agent.goal is None
    agent.get_action(obs)
    assert agent.goal == "A2"


def test_package_keeps_control_after_pickup():
    env = make_env()
    meta = MetaController(library="package", selection_policy="argmax")
    meta.weights[6, 0] = 10
    agent = HRLAgent(meta, SRController(rng=np.random.default_rng(0)))
    obs, _ = env.reset()
    agent.reset(env)
    for _ in range(10):
        action = agent.get_action(obs)
        obs, reward, done, _, info = env.step(action)
        segment = agent.update(reward, obs, done, learn=False)
        if info["event"] == "A1":
            break
    assert segment is None
    assert agent.option == "P1"
    assert "P1" not in legal_options(meta.options, obs["progress"])
    meta.weights[1, 0] = 100  # 其他 option 分数变化不会中断已启动 Package。
    agent.get_action(obs)
    assert agent.goal == "B1"


def test_agent_learns_only_at_boundary_and_resets_execution_state():
    env = make_env()
    meta = MetaController(library="batch", selection_policy="argmax", rng=np.random.default_rng(0))
    meta.weights[9, 0] = 1
    agent = HRLAgent(meta, SRController(rng=np.random.default_rng(0)))
    obs, _ = env.reset()
    agent.reset(env)
    before = meta.weights.copy()

    for _ in range(100):
        action = agent.get_action(obs)
        obs, reward, done, _, _ = env.step(action)
        segment = agent.update(reward, obs, done)
        if done:
            break
        assert segment is None
        np.testing.assert_array_equal(meta.weights, before)
    assert done
    assert segment["td_error"] == segment["reward"] - 1
    np.testing.assert_allclose(meta.weights[9], before[9] + meta.alpha * segment["td_error"] * agent.features)
    np.testing.assert_array_equal(meta.weights[:9], before[:9])

    learned = meta.weights.copy()
    old_sr = agent.sr.sr_matrix
    next_env = make_env(2)
    next_obs, _ = next_env.reset()
    agent.reset(next_env)
    assert agent.option is agent.goal is agent.features is None
    assert agent.reward == agent.steps == 0
    assert agent.targets == next_env.targets
    assert agent.sr.sr_matrix is not old_sr
    np.testing.assert_array_equal(meta.weights, learned)
    agent.get_action(next_obs)
    np.testing.assert_allclose(agent.features[-3:], [0, 0, 0])

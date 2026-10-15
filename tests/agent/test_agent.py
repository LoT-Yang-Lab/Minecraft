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
    np.testing.assert_allclose(ego, [1, 0, 0, 0, 0.5, 0.5, 1])
    assert allo.dtype == ego.dtype == np.float64
    assert np.all((ego >= 0) & (ego <= 1))

    allo = build_room_distance_features(env.distances, env.start_pos, env.targets, (1, 0, 2), "allocentric")
    np.testing.assert_allclose(allo, [1, 2, 1, 0.5, 0, 1])

    # 不对称布局：A 间距离为 3、2、1，B 间为 2、1、3，配对为 1、2、2。
    env = make_env(2)
    features = build_room_distance_features(env.distances, env.start_pos, env.targets, (0, 0, 0))
    np.testing.assert_allclose(features, [1, 0, 0, 0, 0.5, 0.5, 2 / 3])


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


@pytest.mark.parametrize("progress,c", [
    ((0, 0, 0), (0.5, 0.5, 2 / 3)),
    ((1, 0, 0), (1, 0.5, 0.5)),
    ((2, 0, 0), (1, 0, 0.5)),
    ((1, 0, 2), (0, 0.5, 0.5)),
    ((0, 1, 2), (0, 0.5, 1)),
    ((1, 1, 2), (0, 0.5, 0)),
    ((1, 2, 2), (0, 0, 0)),
    ((2, 2, 2), (0, 0, 0)),
])
def test_clustering_and_pairing_follow_remaining_stages(progress, c):
    env = make_env(2)
    features = build_room_distance_features(env.distances, env.start_pos, env.targets, progress)
    np.testing.assert_allclose(features, [1, *(np.asarray(progress) / 2), *c])


@pytest.mark.parametrize("progress", [(0, 0, 0), (1, 0, 2), (1, 1, 1), (2, 2, 2)])
def test_task_features_do_not_depend_on_player_position(progress):
    env = make_env(2)
    features = build_room_distance_features(env.distances, env.start_pos, env.targets, progress)
    for room in range(len(env.distances)):
        moved = build_room_distance_features(env.distances, room, env.targets, progress)
        np.testing.assert_array_equal(moved, features)


def test_pairing_changes_without_changing_pickup_or_delivery_clusters():
    env = make_env()
    initial = build_room_distance_features(env.distances, env.start_pos, env.targets, (0, 0, 0))
    targets = env.targets.copy()
    targets["B1"], targets["B2"] = targets["B2"], targets["B1"]
    features = build_room_distance_features(env.distances, env.start_pos, targets, (0, 0, 0))
    np.testing.assert_array_equal(features[:6], initial[:6])
    assert initial[6] == 1
    assert features[6] == pytest.approx(2 / 3)  # 配对距离从 1、1、1 变为 3、1、1。


def test_fitted_update_records_actual_segments_and_freezes_targets():
    meta = MetaController(library="batch", update_rule="fitted", ridge=1)
    meta.weights[0, 0] = 1000  # A1 在结束状态非法，不得参与后续价值。
    meta.weights[1, 0] = 10
    start = np.zeros(7)
    start[0] = 1
    next_features = start.copy()
    before = meta.weights.copy()
    assert meta.update("P1", start, -6, next_features, (2, 0, 0), False) == 4
    assert meta.update("B3", start, 98, None, (2, 2, 2), True) == 98
    np.testing.assert_array_equal(meta.weights, before)
    np.testing.assert_array_equal(meta.counts, [0, 0, 0, 0, 0, 1, 1, 0, 0, 0])
    assert not meta.samples[6][0][3][0]
    assert not meta.samples[5][0][3].any()
    np.testing.assert_array_equal(meta.samples[5][0][2], np.zeros(7))
    start[0] = 20  # 输入之后变化不能污染已经记录的起始特征。
    next_features[0] = 20
    assert meta.samples[6][0][0][0] == meta.samples[6][0][2][0] == 1
    residual = meta.fit(iterations=1)
    # ridge=1，单样本的一维解为 target/2；终止样本只使用自身奖励。
    assert meta.weights[6, 0] == 2
    assert meta.weights[5, 0] == 49
    assert residual == 25.5
    np.testing.assert_array_equal(meta.weights[[0, 1, 2, 3, 4, 7, 8, 9]], before[[0, 1, 2, 3, 4, 7, 8, 9]])
    np.testing.assert_array_equal(meta.counts, [0, 0, 0, 0, 0, 1, 1, 0, 0, 0])


@pytest.mark.parametrize("library", ["event", "package", "batch"])
def test_fitted_agent_collects_only_training_and_keeps_samples_on_reset(library):
    env = make_env()
    meta = MetaController(library=library, update_rule="fitted",
                          rng=np.random.default_rng(0))
    agent = HRLAgent(meta, SRController(rng=np.random.default_rng(1)))
    obs, _ = env.reset()
    agent.reset(env)
    total = 0
    while True:
        obs, reward, done, _, _ = env.step(agent.get_action(obs))
        segment = agent.update(reward, obs, done)
        if segment:
            total += segment["reward"]
        if done:
            break
    assert total == 100 - 2 * env.step_count - meta.counts.sum()
    assert sum(map(len, meta.samples)) == meta.counts.sum()
    assert not meta.weights.any()
    assert np.isfinite(meta.fit())
    learned, counts = meta.weights.copy(), meta.counts.copy()
    sample_count = sum(map(len, meta.samples))
    obs, _ = env.reset()
    agent.reset(env)
    while True:
        obs, reward, done, _, _ = env.step(agent.get_action(obs))
        agent.update(reward, obs, done, learn=False)
        if done:
            break
    np.testing.assert_array_equal(meta.weights, learned)
    np.testing.assert_array_equal(meta.counts, counts)
    assert sum(map(len, meta.samples)) == sample_count


def test_fitted_targets_use_the_same_previous_weights_for_all_rows():
    meta = MetaController(library="package", update_rule="fitted", ridge=1)
    features = np.zeros(7)
    features[0] = 1
    meta.weights[1, 0] = 20
    meta.weights[4, 0] = 10
    meta.update("A2", features, -3, features, (2, 1, 2), False)
    meta.update("P1", features, -6, features, (2, 0, 2), False)
    meta.fit(iterations=1)
    assert meta.weights[1, 0] == 3.5  # -3 + 旧 B2 价值10，再除以2。
    assert meta.weights[6, 0] == 7  # -6 + 旧 A2 价值20，不能使用已经拟合的3.5。


@pytest.mark.parametrize("library,count", [("event", 6), ("package", 9), ("batch", 10)])
@pytest.mark.parametrize("encoding,size", [("allocentric", 6), ("egocentric", 7)])
def test_meta_weight_shapes(library, count, encoding, size):
    meta = MetaController(library=library, encoding=encoding)
    assert meta.weights.shape == (count, size)
    assert not meta.weights.any()


@pytest.mark.parametrize("policy", ["argmax", "epsilon_greedy", "softmax", "ucb"])
def test_meta_selects_only_legal_options(policy):
    meta = MetaController(library="package", selection_policy=policy, epsilon=0, temperature=0.01)
    meta.weights[5, 0] = 1e6  # B3 尚不合法，即使分数最高也不能选择。
    meta.weights[6, 0] = 10
    features = np.ones(7)
    assert meta.select_option(features, (0, 0, 0)) == "P1"


def test_meta_exploration_and_uniform_ties():
    features = np.ones(7)
    for policy, epsilon in (("argmax", 0), ("epsilon_greedy", 1)):
        meta = MetaController(library="package", selection_policy=policy, epsilon=epsilon, rng=np.random.default_rng(0))
        # 数值误差范围内的差异按并列处理。
        if policy == "argmax":
            meta.weights[0, 0] = 1e-12
        selected = [meta.select_option(features, (0, 0, 0)) for _ in range(600)]
        legal = legal_options(meta.options, (0, 0, 0))
        assert set(selected) == set(legal)
        assert all(65 < selected.count(option) < 135 for option in legal)


def test_ucb_balances_counts_and_trades_off_value():
    meta = MetaController(library="package", selection_policy="ucb", epsilon=0, beta=10, rng=np.random.default_rng(0))
    features = np.ones(7)
    for _ in range(600):
        option = meta.select_option(features, (0, 0, 0))
        meta.update(option, features, 0, None, (2, 2, 2), True)
    np.testing.assert_array_equal(meta.counts, [100, 100, 100, 0, 0, 0, 100, 100, 100])

    # 同样的价值下优先覆盖稀少 option；足够高的价值可以超过探索项。
    meta.counts[0] = 0
    assert meta.select_option(features, (0, 0, 0)) == "A1"
    meta.weights[6, 0] = 100
    assert meta.select_option(features, (0, 0, 0)) == "P1"
    meta.weights[6, 0] = 1
    meta.selection_policy = "argmax"
    assert meta.select_option(features, (0, 0, 0)) == "P1"
    assert meta.counts[0] == 0  # 选择本身不增加训练计数。


def test_ucb_bootstrap_excludes_bonus_and_counts_only_executed_option():
    meta = MetaController(library="package", selection_policy="ucb", beta=100, alpha=0.1)
    meta.counts[6] = 100
    meta.weights[1, 0] = 10
    features = np.ones(7)
    error = meta.update("P1", features, -6, features, (2, 0, 0), False)
    assert error == 4
    np.testing.assert_allclose(meta.weights[6], 0.4 * features)
    np.testing.assert_array_equal(meta.counts, [0, 0, 0, 0, 0, 0, 101, 0, 0])


def test_ucb_preserves_random_exploration_and_zero_beta_matches_epsilon_greedy():
    features = np.ones(7)
    meta = MetaController(library="package", selection_policy="ucb", epsilon=1, rng=np.random.default_rng(0))
    meta.weights[6, 0] = 1e6
    selected = [meta.select_option(features, (0, 0, 0)) for _ in range(600)]
    assert set(selected) == set(legal_options(meta.options, (0, 0, 0)))

    original = MetaController(library="package", epsilon=0.1, rng=np.random.default_rng(1))
    counted = MetaController(library="package", selection_policy="ucb", epsilon=0.1, beta=0,
                             rng=np.random.default_rng(1))
    for controller in (original, counted):
        controller.weights[6, 0] = 10
    assert [original.select_option(features, (0, 0, 0)) for _ in range(600)] == [
        counted.select_option(features, (0, 0, 0)) for _ in range(600)
    ]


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


@pytest.mark.parametrize("library,count", [("event", 6), ("package", 3), ("batch", 1)])
@pytest.mark.parametrize("option_cost", [0.0, 1.0, 2.5])
def test_agent_completes_task_and_preserves_weights_in_evaluation(library, count, option_cost):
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
    agent = HRLAgent(meta, SRController(rng=np.random.default_rng(0)), option_cost=option_cost)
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
    assert total - option_cost * count == sum(segment["reward"] for segment in segments)
    assert all(segment["option_cost"] == option_cost for segment in segments)
    assert env.step_count == sum(segment["steps"] for segment in segments)
    assert set(events) == {"A1", "A2", "A3", "B1", "B2", "B3"}
    assert all(events.index(f"A{i}") < events.index(f"B{i}") for i in range(1, 4))
    if library == "batch":
        assert all(event[0] == "A" for event in events[:3])
    np.testing.assert_array_equal(meta.weights, before)
    assert not meta.counts.any()
    assert agent.option is agent.goal is None


@pytest.mark.parametrize("progress,closer,farther", [
    ((1, 0, 0), "A2", "A3"),
    ((1, 1, 2), "B1", "B2"),
])
def test_batch_chooses_nearest_goal_even_when_h_prefers_farther_goal(progress, closer, farther):
    env = make_env()
    env.start_pos = 0
    env.targets = dict(zip(("A1", "A2", "A3", "B1", "B2", "B3"), (1, 2, 3, 5, 6, 7)))
    env.targets[closer], env.targets[farther] = 8, 4
    meta = MetaController(library="batch", selection_policy="argmax")
    meta.weights[9, 0] = 1
    agent = HRLAgent(meta, SRController(rng=np.random.default_rng(0)))
    obs, _ = env.reset()
    obs["progress"] = np.asarray(progress)
    agent.reset(env)

    assert env.distances[0, 8] == 2 and env.distances[0, 4] == 3
    h = agent.sr.sr_matrix / np.diag(agent.sr.sr_matrix)[None, :]
    assert h[0, 8] < h[0, 4]
    agent.get_action(obs)
    assert agent.goal == closer


def test_batch_samples_uniformly_between_nearest_goals():
    env = make_env(6)
    meta = MetaController(library="batch", selection_policy="argmax")
    meta.weights[9, 0] = 1
    agent = HRLAgent(meta, SRController(rng=np.random.default_rng(0)))
    obs, _ = env.reset()
    agent.reset(env)
    room = env.start_pos
    assert env.distances[room, env.targets["A2"]] == env.distances[room, env.targets["A3"]] == 1
    h = agent.sr.sr_matrix / np.diag(agent.sr.sr_matrix)[None, :]
    assert h[room, env.targets["A2"]] > h[room, env.targets["A3"]]

    chosen = []
    for _ in range(200):
        agent.goal = None
        agent.get_action(obs)
        chosen.append(agent.goal)
    assert set(chosen) == {"A2", "A3"}
    assert all(70 < chosen.count(goal) < 130 for goal in ("A2", "A3"))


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
    # 到达目标不会自动完成事件，必须先交互，再选择下一个目标。
    assert agent.get_action(obs) == env.Action.INTERACT
    obs, reward, done, _, _ = env.step(env.Action.INTERACT)
    assert agent.update(reward, obs, done, learn=False) is None
    assert agent.option == "Batch" and agent.goal is None
    agent.get_action(obs)
    assert agent.goal in {"A2", "A3"}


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
    env_reward = 0.0

    for _ in range(100):
        action = agent.get_action(obs)
        obs, reward, done, _, _ = env.step(action)
        env_reward += reward
        segment = agent.update(reward, obs, done)
        if done:
            break
        assert segment is None
        np.testing.assert_array_equal(meta.weights, before)
    assert done
    assert segment["reward"] == env_reward - agent.option_cost
    assert segment["td_error"] == segment["reward"] - 1
    np.testing.assert_allclose(meta.weights[9], before[9] + meta.alpha * segment["td_error"] * agent.features)
    np.testing.assert_array_equal(meta.weights[:9], before[:9])
    np.testing.assert_array_equal(meta.counts, [0] * 9 + [1])

    learned = meta.weights.copy()
    counts = meta.counts.copy()
    old_sr = agent.sr.sr_matrix
    next_env = make_env(2)
    next_obs, _ = next_env.reset()
    agent.reset(next_env)
    assert agent.option is agent.goal is agent.features is None
    assert agent.reward == agent.steps == 0
    assert agent.targets == next_env.targets
    assert agent.sr.sr_matrix is old_sr
    np.testing.assert_array_equal(meta.weights, learned)
    np.testing.assert_array_equal(meta.counts, counts)
    agent.get_action(next_obs)
    np.testing.assert_allclose(agent.features[1:4], [0, 0, 0])


def test_option_cost_is_charged_once_when_selected():
    env = make_env()
    meta = MetaController(library="package", selection_policy="argmax")
    meta.weights[6, 0] = 10
    agent = HRLAgent(meta, SRController(), option_cost=2.5)
    obs, _ = env.reset()
    agent.reset(env)
    assert agent.reward == 0
    agent.get_action(obs)
    assert agent.reward == -2.5
    agent.get_action(obs)
    assert agent.reward == -2.5
    env_reward = 0.0
    for _ in range(100):
        action = agent.get_action(obs)
        obs, reward, done, _, _ = env.step(action)
        env_reward += reward
        segment = agent.update(reward, obs, done, learn=False)
        if segment is not None:
            break
        assert agent.reward == env_reward - 2.5
    assert segment["option"] == "P1"
    assert segment["reward"] == env_reward - 2.5
    assert agent.reward == 0
    agent.get_action(obs)
    assert agent.reward == -2.5

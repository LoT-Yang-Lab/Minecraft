"""历史单目标模型回归测试（legacy_agent）。"""

import copy

import numpy as np
import pytest

from cognitivemap.legacy_agent import HRLAgent, MetaController, SCHEMAS, SRController
from script.legacy_agent_execution import build_navigation_routes, run_episode


def make_agent(model, seed=0):
    meta = (None if model == "free" else MetaController(
        feature_set="room3", value_model=model, selection_policy="softmax",
        alpha=0.01, rng=np.random.default_rng(seed + 1),
    ))
    return HRLAgent(meta, SRController(rng=np.random.default_rng(seed)),
                    goal_temperature=0.5, reward_mode="movement")


def execute(agent, env, features=None, schema=None, learn=True):
    obs, _ = env.reset()
    agent.reset(env, features=features, schema=schema)
    events, actions = [], []
    for _ in range(1000):
        action = agent.get_action(obs)
        actions.append(action)
        obs, reward, done, _, info = env.step(action)
        record = agent.update(reward, obs, done, learn=learn)
        if info["event"]:
            events.append(info["event"])
        if done:
            return record, events, actions
        # 整局结束前不学习；目标在抵达后也要保留，直到成功交互。
        assert agent.meta is None or agent.meta.counts.sum() == 0
    pytest.fail("任务未完成")


@pytest.mark.parametrize("model,schema", [
    (model, schema) for model in ("linear", "tabular") for schema in SCHEMAS
] + [("free", "Free")])
def test_three_agents_finish_and_use_only_movement_return(model, schema, small_env):
    agent = make_agent(model)
    features = np.array([1., 2., 3.])
    small_env.completion_bonus = 999
    record, events, actions = execute(agent, small_env, features, schema)
    assert len(events) == 6
    moves = sum(action != small_env.Action.INTERACT for action in actions)
    assert record["movement_steps"] == moves
    assert record["steps"] == moves + 6 == small_env.step_count
    assert record["reward"] == -moves
    assert record["cognitive_penalty"] == 0
    if schema == "Package-all":
        assert all(b == "B" + a[1] for a, b in zip(events[::2], events[1::2]))
    elif schema == "Batch":
        assert all(e[0] == "A" for e in events[:3])
        assert all(e[0] == "B" for e in events[3:])
    if model == "free":
        assert agent.meta is None and record["predicted"] is None
        assert record["prediction_error"] is None
    else:
        index = agent.meta.schemas.index(schema)
        assert agent.meta.counts.sum() == agent.meta.counts[index] == 1
        expected = np.zeros(3)
        expected[index] = 0.01 * record["reward"] * (features @ features if model == "linear" else 1)
        np.testing.assert_allclose(agent.meta.get_values(features), expected)
        before = copy.deepcopy(agent.meta.get_values(features))
        agent.reset(small_env, features=features)
        assert agent.goal is agent.schema is agent.start_pos is None
        assert agent.movement_steps == agent.steps == 0
        np.testing.assert_array_equal(agent.meta.get_values(features), before)


@pytest.mark.parametrize("model", ["linear", "tabular"])
def test_full_forced_free_matches_common_free_action_for_action(model, small_env):
    full, free = make_agent(model, 11), make_agent("free", 11)
    features = np.array([1., 2., 3.])
    first = execute(full, small_env, features, schema="Free", learn=False)
    second = execute(free, small_env, learn=True)
    assert first[1:] == second[1:]
    assert first[0]["reward"] == second[0]["reward"]
    assert full.sr.rng.bit_generator.state == free.sr.rng.bit_generator.state
    assert not full.meta.counts.any()
    np.testing.assert_array_equal(full.meta.get_values(features), 0)


def test_event_probabilities_use_sr_values_and_goal_survives_arrival(small_env):
    agent = make_agent("free")
    obs, _ = small_env.reset()
    agent.reset(small_env)
    targets = [small_env.targets[f"A{i}"] for i in (1, 2, 3)]
    values = agent.sr.get_goal_values(obs["player_pos"], targets)
    probs = np.exp((values - values.max()) / agent.goal_temperature)
    np.testing.assert_allclose(
        agent.sr.get_goal_probs(obs["player_pos"], targets, agent.goal_temperature), probs / probs.sum(),
    )
    matrix = agent.sr.sr_matrix.copy()
    agent.get_action(obs)
    goal = agent.goal
    while True:
        action = agent.get_action(obs)
        assert agent.goal == goal
        if action == small_env.Action.INTERACT:
            break
        obs, reward, done, _, _ = small_env.step(action)
        agent.update(reward, obs, done)
        assert agent.goal == goal
    obs, reward, done, _, info = small_env.step(action)
    agent.update(reward, obs, done)
    assert info["event"] == goal and agent.goal is None
    np.testing.assert_array_equal(agent.sr.sr_matrix, matrix)


def test_free_only_can_generate_all_three_external_patterns(small_env):
    agent = make_agent("free", 32)
    patterns = set()
    for _ in range(100):
        _, events, _ = execute(agent, small_env)
        if all(b == "B" + a[1] for a, b in zip(events[::2], events[1::2])):
            patterns.add("package")
        elif all(e[0] == "A" for e in events[:3]):
            patterns.add("batch")
        else:
            patterns.add("mixed")
    assert patterns == {"package", "batch", "mixed"}


@pytest.mark.parametrize("model", ["linear", "tabular", "free"])
def test_fast_loop_preserves_new_agents_and_reward(model, small_env):
    plain, fast = make_agent(model, 8), make_agent(model, 8)
    features = np.array([1., 2., 3.])
    expected, events, _ = execute(plain, small_env, features)
    fast.sr.reset(small_env.neighbors)
    routes = build_navigation_routes(fast.sr)
    task = {"start_pos": small_env.start_pos, "targets": small_env.targets}
    actual = run_episode(fast, small_env, task, routes, features=features)
    for key in expected:
        assert actual[key] == expected[key]
    assert actual["events"] == " ".join(events)
    assert fast.sr.rng.bit_generator.state == plain.sr.rng.bit_generator.state
    if fast.meta is not None:
        np.testing.assert_array_equal(fast.meta.get_values(features), plain.meta.get_values(features))


@pytest.mark.parametrize("model", ["linear", "tabular"])
def test_trial_selects_schema_once_and_copies_initial_features(model, small_env, monkeypatch):
    agent = make_agent(model)
    calls = []
    monkeypatch.setattr(agent.meta, "select_schema", lambda x: calls.append(x.copy()) or "Batch")
    features = np.array([1., 2., 3.])
    obs, _ = small_env.reset()
    agent.reset(small_env, features=features)
    features[:] = 0
    for _ in range(5):
        agent.get_action(obs)
    assert len(calls) == 1 and agent.schema == "Batch"
    np.testing.assert_array_equal(calls[0], [1., 2., 3.])

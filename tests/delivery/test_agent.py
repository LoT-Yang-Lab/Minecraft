"""验证 SR 导航、Basic 的期望成本选择及真实环境中的取送执行。"""

import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from cognitivemap.agents import BasicAgent, SpatialMDP
from cognitivemap.environment import Action, DeliveryEnv, Problem, RoomMap

EXAMPLE = Path(__file__).resolve().parents[2] / "data/maps/rooms_pddl_001"
MAP = RoomMap(json.loads((EXAMPLE / "grid_layout.json").read_text()))
INITIAL_STATE = json.loads((EXAMPLE / "problem.json").read_text())["initial_state"]


class TinyMap:
    """两步捷径经过随机游走的岔路；SR 贪心策略选择另一条三步路。"""

    cells = tuple(range(7))
    moves = (
        {"DOWN": 4, "RIGHT": 1},
        {"RIGHT": 2},
        {"RIGHT": 3},
        {"LEFT": 2},
        {"UP": 0, "DOWN": 5, "LEFT": 6, "RIGHT": 3},
        {"UP": 4},
        {"RIGHT": 4},
    )

    def actions(self, position):
        return tuple(self.moves[position])

    def move(self, position, action):
        return self.moves[position][action]


def make_env(initial_state=None, **costs):
    env = DeliveryEnv(MAP, **costs)
    env.reset(Problem(INITIAL_STATE if initial_state is None else initial_state))
    return env


def run_agent(agent, env):
    """调用方独占物理执行；act 可以绑定操作，但不能更新盘面或累计反馈。"""
    if agent.representation.problem is None:
        agent.reset(env.problem)
    for _ in range(500):
        if env.terminated:
            return
        state, steps, cost, reward = deepcopy(env.state), len(env.history), env.total_cost, env.total_reward
        action = agent.act(env.state)
        assert isinstance(action, Action)
        assert env.state == state
        assert (len(env.history), env.total_cost, env.total_reward) == (steps, cost, reward)
        _, _, _, info = env.step(action)
        agent.observe(info["record"])
    pytest.fail("Basic 未在 500 个物理步内完成任务")


def delivered_state():
    initial = deepcopy(INITIAL_STATE)
    initial["progress"] = dict.fromkeys(initial["progress"], 2)
    initial["item_positions"] = {
        item: initial["target_positions"][destination] for item, destination in Problem(INITIAL_STATE).matches.items()
    }
    return initial


def test_reference_transition_is_uniform_over_legal_directions_and_sr_solves_its_equation():
    mdp = SpatialMDP(MAP, gamma=0.8, arrival_reward=2)
    transition, sr = mdp.transition_matrix, mdp.sr_matrix
    assert mdp.map is MAP and mdp.gamma == 0.8 and mdp.arrival_reward == 2
    assert transition.shape == sr.shape == (90, 90)
    np.testing.assert_allclose(transition.sum(axis=1), 1, rtol=0, atol=1e-14)
    assert (transition >= 0).all()
    for position in range(90):
        expected = np.zeros(90)
        for action in MAP.actions(position):
            expected[MAP.move(position, action)] += 1 / len(MAP.actions(position))
        np.testing.assert_allclose(transition[position], expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose((np.eye(90) - 0.8 * transition) @ sr, np.eye(90), atol=1e-12)


def test_sr_action_values_include_arrival_and_discounted_pre_action_carrying_cost():
    room_map = TinyMap()
    mdp = SpatialMDP(room_map, gamma=0.9, arrival_reward=2)
    target, position = 3, 4
    values = mdp.action_values(position, target, step_cost=0.2, item_cost=0.3, load=2)
    assert np.shape(values) == (4,)
    for action in room_map.actions(position):
        successor = room_map.move(position, action)
        first_arrival = mdp.sr_matrix[successor, target] / mdp.sr_matrix[target, target]
        expected = 2 * first_arrival - 0.8 * (1 - 0.9 * first_arrival) / 0.1
        assert values[("UP", "DOWN", "LEFT", "RIGHT").index(action)] == pytest.approx(expected)
    assert values[3] == pytest.approx(2 - 0.8)
    corridor = mdp.action_values(1, target)
    assert np.isneginf(corridor[[0, 1, 2]]).all()


@pytest.mark.parametrize(
    "arrival_reward,step_cost,item_cost,load",
    [(0.01, 0, 0, 0), (2, 0.2, 0.3, 2), (5, 10, 1, 6)],
)
def test_navigation_policy_agrees_with_cost_scaled_action_values(arrival_reward, step_cost, item_cost, load):
    """到达奖励和移动/负载成本改变价值大小，不能改变当前 SR 导航的方向偏好。"""
    mdp = SpatialMDP(TinyMap(), arrival_reward=arrival_reward)
    for position in (0, 4):
        values = mdp.action_values(position, 3, step_cost=step_cost, item_cost=item_cost, load=load)
        best = values == values.max()
        np.testing.assert_array_equal(mdp.action_probabilities(position, 3), best / best.sum())


def test_argmax_policy_is_uniform_for_symmetric_moves_and_stops_at_target():
    room_map = RoomMap({"size": [3, 3], "rooms": {"L0": [1, 1]}, "regions": {}, "doors": []})
    mdp = SpatialMDP(room_map)
    values = mdp.action_values(0, 8)
    assert values[1] == pytest.approx(values[3], abs=1e-12)
    np.testing.assert_array_equal(mdp.action_probabilities(0, 8), [0, 0.5, 0, 0.5])
    np.testing.assert_array_equal(mdp.action_probabilities(8, 8), np.zeros(4))
    np.testing.assert_array_equal(mdp.action_probabilities(7, 8), [0, 0, 0, 1])


@pytest.mark.parametrize("scale", [0.5, 1e-16])
def test_argmax_ties_use_relative_tolerance_at_first_arrival_scale(monkeypatch, scale):
    mdp = SpatialMDP(TinyMap())
    sr = mdp.sr_matrix.copy()
    target = 2
    sr[target, target] = 1
    # 位置 4 的四个落点为 0、5、6、3；只缩放 h，不改变并列关系。
    sr[[0, 5, 6, 3], target] = scale * np.array([1, 1 - 5e-13, 1 - 1e-8, 0.01])
    monkeypatch.setattr(mdp, "sr_matrix", sr)
    np.testing.assert_array_equal(mdp.action_probabilities(4, target), [0.5, 0.5, 0, 0])


def test_small_discount_preserves_distant_first_arrival_differences():
    mdp = SpatialMDP(MAP, gamma=0.1)
    source, target = 0, 75
    down, right = (MAP.move(source, action) for action in ("DOWN", "RIGHT"))
    h_down = mdp.sr_matrix[down, target] / mdp.sr_matrix[target, target]
    h_right = mdp.sr_matrix[right, target] / mdp.sr_matrix[target, target]
    assert 0 < h_right < h_down < 1e-12
    assert h_down > 100 * h_right
    np.testing.assert_array_equal(mdp.action_probabilities(source, target), [0, 1, 0, 0])
    assert mdp.expected_steps(target)[source] == pytest.approx(9, abs=1e-12)


def test_expected_steps_follow_sr_greedy_policy_instead_of_map_shortest_paths():
    mdp = SpatialMDP(TinyMap())
    # 0→4→3 是两步捷径；策略偏好 0→1→2→3，因而预测必须是三步。
    np.testing.assert_array_equal(mdp.action_probabilities(0, 3), [0, 0, 0, 1])
    expected = mdp.expected_steps(3)
    np.testing.assert_allclose(expected, [3, 2, 1, 0, 1, 2, 2], atol=1e-12)


@pytest.mark.parametrize("target", [4, 19, 43])
def test_expected_steps_satisfy_absorbing_equation_for_actual_uniform_argmax_policy(target):
    mdp = SpatialMDP(MAP)
    expected = mdp.expected_steps(target)
    assert expected.shape == (90,) and np.isfinite(expected).all()
    assert expected[target] == 0
    for position in range(90):
        if position == target:
            continue
        first_arrival = {
            action: mdp.sr_matrix[MAP.move(position, action), target] / mdp.sr_matrix[target, target]
            for action in MAP.actions(position)
        }
        maxima = [
            action
            for action, value in first_arrival.items()
            if np.isclose(value, max(first_arrival.values()), rtol=1e-12, atol=0)
        ]
        continuation = sum(expected[MAP.move(position, action)] for action in maxima) / len(maxima)
        assert expected[position] == pytest.approx(1 + continuation, abs=1e-10)


def test_basic_selects_expected_edge_cost_and_logs_only_feasible_item_instances(monkeypatch):
    initial = delivered_state()
    initial["progress"].update(a=1, b=0)
    initial["item_positions"].update(a=None, b=43)
    env = make_env(initial, step_cost=0.2, item_cost=0.3)
    agent = BasicAgent(MAP, seed=0, step_cost=0.2, item_cost=0.3)
    agent.reset(env.problem)
    target_a = initial["target_positions"]["goala"]
    target_b = initial["target_positions"]["goalb"]
    estimates = {target_a: 8.0, 43: 2.0, target_b: 3.0}

    def expected_steps(target, region):
        assert region == "all"
        return np.full(90, estimates[target])

    forecast = Mock(side_effect=expected_steps)
    monkeypatch.setattr(agent.representation.mdp, "expected_steps", forecast)
    action = agent.act(env.state)
    assert action.kind in MAP.actions(env.player_pos)
    decision = agent.decisions[0]
    assert decision["step"] == 0 and decision["player_pos"] == initial["player_pos"]
    assert decision["progress"] == {"a": 1, "b": 0, "c": 2} and decision["load"] == 1
    candidates = {candidate["item"]: candidate for candidate in decision["candidates"]}
    assert set(candidates) == {"a", "b"}
    assert candidates["a"] == {"program": "DeliverItem", "item": "a", "target": target_a, "cost": 4.5}
    assert candidates["b"] == {"program": "CollectItem", "item": "b", "target": 43, "cost": 1.5}
    assert decision["selected"] == candidates["b"]
    assert agent.program == "CollectItem" and agent.target == 43 and agent.phase == "navigate"
    assert agent.interaction.name == "Pickup" and agent.interaction.args == ("b", "c43")
    assert forecast.call_count > 2 and not env.history
    assert {call.args[0] for call in forecast.call_args_list} == {target_a, 43, target_b}


def test_tiny_action_costs_preserve_strict_candidate_cost_order():
    initial = delivered_state()
    initial["progress"].update(a=1, b=0)
    initial["item_positions"].update(a=None, b=43)
    env, agent = make_env(initial, step_cost=1e-15), BasicAgent(MAP, seed=1, step_cost=1e-15)
    agent.reset(env.problem)
    agent.act(env.state)
    decision = agent.decisions[0]
    costs = {candidate["item"]: candidate["cost"] for candidate in decision["candidates"]}
    assert 0 < costs["b"] < costs["a"] < 1e-12
    assert decision["selected"]["item"] == "b"
    assert decision["selected"]["cost"] == min(costs.values())


def test_colocated_items_remain_separate_tied_candidates():
    initial = delivered_state()
    initial["progress"].update(a=0, b=0)
    initial["item_positions"].update(a=19, b=19)
    selected = set()
    for seed in range(8):
        agent = BasicAgent(MAP, seed=seed)
        env = make_env(initial)
        agent.reset(env.problem)
        agent.act(env.state)
        candidates = agent.decisions[0]["candidates"]
        assert len(candidates) == 2
        assert {candidate["item"] for candidate in candidates} == {"a", "b"}
        assert all(candidate["target"] == 19 for candidate in candidates)
        assert candidates[0]["cost"] == candidates[1]["cost"]
        selected.add(agent.decisions[0]["selected"]["item"])
    assert selected == {"a", "b"}


@pytest.mark.parametrize("progress", [0, 1])
def test_zero_length_navigation_still_requires_real_feedback_at_pre_action_load(monkeypatch, progress):
    initial = delivered_state()
    initial["progress"]["a"] = progress
    initial["item_positions"]["a"] = 19 if progress == 0 else None
    env = make_env(initial, step_cost=0.2, item_cost=0.3)
    target = 19 if progress == 0 else initial["target_positions"]["goala"]
    env.state["player_pos"] = target
    agent = BasicAgent(MAP, step_cost=0.2, item_cost=0.3)
    agent.reset(env.problem)
    applicable = Mock(wraps=agent.representation.domain.is_applicable)
    predict = Mock(side_effect=AssertionError("抽象搜索与真实执行都不推演物理状态"))
    monkeypatch.setattr(agent.representation.domain, "is_applicable", applicable)
    monkeypatch.setattr(agent.representation.domain, "result", predict)
    action = agent.act(env.state)
    assert action == Action("PICKUP" if progress == 0 else "DELIVER", "a") and not env.history
    assert agent.target == target and agent.phase == "interact"
    assert agent.decisions[0]["selected"]["cost"] == pytest.approx(0.2 + 0.3 * progress)
    assert [call.args[1].name for call in applicable.call_args_list] == [
        "Navigate",
        "Pickup" if progress == 0 else "Deliver",
    ]
    assert agent.action_schemas[0]["start_step"] == agent.action_schemas[0]["end_step"] == 0
    assert agent.action_schemas[1]["end_step"] is None and agent.last_interaction is None
    prediction_calls = predict.call_count
    assert prediction_calls == 0  # 图只保存抽象进度，SR 成本扩展不调用物理 Result。
    random_state = deepcopy(agent.rng.bit_generator.state)
    assert agent.act(env.state) == action and not agent.records
    assert agent.rng.bit_generator.state == random_state
    _, _, _, info = env.step(action)
    # 发出动作或环境单独执行，均不能替代 Agent 消费真实反馈。
    assert agent.action_schemas[1]["end_step"] is None and agent.last_interaction is None
    agent.observe(info["record"])
    assert predict.call_count == prediction_calls
    assert applicable.call_count == 2 and len(env.history) == len(agent.records) == 1
    assert agent.action_schemas[1]["end_step"] == 1 and agent.ground_action is None
    assert sum(value == 1 for value in env.history[0].state["progress"].values()) == progress
    assert env.history[0].cost == pytest.approx(0.2 + 0.3 * progress)
    assert env.state["progress"]["a"] == progress + 1
    assert env.state["item_positions"]["a"] == (None if progress == 0 else target)
    with pytest.raises(ValueError, match="反馈"):
        agent.observe(info["record"])
    assert len(agent.records) == 1


def test_basic_keeps_bound_target_when_passing_another_collectable_item(monkeypatch):
    initial = delivered_state()
    initial["progress"].update(a=0, b=0)
    initial["item_positions"].update(a=19, b=25)
    env, agent = make_env(initial), BasicAgent(MAP, seed=0)
    agent.reset(env.problem)
    monkeypatch.setattr(
        agent.representation.mdp,
        "expected_steps",
        lambda target, region: np.full(90, 1 if target == 19 else 100),
    )
    while not env.history or env.history[-1].action.kind not in ("PICKUP", "DELIVER"):
        action = agent.act(env.state)
        assert agent.target == 19 and agent.program == "CollectItem"
        assert len(agent.decisions) == 1
        _, _, _, info = env.step(action)
        agent.observe(info["record"])
    assert 25 in [record.next_state["player_pos"] for record in env.history]
    assert env.state["progress"] == {"a": 1, "b": 0, "c": 2}
    assert env.state["item_positions"]["b"] == 25
    agent.act(env.state)
    assert len(agent.decisions) == 2
    assert agent.decisions[-1]["progress"] == {"a": 1, "b": 0, "c": 2}


def test_complete_basic_trial_checks_schemas_and_confirms_them_from_real_feedback(monkeypatch):
    env, agent = make_env(item_cost=0.2), BasicAgent(MAP, seed=0, item_cost=0.2)
    agent.reset(env.problem)
    applicable = Mock(wraps=agent.representation.domain.is_applicable)
    predict = Mock(side_effect=AssertionError("抽象搜索与真实执行都不推演物理状态"))
    monkeypatch.setattr(agent.representation.domain, "is_applicable", applicable)
    monkeypatch.setattr(agent.representation.domain, "result", predict)
    run_agent(agent, env)
    assert env.progress == (2, 2, 2) and len(agent.decisions) == 6
    predict.assert_not_called()
    assert applicable.call_count == len(agent.action_schemas) == 12
    checked = [call.args[1] for call in applicable.call_args_list]
    assert [action_schema.name for action_schema in checked].count("Navigate") == 6
    assert [action_schema.name for action_schema in checked].count("Pickup") == 3
    assert [action_schema.name for action_schema in checked].count("Deliver") == 3
    assert agent.records == env.history
    assert all(call["end_step"] is not None for call in agent.action_schemas)
    assert sum(call["end_step"] - call["start_step"] for call in agent.action_schemas) == len(env.history)
    for record in env.history:
        load = sum(value == 1 for value in record.state["progress"].values())
        assert record.cost == pytest.approx(0.1 + 0.2 * load)
        for state in (record.state, record.next_state):
            for item, progress in state["progress"].items():
                if progress == 1:
                    assert state["item_positions"][item] is None
    assert env.total_reward == pytest.approx(6 - env.total_cost)
    assert agent.finish_trial(learn=False)["return"] == pytest.approx(env.total_reward)


def test_basic_finishes_partial_initial_progress_without_recollecting_or_touching_delivered_item():
    initial = delivered_state()
    initial["progress"].update(a=1, b=0)
    initial["item_positions"].update(a=None, b=43)
    env, agent = make_env(initial), BasicAgent(MAP, seed=7)
    agent.reset(env.problem)
    run_agent(agent, env)
    interactions = [record.action for record in env.history if record.action.kind in ("PICKUP", "DELIVER")]
    assert sorted((action.kind, action.item) for action in interactions) == [
        ("DELIVER", "a"),
        ("DELIVER", "b"),
        ("PICKUP", "b"),
    ]
    assert len(agent.decisions) == 3 and env.progress == (2, 2, 2)
    assert env.problem.initial_state == initial


def test_seed_reproduces_decisions_and_real_actions():
    first, second = BasicAgent(MAP, seed=12), BasicAgent(MAP, seed=12)
    first_env, second_env = make_env(), make_env()
    run_agent(first, first_env)
    run_agent(second, second_env)
    assert first.decisions == second.decisions
    assert [record.action for record in first_env.history] == [record.action for record in second_env.history]
    assert first_env.state == second_env.state


def test_reset_clears_binding_and_log_but_keeps_spatial_representation_and_random_state():
    agent, env = BasicAgent(MAP, seed=3), make_env()
    agent.reset(env.problem)
    _, _, _, info = env.step(agent.act(env.state))
    agent.observe(info["record"])
    mdp, sr, rng = agent.representation.mdp, agent.representation.mdp.sr_matrix, agent.rng
    random_state = deepcopy(rng.bit_generator.state)
    assert agent.records and agent.decisions and agent.target is not None and agent.interaction is not None
    agent.reset(env.problem)
    assert agent.program is agent.target is agent.interaction is agent.phase is None
    assert agent.decisions == agent.records == agent.action_schemas == []
    assert agent.ground_action is None and agent.last_interaction is None
    assert agent.representation.mdp is mdp and agent.representation.mdp.sr_matrix is sr and agent.rng is rng
    assert agent.rng.bit_generator.state == random_state
    assert not any(hasattr(agent, name) for name in ("Q", "q", "q_values"))

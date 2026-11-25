"""验证物品导向程序的承诺、SR 成本选择，以及成功整局后的单次价值更新。"""

import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from cognitivemap.agents import ObjectAgent
from cognitivemap.environment import Action, DeliveryEnv, Problem, RoomMap


EXAMPLE = Path(__file__).resolve().parents[2] / "data/maps/rooms_pddl_001"
MAP = RoomMap(json.loads((EXAMPLE / "grid_layout.json").read_text()))
INITIAL_STATE = json.loads((EXAMPLE / "problem.json").read_text())["initial_state"]


def make_env(initial_state=None, **costs):
    env = DeliveryEnv(MAP, **costs)
    env.reset(Problem(INITIAL_STATE if initial_state is None else initial_state))
    return env


def run_trial(agent, env):
    """外部调用方执行真实动作，同时检查局内价值和已经选择的程序保持不变。"""
    if agent.representation.problem is None:
        agent.reset(env.problem)
    frozen = agent.q.copy()
    for _ in range(500):
        if env.terminated:
            return
        state, history = deepcopy(env.state), len(env.history)
        cost, reward, schema = env.total_cost, env.total_reward, agent.schema
        action = agent.act(env.state)
        assert isinstance(action, Action)
        assert env.state == state and len(env.history) == history
        assert (env.total_cost, env.total_reward) == (cost, reward)
        if schema is not None:
            assert agent.schema == schema
        np.testing.assert_array_equal(agent.q, frozen)
        _, _, _, info = env.step(action)
        agent.observe(info["record"])
    pytest.fail("ObjectAgent 未在 500 个物理步内完成任务")


def interactions(env):
    return [record.action for record in env.history if record.action.kind in ("PICKUP", "DELIVER")]


def finish_first_interaction(agent, env):
    for _ in range(100):
        action = agent.act(env.state)
        _, _, _, info = env.step(action)
        agent.observe(info["record"])
        if action.kind in ("PICKUP", "DELIVER"):
            return
    pytest.fail("未完成第一次取送交互")


def only_a_unfinished(progress):
    state = deepcopy(INITIAL_STATE)
    state["progress"] = {"a": progress, "b": 2, "c": 2}
    state["item_positions"] = {
        "a": None if progress == 1 else 19,
        "b": state["target_positions"]["goalb"],
        "c": state["target_positions"]["goalc"],
    }
    return state


def test_program_values_start_at_zero_and_softmax_is_stable():
    agent = ObjectAgent(MAP, beta=2)
    assert agent.q.shape == (2,) and agent.q.dtype == np.float64
    np.testing.assert_array_equal(agent.q, [0, 0])
    np.testing.assert_array_equal(agent.program_probabilities(), [0.5, 0.5])
    agent.q[:] = [10003, 10000]
    expected = np.array([1, np.exp(-6)])
    np.testing.assert_allclose(agent.program_probabilities(), expected / expected.sum())
    agent.q[:] = [-10000, 10000]
    np.testing.assert_array_equal(agent.program_probabilities(), [0, 1])


def test_zero_selection_sensitivity_ignores_program_values():
    agent = ObjectAgent(MAP, beta=0)
    agent.q[:] = [1e6, -1e6]
    np.testing.assert_array_equal(agent.program_probabilities(), [0.5, 0.5])


@pytest.mark.parametrize("seed,schema", [(2, "Package"), (0, "Batch")])
def test_full_trial_obeys_selected_program_and_never_executes_inside_act(seed, schema):
    env, agent = make_env(item_cost=0.2), ObjectAgent(MAP, seed=seed, item_cost=0.2)
    agent.reset(env.problem)
    run_trial(agent, env)
    assert env.progress == (2, 2, 2) and agent.schema == schema
    actions = interactions(env)
    assert len(agent.decisions) == len(actions) == 6
    if schema == "Package":
        for collect, deliver in zip(actions[::2], actions[1::2]):
            assert collect.kind == "PICKUP" and deliver.kind == "DELIVER"
            assert collect.item == deliver.item
    else:
        assert [action.kind for action in actions] == ["PICKUP"] * 3 + ["DELIVER"] * 3
        assert {action.item for action in actions[:3]} == {"a", "b", "c"}
        assert {action.item for action in actions[3:]} == {"a", "b", "c"}
    for record in env.history:
        assert record.cost == pytest.approx(0.1 + 0.2 * sum(value == 1 for value in record.state["progress"].values()))
    assert env.total_reward == pytest.approx(6 - env.total_cost)


def test_package_beam_one_chooses_next_collect_then_replans_its_required_delivery(monkeypatch):
    env, agent = make_env(), ObjectAgent(MAP, seed=2)
    agent.reset(env.problem)
    # A 取件最近但配送极远。束宽 1 按独立 C 边剪枝，因此仍应先取 A。
    pickups, targets = INITIAL_STATE["item_positions"], INITIAL_STATE["target_positions"]
    predicted = {
        pickups["a"]: 1,
        pickups["b"]: 2,
        pickups["c"]: 3,
        targets["goala"]: 1000,
        targets["goalb"]: 0,
        targets["goalc"]: 0,
    }
    forecast = Mock(side_effect=lambda target, region: np.full(90, predicted[target], dtype=float))
    monkeypatch.setattr(agent.representation.mdp, "expected_steps", forecast)
    search = Mock(wraps=agent.search)
    select = Mock(wraps=agent.program_probabilities)
    monkeypatch.setattr(agent, "search", search)
    monkeypatch.setattr(agent, "program_probabilities", select)
    finish_first_interaction(agent, env)
    first = agent.decisions[0]
    assert agent.schema == "Package"
    assert first["selected"]["item"] == "a" and first["selected"]["program"] == "CollectItem"
    assert {candidate["program"] for candidate in first["candidates"]} == {"CollectItem"}
    assert first["selected"]["cost"] == pytest.approx(0.2)
    assert "search_cost" not in first["selected"]
    assert first["replanned"] is True and search.call_count == select.call_count == 1
    assert {call.args[0] for call in forecast.call_args_list} == set(predicted)

    # 已取 A 后从真实 Pickup 位置重新搜索；程序规则只允许送 A，顶层不再抽样。
    forecast.reset_mock()
    pickup_position = env.state["player_pos"]
    agent.act(env.state)
    second = agent.decisions[1]
    assert second["selected"]["program"] == "DeliverItem" and second["selected"]["item"] == "a"
    assert second["selected"]["cost"] == pytest.approx(100.1)
    assert second["replanned"] is True and search.call_count == 2 and select.call_count == 1
    assert len(second["candidates"]) == 1
    assert agent.target == targets["goala"] and agent.interaction.args == ("a", f"c{targets['goala']}")
    assert agent.ground_action.args == (f"c{pickup_position}", f"c{targets['goala']}")
    assert forecast.call_count > 1
    assert env.state["progress"] == {"a": 1, "b": 0, "c": 0}
    finish_first_interaction(agent, env)
    assert env.state["progress"]["a"] == 2
    agent.act(env.state)
    assert agent.decisions[-1]["replanned"] is True and search.call_count == 3 and select.call_count == 1


def test_batch_changes_stage_after_last_collect_without_reselecting_program(monkeypatch):
    env, agent = make_env(), ObjectAgent(MAP, seed=0)
    agent.reset(env.problem)
    select = Mock(wraps=agent.program_probabilities)
    monkeypatch.setattr(agent, "program_probabilities", select)
    for _ in range(3):
        finish_first_interaction(agent, env)
        assert agent.schema == "Batch" and select.call_count == 1
    assert env.progress == (1, 1, 1)
    action = agent.act(env.state)
    assert agent.schema == "Batch" and select.call_count == 1
    assert agent.stage == "deliver"
    assert agent.decisions[-1]["selected"]["program"] == "DeliverItem"
    assert {candidate["program"] for candidate in agent.decisions[-1]["candidates"]} == {"DeliverItem"}
    _, _, _, info = env.step(action)
    agent.observe(info["record"])
    run_trial(agent, env)
    assert select.call_count == 1 and len(interactions(env)) == 6


def test_bound_navigation_target_is_not_changed_when_passing_another_item(monkeypatch):
    initial = deepcopy(INITIAL_STATE)
    initial["item_positions"].update(a=19, b=25)
    env, agent = make_env(initial), ObjectAgent(MAP, seed=0)
    agent.reset(env.problem)
    monkeypatch.setattr(
        agent.representation.mdp, "expected_steps", lambda target, region: np.full(90, 1 if target == 19 else 100)
    )
    for _ in range(100):
        action = agent.act(env.state)
        assert agent.target == 19 and agent.item == "a" and len(agent.decisions) == 1
        _, _, _, info = env.step(action)
        agent.observe(info["record"])
        if action.kind in ("PICKUP", "DELIVER"):
            break
    else:
        pytest.fail("绑定目标未完成")
    assert 25 in [record.next_state["player_pos"] for record in env.history]
    assert env.progress == (1, 0, 0) and env.state["item_positions"]["b"] == 25


@pytest.mark.parametrize("seed", [0, 2])
def test_same_cell_navigation_is_free_but_interaction_uses_pre_action_load(seed):
    initial = only_a_unfinished(0)
    initial["target_positions"]["goala"] = 19
    env = make_env(initial, step_cost=0.2, item_cost=0.3)
    env.state["player_pos"] = 19
    agent = ObjectAgent(MAP, seed=seed, step_cost=0.2, item_cost=0.3)
    agent.reset(env.problem)
    action = agent.act(env.state)
    assert action == Action("PICKUP", "a") and agent.target == 19 and not env.history
    assert agent.decisions[0]["selected"]["cost"] == pytest.approx(0.2)
    _, _, _, info = env.step(action)
    agent.observe(info["record"])
    assert len(env.history) == 1
    assert sum(value == 1 for value in env.history[0].state["progress"].values()) == 0 and env.history[
        0
    ].cost == pytest.approx(0.2)
    assert env.state["progress"]["a"] == 1

    # 正常 Pickup 后重新规划交付，测试送达目标上的零步导航。
    action = agent.act(env.state)
    assert action == Action("DELIVER", "a") and agent.target == 19 and len(env.history) == 1
    assert agent.decisions[-1]["selected"]["cost"] == pytest.approx(0.5)
    _, _, _, info = env.step(action)
    agent.observe(info["record"])
    assert sum(value == 1 for value in env.history[-1].state["progress"].values()) == 1 and env.history[
        -1
    ].cost == pytest.approx(0.5)
    assert len(env.history) == 2 and env.terminated


@pytest.mark.parametrize("seed,index", [(2, 0), (0, 1)])
def test_successful_trial_attributes_whole_real_return_and_updates_one_q_once(seed, index):
    env, agent = make_env(item_cost=0.4), ObjectAgent(MAP, alpha=0.25, beta=0, seed=seed, item_cost=0.4)
    agent.reset(env.problem)
    agent.q[:] = [2, -1]
    before = agent.q.copy()
    run_trial(agent, env)
    report = agent.finish_trial()
    real_return = sum(record.reward for record in env.history)
    assert real_return == pytest.approx(env.total_reward)
    assert report["program"] == ("Package", "Batch")[index]
    assert report["completed"] and report["updated"]
    assert report["return"] == pytest.approx(real_return)
    expected = before.copy()
    expected[index] += 0.25 * (real_return - before[index])
    np.testing.assert_allclose(agent.q, expected)
    agent.finish_trial()
    np.testing.assert_array_equal(agent.q, expected)


def test_planning_test_finishes_without_learning_even_if_settlement_repeated():
    env, agent = make_env(), ObjectAgent(MAP, alpha=1, seed=0)
    agent.reset(env.problem)
    run_trial(agent, env)
    report = agent.finish_trial(learn=False)
    assert report["completed"] and not report["updated"]
    np.testing.assert_array_equal(agent.q, [0, 0])
    agent.finish_trial(learn=True)
    np.testing.assert_array_equal(agent.q, [0, 0])


def test_interrupted_trial_does_not_learn():
    env, agent = make_env(), ObjectAgent(MAP, alpha=1, seed=2)
    agent.reset(env.problem)
    _, _, _, info = env.step(agent.act(env.state))
    agent.observe(info["record"])
    assert not env.terminated
    report = agent.finish_trial()
    assert report is None
    np.testing.assert_array_equal(agent.q, [0, 0])


def test_reset_retains_q_spatial_model_and_rng_but_clears_execution_and_logs():
    env, agent = make_env(), ObjectAgent(MAP, seed=2)
    agent.reset(env.problem)
    agent.q[:] = [0.5, -0.7]
    _, _, _, info = env.step(agent.act(env.state))
    agent.observe(info["record"])
    mdp, matrix, rng = agent.representation.mdp, agent.representation.mdp.sr_matrix, agent.rng
    random_state, q = deepcopy(rng.bit_generator.state), agent.q.copy()
    assert agent.schema is not None and agent.selection is not None and agent.decisions and agent.records
    agent.reset(env.problem)
    np.testing.assert_array_equal(agent.q, q)
    assert agent.representation.mdp is mdp and agent.representation.mdp.sr_matrix is matrix and agent.rng is rng
    assert agent.rng.bit_generator.state == random_state
    assert agent.schema is agent.stage is agent.item is agent.target is agent.interaction is agent.phase is None
    assert agent.selection is None and agent.learning is None
    assert agent.decisions == agent.records == agent.action_schemas == []
    assert agent.ground_action is None and agent.last_interaction is None


def test_seed_reproduces_schema_targets_and_actual_actions():
    first, second = ObjectAgent(MAP, seed=8), ObjectAgent(MAP, seed=8)
    first_env, second_env = make_env(), make_env()
    run_trial(first, first_env)
    run_trial(second, second_env)
    assert first.schema == second.schema and first.decisions == second.decisions
    assert [record.action for record in first_env.history] == [record.action for record in second_env.history]


def test_reset_starts_a_new_independently_settled_trial():
    env, agent = make_env(), ObjectAgent(MAP, alpha=0.5, beta=0, seed=0)
    agent.reset(env.problem)
    for _ in range(2):
        before = agent.q.copy()
        run_trial(agent, env)
        index = ("Package", "Batch").index(agent.schema)
        expected = before.copy()
        expected[index] += 0.5 * (env.total_reward - before[index])
        assert agent.finish_trial()["updated"]
        np.testing.assert_allclose(agent.q, expected)
        env.reset(env.problem)
        agent.reset(env.problem)


def test_probabilities_use_frozen_trial_values_then_updated_q_immediately_after_settlement():
    env, agent = make_env(), ObjectAgent(MAP, alpha=0.5, beta=2, seed=0)
    agent.reset(env.problem)
    action = agent.act(env.state)
    assert agent.schema == "Batch"
    # 局内的选择依据是开局快照，即使外部改了持久 Q，也不能改变本局概率。
    agent.q[:] = [10, -10]
    np.testing.assert_array_equal(agent.program_probabilities(), [0.5, 0.5])
    agent.q[:] = [0, 0]
    _, _, _, info = env.step(action)
    agent.observe(info["record"])
    run_trial(agent, env)
    np.testing.assert_array_equal(agent.program_probabilities(), [0.5, 0.5])
    agent.finish_trial()
    expected = np.exp(2 * (agent.q - agent.q.max()))
    expected /= expected.sum()
    np.testing.assert_allclose(agent.program_probabilities(), expected)
    assert expected[1] > 0.5
    agent.reset(env.problem)
    np.testing.assert_allclose(agent.program_probabilities(), expected)


def test_agent_cannot_credit_unobserved_actions_from_another_trial():
    env, previous = make_env(), ObjectAgent(MAP, alpha=1, seed=2)
    previous.reset(env.problem)
    _, _, _, info = env.step(previous.act(env.state))
    previous.observe(info["record"])
    env.reset(env.problem)
    current = ObjectAgent(MAP, seed=0)
    run_trial(current, env)
    assert env.terminated and env.total_reward != 0
    assert previous.finish_trial() is None
    np.testing.assert_array_equal(previous.q, [0, 0])
    assert previous.learning is None

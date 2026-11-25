"""验证位置导向 Agent 的房间承诺、区域回访、SR 动作域和整局价值更新。"""

import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from cognitivemap.agents import LocationAgent
from cognitivemap.environment import Action, DeliveryEnv, Problem, RoomMap


EXAMPLE = Path(__file__).resolve().parents[2] / "data/maps/rooms_pddl_001"
MAP = RoomMap(json.loads((EXAMPLE / "grid_layout.json").read_text()))
INITIAL_STATE = json.loads((EXAMPLE / "problem.json").read_text())["initial_state"]


def make_env(initial_state=None, **costs):
    env = DeliveryEnv(MAP, **costs)
    env.reset(Problem(INITIAL_STATE if initial_state is None else initial_state))
    return env


def act(agent, env):
    """首次接入任务，此后的动作只依赖盘面观察。"""
    if agent.representation.problem is None:
        agent.reset(env.problem)
    return agent.act(env.state)


def room_task(item_rooms, goal_rooms):
    """测试只改变物品与目标所在房间，玩家仍从 L0 中心开始。"""
    state = deepcopy(INITIAL_STATE)
    state["item_positions"] = {item: MAP.room_cells[room][4] for item, room in zip("abc", item_rooms)}
    state["target_positions"] = {f"goal{item}": MAP.room_cells[room][4] for item, room in zip("abc", goal_rooms)}
    return state


def run_trial(agent, env):
    """只由环境执行物理动作，检查 Agent 决策不会提前改变状态或 Q。"""
    frozen = agent.q.copy()
    for _ in range(1000):
        if env.terminated:
            return
        state, history = deepcopy(env.state), len(env.history)
        cost, reward = env.total_cost, env.total_reward
        action = act(agent, env)
        assert isinstance(action, Action)
        assert env.state == state and len(env.history) == history
        assert (env.total_cost, env.total_reward) == (cost, reward)
        np.testing.assert_array_equal(agent.q, frozen)
        agent.observe(env.step(action)[3]["record"])
    pytest.fail("LocationAgent 未在 1000 个物理步内完成任务")


def finish_interaction(agent, env):
    for _ in range(300):
        action = act(agent, env)
        agent.observe(env.step(action)[3]["record"])
        if action.kind in ("PICKUP", "DELIVER"):
            return
    pytest.fail("未完成下一次交互")


def test_values_start_at_zero_and_softmax_masks_unavailable_regions():
    agent = LocationAgent(MAP, beta=2)
    assert agent.PROGRAMS == tuple(MAP.region_cells) == ("R1", "R2", "R3")
    np.testing.assert_array_equal(agent.q, [0, 0, 0])
    np.testing.assert_allclose(agent.program_probabilities(), [1 / 3] * 3)
    agent.q[:] = [10003, -10000, 10000]
    expected = np.array([1, 0, np.exp(-6)])
    np.testing.assert_allclose(agent.program_probabilities(["R1", "R3"]), expected / expected.sum())
    np.testing.assert_array_equal(agent.program_probabilities(["R2"]), [0, 1, 0])
    agent.beta = 0
    np.testing.assert_array_equal(agent.program_probabilities(["R1", "R3"]), [0.5, 0, 0.5])


def test_has_work_is_derived_from_uncollected_or_carried_targets_not_player_position():
    state = room_task(["L1", "L2", "L3"], ["L4", "L5", "L6"])
    env, agent = make_env(state), LocationAgent(MAP)
    before = deepcopy(env.state)
    agent.reset(env.problem)
    targets = agent.work_targets(env.state)
    assert {target["region"] for target in targets} == {"R1"}
    assert {target["program"] for target in targets} == {"CollectItem"}
    env.state["player_pos"] = MAP.room_cells["L8"][4]
    assert agent.work_targets(env.state) == targets
    env.state["player_pos"] = before["player_pos"]
    assert env.state == before
    action = act(agent, env)
    assert agent.selections[0]["available"] == ["R1"]
    assert agent.selections[0]["probabilities"] == [1, 0, 0]
    assert agent.region == "R1"
    agent.observe(env.step(action)[3]["record"])


def test_room_commitment_starts_after_first_interaction_and_clears_new_delivery(monkeypatch):
    state = room_task(["L1", "L1", "L2"], ["L1", "L4", "L7"])
    state["item_positions"]["b"] = MAP.room_cells["L1"][0]
    state["target_positions"]["goala"] = MAP.room_cells["L1"][8]
    env, agent = make_env(state), LocationAgent(MAP)
    a, b, c = (state["item_positions"][item] for item in "abc")
    goala = state["target_positions"]["goala"]
    predicted = {position: 20 for position in state["target_positions"].values()}
    predicted.update({a: 1, b: 2, c: 3})
    forecast = Mock(side_effect=lambda target, region: np.full(90, predicted[target], dtype=float))
    monkeypatch.setattr(agent.representation.mdp, "expected_steps", forecast)
    action = act(agent, env)
    assert agent.room is None and agent.decisions[0]["room"] is None
    assert {candidate["room"] for candidate in agent.decisions[0]["candidates"]} == {"L1", "L2"}
    agent.observe(env.step(action)[3]["record"])
    finish_interaction(agent, env)
    assert env.state["progress"]["a"] == 1
    # C 变得最便宜，但首次交互已经承诺 L1，且新解锁的送 A 也必须在 L1 完成。
    predicted.update({b: 200, c: 0, goala: 100})
    refinements = agent.refinements(env.state)
    assert {(plan[-1].name, plan[-1].args) for plan in refinements} == {
        ("Pickup", ("b", f"c{b}")),
        ("Deliver", ("a", f"c{goala}")),
    }
    assert agent.room is None  # 查询不提前提交首次交互带来的房间承诺。
    action = act(agent, env)
    decision = agent.decisions[-1]
    assert agent.room == decision["room"] == "L1"
    assert {candidate["room"] for candidate in decision["candidates"]} == {"L1"}
    assert decision["selected"]["program"] == "DeliverItem" and decision["selected"]["item"] == "a"
    assert decision["selected"]["cost"] == pytest.approx(10.1)
    assert all(call.kwargs == {"region": "R1"} for call in forecast.call_args_list)
    agent.observe(env.step(action)[3]["record"])
    finish_interaction(agent, env)
    action = act(agent, env)
    assert agent.decisions[-1]["selected"]["item"] == "b"
    assert agent.region == "R1" and len(agent.selections) == 1
    agent.observe(env.step(action)[3]["record"])
    finish_interaction(agent, env)
    assert agent.room == "L1"
    refinements = agent.refinements(env.state)
    assert [(plan[-1].name, plan[-1].args) for plan in refinements] == [("Pickup", ("c", f"c{c}"))]
    assert agent.room == "L1"  # 房间已清空，展开可继续 L2，但查询本身不改变当前承诺。
    action = act(agent, env)
    assert agent.room is None and agent.decisions[-1]["selected"]["item"] == "c"
    assert agent.region == "R1" and len(agent.selections) == 1
    agent.observe(env.step(action)[3]["record"])


def test_refinements_release_completed_region_without_sampling_or_closing_calls():
    env, agent = make_env(), LocationAgent(MAP, seed=0)
    finish_interaction(agent, env)
    finish_interaction(agent, env)
    assert env.progress == (0, 2, 0) and agent.region == "R2"
    before = deepcopy(
        (
            env.state,
            agent.region_calls,
            agent.selections,
            agent.decisions,
            agent.rng.bit_generator.state,
            agent._processed_interaction,
        )
    )
    expected = {("Pickup", (item, f"c{env.state['item_positions'][item]}")) for item in "ac"}
    for context in (None, {"region": "R2", "room": None}):
        plans = agent.refinements(env.state, context)
        assert {(plan[-1].name, plan[-1].args) for plan in plans} == expected
    assert (
        env.state,
        agent.region_calls,
        agent.selections,
        agent.decisions,
        agent.rng.bit_generator.state,
        agent._processed_interaction,
    ) == before
    assert agent.region == "R2" and agent.region_calls[-1]["end_step"] is None
    act(agent, env)
    assert (agent.interaction.name, agent.interaction.args) in expected
    assert len(agent.region_calls) == 2 and agent.region_calls[0]["end_step"] == len(env.history)
    assert agent.region == "R3" and agent.decisions[-1]["selected"]["item"] == "c"


def test_cleared_regions_can_reopen_and_current_region_is_excluded_at_return():
    state = room_task(["L1", "L4", "L7"], ["L4", "L7", "L1"])
    env, agent = make_env(state), LocationAgent(MAP, beta=1, seed=0)
    agent.q[:] = [100, 50, 0]
    run_trial(agent, env)
    report = agent.finish_trial(learn=False)
    assert env.terminated and not report["updated"]
    assert [call["region"] for call in agent.region_calls] == ["R1", "R2", "R3", "R1"]
    assert [selection["selected"] for selection in agent.selections] == ["R1", "R2", "R3", "R1"]
    assert len(agent.decisions) == 6
    for previous, selection in zip(agent.region_calls, agent.selections[1:]):
        assert previous["region"] not in selection["available"]
    assert agent.selections[-1]["available"] == ["R1"]
    assert agent.region is agent.room is None


def test_actual_movement_stays_inside_selected_region_after_entry_and_credits_approach():
    env, agent = make_env(item_cost=0.2), LocationAgent(MAP, seed=2, item_cost=0.2)
    run_trial(agent, env)
    agent.finish_trial(learn=False)
    assert env.total_reward == pytest.approx(6 - env.total_cost)
    assert env.history[0].state["player_pos"] not in MAP.region_cells[agent.region_calls[0]["region"]]
    assert agent.region_calls[0]["start_step"] == 0
    for call in agent.region_calls:
        records = env.history[call["start_step"] : call["end_step"]]
        assert records
        entered = call["start_state"]["player_pos"] in MAP.region_cells[call["region"]]
        for record in records:
            if entered:
                assert record.next_state["player_pos"] in MAP.region_cells[call["region"]]
            entered |= record.next_state["player_pos"] in MAP.region_cells[call["region"]]
    assert sum(call["end_step"] - call["start_step"] for call in agent.region_calls) == len(env.history)


def test_navigation_target_stays_bound_and_room_is_uncommitted_until_collect():
    state = room_task(["L1", "L2", "L3"], ["L4", "L5", "L6"])
    env, agent = make_env(state), LocationAgent(MAP)
    first_target = None
    for _ in range(300):
        action = act(agent, env)
        first_target = agent.target if first_target is None else first_target
        assert agent.target == first_target and agent.room is None
        assert len(agent.decisions) == len(agent.selections) == 1
        agent.observe(env.step(action)[3]["record"])
        if action.kind in ("PICKUP", "DELIVER"):
            break
    else:
        pytest.fail("首次目标未完成")


def test_zero_step_navigation_still_charges_both_interactions_using_pre_action_load():
    state = room_task(["L1", "L2", "L3"], ["L1", "L2", "L3"])
    for item in "bc":
        state["progress"][item] = 2
        state["item_positions"][item] = state["target_positions"][f"goal{item}"]
    env, agent = make_env(state, step_cost=0.2, item_cost=0.3), LocationAgent(MAP, step_cost=0.2, item_cost=0.3)
    env.state["player_pos"] = state["item_positions"]["a"]
    action = act(agent, env)
    assert action.kind in ("PICKUP", "DELIVER") and not env.history
    assert agent.decisions[-1]["selected"]["cost"] == pytest.approx(0.2)
    agent.observe(env.step(action)[3]["record"])
    action = act(agent, env)
    assert action.kind in ("PICKUP", "DELIVER") and agent.room == "L1"
    assert agent.decisions[-1]["selected"]["cost"] == pytest.approx(0.5)
    agent.observe(env.step(action)[3]["record"])
    assert env.terminated and len(env.history) == 2
    assert [sum(value == 1 for value in record.state["progress"].values()) for record in env.history] == [0, 1]
    assert [record.cost for record in env.history] == pytest.approx([0.2, 0.5])


@pytest.mark.parametrize("beam_width", [1, 10, None])
def test_q_is_frozen_across_region_returns_then_all_used_regions_update_once(beam_width):
    state = room_task(["L1", "L4", "L7"], ["L4", "L7", "L1"])
    env, agent = make_env(state, item_cost=0.2), LocationAgent(MAP, alpha=0.25, item_cost=0.2, beam_width=beam_width)
    agent.q[:] = [100, 50, 0]
    before = agent.q.copy()
    run_trial(agent, env)
    assert all(selection["q"] == before.tolist() for selection in agent.selections)
    report = agent.finish_trial(learn=True)
    real_returns = {
        region: sum(
            record.reward
            for call in agent.region_calls
            if call["region"] == region
            for record in env.history[call["start_step"] : call["end_step"]]
        )
        for region in agent.PROGRAMS
    }
    expected = before + 0.25 * (np.array(list(real_returns.values())) - before)
    np.testing.assert_allclose(agent.q, expected)
    assert report["programs"] == list(agent.PROGRAMS)
    assert report["returns"] == pytest.approx(real_returns)
    assert report["return"] == pytest.approx(env.total_reward)
    assert report["updated"] and report["completed"]
    again = agent.finish_trial(learn=True)
    assert again is report
    np.testing.assert_array_equal(agent.q, expected)


def test_unused_region_values_are_unchanged_and_reset_keeps_learning_and_rng():
    state = room_task(["L1", "L2", "L3"], ["L1", "L2", "L3"])
    env, agent = make_env(state), LocationAgent(MAP, alpha=0.5)
    agent.q[:] = [1, 2, 3]
    run_trial(agent, env)
    report = agent.finish_trial(learn=True)
    assert report["programs"] == ["R1"]
    np.testing.assert_allclose(agent.q, [1 + 0.5 * (env.total_reward - 1), 2, 3])
    navigator, rng, q = agent.representation.mdp, agent.rng, agent.q.copy()
    random_state = deepcopy(rng.bit_generator.state)
    agent.reset(env.problem)
    assert agent.representation.mdp is navigator and agent.rng is rng and agent.rng.bit_generator.state == random_state
    np.testing.assert_array_equal(agent.q, q)
    assert agent.region is agent.room is agent.program is agent.target is agent.interaction is agent.phase is None
    assert agent.learning is None and agent.decisions == agent.selections == agent.region_calls == []


def test_interrupted_trial_and_evaluation_do_not_learn():
    env, agent = make_env(), LocationAgent(MAP, alpha=1)
    agent.observe(env.step(act(agent, env))[3]["record"])
    assert agent.finish_trial(learn=True) is None
    np.testing.assert_array_equal(agent.q, [0, 0, 0])
    run_trial(agent, env)
    report = agent.finish_trial(learn=False)
    assert not report["updated"]
    np.testing.assert_array_equal(agent.q, [0, 0, 0])
    agent.finish_trial(learn=True)
    np.testing.assert_array_equal(agent.q, [0, 0, 0])


def test_program_probabilities_keep_frozen_values_until_settlement():
    env, agent = make_env(), LocationAgent(MAP, alpha=0.5, beta=2)
    action = act(agent, env)
    agent.q[:] = [100, -100, -100]
    np.testing.assert_allclose(agent.program_probabilities(), [1 / 3] * 3)
    agent.q[:] = 0
    agent.observe(env.step(action)[3]["record"])
    run_trial(agent, env)
    agent.finish_trial(learn=True)
    weights = np.exp(2 * (agent.q - agent.q.max()))
    np.testing.assert_allclose(agent.program_probabilities(), weights / weights.sum())


def test_observe_rejects_duplicate_feedback_and_reset_starts_a_new_trial():
    env, agent = make_env(), LocationAgent(MAP, alpha=0.5)
    record = env.step(act(agent, env))[3]["record"]
    agent.observe(record)
    with pytest.raises(ValueError, match="反馈"):
        agent.observe(record)
    env.reset(env.problem)
    agent.reset(env.problem)
    assert agent.records == agent.action_schemas == agent.region_calls == []
    assert agent.ground_action is None
    with pytest.raises(ValueError, match="反馈"):
        agent.observe(record)
    assert agent.finish_trial(learn=True) is None
    for _ in range(2):
        before = agent.q.copy()
        run_trial(agent, env)
        report = agent.finish_trial(learn=True)
        for index, region in enumerate(agent.PROGRAMS):
            expected = before[index]
            if region in report["returns"]:
                expected += 0.5 * (report["returns"][region] - expected)
            assert agent.q[index] == pytest.approx(expected)
        env.reset(env.problem)
        agent.reset(env.problem)


def test_seed_reproduces_region_selection_targets_and_physical_actions():
    first, second = LocationAgent(MAP, seed=8), LocationAgent(MAP, seed=8)
    first_env, second_env = make_env(), make_env()
    run_trial(first, first_env)
    run_trial(second, second_env)
    assert first.selections == second.selections and first.decisions == second.decisions
    assert [record.action for record in first_env.history] == [record.action for record in second_env.history]

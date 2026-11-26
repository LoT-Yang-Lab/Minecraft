"""从静态执行记录逐步重放真实环境，核对物理反馈、逻辑状态、绑定动作和区域归属。"""

import json
from pathlib import Path

import pytest

from cognitivemap.agents import BasicAgent, LocationAgent, ObjectAgent
from cognitivemap.environment import Action, DeliveryEnv, Problem, RoomMap
from script.world_executions.recording import decode_state, record_trial


def example():
    maps = Path(__file__).resolve().parents[2] / "data/maps/rooms_pddl_001"
    world = RoomMap(json.loads((maps / "grid_layout.json").read_text()))
    return world, Problem.from_file(maps / "problem.json")


@pytest.mark.parametrize("agent_type", [BasicAgent, ObjectAgent, LocationAgent])
def test_trace_replays_and_preserves_grounded_program_inputs(agent_type):
    world, problem = example()
    agent = agent_type(world)
    env = DeliveryEnv(world)
    trace = record_trial(env, agent, problem, world_id=0, condition="test", max_steps=1000)
    # JSON 往返可捕捉 numpy 标量等无法落盘的字段。
    trace = json.loads(json.dumps(trace, allow_nan=False))
    assert trace["completed"] and trace["stop_reason"] == "goal"
    assert len(trace["states"]) == 1 + trace["n_steps"] == 1 + len(trace["steps"])
    assert len(trace["interactions"]) == 6
    assert trace["total_reward"] == pytest.approx(6 - trace["total_cost"])
    assert agent.learning["updated"] is False
    env.reset(problem)
    for t, (action, item, cost, reward, index) in enumerate(trace["steps"]):
        before = decode_state(trace["states"][t], problem)
        assert before == env.state
        binding = trace["ground_actions"][index]
        assert binding["start_step"] <= t < binding["end_step"]
        if binding["name"] == "Navigate":
            assert binding["carrying"] == [key for key, stage in before["progress"].items() if stage == 1]
            start = trace["states"][binding["start_step"]][0]
            end = trace["states"][binding["end_step"]][0]
            assert binding["args"] == [f"c{start}", f"c{end}"]
        else:
            assert binding["name"].upper() == action
            assert binding["args"] == [item, f"c{before['player_pos']}"]
            if action == "DELIVER":
                assert binding["destination"] == problem.matches[item]
        after, r, _, info = env.step(Action(action, item))
        assert decode_state(trace["states"][t + 1], problem) == after
        assert r == reward
        assert info["record"].cost == cost
    if agent_type is LocationAgent:
        assert sum(trace["region_returns"].values()) == pytest.approx(trace["total_reward"])
        assert trace["region_calls"][-1]["end_step"] == trace["n_steps"]
    if agent_type is ObjectAgent:
        assert trace["object_program"] == agent.selection["selected"]


def test_step_limit_retains_partial_navigation_and_regional_return():
    world, problem = example()
    env, agent = DeliveryEnv(world), LocationAgent(world)
    trace = record_trial(env, agent, problem, world_id=0, condition="test", max_steps=1)
    assert trace["n_steps"] == 1
    assert not trace["completed"] and trace["stop_reason"] == "step_limit"
    assert trace["ground_actions"][0]["end_step"] is None
    assert trace["region_calls"][0]["end_step"] is None
    assert sum(trace["region_returns"].values()) == pytest.approx(trace["total_reward"])
    assert agent.learning is None

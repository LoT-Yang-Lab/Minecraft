"""验证公共执行基类的导航、预测、反馈和合法展开边界。"""

import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import pytest

from cognitivemap.delivery.agents import ActionSchema, BaseAgent, BasicAgent, Domain, LocationAgent, ObjectAgent
from cognitivemap.delivery.environment import Action, DeliveryEnv, Problem, RoomMap, StepRecord


EXAMPLE = Path(__file__).resolve().parents[2] / "data/maps/rooms_pddl_001"
MAP = RoomMap(json.loads((EXAMPLE / "grid_layout.json").read_text()))
INITIAL_STATE = json.loads((EXAMPLE / "problem.json").read_text())["initial_state"]
AGENTS = (BasicAgent, ObjectAgent, LocationAgent)


class ExplicitPlanAgent(BaseAgent):
    """由测试子类明确提供基础动作列表，不引入默认取送策略。"""

    def __init__(self, action_schemas):
        """记录唯一一次展开，额外请求计划时直接暴露意外的重新规划。"""
        super().__init__(MAP)
        self.explicit_schemas = tuple(action_schemas)
        self.plan_calls = 0

    def _plan(self, state):
        """按调用者声明的顺序展开，允许列表只有导航。"""
        assert self.plan_calls == 0
        self.plan_calls += 1
        return self.explicit_schemas


def make_env(initial_state=None, **costs):
    """为测试建立独立环境与任务，避免 Agent 获得环境引用。"""
    env = DeliveryEnv(MAP, **costs)
    env.reset(Problem(INITIAL_STATE if initial_state is None else initial_state))
    return env


def test_explicit_navigation_list_never_inserts_pickup_or_delivery():
    """只给两个导航时可经过物品并继续前往下一格，不会被强制补入取送。"""
    env = make_env()
    agent = ExplicitPlanAgent([ActionSchema("Navigate", ("c40", "c19")), ActionSchema("Navigate", ("c19", "c4"))])
    agent.reset(env.problem)
    initial = deepcopy(env.state)
    for _ in range(6):
        action = agent.act(env.state)
        assert action.kind in ("UP", "DOWN", "LEFT", "RIGHT")
        _, _, _, info = env.step(action)
        agent.observe(info["record"])
    assert env.player_pos == 4 and agent.plan_calls == 1
    assert env.state["progress"] == initial["progress"]
    assert env.state["item_positions"] == initial["item_positions"]
    assert env.total_reward == pytest.approx(-0.6)
    assert [schema["name"] for schema in agent.action_schemas] == ["Navigate", "Navigate"]
    assert [schema["end_step"] for schema in agent.action_schemas] == [3, 6]


def test_domain_prediction_is_a_separate_state_without_real_environment_effects():
    """符号预测能展开完整取送，但不会移动玩家、取走物品或产生真实收益。"""
    env = make_env()
    domain = Domain(env.problem.matches)
    original = deepcopy(env.state)
    predicted = env.state
    for schema in (
        ActionSchema("Navigate", ("c40", "c19")),
        ActionSchema("Pickup", ("a", "c19")),
        ActionSchema("Navigate", ("c19", "c4")),
        ActionSchema("Deliver", ("a", "c4")),
    ):
        previous = deepcopy(predicted)
        assert domain.applicable(predicted, schema)
        successor = domain.predict(predicted, schema)
        assert predicted == previous and successor is not predicted
        assert successor["progress"] is not predicted["progress"]
        predicted = successor
        assert env.state == original and not env.history
        assert env.total_cost == env.total_reward == 0
    assert predicted["progress"]["a"] == 2 and predicted["item_positions"]["a"] == 4
    predicted["target_positions"]["goala"] = -1
    assert env.state == original and env.problem.initial_state == original


@pytest.mark.parametrize("agent_type", AGENTS)
def test_repeated_act_waits_for_feedback_without_consuming_randomness(agent_type):
    """反馈前重复取动作返回同一结果，随后仍与同种子对照走相同轨迹。"""
    env, control_env = make_env(), make_env()
    agent, control = agent_type(MAP, seed=12), agent_type(MAP, seed=12)
    agent.reset(env.problem)
    control.reset(control_env.problem)
    for _ in range(2):
        action = agent.act(env.state)
        expected = control.act(control_env.state)
        assert action == expected
        random_state = deepcopy(agent.rng.bit_generator.state)
        decisions = deepcopy(agent.decisions)
        state = deepcopy(env.state)
        for _ in range(5):
            assert agent.act(env.state) is action
        assert agent.rng.bit_generator.state == random_state == control.rng.bit_generator.state
        assert agent.decisions == decisions and env.state == state
        _, _, _, info = env.step(action)
        _, _, _, control_info = control_env.step(expected)
        agent.observe(info["record"])
        control.observe(control_info["record"])
    assert agent.records == control.records and agent.decisions == control.decisions


def test_observe_confirms_interaction_from_reported_progress():
    """模拟外部执行未改变进度的反馈，发出取件指令不能充当成功证据。"""
    initial = deepcopy(INITIAL_STATE)
    initial["player_pos"] = initial["item_positions"]["a"]
    agent = ExplicitPlanAgent([ActionSchema("Pickup", ("a", "c19"))])
    agent.reset(Problem(initial, goal={"a": 1}))
    action = agent.act(initial)
    assert action == Action("PICKUP", "a")
    unchanged = StepRecord(0, deepcopy(initial), action, deepcopy(initial), 0.1, -0.1, False)
    agent.observe(unchanged)
    assert agent.last_interaction is None and not agent.terminated
    assert agent.action_schemas[-1]["end_step"] is None
    assert agent.act(initial) == action and agent.plan_calls == 1
    successor = deepcopy(initial)
    successor["progress"]["a"] = 1
    successor["item_positions"]["a"] = None
    completed = StepRecord(1, deepcopy(initial), action, successor, 0.1, 0.9, True)
    agent.observe(completed)
    assert agent.terminated and agent.action_schemas[-1]["end_step"] == 2
    assert agent.last_interaction["step"] == 1
    assert agent.finish_trial()["return"] == pytest.approx(0.8)


def test_terminal_feedback_is_recorded_exactly_once_before_settlement():
    """最后一步送件必须先反馈才算完成，重复反馈不会再次累计收益。"""
    initial = deepcopy(INITIAL_STATE)
    for item in ("b", "c"):
        initial["progress"][item] = 2
        initial["item_positions"][item] = initial["target_positions"][f"goal{item}"]
    env = make_env(initial, item_cost=0.03)
    agent = BasicAgent(MAP, item_cost=0.03)
    agent.reset(env.problem)
    for _ in range(100):
        action = agent.act(env.state)
        _, _, terminated, info = env.step(action)
        if terminated:
            assert action == Action("DELIVER", "a")
            assert not agent.terminated and agent.finish_trial() is None
            assert len(agent.records) == len(env.history) - 1
            assert agent.action_schemas[-1]["end_step"] is None
            break
        agent.observe(info["record"])
    else:
        pytest.fail("未收到终局送件反馈")
    agent.observe(info["record"])
    assert agent.terminated and agent.records == env.history
    assert agent.action_schemas[-1]["end_step"] == len(env.history)
    report = agent.finish_trial()
    assert report["return"] == pytest.approx(env.total_reward)
    records = deepcopy(agent.records)
    with pytest.raises(ValueError, match="反馈"):
        agent.observe(info["record"])
    assert agent.records == records and agent.finish_trial() is report
    info["record"].next_state["progress"]["a"] = 0
    assert agent.records[-1].next_state["progress"]["a"] == 2


@pytest.mark.parametrize("agent_type", AGENTS)
def test_refinements_include_more_expensive_legal_candidates_without_sampling(agent_type):
    """合法展开包含远近各个候选；成本偏好和程序价值不会删去理论分支。"""
    initial = deepcopy(INITIAL_STATE)
    initial["item_positions"] = {"a": 19, "b": 4, "c": 64}
    env = make_env(initial)
    agent = agent_type(MAP)
    agent.reset(env.problem)
    if hasattr(agent, "q"):
        agent.q[:] = 0
        agent.q[0] = 1000
    context = {"schema": "Batch", "item": None} if agent_type is ObjectAgent else {}
    costs = [agent.mdp.expected_steps(position)[40] for position in initial["item_positions"].values()]
    assert max(costs) > min(costs)
    state, random_state = deepcopy(env.state), deepcopy(agent.rng.bit_generator.state)
    plans = agent.refinements(env.state, context=context)
    assert {plan[-1] for plan in plans} == {
        ActionSchema("Pickup", ("a", "c19")),
        ActionSchema("Pickup", ("b", "c4")),
        ActionSchema("Pickup", ("c", "c64")),
    }
    for plan in plans:
        predicted = deepcopy(state)
        for schema in plan:
            assert agent.domain.applicable(predicted, schema)
            predicted = agent.domain.predict(predicted, schema)
    assert env.state == state and not env.history
    assert agent.rng.bit_generator.state == random_state
    assert not agent.decisions and not agent.action_schemas


@pytest.mark.parametrize("agent_type", AGENTS)
def test_all_agents_share_base_execution_without_environment_references_or_prediction(agent_type, monkeypatch):
    """三个 Agent 均由观察和真实反馈完成任务，执行期间禁止调用符号预测。"""
    env, agent = make_env(item_cost=0.03), agent_type(MAP, item_cost=0.03, seed=3)
    assert isinstance(agent, BaseAgent)
    agent.reset(env.problem)
    predict = Mock(side_effect=AssertionError("真实执行不可调用预测模型"))
    monkeypatch.setattr(agent.domain, "predict", predict)
    for _ in range(300):
        if env.terminated:
            break
        previous = deepcopy(env.state)
        history_size, cost, reward = len(env.history), env.total_cost, env.total_reward
        action = agent.act(env.state)
        assert env.state == previous and len(env.history) == history_size
        assert (env.total_cost, env.total_reward) == (cost, reward)
        _, _, _, info = env.step(action)
        agent.observe(info["record"])
        assert not any(isinstance(value, DeliveryEnv) for value in vars(agent).values())
        assert not any(hasattr(agent, name) for name in ("env", "environment", "_env"))
    else:
        pytest.fail("Agent 未在 300 个物理步内完成任务")
    predict.assert_not_called()
    assert env.progress == (2, 2, 2) and agent.terminated
    assert agent.records == env.history
    assert agent.finish_trial(learn=False)["return"] == pytest.approx(env.total_reward)

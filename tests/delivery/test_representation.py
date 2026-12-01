"""验证独立知识表征、Agent 组合关系及导航、预测、反馈的执行边界。"""

import json
import re
from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock

import pytest

from cognitivemap.agents import (
    ActionSchema,
    BaseAgent,
    BasicAgent,
    Domain,
    GroundAction,
    LocationAgent,
    ObjectAgent,
    Representation,
    SpatialMDP,
)
from cognitivemap.environment import DEFAULT_MAP_PATH, Action, DeliveryEnv, Problem, RoomMap, StepRecord


MAP = RoomMap(json.loads(DEFAULT_MAP_PATH.read_text()))
INITIAL_STATE = json.loads(DEFAULT_MAP_PATH.with_name("problem.json").read_text())["initial_state"]
START = INITIAL_STATE["player_pos"]
PICKUP_A = INITIAL_STATE["item_positions"]["a"]
TARGET_A = INITIAL_STATE["target_positions"]["goala"]
TARGET_B = INITIAL_STATE["target_positions"]["goalb"]
TARGET_C = INITIAL_STATE["target_positions"]["goalc"]
DOMAIN = Domain({"a": "goala", "b": "goalb", "c": "goalc"}, MAP)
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


def test_facts_expose_static_topology_pairings_and_mutually_exclusive_item_progress():
    """事实是盘面的只读符号视图；背包无地图位置，房间归属具有区域闭包。"""
    initial = deepcopy(INITIAL_STATE)
    initial["progress"].update(b=1, c=2)
    initial["item_positions"].update(b=None, c=TARGET_C)
    original = deepcopy(initial)

    facts = DOMAIN.facts(initial)

    assert isinstance(facts, frozenset)
    expected_locations = {
        ("At", "agent", f"c{START}"),
        ("At", "a", f"c{PICKUP_A}"),
        ("At", "c", f"c{TARGET_C}"),
        ("At", "goala", f"c{TARGET_A}"),
        ("At", "goalb", f"c{TARGET_B}"),
        ("At", "goalc", f"c{TARGET_C}"),
    }
    assert {fact for fact in facts if fact[0] == "At"} == expected_locations
    assert {fact for fact in facts if fact[0] == "Matched"} == {
        ("Matched", "a", "goala"),
        ("Matched", "b", "goalb"),
        ("Matched", "c", "goalc"),
    }
    expected_membership = {("In", f"c{cell}", room) for cell, room in MAP.cell_rooms.items()}
    expected_membership.update(("In", room, region) for room, region in MAP.room_regions.items())
    expected_membership.update(
        ("In", f"c{cell}", MAP.room_regions[room]) for cell, room in MAP.cell_rooms.items() if room in MAP.room_regions
    )
    assert {fact for fact in facts if fact[0] == "In"} == expected_membership
    assert {fact for fact in facts if fact[0] in ("Uncollected", "Carrying", "Delivered")} == {
        ("Uncollected", "a"),
        ("Carrying", "b"),
        ("Delivered", "c"),
    }
    assert initial == original
    initial["player_pos"] = PICKUP_A
    assert ("At", "agent", f"c{START}") in facts and ("At", "agent", f"c{PICKUP_A}") not in facts
    assert ("At", "agent", f"c{PICKUP_A}") in DOMAIN.facts(initial)


def test_reference_pddl_initial_facts_match_the_map_and_problem():
    pddl = DEFAULT_MAP_PATH.with_name("problem.pddl").read_text()
    initial = pddl.split("(:init", 1)[1].split("(:goal", 1)[0]
    facts = {tuple(atom.split()) for atom in re.findall(r"\(([^()]+)\)", initial)}
    problem = Problem.from_file(DEFAULT_MAP_PATH.with_name("problem.json"))
    domain = Domain(problem.matches, MAP)
    domain_pddl = DEFAULT_MAP_PATH.with_name("domain.pddl").read_text()
    assert set(re.findall(r"\(:action\s+(\w+)", domain_pddl)) == set(domain.schemas)
    assert facts == domain.facts(problem.initial_state)


def test_action_schema_binds_parameters_and_additional_known_constants():
    """Schema 保存含变量的规则，GroundAction 的参数、条件和效果全部绑定为常量。"""
    schema = ActionSchema(
        name="Deliver",
        parameters=("?item", "?cell"),
        preconditions=frozenset({("Carrying", "?item"), ("Matched", "?item", "?destination")}),
        add_effects=frozenset({("Delivered", "?item"), ("At", "?item", "?cell")}),
        delete_effects=frozenset({("Carrying", "?item")}),
    )

    action = schema.ground("a", f"c{TARGET_A}", destination="goala")

    assert isinstance(action, GroundAction) and not isinstance(action, ActionSchema)
    assert action.name == "Deliver" and action.args == ("a", f"c{TARGET_A}")
    assert action.preconditions == frozenset({("Carrying", "a"), ("Matched", "a", "goala")})
    assert action.add_effects == frozenset({("Delivered", "a"), ("At", "a", f"c{TARGET_A}")})
    assert action.delete_effects == frozenset({("Carrying", "a")})
    assert ("Carrying", "?item") in schema.preconditions
    assert str(action) == f"Deliver(a,c{TARGET_A})"


def test_domain_binds_all_basic_actions_without_free_variables_and_deliver_checks_matching_destination():
    """Deliver 的隐藏目的地由当前配对确定，且仍显式检验目的地位置。"""
    domain = Domain({"a": "goalb", "b": "goala", "c": "goalc"}, MAP)
    initial = deepcopy(INITIAL_STATE)
    initial["player_pos"] = TARGET_A
    initial["progress"]["b"], initial["item_positions"]["b"] = 1, None
    actions = [domain.ground("Navigate", f"c{TARGET_A}", f"c{PICKUP_A}"), *domain.candidate_interactions(initial)]
    assert set(domain.schemas) == {"Navigate", "Pickup", "Deliver"}
    for action in actions:
        assert isinstance(domain.schemas[action.name], ActionSchema)
        assert all(
            not atom.startswith("?")
            for fact in action.preconditions | action.add_effects | action.delete_effects
            for atom in fact
        )
    delivery = domain.ground("Deliver", "b", f"c{TARGET_A}")
    assert {("Matched", "b", "goala"), ("At", "goala", f"c{TARGET_A}")} <= delivery.preconditions
    assert domain.is_applicable(initial, delivery)
    assert not domain.is_applicable(initial, domain.ground("Deliver", "b", "c43"))
    initial["target_positions"]["goala"] = 79
    assert not domain.is_applicable(initial, delivery)


def test_schema_rules_are_the_single_source_for_applicability_and_state_effects(monkeypatch):
    """更换同一 Schema 的条件和效果，即可同时改变判断和符号后继，无动作名分支副本。"""
    domain = Domain(DOMAIN.matches, MAP)
    domain.schemas["Navigate"] = replace(
        domain.schemas["Navigate"],
        preconditions=domain.schemas["Navigate"].preconditions | {("Carrying", "a")},
        add_effects=frozenset({("At", "agent", f"c{TARGET_A}")}),
    )
    action = domain.ground("Navigate", f"c{START}", f"c{PICKUP_A}")
    state = deepcopy(INITIAL_STATE)
    assert not domain.is_applicable(state, action)
    state["progress"]["a"], state["item_positions"]["a"] = 1, None
    assert domain.is_applicable(state, action)
    original = deepcopy(state)
    monkeypatch.setattr(domain, "is_applicable", Mock(side_effect=AssertionError("不重复检查前提")))

    successor = domain.result(state, action)

    assert successor["player_pos"] == TARGET_A and action.args == (f"c{START}", f"c{PICKUP_A}")
    assert domain.facts(successor) == (domain.facts(state) - action.delete_effects) | action.add_effects
    assert state == original and successor is not state


def test_zero_distance_navigate_preserves_the_fact_shared_by_delete_and_add():
    """先删除再添加与 Result 公式一致；零距离导航不移除玩家位置事实。"""
    state = deepcopy(INITIAL_STATE)
    action = DOMAIN.ground("Navigate", f"c{START}", f"c{START}")
    assert ("At", "agent", f"c{START}") in action.delete_effects & action.add_effects
    assert DOMAIN.is_applicable(state, action)

    successor = DOMAIN.result(state, action)

    assert successor == state and successor is not state
    assert ("At", "agent", f"c{START}") in DOMAIN.facts(successor)


def test_representation_initializes_spatial_knowledge_without_binding_a_problem():
    """表征可独立创建空间模型；任务知识在显式绑定后才出现。"""
    representation = Representation(MAP, gamma=0.8, arrival_reward=2)
    assert representation.problem is representation.domain is None
    assert isinstance(representation.mdp, SpatialMDP)
    assert representation.mdp.map is MAP
    assert representation.mdp.gamma == 0.8 and representation.mdp.arrival_reward == 2
    assert not any(
        hasattr(representation, name)
        for name in (
            "act",
            "observe",
            "reset",
            "finish_trial",
            "refinements",
            "rng",
            "q",
            "learning",
            "records",
            "decisions",
            "action_schemas",
            "ground_action",
            "program",
            "target",
            "phase",
            "env",
            "environment",
            "_env",
        )
    )


def test_agents_share_base_execution_but_keep_separate_knowledge_randomness_and_runtime():
    """继承共享执行能力；每个实例仍独立持有表征、随机流及本局状态。"""
    agents = [agent_type(MAP) for agent_type in AGENTS] + [BasicAgent(MAP), BaseAgent(MAP)]
    problem = Problem(INITIAL_STATE)
    for agent in agents:
        assert isinstance(agent, BaseAgent)
        assert isinstance(agent.representation, Representation)
        assert not any(hasattr(agent, name) for name in ("problem", "domain", "mdp"))
        agent.reset(problem)
        assert agent.representation.problem is problem
    assert len({id(agent.representation) for agent in agents}) == len(agents)
    assert len({id(agent.representation.domain) for agent in agents}) == len(agents)
    assert len({id(agent.representation.mdp) for agent in agents}) == len(agents)
    assert len({id(agent.representation.mdp.sr_matrix) for agent in agents}) == len(agents)
    assert len({id(agent.rng) for agent in agents}) == len(agents)
    assert all(
        len({id(getattr(agent, name)) for agent in agents}) == len(agents)
        for name in ("records", "action_schemas", "_plan_queue")
    )
    other_random_states = [deepcopy(agent.rng.bit_generator.state) for agent in agents[1:]]
    env = make_env()
    agents[0].observe(env.step(agents[0].act(env.state))[3]["record"])
    assert agents[0].records and agents[0].decisions and agents[0].ground_action is not None
    for agent, random_state in zip(agents[1:], other_random_states):
        assert not agent.records and not agent.action_schemas and not agent._plan_queue
        if isinstance(agent, BasicAgent):
            assert not agent.decisions
        else:
            assert not hasattr(agent, "decisions")
        assert agent.ground_action is agent._pending_action is None
        assert agent.rng.bit_generator.state == random_state


def test_base_agent_requires_an_explicit_plan_and_never_invents_a_target():
    """基类只执行基础符号动作，不提供取送程序、目标比较或默认展开。"""
    agent = BaseAgent(MAP)
    problem = Problem(INITIAL_STATE)
    agent.reset(problem)
    assert not any(
        hasattr(agent, name)
        for name in ("work_targets", "choose_target", "program", "target", "interaction", "decisions")
    )

    with pytest.raises(NotImplementedError):
        agent.act(problem.initial_state)

    assert not agent.records and not agent.action_schemas
    assert agent.ground_action is agent._pending_action is None
    assert not any(hasattr(agent, name) for name in ("program", "target", "interaction", "decisions"))


def test_set_problem_rebinds_task_knowledge_and_preserves_spatial_matrices_and_caches():
    """更换配对、目标和初态只更新符号任务，不重算已知空间结构。"""
    representation = Representation(MAP)
    first = Problem(INITIAL_STATE)
    representation.set_problem(first)
    domain, mdp = representation.domain, representation.mdp
    transition, sr = mdp.reference_matrices()
    regional_transition, regional_sr = mdp.reference_matrices("R1")
    expected_steps = mdp.expected_steps(13, region="R1")
    initial = deepcopy(INITIAL_STATE)
    initial["player_pos"] = initial["target_positions"]["goalb"] = 79
    initial["progress"]["a"], initial["item_positions"]["a"] = 1, None
    second = Problem(initial, goal={"a": 1}, matches={"a": "goalb", "b": "goala", "c": "goalc"})
    first_data, second_data = first.to_dict(), second.to_dict()

    representation.set_problem(second)

    assert representation.problem is second
    assert representation.domain is not domain and representation.domain.matches == second.matches
    assert domain.matches == first.matches
    assert not domain.is_goal(first.initial_state, first.goal)
    assert representation.domain.is_goal(second.initial_state, second.goal)
    delivery = representation.domain.ground("Deliver", "a", "c79")
    assert delivery in representation.domain.candidate_interactions(second.initial_state)
    assert representation.domain.is_applicable(second.initial_state, delivery)
    assert representation.mdp is mdp and mdp.transition_matrix is transition and mdp.sr_matrix is sr
    assert mdp.reference_matrices("R1")[0] is regional_transition
    assert mdp.reference_matrices("R1")[1] is regional_sr
    assert mdp.expected_steps(13, region="R1") is expected_steps
    assert first.to_dict() == first_data and second.to_dict() == second_data


def test_domain_interactions_bind_only_basic_actions_with_current_pairings():
    """候选保留远处取送实例，排除已送物品，不携带任何高层程序名称。"""
    initial = deepcopy(INITIAL_STATE)
    initial["progress"].update(b=1, c=2)
    initial["item_positions"].update(b=None, c=TARGET_C)
    domain = Domain({"a": "goalb", "b": "goala", "c": "goalc"})
    original = deepcopy(initial)

    interactions = domain.candidate_interactions(initial)

    assert interactions == [domain.ground("Pickup", "a", f"c{PICKUP_A}"), domain.ground("Deliver", "b", f"c{TARGET_A}")]
    assert all(isinstance(schema, GroundAction) and schema.name in ("Pickup", "Deliver") for schema in interactions)
    assert not any(domain.is_applicable(initial, schema) for schema in interactions)
    assert initial == original
    initial["player_pos"] = TARGET_A
    assert domain.candidate_interactions(initial) == interactions
    assert domain.is_applicable(initial, interactions[1])


@pytest.mark.parametrize("agent_type", AGENTS)
def test_reset_binds_a_new_problem_without_replacing_agent_representation(agent_type):
    """重开任务保留参数、空间知识与随机流，并以新初态及目标判断终止。"""
    env, agent = make_env(), agent_type(MAP)
    agent.reset(env.problem)
    if hasattr(agent, "q"):
        agent.q[:] = [0.25 * (index + 1) for index in range(len(agent.q))]
    agent.observe(env.step(agent.act(env.state))[3]["record"])
    representation, mdp = agent.representation, agent.representation.mdp
    sr, random_state = mdp.sr_matrix, deepcopy(agent.rng.bit_generator.state)
    q = agent.q.copy() if hasattr(agent, "q") else None
    initial = deepcopy(INITIAL_STATE)
    initial["progress"]["a"], initial["item_positions"]["a"] = 1, None
    problem = Problem(initial, goal={"a": 1}, matches={"a": "goalb", "b": "goala", "c": "goalc"})

    agent.reset(problem)

    assert agent.representation is representation and representation.mdp is mdp
    assert mdp.sr_matrix is sr and agent.rng.bit_generator.state == random_state
    if q is not None:
        assert (agent.q == q).all()
    assert representation.problem is problem and representation.domain.matches == problem.matches
    assert agent.terminated and agent.records == agent.decisions == agent.action_schemas == []


def test_explicit_navigation_list_never_inserts_pickup_or_delivery():
    """只给两个导航时可经过物品并继续前往下一格，不会被强制补入取送。"""
    env = make_env()
    agent = ExplicitPlanAgent(
        [
            DOMAIN.ground("Navigate", f"c{START}", f"c{PICKUP_A}"),
            DOMAIN.ground("Navigate", f"c{PICKUP_A}", f"c{TARGET_A}"),
        ]
    )
    agent.reset(env.problem)
    initial = deepcopy(env.state)
    for _ in range(6):
        action = agent.act(env.state)
        assert action.kind in ("UP", "DOWN", "LEFT", "RIGHT")
        _, _, _, info = env.step(action)
        agent.observe(info["record"])
    assert env.player_pos == TARGET_A and agent.plan_calls == 1
    assert env.state["progress"] == initial["progress"]
    assert env.state["item_positions"] == initial["item_positions"]
    assert env.total_reward == pytest.approx(-0.6)
    assert [schema["name"] for schema in agent.action_schemas] == ["Navigate", "Navigate"]
    assert [schema["end_step"] for schema in agent.action_schemas] == [3, 6]
    assert not any(hasattr(agent, name) for name in ("program", "target", "interaction", "decisions"))


def test_domain_prediction_is_a_separate_state_without_real_environment_effects():
    """符号预测能展开完整取送，但不会移动玩家、取走物品或产生真实收益。"""
    env = make_env()
    domain = Domain(env.problem.matches)
    original = deepcopy(env.state)
    predicted = env.state
    for schema in (
        DOMAIN.ground("Navigate", f"c{START}", f"c{PICKUP_A}"),
        DOMAIN.ground("Pickup", "a", f"c{PICKUP_A}"),
        DOMAIN.ground("Navigate", f"c{PICKUP_A}", f"c{TARGET_A}"),
        DOMAIN.ground("Deliver", "a", f"c{TARGET_A}"),
    ):
        previous = deepcopy(predicted)
        assert domain.is_applicable(predicted, schema)
        successor = domain.result(predicted, schema)
        assert predicted == previous and successor is not predicted
        assert successor["progress"] is not predicted["progress"]
        predicted = successor
        assert env.state == original and not env.history
        assert env.total_cost == env.total_reward == 0
    assert predicted["progress"]["a"] == 2 and predicted["item_positions"]["a"] == TARGET_A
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
    agent = ExplicitPlanAgent([DOMAIN.ground("Pickup", "a", f"c{PICKUP_A}")])
    agent.reset(Problem(initial, goal={"a": 1}))
    action = agent.act(initial)
    assert action == Action("PICKUP", "a")
    assert [schema["name"] for schema in agent.action_schemas] == ["Pickup"]
    assert not any(hasattr(agent, name) for name in ("program", "target", "interaction", "decisions"))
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
    initial["item_positions"] = {"a": PICKUP_A, "b": TARGET_A, "c": 43}
    env = make_env(initial)
    agent = agent_type(MAP)
    agent.reset(env.problem)
    if hasattr(agent, "q"):
        agent.q[:] = 0
        agent.q[0] = 1000
    context = {"schema": "Batch", "item": None} if agent_type is ObjectAgent else {}
    costs = [
        agent.representation.mdp.expected_steps(position)[START] for position in initial["item_positions"].values()
    ]
    assert max(costs) > min(costs)
    state, random_state = deepcopy(env.state), deepcopy(agent.rng.bit_generator.state)
    plans = agent.refinements(env.state, context=context)
    assert {plan[-1] for plan in plans} == {
        DOMAIN.ground("Pickup", "a", f"c{PICKUP_A}"),
        DOMAIN.ground("Pickup", "b", f"c{TARGET_A}"),
        DOMAIN.ground("Pickup", "c", "c43"),
    }
    for plan in plans:
        predicted = deepcopy(state)
        for schema in plan:
            assert agent.representation.domain.is_applicable(predicted, schema)
            predicted = agent.representation.domain.result(predicted, schema)
    assert env.state == state and not env.history
    assert agent.rng.bit_generator.state == random_state
    assert not agent.decisions and not agent.action_schemas


@pytest.mark.parametrize("agent_type", AGENTS)
def test_all_agents_execute_from_observations_without_predicting_another_physical_state(agent_type, monkeypatch):
    """Basic 在抽象图上搜索；三种 Agent 都只能依据真实反馈推进物理盘面。"""
    env, agent = make_env(item_cost=0.03), agent_type(MAP, item_cost=0.03, seed=3)
    agent.reset(env.problem)
    predict = Mock(side_effect=AssertionError("抽象规划和物理执行不能另行推演盘面"))
    monkeypatch.setattr(agent.representation.domain, "result", predict)
    for _ in range(300):
        if env.terminated:
            break
        previous = deepcopy(env.state)
        history_size, cost, reward = len(env.history), env.total_cost, env.total_reward
        prediction_calls = predict.call_count
        replanning = agent.ground_action is None and not agent._plan_queue
        action = agent.act(env.state)
        if not replanning:
            assert predict.call_count == prediction_calls
        prediction_calls = predict.call_count
        assert env.state == previous and len(env.history) == history_size
        assert (env.total_cost, env.total_reward) == (cost, reward)
        assert agent.act(env.state) is action
        assert predict.call_count == prediction_calls
        _, _, _, info = env.step(action)
        agent.observe(info["record"])
        assert predict.call_count == prediction_calls
        assert not any(isinstance(value, DeliveryEnv) for value in vars(agent).values())
        assert not any(hasattr(agent, name) for name in ("env", "environment", "_env"))
        assert not any(
            isinstance(value, (DeliveryEnv, StepRecord))
            for component in (agent.representation, agent.representation.domain, agent.representation.mdp)
            for value in vars(component).values()
        )
        assert not any(
            hasattr(agent.representation, name)
            for name in ("records", "decisions", "q", "learning", "program", "target", "phase", "_last_state")
        )
    else:
        pytest.fail("Agent 未在 300 个物理步内完成任务")
    predict.assert_not_called()
    assert env.progress == (2, 2, 2) and agent.terminated
    assert agent.records == env.history
    assert agent.finish_trial(learn=False)["return"] == pytest.approx(env.total_reward)

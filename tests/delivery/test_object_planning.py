"""独立验证 Object 两种取送认知图、SR 成本与按层规划的执行边界。"""

import json
from copy import deepcopy
from itertools import permutations
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from cognitivemap.agents import ObjectAgent
from cognitivemap.environment import DeliveryEnv, Problem, RoomMap

EXAMPLE = Path(__file__).resolve().parents[2] / "data/maps/rooms_pddl_001"
MAP = RoomMap(json.loads((EXAMPLE / "grid_layout.json").read_text()))
INITIAL_STATE = json.loads((EXAMPLE / "problem.json").read_text())["initial_state"]
ITEMS = ("a", "b", "c")


def orders(schema):
    """按程序语法直接枚举六条 Package 或三十六条 Batch 完整顺序。"""
    for collect in permutations(ITEMS):
        if schema == "Package":
            yield [(program, item) for item in collect for program in ("CollectItem", "DeliverItem")]
        else:
            for deliver in permutations(ITEMS):
                yield [("CollectItem", item) for item in collect] + [("DeliverItem", item) for item in deliver]


def independently_enumerate(agent, problem, schema):
    """只用物品事件规则和 SR 步数推导节点、边和计划成本，不调用建图函数。"""
    initial = problem.initial_state
    start = (0, 0, 0), initial["player_pos"]
    nodes, edges, costs = {start}, {}, []
    for order in orders(schema):
        progress, position, total = [0, 0, 0], initial["player_pos"], 0.0
        for program, item in order:
            index = ITEMS.index(item)
            source = tuple(progress), position
            load = progress.count(1)
            pickup = program == "CollectItem"
            target = initial["item_positions"][item] if pickup else initial["target_positions"][problem.matches[item]]
            navigation = agent.representation.mdp.expected_steps(target)[position]
            cost = (agent.step_cost + agent.item_cost * load) * (navigation + 1)
            progress[index] += 1
            position = target
            successor = tuple(progress), position
            nodes.add(successor)
            edges[source, program, item, successor] = float(cost)
            total += cost
        costs.append(total)
    return nodes, edges, costs


def run(agent, env):
    """由环境推进真实动作并提供反馈；保留测试对 Agent 副作用的独立检查。"""
    for _ in range(500):
        if env.terminated:
            return
        state = deepcopy(env.state)
        action = agent.act(env.state)
        assert env.state == state
        _, _, _, info = env.step(action)
        agent.observe(info["record"])
    pytest.fail("Object 未在 500 个物理步内完成")


@pytest.mark.parametrize(
    "schema,builder,node_count,edge_count,path_count,depth",
    [
        ("Package", "build_package_cognitive_map", 25, 27, 6, 6),
        ("Batch", "build_batch_cognitive_map", 25, 36, 36, 6),
    ],
)
def test_schema_graph_and_unpruned_plan_match_independent_complete_order_enumeration(
    schema, builder, node_count, edge_count, path_count, depth
):
    agent = ObjectAgent(MAP, step_cost=0.2, item_cost=0.3, beam_width=None)
    problem = Problem(INITIAL_STATE)
    agent.reset(problem)
    graph = getattr(agent, builder)(problem.initial_state)
    nodes, expected, costs = independently_enumerate(agent, problem, schema)
    actual = {
        (source, program, item, target): cost
        for source, edges in graph.items()
        for program, item, target, cost in edges
    }
    assert set(graph) == nodes and len(graph) == node_count
    assert set(actual) == set(expected) and len(actual) == edge_count
    assert len(costs) == path_count
    for key, value in expected.items():
        assert actual[key] == pytest.approx(value)
    start = (0, 0, 0), INITIAL_STATE["player_pos"]
    goals = {node for node in graph if node[0] == (2, 2, 2)}
    before = deepcopy(graph)
    result = agent.search(graph, start, goals, beam_width=None)
    assert len(result["path"]) == depth
    assert result["cost"] == pytest.approx(min(costs))
    assert result["cost"] == pytest.approx(sum(edge[3] for edge in result["path"]))
    assert graph == before and all(not graph[node] for node in goals)
    if schema == "Package":
        assert len({node[0] for node in graph}) == 20
        assert (
            len({(source[0], edge[0], edge[1], edge[2][0]) for source, edges in graph.items() for edge in edges}) == 24
        )
        for (progress, _), edges in graph.items():
            assert progress.count(1) <= 1
            if 1 in progress:
                assert len(edges) == 1
                assert edges[0][0:2] == ("DeliverItem", ITEMS[progress.index(1)])
            else:
                assert all(edge[0] == "CollectItem" and progress[ITEMS.index(edge[1])] == 0 for edge in edges)
    else:
        for (progress, _), edges in graph.items():
            assert all(edge[0] == ("CollectItem" if 0 in progress else "DeliverItem") for edge in edges)


@pytest.mark.parametrize("builder", ["build_package_cognitive_map", "build_batch_cognitive_map"])
def test_schema_builders_do_not_select_program_learn_or_change_runtime(builder, monkeypatch):
    env = DeliveryEnv(MAP)
    problem = Problem(INITIAL_STATE)
    env.reset(problem)
    agent = ObjectAgent(MAP, seed=9, item_cost=0.03)
    agent.reset(problem)
    agent.q[:] = [2.0, -1.0]
    forbidden = Mock(side_effect=AssertionError("建图不能选择程序或执行搜索"))
    monkeypatch.setattr(agent, "program_probabilities", forbidden)
    monkeypatch.setattr(agent, "search", forbidden)
    before = deepcopy((env.state, problem.to_dict(), agent.rng.bit_generator.state, agent.q.tolist()))
    first = getattr(agent, builder)(env.state)
    second = getattr(agent, builder)(env.state)
    assert first == second
    assert (env.state, problem.to_dict(), agent.rng.bit_generator.state, agent.q.tolist()) == before
    assert not env.history and not agent.records and not agent.decisions and not agent.action_schemas
    assert agent.schema is agent.selection is agent.item is agent.planning is None
    forbidden.assert_not_called()


def test_package_initial_carried_items_are_delivered_before_starting_another_pair():
    state = deepcopy(INITIAL_STATE)
    state["progress"].update(a=1, b=1)
    state["item_positions"].update(a=None, b=None)
    problem = Problem(state)
    agent = ObjectAgent(MAP, step_cost=0.2, item_cost=0.3, beam_width=None)
    agent.reset(problem)
    graph = agent.build_package_cognitive_map(state)
    for (progress, position), edges in graph.items():
        carried = [ITEMS[index] for index, stage in enumerate(progress) if stage == 1]
        if carried:
            assert {edge[1] for edge in edges} == set(carried)
            assert all(edge[0] == "DeliverItem" for edge in edges)
            for _, item, target, cost in edges:
                target_position = state["target_positions"][problem.matches[item]]
                navigation = agent.representation.mdp.expected_steps(target_position)[position]
                assert target[1] == target_position
                assert cost == pytest.approx((0.2 + 0.3 * len(carried)) * (navigation + 1))
        else:
            assert all(edge[0] == "CollectItem" and edge[1] == "c" for edge in edges)
    env = DeliveryEnv(MAP, step_cost=0.2, item_cost=0.3)
    env.reset(problem)
    agent.q[:] = [1000, -1000]
    run(agent, env)
    events = [record.action for record in env.history if record.action.kind in ("PICKUP", "DELIVER")]
    assert [(event.kind, event.item) for event in events[:2]] in [
        [("DELIVER", "a"), ("DELIVER", "b")],
        [("DELIVER", "b"), ("DELIVER", "a")],
    ]
    assert [(event.kind, event.item) for event in events[2:]] == [("PICKUP", "c"), ("DELIVER", "c")]


@pytest.mark.parametrize(
    "schema,builder", [("Package", "build_package_cognitive_map"), ("Batch", "build_batch_cognitive_map")]
)
def test_partial_goal_finishes_at_pickup_without_planning_or_charging_a_delivery(schema, builder):
    state = deepcopy(INITIAL_STATE)
    state["progress"].update(b=2, c=2)
    for item in ("b", "c"):
        state["item_positions"][item] = state["target_positions"][f"goal{item}"]
    problem = Problem(state, goal={"a": 1})
    agent = ObjectAgent(MAP, step_cost=0.2, item_cost=0.3)
    agent.reset(problem)
    graph = getattr(agent, builder)(state)
    start, target = ((0, 2, 2), state["player_pos"]), ((1, 2, 2), state["item_positions"]["a"])
    movement = agent.representation.mdp.expected_steps(target[1])[start[1]]
    assert set(graph) == {start, target} and graph[target] == []
    assert graph[start] == [("CollectItem", "a", target, pytest.approx(0.2 * (movement + 1)))]
    env = DeliveryEnv(MAP, step_cost=0.2, item_cost=0.3)
    env.reset(problem)
    agent.q[:] = [1000, -1000] if schema == "Package" else [-1000, 1000]
    run(agent, env)
    events = [record.action for record in env.history if record.action.kind in ("PICKUP", "DELIVER")]
    assert len(events) == 1 and events[0].kind == "PICKUP" and events[0].item == "a"
    assert env.progress == (1, 2, 2) and agent.schema == schema


@pytest.mark.parametrize("width,item,total", [(1, "a", 10.6), (10, "b", 0.7), (None, "b", 0.7)])
def test_package_beam_width_changes_choice_using_future_pair_costs(width, item, total, monkeypatch):
    """A 的下一次取件较近，但先 B 再 C 最后 A 的完整计划代价更低。"""
    agent = ObjectAgent(MAP, seed=2, beam_width=width)
    agent.reset(Problem(INITIAL_STATE))
    agent.q[:] = [1000, -1000]

    def expected_steps(target, region):
        assert region == "all"
        steps = np.zeros(90, dtype=float)
        pickups = INITIAL_STATE["item_positions"]
        if target in pickups.values():
            steps[INITIAL_STATE["player_pos"]] = {pickups["a"]: 0, pickups["b"]: 1, pickups["c"]: 100}[target]
            if target in (pickups["b"], pickups["c"]):
                steps[INITIAL_STATE["target_positions"]["goala"]] = 100
        return steps

    monkeypatch.setattr(agent.representation.mdp, "expected_steps", expected_steps)
    before = deepcopy(INITIAL_STATE)
    agent.act(INITIAL_STATE)
    assert INITIAL_STATE == before and agent.schema == "Package" and agent.beam_width == width
    assert agent.decisions[0]["selected"]["item"] == item
    assert agent.planning["cost"] == pytest.approx(total)
    assert len(agent.planning["path"]) == 6
    for collect, deliver in zip(agent.planning["path"][::2], agent.planning["path"][1::2]):
        assert collect[0] == "CollectItem" and deliver[0] == "DeliverItem"
        assert collect[1] == deliver[1]


@pytest.mark.parametrize("schema", ["Package", "Batch"])
def test_every_interaction_replans_without_reselecting_the_program(schema, monkeypatch):
    env = DeliveryEnv(MAP)
    problem = Problem(INITIAL_STATE)
    env.reset(problem)
    agent = ObjectAgent(MAP)
    agent.reset(problem)
    agent.q[:] = [1000, -1000] if schema == "Package" else [-1000, 1000]
    search = Mock(wraps=agent.search)
    select = Mock(wraps=agent.program_probabilities)
    monkeypatch.setattr(agent, "search", search)
    monkeypatch.setattr(agent, "program_probabilities", select)
    run(agent, env)
    assert [decision["replanned"] for decision in agent.decisions] == [True] * 6
    assert search.call_count == 6 and select.call_count == 1
    assert len(agent.decisions) == 6
    assert all(
        "search_cost" not in candidate and "cost" in candidate
        for decision in agent.decisions
        for candidate in decision["candidates"]
    )

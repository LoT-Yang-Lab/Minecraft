"""用独立事件枚举验证位置导向运行图、区域终点和共享束搜索。"""

import json
from copy import deepcopy
from itertools import permutations
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from cognitivemap.agents import LocationAgent
from cognitivemap.environment import DeliveryEnv, Problem, RoomMap


EXAMPLE = Path(__file__).resolve().parents[2] / "data/maps/rooms_pddl_001"
MAP = RoomMap(json.loads((EXAMPLE / "grid_layout.json").read_text()))
INITIAL_STATE = json.loads((EXAMPLE / "problem.json").read_text())["initial_state"]


def room_task(item_rooms=("L1", "L1", "L2"), goal_rooms=("L1", "L4", "L2")):
    """目标和物品分别放在房间不同格，保留位置对成本的影响。"""
    state = deepcopy(INITIAL_STATE)
    state["item_positions"] = {
        item: MAP.room_cells[room][index] for index, (item, room) in enumerate(zip("abc", item_rooms))
    }
    state["target_positions"] = {
        f"goal{item}": MAP.room_cells[room][8 - index] for index, (item, room) in enumerate(zip("abc", goal_rooms))
    }
    return state


def event_order_graph(problem, state, region, initial_room=None):
    """检查剩余事件的全部排列，按前提、房间承诺与区域清空截断合法前缀。

    不调用 Agent 的候选、上下文或展开函数；同时保留不同位置的同进度节点。
    """
    items = sorted(state["progress"])
    root = tuple(state["progress"][item] for item in items), state["player_pos"]
    events = [
        (program, item)
        for item in items
        for stage, program in ((0, "CollectItem"), (1, "DeliverItem"))
        if state["progress"][item] <= stage
    ]
    positions = {
        (program, item): (
            state["item_positions"][item]
            if program == "CollectItem"
            else state["target_positions"][problem.matches[item]]
        )
        for program, item in events
    }
    nodes, edges, terminals, paths = {root}, set(), set(), set()
    for order in permutations(events):
        progress, source, room = state["progress"].copy(), root, initial_room
        path, candidate_nodes, candidate_edges = [], {root}, set()
        for event in (*order, None):
            work = []
            for item in items:
                if progress[item] == 2:
                    continue
                program = "CollectItem" if progress[item] == 0 else "DeliverItem"
                target = positions[program, item]
                target_room = MAP.cell_rooms[target]
                if MAP.room_regions[target_room] == region:
                    work.append((program, item, target, target_room))
            if all(progress[item] == stage for item, stage in problem.goal.items()) or not work:
                nodes.update(candidate_nodes)
                edges.update(candidate_edges)
                terminals.add(source)
                paths.add(tuple(path))
                break
            if room is not None and not any(target_room == room for _, _, _, target_room in work):
                room = None
            allowed = [target for target in work if room is None or target[3] == room]
            selected = next((target for target in allowed if target[:2] == event), None)
            if selected is None:
                break
            program, item, position, room = selected
            progress[item] += 1
            successor = tuple(progress[item] for item in items), position
            candidate_nodes.add(successor)
            candidate_edges.add((source, program, item, successor))
            path.append((program, item))
            source = successor
    return nodes, edges, terminals, paths


@pytest.mark.parametrize("case", ["dynamic", "partial_initial", "partial_goal", "external_pickups", "no_work"])
def test_regional_graph_matches_independent_event_orders_and_source_load_costs(case, monkeypatch):
    state, goal, region = room_task(), None, "R1"
    if case == "partial_initial":
        state["progress"].update(a=1, c=2)
        state["item_positions"].update(a=None, c=state["target_positions"]["goalc"])
    elif case == "partial_goal":
        goal = {"a": 1}
    elif case == "external_pickups":
        state = room_task(("L4", "L1", "L7"), ("L1", "L4", "L1"))
    elif case == "no_work":
        region = "R3"
    problem = Problem(state, goal=goal)
    agent = LocationAgent(MAP, step_cost=0.2, item_cost=0.3)
    agent.reset(problem)
    cost = Mock(wraps=agent.representation.mdp.expected_cost)
    monkeypatch.setattr(agent.representation.mdp, "expected_cost", cost)
    graph = agent.build_cognitive_map(state, region=region)
    nodes, edges, terminals, paths = event_order_graph(problem, state, region)
    assert set(graph) == nodes and paths
    assert {
        (source, program, item, target) for source, outgoing in graph.items() for program, item, target, _ in outgoing
    } == edges
    assert {node for node, outgoing in graph.items() if not outgoing} == terminals
    actual_cost_calls = []
    for source, outgoing in graph.items():
        for _, _, target, value in outgoing:
            load = source[0].count(1)
            movement = agent.representation.mdp.expected_steps(target[1], region=region)[source[1]]
            assert value == pytest.approx((0.2 + 0.3 * load) * (movement + 1))
            assert MAP.room_regions[MAP.cell_rooms[target[1]]] == region
            actual_cost_calls.append((source[1], target[1], load))
    assert len(cost.call_args_list) == len(actual_cost_calls)
    assert sorted((call.args[0], call.args[1], call.kwargs["load"]) for call in cost.call_args_list) == sorted(
        actual_cost_calls
    )
    assert all(
        call.kwargs == dict(step_cost=0.2, item_cost=0.3, load=call.kwargs["load"], region=region, interaction_steps=1)
        for call in cost.call_args_list
    )
    if case in ("dynamic", "external_pickups"):
        assert all(node[0] != (2, 2, 2) for node in terminals)
    if case == "external_pickups":
        assert {node[0] for node in terminals} == {(0, 1, 0)}
        assert {(program, item) for _, program, item, _ in edges} == {("CollectItem", "b")}
    if case == "partial_goal":
        assert any(node[0][0] == 1 for node in terminals)
        assert all(node[0][0] < 2 for node in graph)


def test_graph_query_uses_effective_room_without_mutating_context_or_random_stream():
    state = room_task()
    state["progress"]["a"], state["item_positions"]["a"] = 1, None
    state["player_pos"] = MAP.room_cells["L1"][0]
    problem = Problem(state)
    env = DeliveryEnv(MAP)
    env.reset(problem)
    agent = LocationAgent(MAP, seed=8)
    agent.reset(problem)
    agent.region, agent.room = "R1", None
    agent.last_interaction = dict(name="Pickup", item="a", target=state["player_pos"], step=0)
    agent.region_calls.append(dict(region="R1", start_step=0, end_step=None))
    before = deepcopy(
        (
            env.state,
            problem.to_dict(),
            agent.region,
            agent.room,
            agent._previous_region,
            agent.last_interaction,
            agent._processed_interaction,
            agent.region_calls,
            agent.selections,
            agent.decisions,
            agent.records,
            agent.action_schemas,
            agent.rng.bit_generator.state,
        )
    )
    sr, q = agent.representation.mdp.sr_matrix.copy(), agent.q.copy()
    first = agent.build_cognitive_map(env.state)
    assert first == agent.build_cognitive_map(env.state, region="R1")
    expected_nodes, expected_edges, _, _ = event_order_graph(problem, state, "R1", initial_room="L1")
    assert set(first) == expected_nodes
    assert {
        (source, program, item, target) for source, outgoing in first.items() for program, item, target, _ in outgoing
    } == expected_edges
    root = (1, 0, 0), state["player_pos"]
    assert {(program, item) for program, item, _, _ in first[root]} == {("DeliverItem", "a"), ("CollectItem", "b")}
    assert (
        env.state,
        problem.to_dict(),
        agent.region,
        agent.room,
        agent._previous_region,
        agent.last_interaction,
        agent._processed_interaction,
        agent.region_calls,
        agent.selections,
        agent.decisions,
        agent.records,
        agent.action_schemas,
        agent.rng.bit_generator.state,
    ) == before
    np.testing.assert_array_equal(agent.representation.mdp.sr_matrix, sr)
    np.testing.assert_array_equal(agent.q, q)
    first[root].clear()
    assert agent.build_cognitive_map(env.state)[root]


def test_explicit_other_region_ignores_current_room_and_satisfied_goal_has_no_edges():
    state = room_task(("L1", "L4", "L7"), ("L1", "L5", "L7"))
    agent = LocationAgent(MAP)
    agent.reset(Problem(state))
    agent.region, agent.room = "R1", "L1"
    graph = agent.build_cognitive_map(state, region="R2")
    nodes, edges, terminals, _ = event_order_graph(agent.representation.problem, state, "R2")
    assert set(graph) == nodes
    assert {
        (source, program, item, target) for source, outgoing in graph.items() for program, item, target, _ in outgoing
    } == edges
    assert {node for node, outgoing in graph.items() if not outgoing} == terminals
    assert agent.region == "R1" and agent.room == "L1"
    state["progress"]["a"], state["item_positions"]["a"] = 1, None
    agent.reset(Problem(state, goal={"a": 1}))
    assert agent.build_cognitive_map(state, region="R1") == {((1, 0, 0), state["player_pos"]): []}


@pytest.mark.parametrize("beam_width,first_item,total_cost", [(1, "a", 103), (10, "b", 5), (None, "b", 5)])
def test_location_uses_shared_search_width_and_accumulated_regional_path_cost(
    beam_width, first_item, total_cost, monkeypatch
):
    """取 a 当前较便宜，但取 b 后可经交付 b 避开 a 位置的昂贵后续。"""
    state = room_task(("L1", "L1", "L2"), ("L1", "L1", "L2"))
    state["progress"]["c"] = 2
    state["item_positions"]["c"] = state["target_positions"]["goalc"]
    agent = LocationAgent(MAP, beam_width=beam_width)
    agent.reset(Problem(state))
    start, a, b, goala = (
        state["player_pos"],
        state["item_positions"]["a"],
        state["item_positions"]["b"],
        state["target_positions"]["goala"],
    )
    prices = {(start, a): 1, (start, b): 2, (a, b): 100, (a, goala): 100}
    forecast = Mock(side_effect=lambda source, target, **kwargs: float(prices.get((source, target), 1)))
    monkeypatch.setattr(agent.representation.mdp, "expected_cost", forecast)
    search = Mock(wraps=agent.search)
    monkeypatch.setattr(agent, "search", search)
    plan = agent._plan(state)
    assert search.call_count == 1 and search.call_args.kwargs == {"beam_width": beam_width}
    graph, root, goals = search.call_args.args
    assert root == ((0, 0, 2), start)
    assert goals == {node for node, outgoing in graph.items() if not outgoing}
    assert all(node[0] == (2, 2, 2) for node in goals)
    assert len(agent.planning["path"]) == 4
    assert agent.planning["cost"] == pytest.approx(total_cost)
    assert agent.decisions[-1]["selected"]["item"] == first_item
    assert plan[-1].args[0] == first_item
    assert agent.decisions[-1]["selected"]["cost"] == (1 if first_item == "a" else 2)


def test_location_executes_only_first_edge_and_rebuilds_after_each_real_interaction(monkeypatch):
    state = room_task(("L1", "L1", "L2"), ("L1", "L1", "L2"))
    problem = Problem(state)
    env = DeliveryEnv(MAP, item_cost=0.03)
    env.reset(problem)
    agent = LocationAgent(MAP, seed=4, item_cost=0.03, beam_width=10)
    agent.reset(problem)
    original_search, captured = agent.search, []

    def capture(graph, start, goals, beam_width=1):
        result = original_search(graph, start, goals, beam_width=beam_width)
        captured.append((deepcopy(graph), deepcopy(result), start, goals.copy()))
        return result

    search = Mock(side_effect=capture)
    monkeypatch.setattr(agent, "search", search)
    completed = 0
    for _ in range(1000):
        if env.terminated:
            break
        before = deepcopy(env.state)
        action = agent.act(env.state)
        assert env.state == before and search.call_count == completed + 1
        assert agent.act(env.state) == action and search.call_count == completed + 1
        assert len(agent.decisions) == completed + 1 and len(agent._plan_queue) <= 1
        graph, result, root, goals = captured[-1]
        assert result["path"][-1][2] in goals
        assert result["cost"] == pytest.approx(sum(edge[3] for edge in result["path"]))
        agent.observe(env.step(action)[3]["record"])
        if action.kind in ("PICKUP", "DELIVER"):
            first = result["path"][0]
            assert action.item == first[1]
            assert action.kind == ("PICKUP" if first[0] == "CollectItem" else "DELIVER")
            assert first[2] == (tuple(env.state["progress"][item] for item in "abc"), env.state["player_pos"])
            assert agent.ground_action is None and not agent._plan_queue
            completed += 1
    else:
        pytest.fail("位置导向 Agent 未在 1000 步内完成")
    assert env.terminated and completed == search.call_count == len(captured) == 6
    assert len(captured[0][1]["path"]) == 6
    for previous, current in zip(captured, captured[1:]):
        assert current[2] == previous[1]["path"][0][2]
        assert current[2] in current[0] and previous[2] not in current[0]
        assert len(current[1]["path"]) == len(previous[1]["path"]) - 1
    assert all(decision["replanned"] for decision in agent.decisions)

"""验证元组认知图、SR 路径成本与堆式束搜索的职责和规划行为。"""

import json
from collections import Counter
from copy import deepcopy
from itertools import permutations
from pathlib import Path
from unittest.mock import Mock

import pytest

from cognitivemap.agents import BaseAgent, BasicAgent, SpatialMDP
from cognitivemap.environment import DeliveryEnv, Problem, RoomMap

EXAMPLE = Path(__file__).resolve().parents[2] / "data/maps/rooms_pddl_001"
MAP = RoomMap(json.loads((EXAMPLE / "grid_layout.json").read_text()))
INITIAL_STATE = json.loads((EXAMPLE / "problem.json").read_text())["initial_state"]


def search_graph(transitions):
    """用独立的加权小图检查搜索，不依赖配送任务的建图实现。"""
    graph = {}
    for index, (source, target, cost) in enumerate(transitions):
        graph.setdefault(source, []).append(("Move", f"e{index}", target, float(cost)))
        graph.setdefault(target, [])
    return graph


def event_orders():
    """独立枚举六个事件，只保留每件物品先取后送的 90 个顺序。"""
    events = [(program, item) for item in ("a", "b", "c") for program in ("CollectItem", "DeliverItem")]
    return [
        order
        for order in permutations(events)
        if all(order.index(("CollectItem", item)) < order.index(("DeliverItem", item)) for item in ("a", "b", "c"))
    ]


def test_beam_width_one_and_unpruned_search_make_different_complete_plans():
    """局部便宜不代表整条计划便宜；必须真的向后搜索并累计成本。"""
    graph = search_graph([("s", "a", 2), ("s", "b", 4), ("a", "g", 100), ("b", "g", 1)])
    original = deepcopy(graph)
    agent = BaseAgent(MAP)

    greedy = agent.search(graph, "s", {"g"}, beam_width=1)
    retained = agent.search(graph, "s", {"g"}, beam_width=2)
    optimal = agent.search(graph, "s", {"g"}, beam_width=None)

    assert [edge[2] for edge in greedy["path"]] == ["a", "g"]
    assert greedy["cost"] == 102
    for result in (retained, optimal):
        assert [edge[2] for edge in result["path"]] == ["b", "g"]
        assert result["cost"] == 5
    assert graph == original and not hasattr(agent, "program")


def test_beam_expands_all_parents_at_the_same_depth_before_pruning_the_next_layer():
    """第二层须先合并 c3、d4、c12 再保留两条，不能跨层提前剪去 d4。"""
    graph = search_graph(
        [("s", "a", 1), ("s", "b", 2), ("a", "c", 2), ("a", "d", 3), ("b", "c", 10), ("c", "g", 100), ("d", "g", 1)]
    )
    result = BaseAgent(MAP).search(graph, "s", {"g"}, beam_width=2)
    assert [edge[2] for edge in result["path"]] == ["a", "d", "g"]
    assert result["cost"] == 5


def test_a_new_goal_must_survive_pruning_in_its_own_layer():
    """第二层 c5、d6、g12 只保留前两条；已被剪掉的目标不能成为完成结果。"""
    graph = search_graph([("s", "a", 1), ("s", "b", 2), ("a", "c", 4), ("a", "d", 5), ("b", "g", 10), ("c", "g", 20)])
    result = BaseAgent(MAP).search(graph, "s", {"g"}, beam_width=2)
    assert [edge[2] for edge in result["path"]] == ["a", "c", "g"]
    assert result["cost"] == 25


def test_unpruned_layer_search_compares_completed_goals_at_different_depths():
    """浅层目标成本 10，深层目标成本 2；不能找到浅目标就提前停止。"""
    graph = search_graph([("s", "g", 10), ("s", "a", 1), ("a", "g", 1)])
    result = BaseAgent(MAP).search(graph, "s", {"g"}, beam_width=None)
    assert [edge[2] for edge in result["path"]] == ["a", "g"]
    assert result["cost"] == 2


def test_completed_goals_do_not_expand_or_occupy_later_layers_beam_slots():
    """目标先进入完成集合，下一层的两条非目标候选均须保留并继续展开。"""
    expanded = []

    class RecordingGraph(dict):
        def get(self, node, default=None):
            expanded.append(node)
            return super().get(node, default)

    graph = RecordingGraph(
        search_graph([("s", "g", 0.5), ("s", "a", 1), ("a", "b", 2), ("a", "c", 3), ("g", "never", 1)])
    )
    result = BaseAgent(MAP).search(graph, "s", {"g"}, beam_width=2)
    assert expanded == ["s", "a", "b", "c"]
    assert "g" not in expanded and "never" not in expanded
    assert result["cost"] == 0.5 and [edge[2] for edge in result["path"]] == ["g"]


def test_search_uses_accumulated_cost_instead_of_the_last_edge_cost():
    graph = search_graph([("s", "a", 1), ("s", "b", 3), ("a", "g", 10), ("b", "c", 1), ("c", "g", 8)])
    result = BaseAgent(MAP).search(graph, "s", {"g"}, beam_width=None)
    assert [edge[2] for edge in result["path"]] == ["a", "g"]
    assert result["cost"] == 11


@pytest.mark.parametrize("beam_width", [1, None])
def test_tied_paths_to_the_same_node_remain_distinct_and_are_selected_uniformly(beam_width):
    """不同动作即使到达同一节点也须保留；并列随机选择不能固定偏向第一条边。"""
    graph = search_graph([("s", "g", 1), ("s", "g", 1)])
    agent = BaseAgent(MAP, seed=14)
    counts = Counter(agent.search(graph, "s", {"g"}, beam_width=beam_width)["path"][0][1] for _ in range(400))
    assert set(counts) == {"e0", "e1"}
    assert 140 < counts["e0"] < 260


def test_search_reports_unreachable_goal_and_accepts_an_already_satisfied_goal():
    agent = BaseAgent(MAP)
    graph = search_graph([("s", "a", 1)])
    with pytest.raises(ValueError):
        agent.search(graph, "s", {"g"}, beam_width=None)
    graph = search_graph([])
    random_state = deepcopy(agent.rng.bit_generator.state)
    assert agent.search(graph, "g", {"g"}) == {"path": [], "cost": 0.0}
    assert agent.rng.bit_generator.state == random_state


def test_search_distinguishes_equal_progress_at_different_positions():
    """位置进入节点后，同进度两个节点有不同的后续成本，不能按进度合并。"""
    start, near, far, goal = ((0,), 40), ((1,), 19), ((1,), 43), ((2,), 64)
    graph = {
        start: [("Move", "a", near, 1.0), ("Move", "b", far, 2.0)],
        near: [("Move", "c", goal, 100.0)],
        far: [("Move", "c", goal, 1.0)],
        goal: [],
    }
    original = deepcopy(graph)
    result = BaseAgent(MAP).search(graph, start, {goal}, beam_width=None)
    assert [edge[1] for edge in result["path"]] == ["b", "c"]
    assert result["cost"] == 3.0 and result["path"][0][2] == far
    assert graph == original and near[0] == far[0] and near != far


def test_heap_ties_accept_nodes_that_cannot_be_ordered():
    """等价优先级通过序号区分，不能尝试比较两个不支持大小排序的节点。"""
    start, left, right, goal = [object() for _ in range(4)]
    graph = {
        start: [("Move", "a", left, 1.0), ("Move", "b", right, 1.0)],
        left: [("Move", "c", goal, 1.0)],
        right: [("Move", "c", goal, 1.0)],
        goal: [],
    }
    result = BaseAgent(MAP).search(graph, start, {goal}, beam_width=None)
    assert result["cost"] == 2 and len(result["path"]) == 2
    assert result["path"][-1][2] is goal


@pytest.mark.parametrize("difference,tied", [(5e-13, True), (1e-8, False)])
def test_heap_minimum_uses_relative_tolerance_for_near_equal_costs(difference, tied):
    graph = search_graph([("s", "g", 1), ("s", "g", 1 + difference)])
    agent = BaseAgent(MAP, seed=23)
    counts = Counter(agent.search(graph, "s", {"g"}, beam_width=None)["path"][0][1] for _ in range(240))
    if tied:
        assert set(counts) == {"e0", "e1"} and 70 < counts["e0"] < 170
    else:
        assert counts == {"e0": 240}


def test_heap_pruning_samples_near_equal_costs_at_the_same_layer_beam_boundary():
    graph = search_graph(
        [("s", "a", 1), ("s", "b", 2), ("s", "c", 2 + 5e-13), ("a", "g", 100), ("b", "g", 1), ("c", "g", 1)]
    )
    agent = BaseAgent(MAP, seed=51)
    counts = Counter(agent.search(graph, "s", {"g"}, beam_width=2)["path"][0][2] for _ in range(240))
    assert set(counts) == {"b", "c"} and 70 < counts["b"] < 170


def test_sr_expected_cost_includes_optional_interaction_at_pre_action_load():
    """SR 只预测导航长度；额外交互步也按交互前负载计费。"""
    mdp = SpatialMDP(MAP)
    target = 19
    navigation = mdp.expected_steps(target)
    for source in (target, 40):
        expected = 0.2 + 0.3 * 2
        assert mdp.expected_cost(source, target, step_cost=0.2, item_cost=0.3, load=2) == pytest.approx(
            expected * navigation[source]
        )
        assert mdp.expected_cost(
            source, target, step_cost=0.2, item_cost=0.3, load=2, interaction_steps=1
        ) == pytest.approx(expected * (navigation[source] + 1))


def test_basic_cognitive_map_matches_all_independently_enumerated_progress_and_position_states():
    """以完整事件顺序独立恢复所有边界，核对同进度不同位置不会被合并。"""
    agent = BasicAgent(MAP, step_cost=0.2, item_cost=0.3)
    problem = Problem(INITIAL_STATE)
    agent.reset(problem)
    graph = agent.build_cognitive_map(problem.initial_state)
    orders = event_orders()
    assert len(orders) == 90
    expected_nodes, expected_edges = {((0, 0, 0), INITIAL_STATE["player_pos"])}, set()
    for order in orders:
        position, progress = INITIAL_STATE["player_pos"], [0, 0, 0]
        for program, item in order:
            source = tuple(progress), position
            position = (
                INITIAL_STATE["item_positions"][item]
                if program == "CollectItem"
                else INITIAL_STATE["target_positions"][problem.matches[item]]
            )
            progress[("a", "b", "c").index(item)] += 1
            target = tuple(progress), position
            expected_nodes.add(target)
            expected_edges.add((source, target, program, item))
    assert set(graph) == expected_nodes and len(graph) == 55
    actual_edges = {(node, edge[2], edge[0], edge[1]) for node, edges in graph.items() for edge in edges}
    assert actual_edges == expected_edges and sum(map(len, graph.values())) == 102
    assert len({node[0] for node in graph}) == 27
    assert {node[1] for node in graph if node[0] == (1, 1, 0)} == {
        INITIAL_STATE["item_positions"]["a"],
        INITIAL_STATE["item_positions"]["b"],
    }
    assert all(not edges for node, edges in graph.items() if node[0] == (2, 2, 2))
    assert all(isinstance(node, tuple) and isinstance(node[0], tuple) and isinstance(node[1], int) for node in graph)
    assert all(isinstance(edge, tuple) and len(edge) == 4 for edges in graph.values() for edge in edges)


def test_different_maps_and_layouts_change_position_states_and_costs_but_keep_progress_rules():
    """完整节点与成本由具体任务确定，投影到进度后的合法取送规则保持相同。"""
    first = BasicAgent(MAP)
    first.reset(Problem(INITIAL_STATE))
    graph = first.build_cognitive_map(INITIAL_STATE)
    room_map = RoomMap({"size": [3, 3], "rooms": {"L0": [1, 1]}, "regions": {}, "doors": []})
    second_state = deepcopy(INITIAL_STATE)
    second_state.update(
        player_pos=4,
        item_positions={"a": 0, "b": 1, "c": 2},
        target_positions={"goala": 3, "goalb": 5, "goalc": 6},
    )
    second = BasicAgent(room_map, gamma=0.5, step_cost=3, item_cost=1)
    second.reset(Problem(second_state, matches={"a": "goalb", "b": "goalc", "c": "goala"}))
    other = second.build_cognitive_map(second_state)
    projected = {(node[0], edge[2][0], edge[0], edge[1]) for node, edges in graph.items() for edge in edges}
    other_projected = {(node[0], edge[2][0], edge[0], edge[1]) for node, edges in other.items() for edge in edges}
    assert projected == other_projected and len(projected) == 54
    assert graph != other
    assert {edge[3] for edge in graph[((0, 0, 0), INITIAL_STATE["player_pos"])]} != {
        edge[3] for edge in other[((0, 0, 0), 4)]
    }


def test_each_edge_cost_uses_its_source_position_and_progress_load():
    """从源状态及目标格独立核对未折扣导航加一次交互，不能复用初始负载。"""
    agent = BasicAgent(MAP, step_cost=0.2, item_cost=0.3)
    agent.reset(Problem(INITIAL_STATE))
    graph = agent.build_cognitive_map(INITIAL_STATE)
    loads = set()
    for (progress, position), edges in graph.items():
        load = progress.count(1)
        for program, item, target, cost in edges:
            loads.add(load)
            target_position = (
                INITIAL_STATE["item_positions"][item]
                if program == "CollectItem"
                else INITIAL_STATE["target_positions"][agent.representation.problem.matches[item]]
            )
            movement = agent.representation.mdp.expected_steps(target_position)[position]
            assert target[1] == target_position
            assert cost == pytest.approx((0.2 + 0.3 * load) * (movement + 1))
    assert loads == {0, 1, 2, 3}


def test_weighted_graph_preparation_preserves_state_randomness_and_execution_logs(monkeypatch):
    env = DeliveryEnv(MAP)
    problem = Problem(INITIAL_STATE)
    env.reset(problem)
    agent = BasicAgent(MAP, seed=23)
    agent.reset(problem)
    forbidden = Mock(side_effect=AssertionError("规划建图不能推演或修改真实物理状态"))
    forecast = Mock(wraps=agent.representation.mdp.expected_cost)
    monkeypatch.setattr(agent.representation.mdp, "expected_cost", forecast)
    monkeypatch.setattr(agent.representation.domain, "result", forbidden)
    before = deepcopy((env.state, problem.to_dict(), agent.rng.bit_generator.state, agent.decisions, agent.records))
    first = agent.build_cognitive_map(env.state)
    repeated = agent.build_cognitive_map(env.state)
    assert first == repeated and forecast.call_count > 0
    assert (env.state, problem.to_dict(), agent.rng.bit_generator.state, agent.decisions, agent.records) == before
    assert not env.history and not agent.action_schemas and agent.ground_action is None
    forbidden.assert_not_called()
    first[((0, 0, 0), INITIAL_STATE["player_pos"])].clear()
    assert env.state == before[0] and problem.to_dict() == before[1]


def test_basic_search_accepts_multiple_partial_goal_states_and_stops_graph_expansion_there():
    agent = BasicAgent(MAP)
    problem = Problem(INITIAL_STATE, goal={"a": 1})
    agent.reset(problem)
    graph = agent.build_cognitive_map(INITIAL_STATE)
    before = deepcopy(graph)
    start = (0, 0, 0), INITIAL_STATE["player_pos"]
    goals = {node for node in graph if node[0][0] == 1}
    assert len(goals) > 1 and all(not graph[node] for node in goals)
    assert not any(node[0][0] == 2 for node in graph)
    terminal_state = deepcopy(INITIAL_STATE)
    terminal_state["progress"]["a"], terminal_state["item_positions"]["a"] = 1, None
    terminal_start = (1, 0, 0), terminal_state["player_pos"]
    assert agent.build_cognitive_map(terminal_state) == {terminal_start: []}
    result = agent.search(graph, start, goals, beam_width=None)
    assert result["path"][-1][2] in goals and len(result["path"]) < 6
    assert graph == before


def test_partial_initial_progress_expands_only_reachable_actions_without_collecting_carried_items():
    """携带物品没有地图位置，只展开当前可达边，不能再估计它的取件动作。"""
    state = deepcopy(INITIAL_STATE)
    state["progress"].update(a=1, c=2)
    state["item_positions"].update(a=None, c=state["target_positions"]["goalc"])
    agent = BasicAgent(MAP)
    agent.reset(Problem(state))
    before = deepcopy(state)
    graph = agent.build_cognitive_map(state)
    start = (1, 0, 2), state["player_pos"]
    goals = {node for node in graph if node[0] == (2, 2, 2)}
    assert start in graph and goals
    assert all(progress[0] >= 1 and progress[2] == 2 and position is not None for progress, position in graph)
    assert {node[0] for node, edges in graph.items() if edges} == {
        (1, 0, 2),
        (2, 0, 2),
        (1, 1, 2),
        (2, 1, 2),
        (1, 2, 2),
    }
    assert all(edge[0] != "CollectItem" or edge[1] == "b" for edges in graph.values() for edge in edges)
    assert all(not graph[node] for node in goals)
    assert state == before
    result = agent.search(graph, start, goals, beam_width=None)
    assert result["path"][-1][2] in goals and len(result["path"]) == 3


def test_unpruned_basic_search_matches_independent_enumeration_of_all_90_order_costs(monkeypatch):
    agent = BasicAgent(MAP, item_cost=0.05, beam_width=None)
    problem = Problem(INITIAL_STATE)
    agent.reset(problem)
    graph = agent.build_cognitive_map(problem.initial_state)
    order_costs = []
    for order in event_orders():
        position, progress = INITIAL_STATE["player_pos"], [0, 0, 0]
        cost = 0.0
        for program, item in order:
            target = (
                INITIAL_STATE["item_positions"][item]
                if program == "CollectItem"
                else INITIAL_STATE["target_positions"][problem.matches[item]]
            )
            cost += (0.1 + 0.05 * progress.count(1)) * (agent.representation.mdp.expected_steps(target)[position] + 1)
            progress[("a", "b", "c").index(item)] += 1
            position = target
        order_costs.append(cost)
    before = deepcopy(graph)
    start = (0, 0, 0), INITIAL_STATE["player_pos"]
    goals = {node for node in graph if node[0] == (2, 2, 2)}
    forbidden = Mock(side_effect=AssertionError("图边已经带成本，搜索不能再查询 SR"))
    with monkeypatch.context() as patch:
        patch.setattr(agent.representation.mdp, "expected_cost", forbidden)
        result = agent.search(graph, start, goals, beam_width=None)
    forbidden.assert_not_called()
    assert len(result["path"]) == 6 and result["cost"] == pytest.approx(min(order_costs))
    assert result["cost"] == pytest.approx(sum(edge[3] for edge in result["path"]))
    node = start
    for edge in result["path"]:
        assert edge in graph[node]
        node = edge[2]
    assert node in goals and graph == before


def test_basic_plans_to_goal_but_executes_only_first_macro_edge_before_replanning(monkeypatch):
    env = DeliveryEnv(MAP)
    env.reset(Problem(INITIAL_STATE))
    agent = BasicAgent(MAP, beam_width=2, seed=5)
    agent.reset(env.problem)
    original_search, results = agent.search, []

    def capture_search(graph, start, goals, beam_width=1):
        result = original_search(graph, start, goals, beam_width=beam_width)
        results.append((deepcopy(graph), deepcopy(result), start, goals))
        return result

    search = Mock(side_effect=capture_search)
    monkeypatch.setattr(agent, "search", search)
    while not env.history or env.history[-1].action.kind not in ("PICKUP", "DELIVER"):
        before = deepcopy(env.state)
        action = agent.act(env.state)
        assert env.state == before and search.call_count == 1
        assert len(agent.decisions) == 1 and len(agent._plan_queue) <= 1
        _, _, _, info = env.step(action)
        agent.observe(info["record"])
    graph, result, start, goals = results[0]
    assert start == ((0, 0, 0), INITIAL_STATE["player_pos"])
    assert len(result["path"]) == 6 and result["path"][-1][2] in goals
    first = result["path"][0]
    assert env.history[-1].action.item == first[1]
    assert env.history[-1].action.kind == ("PICKUP" if first[0] == "CollectItem" else "DELIVER")
    assert agent.ground_action is None and not agent._plan_queue
    updated = deepcopy(env.state)
    agent.act(env.state)
    assert env.state == updated and search.call_count == 2 and len(agent.decisions) == 2
    new_graph, new_result, start, _ = results[1]
    assert set(new_graph) < set(graph) and len(new_result["path"]) == 5
    assert start == (tuple(updated["progress"][item] for item in sorted(updated["progress"])), updated["player_pos"])
    assert start == first[2] and results[0][2] not in new_graph

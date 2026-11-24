"""验证物品导向认知图的程序约束，以及独立于内部标签的行为重建。"""

import json
from copy import deepcopy
from dataclasses import asdict
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cognitivemap.agents import Domain, ObjectAgent, SpatialMDP
from cognitivemap.environment import Action, DeliveryEnv, Problem, RoomMap

from script.object_agent.step1_example import recover_search_path
from script.object_agent.step2_theory import build_theoretical_graph
from script.object_agent.step5_reconstruct_map import compare_graphs, reconstruct_graph
from tests.delivery.navigation import shortest_directions

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "data/maps/rooms_pddl_001"
MAP = RoomMap(json.loads((EXAMPLE / "grid_layout.json").read_text()))
INITIAL_STATE = json.loads((EXAMPLE / "problem.json").read_text())["initial_state"]


@pytest.fixture(scope="module")
def analysis():
    """理论与日志重建来自各自的独立阶段。"""
    return SimpleNamespace(
        build_theoretical_graph=build_theoretical_graph,
        reconstruct_graph=reconstruct_graph,
        compare_graphs=compare_graphs,
    )


@pytest.fixture(scope="module")
def mdp():
    return SpatialMDP(MAP)


@pytest.fixture
def problem():
    return Problem(INITIAL_STATE, name="object-cognitive-map-test")


def boundary_key(state):
    return state["player_pos"], tuple(state["progress"][item] for item in ("a", "b", "c"))


def enumerate_event_orders(schema):
    """独立枚举语法允许的事件顺序，不调用待测图展开函数。"""
    for collect_order in permutations(("a", "b", "c")):
        if schema == "Package":
            yield [(event, item) for item in collect_order for event in ("CollectItem", "DeliverItem")]
        else:
            for deliver_order in permutations(("a", "b", "c")):
                yield [("CollectItem", item) for item in collect_order] + [
                    ("DeliverItem", item) for item in deliver_order
                ]


def expected_boundaries(problem, schema):
    """每条事件完成后的格子与进度足以独立校验完整边界图。"""
    initial = problem.initial_state
    nodes, edges = {boundary_key(initial)}, set()
    for events in enumerate_event_orders(schema):
        position, progress = boundary_key(initial)
        progress = list(progress)
        for program, item in events:
            source = position, tuple(progress)
            index = ("a", "b", "c").index(item)
            if program == "CollectItem":
                position = initial["item_positions"][item]
                progress[index] = 1
            else:
                position = initial["target_positions"][problem.matches[item]]
                progress[index] = 2
            target = position, tuple(progress)
            nodes.add(target)
            edges.add((source, target, program, item))
    return nodes, edges


def execute(problem, *, seed=0, order=None, item_cost=0.0, beam_width=1):
    """产生仅含真实动作与状态反馈的逐步日志，不提供 Agent 内部规划。"""
    env = DeliveryEnv(MAP, item_cost=item_cost)
    env.reset(problem)
    agent = ObjectAgent(MAP, seed=seed, item_cost=item_cost, beam_width=beam_width)
    agent.reset(problem)
    if order is None:
        while not env.terminated:
            _, _, _, info = env.step(agent.act(env.state))
            agent.observe(info["record"])
        agent.finish_trial(learn=False)
    else:
        for name, item in order:
            pickup = name == "CollectItem"
            entity = item if pickup else problem.matches[item]
            positions = env.state["item_positions"] if pickup else env.state["target_positions"]
            target = positions[entity]
            for direction in shortest_directions(MAP, env.player_pos, target):
                env.step(Action(direction))
            env.step(Action("PICKUP" if pickup else "DELIVER", item))
    trial = {"task_id": problem.name, "steps": [asdict(record) for record in env.history]}
    return env, agent, trial


@pytest.mark.parametrize(
    "schema,full_nodes,full_edges,progress_nodes,progress_edges,paths",
    [("Package", 25, 27, 20, 24, 6), ("Batch", 25, 36, 15, 24, 36)],
)
def test_theory_matches_independently_enumerated_schema_orders(
    analysis, mdp, problem, schema, full_nodes, full_edges, progress_nodes, progress_edges, paths
):
    theory = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp)
    graph = theory["graphs"][schema]
    expected_nodes, expected_edges = expected_boundaries(problem, schema)
    nodes = {node["id"]: node for node in graph["nodes"]}
    actual_edges = {
        (
            boundary_key(nodes[edge["source"]]["state"]),
            boundary_key(nodes[edge["target"]]["state"]),
            edge["program"],
            edge["item"],
        )
        for edge in graph["edges"]
    }
    assert {boundary_key(node["state"]) for node in graph["nodes"]} == expected_nodes
    assert actual_edges == expected_edges
    assert len(graph["nodes"]) == full_nodes and len(graph["edges"]) == full_edges
    assert graph["progress_nodes"] == progress_nodes and graph["progress_edges"] == progress_edges
    assert graph["path_count"] == theory["path_counts"][schema] == paths
    assert theory["path_count"] == 42


def test_schema_context_keeps_binding_stage_and_node_identities_separate(analysis, mdp, problem):
    theory = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp)
    node_ids, edge_ids = [], []
    for schema, graph in theory["graphs"].items():
        nodes = {node["id"]: node for node in graph["nodes"]}
        node_ids.append(set(nodes))
        edge_ids.append({edge["id"] for edge in graph["edges"]})
        for node in graph["nodes"]:
            context, progress = node["context"], node["state"]["progress"]
            carrying = [item for item, value in progress.items() if value == 1]
            assert context["schema"] == schema and node["id"].startswith(f"{schema}|")
            if all(value == 2 for value in progress.values()):
                assert context["stage"] == "complete" and context["bound_item"] is None
            elif schema == "Package":
                assert context["stage"] == ("deliver" if carrying else "collect")
                assert context["bound_item"] == (carrying[0] if carrying else None)
            else:
                assert context["stage"] == ("collect" if 0 in progress.values() else "deliver")
                assert context["bound_item"] is None
        for edge in graph["edges"]:
            source = nodes[edge["source"]]
            assert edge["schema"] == schema and edge["id"].startswith(f"{schema}|")
            assert edge["source_context"] == source["context"]
            assert edge["target_context"] == nodes[edge["target"]]["context"]
            if schema == "Package" and source["context"]["bound_item"] is not None:
                assert edge["program"] == "DeliverItem" and edge["item"] == source["context"]["bound_item"]
            if schema == "Batch":
                assert edge["program"] == ("CollectItem" if source["context"]["stage"] == "collect" else "DeliverItem")
    assert node_ids[0].isdisjoint(node_ids[1]) and edge_ids[0].isdisjoint(edge_ids[1])


def test_schema_filters_recompute_minimum_cost_probabilities_and_reachable_support(analysis, mdp, problem):
    theory = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp, item_cost=0.03)
    for graph in theory["graphs"].values():
        outgoing = {}
        for edge in graph["edges"]:
            outgoing.setdefault(edge["source"], []).append(edge)
        for candidates in outgoing.values():
            assert sum(edge["selection_probability"] for edge in candidates) == pytest.approx(1)
            minimum = min(edge["cost"] for edge in candidates)
            for edge in candidates:
                assert (edge["selection_probability"] > 0) == np.isclose(edge["cost"], minimum, rtol=1e-12, atol=0)
        reached, pending, support = {graph["root"]}, [graph["root"]], set()
        while pending:
            for edge in outgoing.get(pending.pop(), []):
                if edge["selection_probability"] == 0:
                    continue
                support.add(edge["id"])
                if edge["target"] not in reached:
                    reached.add(edge["target"])
                    pending.append(edge["target"])
        assert {edge["id"] for edge in graph["edges"] if edge["policy_reachable"]} == support
        assert {node["id"] for node in graph["nodes"] if node["policy_reachable"]} == reached
        assert len(support) < len(graph["edges"])


def test_frozen_shared_q_softmax_changes_schema_choice_without_pruning_graph(analysis, mdp, problem):
    q = np.array([2.0, -1.0])
    theory = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp, q=q, beta=2)
    expected = np.exp([0, -6])
    expected /= expected.sum()
    assert theory["schema_probabilities"] == pytest.approx(expected)
    assert theory["q"] == [2.0, -1.0]
    q[0] = 99
    assert theory["q"] == [2.0, -1.0]
    uniform = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp, q=q, beta=0)
    assert uniform["schema_probabilities"] == [0.5, 0.5]
    for schema in ("Package", "Batch"):
        for field in ("root", "nodes", "edges", "path_count"):
            assert theory["graphs"][schema][field] == uniform["graphs"][schema][field]

    only_package = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp, q=[0, -1000])
    assert only_package["schema_probabilities"] == [1.0, 0.0]
    batch = only_package["graphs"]["Batch"]
    assert len(batch["edges"]) == 36 and batch["path_count"] == 36
    assert not any(edge["policy_reachable"] for edge in batch["edges"])
    assert not any(node["policy_reachable"] for node in batch["nodes"])


def test_theoretical_expansion_preserves_problem_environment_and_random_stream(analysis, problem):
    agent = ObjectAgent(MAP, seed=8)
    env = DeliveryEnv(MAP)
    env.reset(problem)
    before = deepcopy((problem.to_dict(), env.state, env.history, agent.rng.bit_generator.state))
    sr = agent.representation.mdp.sr_matrix.copy()
    first = analysis.build_theoretical_graph(problem, Domain(problem.matches), agent.representation.mdp)
    second = analysis.build_theoretical_graph(problem, Domain(problem.matches), agent.representation.mdp)
    assert first == second
    assert (problem.to_dict(), env.state, env.history, agent.rng.bit_generator.state) == before
    np.testing.assert_array_equal(agent.representation.mdp.sr_matrix, sr)


@pytest.mark.parametrize("seed,schema", [(0, "Batch"), (2, "Package")])
def test_behavior_log_infers_schema_despite_false_internal_labels(analysis, problem, seed, schema):
    env, agent, trial = execute(problem, seed=seed, item_cost=0.05)
    assert agent.schema == schema and env.terminated
    trial.update(schema="Package" if schema == "Batch" else "Batch", decisions=[{"selected": "false"}])
    original = deepcopy(trial)
    empirical = analysis.reconstruct_graph(problem, [trial])
    assert trial == original
    assert empirical["unclassified_trials"] == []
    assert empirical["schema_counts"] == {name: int(name == schema) for name in ("Package", "Batch")}
    graph = empirical["graphs"][schema]
    assert graph["trial_count"] == 1 and graph["program_count"] == 6
    assert len(graph["nodes"]) == 7 and len(graph["edges"]) == 6
    assert sum(edge["total_steps"] for edge in graph["edges"]) == len(env.history)
    assert sum(edge["total_cost"] for edge in graph["edges"]) == pytest.approx(env.total_cost)
    assert sum(edge["total_reward"] for edge in graph["edges"]) == pytest.approx(env.total_reward)
    other = empirical["graphs"]["Package" if schema == "Batch" else "Batch"]
    assert other["root"] is None and other["nodes"] == other["edges"] == []
    assert other["trial_count"] == other["program_count"] == 0


def test_mixed_free_sequence_is_unclassified_and_does_not_invent_schema_edges(analysis, problem):
    order = [
        ("CollectItem", "a"),
        ("CollectItem", "b"),
        ("DeliverItem", "a"),
        ("CollectItem", "c"),
        ("DeliverItem", "b"),
        ("DeliverItem", "c"),
    ]
    _, _, trial = execute(problem, order=order)
    trial["trial_id"] = "mixed-trial"
    trial["schema"] = "Package"
    empirical = analysis.reconstruct_graph(problem, [trial])
    assert len(empirical["unclassified_trials"]) == 1
    assert empirical["schema_counts"] == {"Package": 0, "Batch": 0}
    assert empirical["unclassified_details"]
    for graph in empirical["graphs"].values():
        assert graph["root"] is None and graph["nodes"] == graph["edges"] == []


def test_same_cell_delivery_and_repeated_logs_preserve_all_feedback(analysis):
    initial = deepcopy(INITIAL_STATE)
    for item, destination in Problem(INITIAL_STATE).matches.items():
        initial["target_positions"][destination] = initial["item_positions"][item]
    problem = Problem(initial, name="zero-navigation-deliveries")
    env, _, trial = execute(problem, seed=2, item_cost=0.03)
    empirical = analysis.reconstruct_graph(problem, [trial, deepcopy(trial)])
    graph = empirical["graphs"]["Package"]
    assert graph["trial_count"] == 2 and graph["program_count"] == 12
    assert len(graph["nodes"]) == 7 and len(graph["edges"]) == 6
    for edge in graph["edges"]:
        assert edge["count"] == 2
        assert edge["total_steps"] == edge["total_movement_steps"] + 2
        if edge["program"] == "DeliverItem":
            assert edge["total_movement_steps"] == 0 and edge["mean_steps"] == 1
            assert edge["mean_cost"] == pytest.approx(0.13)
            assert edge["mean_reward"] == pytest.approx(0.87)
    assert sum(edge["total_steps"] for edge in graph["edges"]) == 2 * len(env.history)
    assert sum(edge["total_cost"] for edge in graph["edges"]) == pytest.approx(2 * env.total_cost)
    assert sum(edge["total_reward"] for edge in graph["edges"]) == pytest.approx(2 * env.total_reward)


def test_comparison_uses_schema_constraints_for_real_and_legal_non_greedy_paths(analysis, mdp, problem):
    theory = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp)
    _, _, package_trial = execute(problem, seed=2)
    _, _, batch_trial = execute(problem, seed=0)
    empirical = analysis.reconstruct_graph(problem, [package_trial, batch_trial])
    comparison = analysis.compare_graphs(theory, empirical)
    for metrics in comparison["by_schema"].values():
        assert metrics["policy_consistency"] == 1 and metrics["observed_programs"] == 6
        for level in ("full_state", "progress_projection"):
            assert metrics[level]["illegal_nodes"] == metrics[level]["illegal_edges"] == []
            assert 0 < metrics[level]["edge_coverage"] < 1
        assert len(metrics["cost_comparisons"]) == 6
    # 直接找一条包含非最低成本选择的合法 Package 顺序；固定样例有多处并列。
    package_graph = theory["graphs"]["Package"]
    outgoing = {}
    for edge in package_graph["edges"]:
        outgoing.setdefault(edge["source"], []).append(edge)
    order = None
    for candidate in enumerate_event_orders("Package"):
        source, non_greedy = package_graph["root"], False
        for event, item in candidate:
            edge = next(edge for edge in outgoing[source] if edge["program"] == event and edge["item"] == item)
            non_greedy |= edge["selection_probability"] == 0
            source = edge["target"]
        if non_greedy:
            order = candidate
            break
    assert order is not None
    _, _, non_greedy_trial = execute(problem, order=order)
    comparison = analysis.compare_graphs(theory, analysis.reconstruct_graph(problem, [non_greedy_trial]))
    package = comparison["by_schema"]["Package"]
    assert package["policy_consistency"] < 1
    assert package["full_state"]["illegal_edges"] == package["progress_projection"]["illegal_edges"] == []


def test_package_support_uses_current_interaction_cost_and_replans_after_every_event(analysis, mdp):
    """B=1先选当前取件成本最低的a，后续送件成本属于下一条独立边。"""
    initial = {
        "player_pos": 40,
        "item_positions": {"a": 86, "b": 14, "c": 46},
        "target_positions": {"goala": 28, "goalb": 33, "goalc": 80},
        "progress": {"a": 0, "b": 0, "c": 0},
    }
    problem = Problem(initial, name="single-interaction-package-cost")
    theory = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp, item_cost=0.03)
    package = theory["graphs"]["Package"]
    root_edges = {edge["item"]: edge for edge in package["edges"] if edge["source"] == package["root"]}
    assert min(root_edges, key=lambda item: root_edges[item]["cost"]) == "a"
    assert {item for item, edge in root_edges.items() if edge["selection_probability"] > 0} == {"a"}
    assert root_edges["a"]["cost"] == pytest.approx(0.4)
    assert root_edges["c"]["cost"] == pytest.approx(0.6)

    # 每条边只按自己源状态的负载计算导航和一次交互，不把后续送件加到C上。
    nodes = {node["id"]: node["state"] for node in package["nodes"]}
    for edge in package["edges"]:
        source, target = nodes[edge["source"]], nodes[edge["target"]]
        load = list(source["progress"].values()).count(1)
        steps = mdp.expected_steps(target["player_pos"])[source["player_pos"]] + 1
        assert edge["cost"] == pytest.approx((0.1 + 0.03 * load) * steps)
        assert "search_cost" not in edge

    _, agent, trial = execute(problem, seed=2, item_cost=0.03)
    assert agent.schema == "Package" and agent.decisions[0]["selected"]["item"] == "a"
    assert [decision["replanned"] for decision in agent.decisions] == [True] * 6
    assert all("search_cost" not in candidate for decision in agent.decisions for candidate in decision["candidates"])
    metrics = analysis.compare_graphs(theory, analysis.reconstruct_graph(problem, [trial]))["by_schema"]["Package"]
    assert metrics["policy_support_applicable"] and metrics["policy_consistency"] == 1


@pytest.mark.parametrize("beam_width", [10, None])
def test_wider_search_keeps_all_theory_and_leaves_local_policy_audits_unestimated(analysis, mdp, problem, beam_width):
    """宽束仍可比较合法边和真实成本，但不能把局部最小值当成精确策略概率。"""
    theory = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp, beam_width=beam_width)
    control = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp)
    for schema, graph in theory["graphs"].items():
        assert not graph["metadata"]["policy_support_applicable"]
        assert graph["metadata"]["beam_width"] == beam_width
        assert {edge["id"] for edge in graph["edges"]} == {edge["id"] for edge in control["graphs"][schema]["edges"]}
        assert all(
            edge["selection_probability"] is None and edge["policy_reachable"] is None for edge in graph["edges"]
        )
        assert all(node["policy_reachable"] is None for node in graph["nodes"])

    _, _, trial = execute(problem, seed=2, beam_width=beam_width)
    before = deepcopy(theory)
    comparison = analysis.compare_graphs(theory, analysis.reconstruct_graph(problem, [trial]))
    assert theory == before
    for metrics in comparison["by_schema"].values():
        assert not metrics["policy_support_applicable"]
        assert metrics["policy_consistency"] is metrics["policy_edge_coverage"] is metrics["policy_edges"] is None
        assert metrics["full_state"]["illegal_edges"] == metrics["progress_projection"]["illegal_edges"] == []
    assert len(comparison["by_schema"]["Package"]["cost_comparisons"]) == 6


def test_theory_handles_initial_carry_and_stops_after_a_partial_pickup_goal(analysis, mdp):
    """初始携带必须先送完；若取件即达到整个goal，Package不额外追加送件。"""
    initial = deepcopy(INITIAL_STATE)
    initial["progress"] = {"a": 1, "b": 1, "c": 0}
    initial["item_positions"]["a"] = initial["item_positions"]["b"] = None
    problem = Problem(initial)
    package = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp)["graphs"]["Package"]
    nodes = {node["id"]: node for node in package["nodes"]}
    assert len([edge for edge in package["edges"] if edge["source"] == package["root"]]) == 2
    for edge in package["edges"]:
        if 1 in nodes[edge["source"]]["state"]["progress"].values():
            assert edge["program"] == "DeliverItem"

    problem = Problem(INITIAL_STATE, goal={"a": 1})
    package = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp)["graphs"]["Package"]
    collect = next(edge for edge in package["edges"] if edge["source"] == package["root"] and edge["item"] == "a")
    assert collect["program"] == "CollectItem" and "search_cost" not in collect
    assert not any(edge["source"] == collect["target"] for edge in package["edges"])


@pytest.mark.parametrize("beam_width", [1, 10, None])
@pytest.mark.parametrize("seed,schema", [(2, "Package"), (0, "Batch")])
def test_example_path_recovery_matches_every_real_collect_and_deliver(problem, beam_width, seed, schema):
    """图上高亮必须来自六次真实交互，不能跳过取件或沿用开局计划后缀。"""
    env, agent, _ = execute(problem, seed=seed, beam_width=beam_width)
    assert agent.schema == schema
    graph = agent.build_cognitive_map(problem.initial_state, schema=schema)
    start = (
        tuple(problem.initial_state["progress"][item] for item in ("a", "b", "c")),
        problem.initial_state["player_pos"],
    )
    goals = {node for node in graph if node[0] == (2, 2, 2)}
    path = recover_search_path(graph, start, goals, env.history)
    assert len(path) == 6
    events = [record for record in env.history if record.action.kind in ("PICKUP", "DELIVER")]
    for edge, record in zip(path, events):
        assert edge[0] == ("CollectItem" if record.action.kind == "PICKUP" else "DeliverItem")
        assert edge[1] == record.action.item
        assert edge[2][0] == tuple(record.next_state["progress"][item] for item in ("a", "b", "c"))
        assert edge[2][1] == record.next_state["player_pos"]
    assert all(decision["replanned"] for decision in agent.decisions)


def test_example_path_recovery_rejects_a_graph_without_the_real_pickup_boundary(problem):
    """旧式整对边无法代表新运行图的单次交互，不得静默略过真实Pickup。"""
    env, _, _ = execute(problem, seed=2)
    start = (tuple(problem.initial_state["progress"].values()), problem.initial_state["player_pos"])
    first_delivery = next(record for record in env.history if record.action.kind == "DELIVER")
    target = (tuple(first_delivery.next_state["progress"].values()), first_delivery.next_state["player_pos"])
    graph = {start: [("Package", first_delivery.action.item, target, 1.0)], target: []}
    with pytest.raises(ValueError, match="真实取送序列"):
        recover_search_path(graph, start, {target}, env.history)

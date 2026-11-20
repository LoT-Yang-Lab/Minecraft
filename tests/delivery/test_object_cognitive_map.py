"""验证物品导向认知图的程序约束，以及独立于内部标签的行为重建。"""

import json
from copy import deepcopy
from dataclasses import asdict
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cognitivemap.delivery import Action, DeliveryEnv, Domain, ObjectAgent, Operation, Problem, RoomMap, SRNavigator

from script.object_agent.step2_theory import build_theoretical_graph
from script.object_agent.step5_reconstruct_map import compare_graphs, reconstruct_graph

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
def navigator():
    return SRNavigator(MAP)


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
                position = initial["target_positions"][Domain().matches[item]]
                progress[index] = 2
            target = position, tuple(progress)
            nodes.add(target)
            edges.add((source, target, program, item))
    return nodes, edges


def execute(problem, *, seed=0, order=None, item_cost=0.0):
    """产生纯逐步物理日志，不把 Agent 的选择记录交给经验图。"""
    env = DeliveryEnv(MAP, Domain(), problem, item_cost=item_cost)
    agent = ObjectAgent(MAP, seed=seed)
    if order is None:
        while not env.terminated:
            env.step(agent.act(env))
    else:
        for program, item in order:
            collect = program == "CollectItem"
            entity = item if collect else env.domain.matches[item]
            positions = env.state["item_positions"] if collect else env.state["target_positions"]
            target = positions[entity]
            env.start(Operation("Navigate", (f"c{env.player_pos}", f"c{target}")))
            while not env.operation_completed:
                action = min(
                    MAP.actions(env.player_pos),
                    key=lambda candidate: MAP.distances[MAP.move(env.player_pos, candidate), target],
                )
                env.step(action)
            args = (item, f"c{target}") if collect else (item, entity, f"c{target}")
            env.start(Operation("Collect" if collect else "Deliver", args))
            env.step(Action.INTERACT)
    records = []
    for record in env.history:
        payload = asdict(record)
        payload["action"] = record.action.name
        records.append(payload)
    return env, agent, {"task_id": problem.name, "steps": records}


@pytest.mark.parametrize(
    "schema,full_nodes,full_edges,progress_nodes,progress_edges,paths",
    [("Package", 25, 27, 20, 24, 6), ("Batch", 25, 36, 15, 24, 36)],
)
def test_theory_matches_independently_enumerated_schema_orders(
    analysis, navigator, problem, schema, full_nodes, full_edges, progress_nodes, progress_edges, paths
):
    theory = analysis.build_theoretical_graph(problem, Domain(), navigator)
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


def test_schema_context_keeps_binding_stage_and_node_identities_separate(analysis, navigator, problem):
    theory = analysis.build_theoretical_graph(problem, Domain(), navigator)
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


def test_schema_filters_recompute_minimum_cost_probabilities_and_reachable_support(analysis, navigator, problem):
    theory = analysis.build_theoretical_graph(problem, Domain(), navigator, item_cost=0.03)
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


def test_frozen_shared_q_softmax_changes_schema_choice_without_pruning_graph(analysis, navigator, problem):
    q = np.array([2.0, -1.0])
    theory = analysis.build_theoretical_graph(problem, Domain(), navigator, q=q, beta=2)
    expected = np.exp([0, -6])
    expected /= expected.sum()
    assert theory["schema_probabilities"] == pytest.approx(expected)
    assert theory["q"] == [2.0, -1.0]
    q[0] = 99
    assert theory["q"] == [2.0, -1.0]
    uniform = analysis.build_theoretical_graph(problem, Domain(), navigator, q=q, beta=0)
    assert uniform["schema_probabilities"] == [0.5, 0.5]
    for schema in ("Package", "Batch"):
        for field in ("root", "nodes", "edges", "path_count"):
            assert theory["graphs"][schema][field] == uniform["graphs"][schema][field]

    only_package = analysis.build_theoretical_graph(problem, Domain(), navigator, q=[0, -1000])
    assert only_package["schema_probabilities"] == [1.0, 0.0]
    batch = only_package["graphs"]["Batch"]
    assert len(batch["edges"]) == 36 and batch["path_count"] == 36
    assert not any(edge["policy_reachable"] for edge in batch["edges"])
    assert not any(node["policy_reachable"] for node in batch["nodes"])


def test_theoretical_expansion_preserves_problem_environment_and_random_stream(analysis, problem):
    agent = ObjectAgent(MAP, seed=8)
    env = DeliveryEnv(MAP, Domain(), problem)
    before = deepcopy((problem.to_dict(), env.state, env.history, agent.rng.bit_generator.state))
    sr = agent.navigator.sr_matrix.copy()
    first = analysis.build_theoretical_graph(problem, env.domain, agent.navigator)
    second = analysis.build_theoretical_graph(problem, env.domain, agent.navigator)
    assert first == second
    assert (problem.to_dict(), env.state, env.history, agent.rng.bit_generator.state) == before
    np.testing.assert_array_equal(agent.navigator.sr_matrix, sr)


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
    for item, destination in Domain().matches.items():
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


def test_comparison_uses_schema_constraints_for_real_and_legal_non_greedy_paths(analysis, navigator, problem):
    theory = analysis.build_theoretical_graph(problem, Domain(), navigator)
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

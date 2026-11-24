"""验证理论任务图与仅从真实物理轨迹重建的经验图。"""

import json
from copy import deepcopy
from dataclasses import asdict
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from cognitivemap.agents import BasicAgent, Domain, SpatialMDP
from cognitivemap.environment import Action, DeliveryEnv, Problem, RoomMap

from script.basic_agent.step2_theory import build_theoretical_graph
from script.basic_agent.step5_reconstruct_map import compare_graphs, completed_event, reconstruct_graph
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
    return Problem(INITIAL_STATE, name="cognitive-map-test")


def execute(problem, *, order=None, item_cost=0.0):
    """产生仅含真实动作与状态反馈的逐步日志，不提供 Agent 内部规划。"""
    env = DeliveryEnv(MAP, item_cost=item_cost)
    env.reset(problem)
    agent = BasicAgent(MAP, seed=0, item_cost=item_cost)
    agent.reset(problem)
    if order is None:
        while not env.terminated:
            _, _, _, info = env.step(agent.act(env.state))
            agent.observe(info["record"])
        agent.finish_trial(learn=False)
    else:
        for name, item in order:
            pickup = name == "Pickup"
            entity = item if pickup else problem.matches[item]
            positions = env.state["item_positions"] if pickup else env.state["target_positions"]
            target = positions[entity]
            for direction in shortest_directions(MAP, env.player_pos, target):
                env.step(Action(direction))
            env.step(Action("PICKUP" if pickup else "DELIVER", item))
    trial = {"task_id": problem.name, "steps": [asdict(record) for record in env.history]}
    return env, trial


def progress_of(node):
    return tuple(node["state"]["progress"][item] for item in sorted(node["state"]["progress"]))


def expected_position_graph(problem):
    """独立枚举剩余事件顺序，在目标首次成立处截断，不调用待测建图方法。"""
    initial = problem.initial_state
    items = sorted(initial["progress"])
    events = [
        (name, item)
        for item in items
        for stage, name in ((0, "CollectItem"), (1, "DeliverItem"))
        if initial["progress"][item] <= stage
    ]
    root = tuple(initial["progress"][item] for item in items), initial["player_pos"]
    nodes, edges, paths = {root}, set(), set()
    for order in permutations(events):
        if any(
            initial["progress"][item] == 0 and order.index(("CollectItem", item)) > order.index(("DeliverItem", item))
            for item in items
        ):
            continue
        progress = initial["progress"].copy()
        position = initial["player_pos"]
        prefix = []
        for program, item in order:
            if all(progress[name] == stage for name, stage in problem.goal.items()):
                break
            source = tuple(progress[name] for name in items), position
            position = (
                initial["item_positions"][item]
                if program == "CollectItem"
                else initial["target_positions"][problem.matches[item]]
            )
            progress[item] += 1
            target = tuple(progress[name] for name in items), position
            nodes.add(target)
            edges.add((source, target, program, item))
            prefix.append((program, item))
        if all(progress[name] == stage for name, stage in problem.goal.items()):
            paths.add(tuple(prefix))
    return nodes, edges, paths


def test_theoretical_projection_has_all_27_states_54_edges_and_90_orders(analysis, mdp, problem):
    graph = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp)
    assert graph["progress_nodes"] == 27
    assert graph["progress_edges"] == 54
    assert graph["path_count"] == 90
    assert {progress_of(node) for node in graph["nodes"]} == {
        (a, b, c) for a in range(3) for b in range(3) for c in range(3)
    }
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert progress_of(nodes[graph["root"]]) == (0, 0, 0)
    for edge in graph["edges"]:
        before, after = progress_of(nodes[edge["source"]]), progress_of(nodes[edge["target"]])
        item = ("a", "b", "c").index(edge["item"])
        assert after[item] == before[item] + 1
        assert all(before[index] == after[index] for index in range(3) if index != item)
        assert edge["program"] == ("CollectItem" if before[item] == 0 else "DeliverItem")


def test_theoretical_position_graph_matches_independently_enumerated_event_orders(analysis, mdp, problem):
    graph = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp)
    expected_nodes, expected_edges, paths = expected_position_graph(problem)
    nodes = {node["id"]: node for node in graph["nodes"]}
    actual_nodes = {(progress_of(node), node["state"]["player_pos"]) for node in nodes.values()}
    actual_edges = {
        (
            (progress_of(nodes[edge["source"]]), nodes[edge["source"]]["state"]["player_pos"]),
            (progress_of(nodes[edge["target"]]), nodes[edge["target"]]["state"]["player_pos"]),
            edge["program"],
            edge["item"],
        )
        for edge in graph["edges"]
    }
    assert actual_nodes == expected_nodes and actual_edges == expected_edges
    assert graph["full_nodes"] == len(expected_nodes) == 55
    assert graph["full_edges"] == len(expected_edges) == 102
    assert graph["path_count"] == len(paths) == 90
    assert {node["state"]["player_pos"] for node in nodes.values() if progress_of(node) == (1, 1, 0)} == {
        INITIAL_STATE["item_positions"]["a"],
        INITIAL_STATE["item_positions"]["b"],
    }
    assert all(node["id"] == f'{node["state"]["player_pos"]}:{node["progress"]}' for node in nodes.values())


def test_theory_stores_sr_cost_at_each_source_position_and_keeps_non_greedy_alternatives(analysis, mdp, problem):
    graph = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp, step_cost=0.2, item_cost=0.3)
    nodes = {node["id"]: node for node in graph["nodes"]}
    outgoing = {}
    loads = set()
    for edge in graph["edges"]:
        source, target = nodes[edge["source"]]["state"], nodes[edge["target"]]["state"]
        load = sum(stage == 1 for stage in source["progress"].values())
        loads.add(load)
        expected_steps = mdp.expected_steps(target["player_pos"])[source["player_pos"]]
        assert edge["cost"] == pytest.approx((0.2 + 0.3 * load) * (expected_steps + 1))
        assert edge["target_pos"] == target["player_pos"]
        assert edge["expected_movement_steps"] == pytest.approx(expected_steps)
        outgoing.setdefault(edge["source"], []).append(edge)
    assert loads == {0, 1, 2, 3}
    for candidates in outgoing.values():
        assert sum(edge["selection_probability"] for edge in candidates) == pytest.approx(1)
        minimum = min(edge["cost"] for edge in candidates)
        for edge in candidates:
            assert (edge["selection_probability"] > 0) == np.isclose(edge["cost"], minimum, rtol=1e-12, atol=0)
    reached, support, pending = {graph["root"]}, set(), [graph["root"]]
    for source in pending:
        for edge in outgoing.get(source, []):
            if edge["selection_probability"] == 0:
                continue
            support.add(edge["id"])
            if edge["target"] not in reached:
                reached.add(edge["target"])
                pending.append(edge["target"])
    assert {edge["id"] for edge in graph["edges"] if edge["policy_reachable"]} == support
    assert {node["id"] for node in graph["nodes"] if node["policy_reachable"]} == reached
    assert len(support) < len(graph["edges"])


def test_partial_goal_stops_each_reachable_branch_at_first_completion(analysis, mdp):
    problem = Problem(INITIAL_STATE, goal={"a": 1}, name="stop-at-pickup-a")
    graph = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp)
    expected_nodes, expected_edges, paths = expected_position_graph(problem)
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert {(progress_of(node), node["state"]["player_pos"]) for node in nodes.values()} == expected_nodes
    actual_edges = {
        (
            (progress_of(nodes[edge["source"]]), nodes[edge["source"]]["state"]["player_pos"]),
            (progress_of(nodes[edge["target"]]), nodes[edge["target"]]["state"]["player_pos"]),
            edge["program"],
            edge["item"],
        )
        for edge in graph["edges"]
    }
    assert actual_edges == expected_edges and graph["path_count"] == len(paths)
    goals = {node["id"] for node in nodes.values() if node["state"]["progress"]["a"] == 1}
    assert set(graph["goals"]) == goals and goals
    assert not any(edge["source"] in goals for edge in graph["edges"])
    assert all(node["state"]["progress"]["a"] <= 1 for node in nodes.values())


def test_already_satisfied_goal_exports_only_the_actual_position_node(analysis, mdp):
    initial = deepcopy(INITIAL_STATE)
    initial["progress"]["a"], initial["item_positions"]["a"] = 1, None
    problem = Problem(initial, goal={"a": 1}, name="goal-already-satisfied")
    graph = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp)
    assert graph["root"] == f'{initial["player_pos"]}:100'
    assert graph["goals"] == [graph["root"]]
    assert len(graph["nodes"]) == graph["full_nodes"] == 1
    assert graph["edges"] == [] and graph["path_count"] == 1


def test_theoretical_expansion_does_not_change_problem_environment_sr_or_random_stream(analysis, problem):
    agent = BasicAgent(MAP, seed=8)
    env = DeliveryEnv(MAP)
    env.reset(problem)
    initial = deepcopy((problem.to_dict(), env.state, env.history, agent.rng.bit_generator.state))
    sr = agent.representation.mdp.sr_matrix.copy()
    first = analysis.build_theoretical_graph(problem, Domain(problem.matches), agent.representation.mdp)
    second = analysis.build_theoretical_graph(problem, Domain(problem.matches), agent.representation.mdp)
    assert first == second
    assert (problem.to_dict(), env.state, env.history, agent.rng.bit_generator.state) == initial
    np.testing.assert_array_equal(agent.representation.mdp.sr_matrix, sr)


def test_log_only_reconstruction_preserves_six_bound_programs_and_all_physical_feedback(analysis, problem):
    env, trial = execute(problem, item_cost=0.05)
    original = deepcopy(trial)
    graph = analysis.reconstruct_graph(problem, [trial])
    assert trial == original and "decisions" not in trial
    assert graph["trial_count"] == 1 and graph["program_count"] == 6
    assert len(graph["edges"]) == 6 and len(graph["nodes"]) == 7
    assert sum(edge["count"] for edge in graph["edges"]) == 6
    assert sum(edge["total_steps"] for edge in graph["edges"]) == len(env.history)
    assert sum(edge["total_movement_steps"] for edge in graph["edges"]) == sum(
        record.action.kind in ("UP", "DOWN", "LEFT", "RIGHT") for record in env.history
    )
    assert sum(edge["total_cost"] for edge in graph["edges"]) == pytest.approx(env.total_cost)
    assert sum(edge["total_reward"] for edge in graph["edges"]) == pytest.approx(env.total_reward)
    selected = [(edge["program"], edge["item"]) for edge in graph["edges"]]
    assert selected == [(program, item) for item in ("c", "a", "b") for program in ("CollectItem", "DeliverItem")]
    for edge in graph["edges"]:
        item = edge["item"]
        target = (
            INITIAL_STATE["item_positions"][item]
            if edge["program"] == "CollectItem"
            else INITIAL_STATE["target_positions"][problem.matches[item]]
        )
        assert edge["target_pos"] == target
        assert "executions" not in edge
        assert edge["total_steps"] == edge["total_movement_steps"] + 1


def test_reconstruction_uses_physical_logs_without_program_labels_or_task_models(analysis, problem, monkeypatch):
    """错误的内部标签不能改变经验图；重建阶段也不能调用模型补出边。"""
    _, trial = execute(problem)
    expected = analysis.reconstruct_graph(problem, [trial])
    corrupted_labels = deepcopy(trial)
    corrupted_labels["decisions"] = [{"selected": {"program": "InventedProgram", "item": "unknown"}}]
    corrupted_labels["action_schemas"] = [{"name": "InventedAction", "args": ["unknown", "c999"]}]
    for step in corrupted_labels["steps"]:
        step["action_schema"] = "InventedAction"
    forbidden = Mock(side_effect=AssertionError("经验图不得从 Agent、符号预测或 SR 生成状态与边"))
    monkeypatch.setattr(BasicAgent, "build_cognitive_map", forbidden)
    monkeypatch.setattr(Domain, "result", forbidden)
    monkeypatch.setattr(SpatialMDP, "expected_cost", forbidden)
    assert analysis.reconstruct_graph(problem, [corrupted_labels]) == expected
    forbidden.assert_not_called()


def test_event_detection_requires_matching_action_and_single_progress_change(problem):
    _, trial = execute(problem)
    pickup = deepcopy(next(step for step in trial["steps"] if step["action"]["kind"] == "PICKUP"))
    item = pickup["action"]["item"]
    assert completed_event(pickup) == ("Pickup", item)
    pickup["action_schemas"] = [{"name": "Deliver", "args": [item, "c0"]}]
    assert completed_event(pickup) == ("Pickup", item)
    pickup["action"]["kind"] = "DELIVER"
    assert completed_event(pickup) is None
    pickup["action"]["kind"] = "PICKUP"
    other = next(name for name in problem.matches if name != item)
    pickup["next_state"]["progress"][other] = pickup["state"]["progress"][other] + 1
    assert completed_event(pickup) is None
    pickup["next_state"]["progress"] = deepcopy(pickup["state"]["progress"])
    assert completed_event(pickup) is None


def test_repeated_trial_increases_edge_counts_without_inventing_connections(analysis, problem):
    _, trial = execute(problem)
    single = analysis.reconstruct_graph(problem, [trial])
    repeated = analysis.reconstruct_graph(problem, [trial, deepcopy(trial)])
    assert repeated["trial_count"] == 2 and repeated["program_count"] == 12
    assert repeated["nodes"] == single["nodes"]
    first_edges = {edge["id"]: edge for edge in single["edges"]}
    assert len(repeated["edges"]) == len(first_edges) == 6
    for edge in repeated["edges"]:
        first = first_edges[edge["id"]]
        assert edge["count"] == 2
        for quantity in ("steps", "movement_steps", "cost", "reward"):
            assert edge[f"total_{quantity}"] == pytest.approx(2 * first[f"total_{quantity}"])
            assert edge[f"mean_{quantity}"] == pytest.approx(first[f"mean_{quantity}"])


def test_reconstruction_keeps_different_player_positions_at_the_same_progress(analysis, problem):
    """两条路径到达 110 的位置不同，后续 DeliverItem(a) 属于不同的宏边。"""
    suffix = [("Deliver", "a"), ("Deliver", "b"), ("Pickup", "c"), ("Deliver", "c")]
    _, first = execute(problem, order=[("Pickup", "a"), ("Pickup", "b"), *suffix])
    _, second = execute(problem, order=[("Pickup", "b"), ("Pickup", "a"), *suffix])
    graph = analysis.reconstruct_graph(problem, [first, second])
    nodes = {node["id"]: node for node in graph["nodes"]}
    sources = {node["id"] for node in nodes.values() if progress_of(node) == (1, 1, 0)}
    assert len(sources) == 2
    assert {nodes[key]["state"]["player_pos"] for key in sources} == {
        INITIAL_STATE["item_positions"]["a"],
        INITIAL_STATE["item_positions"]["b"],
    }
    deliveries = [edge for edge in graph["edges"] if edge["source"] in sources and edge["item"] == "a"]
    assert len(deliveries) == 2 and all(edge["program"] == "DeliverItem" and edge["count"] == 1 for edge in deliveries)
    assert len({edge["target"] for edge in deliveries}) == 1
    assert {edge["target_pos"] for edge in deliveries} == {INITIAL_STATE["target_positions"][problem.matches["a"]]}


def test_zero_navigation_program_is_reconstructed_from_its_single_interaction(analysis):
    initial = deepcopy(INITIAL_STATE)
    initial["progress"].update(b=2, c=2)
    for item in ("b", "c"):
        initial["item_positions"][item] = initial["target_positions"][Problem(INITIAL_STATE).matches[item]]
    initial["target_positions"]["goala"] = initial["item_positions"]["a"]
    problem = Problem(initial, name="same-cell-pickup-and-delivery")
    env, trial = execute(problem)
    graph = analysis.reconstruct_graph(problem, [trial])
    assert env.terminated and graph["program_count"] == 2
    collect, deliver = graph["edges"]
    assert collect["program"] == "CollectItem" and deliver["program"] == "DeliverItem"
    assert collect["target_pos"] == deliver["target_pos"]
    assert deliver["total_movement_steps"] == 0 and deliver["total_steps"] == 1
    assert deliver["mean_cost"] == pytest.approx(0.1)
    assert deliver["mean_reward"] == pytest.approx(0.9)
    assert collect["target"] == deliver["source"]


def test_comparison_recognizes_real_legal_greedy_path_and_reports_missing_alternatives(analysis, mdp, problem):
    _, trial = execute(problem)
    theory = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp)
    empirical = analysis.reconstruct_graph(problem, [trial])
    agent = BasicAgent(MAP)
    agent.reset(problem)
    comparison = analysis.compare_graphs(theory, empirical, agent=agent)
    assert comparison["policy_consistency"] == 1 and comparison["observed_programs"] == 6
    for level, total_nodes, total_edges in (("full_state", 55, 102), ("progress_projection", 27, 54)):
        metrics = comparison[level]
        assert metrics["illegal_nodes"] == metrics["illegal_edges"] == []
        assert metrics["theoretical_nodes"] == total_nodes and metrics["theoretical_edges"] == total_edges
        assert metrics["node_coverage"] == pytest.approx(7 / total_nodes)
        assert metrics["edge_coverage"] == pytest.approx(6 / total_edges)
        assert len(metrics["missing_edges"]) == total_edges - 6
    assert comparison["missing_nonpolicy_edges"]
    assert comparison["audited_programs"] == 6
    assert len(comparison["cost_comparisons"]) == 6
    assert len(comparison["execution_audits"]) == 6
    assert all(
        audit["theoretical_cost"] == pytest.approx(audit["stored_cost"]) for audit in comparison["execution_audits"]
    )


def test_comparison_distinguishes_legal_non_greedy_sequence_from_illegal_transition(analysis, mdp, problem):
    order = [(name, item) for name in ("Pickup", "Deliver") for item in ("a", "b", "c")]
    _, trial = execute(problem, order=order)
    theory = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp)
    empirical = analysis.reconstruct_graph(problem, [trial])
    agent = BasicAgent(MAP)
    agent.reset(problem)
    comparison = analysis.compare_graphs(theory, empirical, agent=agent)
    assert comparison["full_state"]["illegal_edges"] == []
    assert comparison["progress_projection"]["illegal_edges"] == []
    assert comparison["policy_consistency"] < 1

    corrupted = deepcopy(empirical)
    bogus = deepcopy(corrupted["edges"][0])
    destination = next(node for node in theory["nodes"] if node["progress"] == "200")
    if destination["id"] not in {node["id"] for node in corrupted["nodes"]}:
        corrupted["nodes"].append(deepcopy(destination))
    bogus.update(
        id="forged-illegal-edge",
        source=theory["root"],
        target=destination["id"],
        progress_before="000",
        progress_after="200",
    )
    corrupted["edges"].append(bogus)
    comparison = analysis.compare_graphs(theory, corrupted, agent=agent)
    assert comparison["full_state"]["illegal_nodes"] == []
    assert comparison["full_state"]["illegal_edges"] == ["forged-illegal-edge"]
    assert comparison["progress_projection"]["illegal_edges"] == [("000", "200")]


def test_comparison_uses_stored_weights_without_requiring_an_sr_auditor(analysis, mdp, problem, monkeypatch):
    _, trial = execute(problem)
    theory = analysis.build_theoretical_graph(problem, Domain(problem.matches), mdp)
    empirical = analysis.reconstruct_graph(problem, [trial])
    forbidden = Mock(side_effect=AssertionError("无 auditor 的比较只读已有图和真实执行统计"))
    monkeypatch.setattr(SpatialMDP, "expected_cost", forbidden)
    comparison = analysis.compare_graphs(theory, empirical)
    assert comparison["full_state"]["illegal_edges"] == []
    assert comparison["policy_consistency"] == 1 and comparison["audited_programs"] == 0
    assert len(comparison["cost_comparisons"]) == 6 and comparison["execution_audits"] == []
    forbidden.assert_not_called()

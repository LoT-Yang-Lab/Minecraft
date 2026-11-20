"""验证理论任务图与仅从真实物理轨迹重建的经验图。"""

import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cognitivemap.delivery import Action, BasicAgent, DeliveryEnv, Domain, Operation, Problem, RoomMap, SRNavigator

from script.basic_agent.step2_theory import build_theoretical_graph
from script.basic_agent.step5_reconstruct_map import compare_graphs, reconstruct_graph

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
    return Problem(INITIAL_STATE, name="cognitive-map-test")


def execute(problem, *, order=None, item_cost=0.0):
    """生成与 env.save 相同的逐步日志；经验重建不提供 Agent 内部决策。"""
    env = DeliveryEnv(MAP, Domain(), problem, item_cost=item_cost)
    agent = BasicAgent(MAP, seed=0)
    if order is None:
        while not env.terminated:
            env.step(agent.act(env))
    else:
        for name, item in order:
            entity = item if name == "Collect" else env.domain.matches[item]
            positions = env.state["item_positions"] if name == "Collect" else env.state["target_positions"]
            target = positions[entity]
            env.start(Operation("Navigate", (f"c{env.player_pos}", f"c{target}")))
            while not env.operation_completed:
                action = min(
                    MAP.actions(env.player_pos),
                    key=lambda candidate: MAP.distances[MAP.move(env.player_pos, candidate), target],
                )
                env.step(action)
            args = (item, f"c{target}") if name == "Collect" else (item, entity, f"c{target}")
            env.start(Operation(name, args))
            env.step(Action.INTERACT)
    steps = []
    for record in env.history:
        payload = asdict(record)
        payload["action"] = record.action.name
        steps.append(payload)
    trial = {"task_id": problem.name, "steps": steps}
    return env, trial


def progress_of(node):
    return tuple(node["state"]["progress"][item] for item in sorted(node["state"]["progress"]))


def test_theoretical_projection_has_all_27_states_54_edges_and_90_orders(analysis, navigator, problem):
    graph = analysis.build_theoretical_graph(problem, Domain(), navigator)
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


def test_complete_state_graph_keeps_positions_that_progress_projection_merges(analysis, navigator, problem):
    graph = analysis.build_theoretical_graph(problem, Domain(), navigator)
    positions = {node["state"]["player_pos"] for node in graph["nodes"] if progress_of(node) == (1, 1, 0)}
    assert positions == {INITIAL_STATE["item_positions"]["a"], INITIAL_STATE["item_positions"]["b"]}
    assert len(graph["nodes"]) > graph["progress_nodes"]


def test_theory_retains_legal_alternatives_but_policy_support_starts_at_root(analysis, navigator, problem):
    graph = analysis.build_theoretical_graph(problem, Domain(), navigator)
    outgoing = {}
    for edge in graph["edges"]:
        outgoing.setdefault(edge["source"], []).append(edge)
    for candidates in outgoing.values():
        assert sum(edge["selection_probability"] for edge in candidates) == pytest.approx(1)
        minimum = min(edge["cost"] for edge in candidates)
        for edge in candidates:
            assert (edge["selection_probability"] > 0) == np.isclose(edge["cost"], minimum, rtol=1e-12, atol=0)
    reached, support = {graph["root"]}, set()
    pending = [graph["root"]]
    while pending:
        source = pending.pop()
        for edge in outgoing.get(source, []):
            if edge["selection_probability"] == 0:
                continue
            support.add(edge["id"])
            if edge["target"] not in reached:
                reached.add(edge["target"])
                pending.append(edge["target"])
    assert {edge["id"] for edge in graph["edges"] if edge["policy_reachable"]} == support
    assert len(support) < len(graph["edges"])


def test_theoretical_expansion_does_not_change_problem_environment_sr_or_random_stream(analysis, problem):
    agent = BasicAgent(MAP, seed=8)
    env = DeliveryEnv(MAP, Domain(), problem)
    initial = deepcopy((problem.to_dict(), env.state, env.history, agent.rng.bit_generator.state))
    sr = agent.navigator.sr_matrix.copy()
    first = analysis.build_theoretical_graph(problem, env.domain, agent.navigator)
    second = analysis.build_theoretical_graph(problem, env.domain, agent.navigator)
    assert first == second
    assert (problem.to_dict(), env.state, env.history, agent.rng.bit_generator.state) == initial
    np.testing.assert_array_equal(agent.navigator.sr_matrix, sr)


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
        record.action != Action.INTERACT for record in env.history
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
            else INITIAL_STATE["target_positions"][Domain().matches[item]]
        )
        assert edge["target_pos"] == target
        assert edge["total_steps"] == edge["total_movement_steps"] + 1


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


def test_zero_navigation_program_is_reconstructed_from_its_single_interaction(analysis):
    initial = deepcopy(INITIAL_STATE)
    initial["progress"].update(b=2, c=2)
    for item in ("b", "c"):
        initial["item_positions"][item] = initial["target_positions"][Domain().matches[item]]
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


def test_comparison_recognizes_real_legal_greedy_path_and_reports_missing_alternatives(analysis, navigator, problem):
    _, trial = execute(problem)
    theory = analysis.build_theoretical_graph(problem, Domain(), navigator)
    empirical = analysis.reconstruct_graph(problem, [trial])
    comparison = analysis.compare_graphs(theory, empirical)
    assert comparison["policy_consistency"] == 1 and comparison["observed_programs"] == 6
    for level in ("full_state", "progress_projection"):
        metrics = comparison[level]
        assert metrics["illegal_nodes"] == metrics["illegal_edges"] == []
        assert 0 < metrics["node_coverage"] < 1 and 0 < metrics["edge_coverage"] < 1
    assert comparison["progress_projection"]["edge_coverage"] == pytest.approx(6 / 54)
    assert comparison["missing_nonpolicy_edges"]
    assert len(comparison["cost_comparisons"]) == 6


def test_comparison_distinguishes_legal_non_greedy_sequence_from_illegal_transition(analysis, navigator, problem):
    order = [(name, item) for name in ("Collect", "Deliver") for item in ("a", "b", "c")]
    _, trial = execute(problem, order=order)
    theory = analysis.build_theoretical_graph(problem, Domain(), navigator)
    empirical = analysis.reconstruct_graph(problem, [trial])
    comparison = analysis.compare_graphs(theory, empirical)
    assert comparison["full_state"]["illegal_edges"] == []
    assert comparison["progress_projection"]["illegal_edges"] == []
    assert comparison["policy_consistency"] < 1

    corrupted = deepcopy(empirical)
    bogus = deepcopy(corrupted["edges"][0])
    bogus.update(id="forged-illegal-edge", source=theory["root"], progress_before="000", progress_after="200")
    corrupted["edges"].append(bogus)
    comparison = analysis.compare_graphs(theory, corrupted)
    assert comparison["full_state"]["illegal_edges"] == ["forged-illegal-edge"]
    assert comparison["progress_projection"]["illegal_edges"] == [("000", "200")]

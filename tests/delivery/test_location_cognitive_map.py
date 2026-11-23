"""位置导向理论图和物理反馈与实际调用区间的重建，使用独立事件枚举作交叉检查。"""

from copy import deepcopy
from dataclasses import asdict
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import pytest

from cognitivemap.delivery.agents import Domain, LocationAgent, SpatialMDP
from cognitivemap.delivery.environment import DeliveryEnv, Problem, RoomMap
from script.location_agent.step2_theory import build_theoretical_graph
from script.location_agent.step5_reconstruct_map import (
    audit_execution,
    build_display_projection,
    build_task_projection,
    compare_graphs,
    compare_projection,
    reconstruct_graph,
)

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "data/maps/rooms_pddl_001"
MAP = RoomMap(json.loads((EXAMPLE / "grid_layout.json").read_text()))
INITIAL = json.loads((EXAMPLE / "problem.json").read_text())["initial_state"]
MATCHES = Problem(INITIAL).matches


@pytest.fixture(scope="module")
def navigator():
    return SpatialMDP(MAP)


@pytest.fixture
def problem():
    return Problem(INITIAL, name="location-cognitive-test")


def signature(node):
    context = node["context"]
    return (
        node["state"]["player_pos"],
        node["progress"],
        context["region"],
        context["room"],
        context["previous_region"],
    )


def independent_boundaries(problem):
    """枚举六事件的720排列，独立检查前提、房间清空和区域清空，避免调用待测展开。"""
    initial = problem.initial_state
    targets = {
        (kind, item): (
            initial["item_positions"][item]
            if kind == "CollectItem"
            else initial["target_positions"][problem.matches[item]]
        )
        for kind in ("CollectItem", "DeliverItem")
        for item in "abc"
    }
    root = (initial["player_pos"], "000", None, None, None)
    nodes, edges, regional_edges, paths = {root}, set(), set(), 0
    for order in permutations(targets):
        progress, source, active_region, room, previous, call_source = (
            dict.fromkeys("abc", 0),
            root,
            None,
            None,
            None,
            root,
        )
        valid, candidate_nodes, candidate_edges, candidate_calls = True, {root}, set(), set()
        for kind, item in order:
            if progress[item] != (0 if kind == "CollectItem" else 1):
                valid = False
                break
            target_pos = targets[kind, item]
            target_room = MAP.cell_rooms[target_pos]
            selected_region = MAP.room_regions[target_room]
            if active_region is None:
                if selected_region == previous:
                    valid = False
                    break
                active_region = selected_region
            if selected_region != active_region or room not in (None, target_room):
                valid = False
                break
            room = target_room
            progress[item] += 1
            work_rooms = {
                MAP.cell_rooms[targets["CollectItem" if value == 0 else "DeliverItem", other]]
                for other, value in progress.items()
                if value != 2
            }
            used_region = active_region
            if not any(MAP.room_regions[work_room] == active_region for work_room in work_rooms):
                previous, active_region, room = active_region, None, None
            elif room not in work_rooms:
                room = None
            target = (
                target_pos,
                "".join(str(progress[other]) for other in "abc"),
                active_region,
                room,
                previous if active_region is None else None,
            )
            candidate_nodes.add(target)
            candidate_edges.add((source, target, used_region, kind, item))
            if active_region is None:
                candidate_calls.add((call_source, target, used_region))
                call_source = target
            source = target
        if valid:
            paths += 1
            nodes.update(candidate_nodes)
            edges.update(candidate_edges)
            regional_edges.update(candidate_calls)
    return nodes, edges, regional_edges, paths


def execute(problem, seed=0):
    env = DeliveryEnv(MAP, item_cost=0.03)
    env.reset(problem)
    agent = LocationAgent(MAP, seed=seed, item_cost=0.03)
    agent.reset(problem)
    while not env.terminated:
        _, _, _, info = env.step(agent.act(env.state))
        agent.observe(info["record"])
    agent.finish_trial(learn=False)
    return (
        env,
        agent,
        {
            "trial_id": "observed",
            "steps": [asdict(record) for record in env.history],
            "region_calls": deepcopy(agent.region_calls),
            "action_schemas": deepcopy(agent.action_schemas),
        },
    )


def test_all_legal_refinements_match_independent_event_enumeration(navigator, problem):
    theory = build_theoretical_graph(problem, Domain(MATCHES), navigator)
    expected_nodes, expected_edges, expected_calls, paths = independent_boundaries(problem)
    full = theory["graphs"]["full"]
    nodes = {node["id"]: node for node in full["nodes"]}
    assert {signature(node) for node in nodes.values()} == expected_nodes
    assert {
        (
            signature(nodes[edge["source"]]),
            signature(nodes[edge["target"]]),
            edge["region"],
            edge["program"],
            edge["item"],
        )
        for edge in full["edges"]
    } == expected_edges
    assert full["path_count"] == paths
    calls = theory["graphs"]["compressed"]
    assert {
        (signature(nodes[edge["source"]]), signature(nodes[edge["target"]]), edge["region"]) for edge in calls["edges"]
    } == expected_calls
    assert all(node["context"]["region"] is None and node["context"]["room"] is None for node in calls["nodes"])


def test_q_changes_region_probabilities_without_removing_non_greedy_edges(navigator, problem):
    initial = deepcopy(problem.initial_state)
    initial["item_positions"]["a"] = MAP.room_cells["L1"][4]
    initial["item_positions"]["b"] = MAP.room_cells["L2"][0]
    problem = Problem(initial, name="non-greedy-legal-refinements")
    theory = build_theoretical_graph(problem, Domain(MATCHES), navigator, q=[2, 0, -1], beta=2)
    graph = theory["graphs"]["full"]
    nodes = {node["id"]: node for node in graph["nodes"]}
    outgoing = {}
    for edge in graph["edges"]:
        outgoing.setdefault(edge["source"], []).append(edge)
    for source, candidates in outgoing.items():
        assert sum(edge["selection_probability"] for edge in candidates) == pytest.approx(1)
        for region in {edge["region"] for edge in candidates}:
            regional = [edge for edge in candidates if edge["region"] == region]
            minimum = min(edge["cost"] for edge in regional)
            for edge in regional:
                assert (edge["selection_probability"] > 0) == np.isclose(edge["cost"], minimum, rtol=1e-12, atol=0)
                context = nodes[source]["context"]
                if context["room"] is not None:
                    assert edge["room"] == context["room"]
                if context["region"] is not None:
                    assert region == context["region"]
    assert any(edge["selection_probability"] == 0 for edge in graph["edges"])
    root_edges = outgoing[graph["root"]]
    available = sorted({edge["region"] for edge in root_edges})
    logits = np.array([2, 0, -1])[[("R1", "R2", "R3").index(region) for region in available]] * 2
    expected = np.exp(logits - logits.max())
    expected /= expected.sum()
    assert [
        sum(edge["selection_probability"] for edge in root_edges if edge["region"] == region) for region in available
    ] == pytest.approx(expected)


def test_region_can_reopen_after_collecting_in_another_region(navigator):
    initial = deepcopy(INITIAL)
    initial["item_positions"] = {
        "a": MAP.room_cells["L1"][4],
        "b": MAP.room_cells["L4"][4],
        "c": MAP.room_cells["L7"][4],
    }
    initial["target_positions"] = {
        "goala": MAP.room_cells["L4"][0],
        "goalb": MAP.room_cells["L1"][0],
        "goalc": MAP.room_cells["L7"][0],
    }
    theory = build_theoretical_graph(Problem(initial), Domain(MATCHES), navigator)
    graph = theory["graphs"]["compressed"]
    outgoing = {}
    for edge in graph["edges"]:
        outgoing.setdefault(edge["source"], []).append(edge)
    paths = [(graph["root"], ())]
    for key, sequence in paths:
        paths.extend((edge["target"], sequence + (edge["region"],)) for edge in outgoing.get(key, []))
    assert any(sequence[:3] == ("R1", "R2", "R1") for _, sequence in paths)


def test_true_logs_recover_context_and_all_feedback_without_candidate_labels(navigator, problem):
    env, agent, trial = execute(problem)
    trial.update(decisions=[{"room": "wrong"}], selections=["wrong"])
    saved = deepcopy(trial)
    empirical = reconstruct_graph(problem, [trial, deepcopy(trial)], MAP)
    assert trial == saved and empirical["incomplete_trials"] == []
    theory = build_theoretical_graph(problem, Domain(MATCHES), navigator, item_cost=0.03)
    comparison = compare_graphs(theory, empirical)
    for level in ("full", "compressed"):
        graph, result = empirical["graphs"][level], comparison["by_level"][level]
        assert sum(edge["total_steps"] for edge in graph["edges"]) == 2 * len(env.history)
        assert sum(edge["total_cost"] for edge in graph["edges"]) == pytest.approx(2 * env.total_cost)
        assert sum(edge["total_reward"] for edge in graph["edges"]) == pytest.approx(2 * env.total_reward)
        assert result["full_state"]["illegal_nodes"] == result["full_state"]["illegal_edges"] == []
        assert result["policy_consistency"] == 1
    assert empirical["graphs"]["full"]["program_count"] == 12
    assert empirical["graphs"]["compressed"]["program_count"] == 2 * len(agent.region_calls)
    audit = audit_execution(problem, [trial], MAP, navigator, item_cost=0.03)
    assert audit["issues"] == [] and audit["navigation_policy_consistency"] == 1


def test_missing_actual_region_calls_do_not_invent_regional_edges(problem):
    _, _, trial = execute(problem)
    trial.pop("region_calls")
    empirical = reconstruct_graph(problem, [trial], MAP)
    assert empirical["incomplete_trials"] == [trial["trial_id"]]
    assert all(graph["edges"] == [] for graph in empirical["graphs"].values())


def test_interaction_without_progress_change_does_not_create_an_empirical_edge(problem):
    _, _, trial = execute(problem)
    stop = next(index + 1 for index, step in enumerate(trial["steps"]) if step["action"]["kind"] == "PICKUP")
    trial["steps"] = trial["steps"][:stop]
    trial["steps"][-1]["next_state"] = deepcopy(trial["steps"][-1]["state"])
    trial["region_calls"] = [{**trial["region_calls"][0], "end_step": stop}]
    empirical = reconstruct_graph(problem, [trial], MAP)
    assert empirical["incomplete_trials"] == [trial["trial_id"]]
    assert all(graph["edges"] == [] for graph in empirical["graphs"].values())


def test_global_partial_goal_closes_call_and_stops_expansion(navigator):
    problem = Problem(INITIAL, goal={"a": 1}, name="partial-goal")
    theory = build_theoretical_graph(problem, Domain(MATCHES), navigator)
    nodes = {node["id"]: node for node in theory["graphs"]["full"]["nodes"]}
    for edge in theory["graphs"]["full"]["edges"]:
        assert nodes[edge["source"]]["state"]["progress"]["a"] != 1
    complete = [node for node in nodes.values() if node["state"]["progress"]["a"] == 1]
    assert complete and all(node["context"]["region"] is None for node in complete)
    env, _, trial = execute(problem)
    empirical = reconstruct_graph(problem, [trial], MAP)
    assert env.terminated and empirical["incomplete_trials"] == []
    assert compare_graphs(theory, empirical)["by_level"]["compressed"]["full_state"]["illegal_edges"] == []


def test_audit_detects_wrong_action_domain_and_region_switch(navigator, problem):
    _, _, trial = execute(problem)
    corrupted = deepcopy(trial)
    corrupted["action_schemas"][0]["region"] = "wrong"
    first_call = corrupted["region_calls"][0]
    remainder = {**first_call, "start_step": 1}
    first_call["end_step"] = 1
    corrupted["region_calls"].insert(1, remainder)
    issues = audit_execution(problem, [corrupted], MAP, navigator, item_cost=0.03)["issues"]
    assert {row["kind"] for row in issues} >= {"movement_domain", "region_commitment"}


def test_document_cyclic_layout_has_17_nodes_and_27_colored_regional_edges(navigator):
    initial = deepcopy(INITIAL)
    initial["item_positions"] = dict(zip("abc", (MAP.room_cells[room][4] for room in ("L1", "L4", "L7"))))
    initial["target_positions"] = dict(
        zip(("goala", "goalb", "goalc"), (MAP.room_cells[room][4] for room in ("L4", "L7", "L1")))
    )
    graph = build_theoretical_graph(Problem(initial), Domain(MATCHES), navigator)["graphs"]["compressed"]
    projected_nodes = {node["progress"] for node in graph["nodes"]}
    projected_edges = {(edge["progress_before"], edge["progress_after"], edge["region"]) for edge in graph["edges"]}
    assert len(projected_nodes) == 17 and len(projected_edges) == 27
    assert [sum(region == selected for _, _, region in projected_edges) for selected in ("R1", "R2", "R3")] == [9, 9, 9]


def test_family_display_always_uses_all_saved_tasks_despite_reference(navigator, problem):
    _, _, trial = execute(problem)
    empirical = reconstruct_graph(problem, [trial, deepcopy(trial)], MAP)
    theory = build_theoretical_graph(problem, Domain(MATCHES), navigator, item_cost=0.03)
    reference = build_task_projection(theory, empirical)
    aggregate = deepcopy(reference)
    aggregate["compressed"]["theoretical_edges"].append({"source": "000", "target": "222", "region": "R3"})
    summary = {
        "by_level": {level: {"projection": graph} for level, graph in aggregate.items()},
        "totals": {"trials": 1000},
        "scope": {"task_count": 100, "repeats": 10},
        "reference_task": {
            "task_id": problem.name,
            "repeat_count": 2,
            "by_level": {level: {"projection": graph} for level, graph in reference.items()},
        },
    }
    original = deepcopy(summary)
    display = build_display_projection(summary)
    assert summary == original
    assert display["task_id"] is None and display["trial_count"] == 1000
    assert display["scope"] == "cyclic_task_family"
    assert display["task_count"] == 100 and display["repeats_per_task"] == 10
    assert display["compressed"] == aggregate["compressed"]
    assert display["compressed"] != reference["compressed"]
    assert display["projection_comparison"]["compressed"]["exact_match"] is False
    without_reference = deepcopy(summary)
    without_reference.pop("reference_task")
    assert build_display_projection(without_reference) == display
    for level in ("full", "compressed"):
        outgoing = {}
        for edge in display[level]["observed_edges"]:
            outgoing[edge["source"]] = outgoing.get(edge["source"], 0) + edge["frequency"]
        assert all(value == pytest.approx(1) for value in outgoing.values())


def test_projection_comparison_requires_same_nodes_and_region_colored_edges():
    projection = {
        "theoretical_nodes": ["000", "100", "110"],
        "observed_nodes": ["000", "100", "010"],
        "theoretical_edges": [
            {"source": "000", "target": "100", "region": "R1"},
            {"source": "100", "target": "110", "region": "R2"},
        ],
        "observed_edges": [
            {"source": "000", "target": "100", "region": "R1", "count": 3},
            {"source": "100", "target": "110", "region": "R3", "count": 2},
        ],
    }
    comparison = compare_projection(projection)
    assert comparison["missing_nodes"] == ["110"] and comparison["extra_nodes"] == ["010"]
    assert comparison["missing_edges"] == [{"source": "100", "target": "110", "region": "R2"}]
    assert comparison["extra_edges"] == [{"source": "100", "target": "110", "region": "R3"}]
    assert comparison["node_coverage"] == pytest.approx(2 / 3)
    assert comparison["edge_coverage"] == 0.5 and not comparison["exact_match"]
    projection["observed_nodes"] = projection["theoretical_nodes"].copy()
    projection["observed_edges"] = deepcopy(projection["theoretical_edges"])
    assert compare_projection(projection)["exact_match"] is True

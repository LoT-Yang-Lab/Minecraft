"""第五步：只从真实物理日志重建认知地图，比较理论并保存显示数据。"""

import argparse
from collections import Counter
from copy import deepcopy
import gzip
from itertools import groupby
import json
import numpy as np

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.delivery import Action, Domain, Operation, Problem, RoomMap, SRNavigator
from script.basic_agent.step5_reconstruct_map import compare_graphs as compare_basic_graphs
from script.location_agent.step2_theory import _after_interaction, _edge, _node, _work

LEVELS = ("full", "compressed")


def reconstruct_graph(problem, trials, room_map, domain=None):
    """仅从任务、环境状态和真实物理步恢复区域调用；不读取Agent决策记录。"""
    domain = Domain() if domain is None else domain
    root = _node(problem.initial_state)
    graphs = {
        level: {
            "task_id": problem.name,
            "root": root["id"],
            "nodes": {root["id"]: root},
            "edges": {},
            "trial_count": 0,
            "program_count": 0,
            "metadata": {"source": "physical_execution_log", "level": level},
        }
        for level in ("full", "compressed")
    }
    incomplete = []

    def record_edge(level, source, target, region, program, item, segment):
        graph = graphs[level]
        graph["nodes"].setdefault(source["id"], source)
        graph["nodes"].setdefault(target["id"], target)
        edge = _edge(source, target, region, program, item)
        if edge["id"] not in graph["edges"]:
            edge.update(count=0, total_movement_steps=0, total_steps=0, total_cost=0.0, total_reward=0.0)
            graph["edges"][edge["id"]] = edge
        aggregate = graph["edges"][edge["id"]]
        aggregate["count"] += 1
        aggregate["total_movement_steps"] += sum(step["operation"]["name"] == "Navigate" for step in segment)
        aggregate["total_steps"] += len(segment)
        aggregate["total_cost"] += sum(step["cost"] for step in segment)
        aggregate["total_reward"] += sum(step["reward"] for step in segment)
        graph["program_count"] += 1

    for trial in trials:
        for graph in graphs.values():
            graph["trial_count"] += 1
        source, call_source, segment, call_segment = root, root, [], []
        for step in trial["steps"]:
            segment.append(step)
            call_segment.append(step)
            operation = step["operation"]
            if operation["name"] not in ("Collect", "Deliver") or not step["operation_completed"]:
                continue
            region = segment[0]["region"]
            room = source["context"]["room"] or room_map.cell_rooms[step["next_state"]["player_pos"]]
            target = _after_interaction(step["next_state"], region, room, room_map, domain.matches, problem.goal)
            program = "CollectItem" if operation["name"] == "Collect" else "DeliverItem"
            record_edge("full", source, target, region, program, operation["args"][0], segment)
            source, segment = target, []
            if target["context"]["region"] is None:
                record_edge("compressed", call_source, target, region, "WorkInRegion", None, call_segment)
                call_source, call_segment = target, []
        if segment or call_segment:
            incomplete.append(trial.get("trial_id", problem.name))
    for graph in graphs.values():
        graph["nodes"] = list(graph["nodes"].values())
        graph["edges"] = list(graph["edges"].values())
        for edge in graph["edges"]:
            for quantity in ("movement_steps", "steps", "cost", "reward"):
                edge[f"mean_{quantity}"] = edge[f"total_{quantity}"] / edge["count"]
    return {"task_id": problem.name, "graphs": graphs, "incomplete_trials": incomplete}


def compare_graphs(theory, empirical):
    """完整执行上下文与整次区域调用分别比较，进度投影不替代完整态校验。"""
    return {
        "task_id": theory["task_id"],
        "by_level": {
            level: compare_basic_graphs(theory["graphs"][level], empirical["graphs"][level])
            for level in ("full", "compressed")
        },
        "incomplete_trials": empirical["incomplete_trials"],
    }


def audit_execution(problem, trials, room_map, navigator, step_cost=0.1, item_cost=0.0, domain=None):
    """逐步核对真实日志的区域/房间承诺、实际移动、SR动作支持和反馈归属。"""
    domain = Domain() if domain is None else domain
    issues, movement_steps, consistent_moves = [], 0, 0
    for trial in trials:
        expected_state, context = deepcopy(problem.initial_state), _node(problem.initial_state)["context"]
        active_region = None
        for index, record in enumerate(trial["steps"]):

            def issue(kind):
                issues.append({"trial_id": trial.get("trial_id", problem.name), "step": index, "kind": kind})

            state, operation, region = record["state"], record["operation"], record["region"]
            if state != expected_state:
                issue("state_continuity")
            if active_region is None:
                available = {work["region"] for work in _work(state, room_map, domain.matches)}
                available.discard(context["previous_region"])
                if region not in available:
                    issue("unavailable_region")
                active_region = region
            elif region != active_region:
                issue("region_commitment")
            movement_region = active_region if state["player_pos"] in room_map.region_cells[active_region] else "all"
            if record["movement_region"] != movement_region:
                issue("movement_domain")
            load = sum(value == 1 for value in state["progress"].values())
            expected_cost = step_cost + item_cost * load
            if not np.isclose(record["cost"], expected_cost) or record["load"] != load:
                issue("step_cost")
            if operation["name"] == "Navigate":
                movement_steps += 1
                action = Action[record["action"]]
                target = int(operation["args"][1][1:])
                permitted = room_map.actions(state["player_pos"], movement_region)
                if action not in permitted:
                    issue("illegal_navigation")
                    next_state = record["next_state"]
                else:
                    next_state = deepcopy(state)
                    next_state["player_pos"] = room_map.move(state["player_pos"], action, movement_region)
                    probabilities = navigator.action_probabilities(
                        state["player_pos"], target, step_cost, item_cost, load, region=active_region
                    )
                    if probabilities[action] > 0:
                        consistent_moves += 1
                    else:
                        issue("non_sr_action")
                if target not in room_map.region_cells[active_region]:
                    issue("target_outside_region")
                if record["operation_completed"] != (next_state["player_pos"] == target):
                    issue("navigation_completion")
                expected_reward = -expected_cost
            else:
                op = Operation(operation["name"], tuple(operation["args"]))
                if record["action"] != "INTERACT" or not domain.applicable(state, op):
                    issue("illegal_interaction")
                    next_state = record["next_state"]
                else:
                    next_state = domain.apply(state, op)
                target_room = room_map.cell_rooms[state["player_pos"]]
                if room_map.room_regions[target_room] != active_region:
                    issue("interaction_region")
                if context["room"] not in (None, target_room):
                    issue("room_commitment")
                node = _after_interaction(
                    next_state, active_region, context["room"] or target_room, room_map, domain.matches, problem.goal
                )
                context = node["context"]
                if context["region"] is None:
                    active_region = None
                expected_reward = 1.0 - expected_cost
            if next_state != record["next_state"]:
                issue("state_effect")
            if not np.isclose(record["reward"], expected_reward):
                issue("step_reward")
            expected_state = record["next_state"]
    return {
        "issues": issues,
        "movement_steps": movement_steps,
        "consistent_moves": consistent_moves,
        "navigation_policy_consistency": consistent_moves / movement_steps if movement_steps else 1.0,
    }


def build_task_projection(theory, empirical):
    """同一任务的两种尺度独立投影，经验频率只使用该任务的真实出边计数。"""
    projections = {}
    for level in ("full", "compressed"):
        expected, observed = theory["graphs"][level], empirical["graphs"][level]
        expected_edges, supported, actual_edges = {}, {}, {}
        for edge in expected["edges"]:
            key = edge["progress_before"], edge["progress_after"], edge["region"]
            expected_edges[key] = {"source": key[0], "target": key[1], "region": key[2]}
            if edge["policy_reachable"]:
                supported[key] = expected_edges[key].copy()
        for edge in observed["edges"]:
            key = edge["progress_before"], edge["progress_after"], edge["region"]
            if key not in actual_edges:
                actual_edges[key] = {"source": key[0], "target": key[1], "region": key[2], "count": 0}
            actual_edges[key]["count"] += edge["count"]
        outgoing = {}
        for edge in actual_edges.values():
            outgoing[edge["source"]] = outgoing.get(edge["source"], 0) + edge["count"]
        for edge in actual_edges.values():
            edge["frequency"] = edge["count"] / outgoing[edge["source"]]
        projections[level] = {
            "theoretical_nodes": sorted({node["progress"] for node in expected["nodes"]}),
            "theoretical_edges": [expected_edges[key] for key in sorted(expected_edges)],
            "observed_nodes": sorted({node["progress"] for node in observed["nodes"]}),
            "observed_edges": [actual_edges[key] for key in sorted(actual_edges)],
            "policy_supported_edges": [supported[key] for key in sorted(supported)],
        }
    return projections


def build_display_projection(summary):
    """主图只比较本批循环任务的共同进度图，代表轨迹不参与主图范围选择。"""
    displays = {level: deepcopy(summary["by_level"][level]["projection"]) for level in ("full", "compressed")}
    scope = summary["scope"]
    displays.update(
        task_id=None,
        task_count=scope["task_count"],
        trial_count=summary["totals"]["trials"],
        repeats_per_task=scope["repeats"],
        scope="cyclic_task_family",
        projection_comparison={level: compare_projection(displays[level]) for level in ("full", "compressed")},
    )
    return displays


def compare_projection(projection):
    """比较进度＋区域的精确集合；不将投影覆盖率解释为完整状态图覆盖率。"""
    expected_nodes, observed_nodes = set(projection["theoretical_nodes"]), set(projection["observed_nodes"])
    expected_edges = {(edge["source"], edge["target"], edge["region"]) for edge in projection["theoretical_edges"]}
    observed_edges = {(edge["source"], edge["target"], edge["region"]) for edge in projection["observed_edges"]}
    return {
        "theoretical_node_count": len(expected_nodes),
        "observed_node_count": len(observed_nodes),
        "theoretical_edge_count": len(expected_edges),
        "observed_edge_count": len(observed_edges),
        "missing_nodes": sorted(expected_nodes - observed_nodes),
        "extra_nodes": sorted(observed_nodes - expected_nodes),
        "missing_edges": [
            {"source": source, "target": target, "region": region}
            for source, target, region in sorted(expected_edges - observed_edges)
        ],
        "extra_edges": [
            {"source": source, "target": target, "region": region}
            for source, target, region in sorted(observed_edges - expected_edges)
        ],
        "node_coverage": len(expected_nodes & observed_nodes) / len(expected_nodes),
        "edge_coverage": len(expected_edges & observed_edges) / len(expected_edges),
        "exact_match": expected_nodes == observed_nodes and expected_edges == observed_edges,
    }


def rebuild_analysis(data_dir):
    """经验图先由物理步独立恢复，再与理论逐任务比较，最后只在显示层合并进度。"""
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    room_map, domain = RoomMap(shared["layout"]), Domain(shared["matches"])
    settings = shared["configuration"]
    navigator = SRNavigator(room_map, settings["gamma"], settings["arrival_reward"])
    with (data_dir / "tasks.jsonl").open(encoding="utf-8") as task_file:
        tasks = {row["name"]: Problem(**row) for row in map(json.loads, task_file)}
    # 首任务只供轨迹示例；认知地图始终聚合本文件中的全部任务。
    reference_task = {
        "task_id": next(iter(tasks)),
        "repeat_count": 0,
        "selection_rule": "任务文件中的第一题、第一条真实执行；不按覆盖率挑选",
        "scope": "single_example_trajectory",
    }
    aggregates = {
        level: {
            "theoretical_nodes": set(),
            "theoretical_edges": {},
            "supported_edges": {},
            "observed_nodes": set(),
            "observed_edges": {},
            "full": Counter(),
            "counts": Counter(),
            "coverage": [],
        }
        for level in LEVELS
    }
    totals, comparisons, event_sequences, region_sequences = Counter(), [], Counter(), Counter()

    def edge_key(edge):
        return edge["progress_before"], edge["progress_after"], edge["region"]

    def projected_edge(key):
        source, target, region = key
        return {"source": source, "target": target, "region": region}

    def add_observation(aggregate, graph, trial):
        aggregate["observed_nodes"].update(node["progress"] for node in graph["nodes"])
        for edge in graph["edges"]:
            key = edge_key(edge)
            if key not in aggregate["observed_edges"]:
                aggregate["observed_edges"][key] = {
                    **projected_edge(key),
                    "count": 0,
                    "total_cost": 0.0,
                    "total_movement_steps": 0,
                    "source_trials": [],
                }
            for field in ("count", "total_cost", "total_movement_steps"):
                aggregate["observed_edges"][key][field] += edge[field]
            aggregate["observed_edges"][key]["source_trials"].append(
                {"task_id": trial["task_id"], "trial_id": trial["trial_id"], "count": edge["count"]}
            )

    with (
        gzip.open(data_dir / "trials.jsonl.gz", "rt", encoding="utf-8") as logs,
        gzip.open(data_dir / "theoretical_graphs.jsonl.gz", "rt", encoding="utf-8") as theories,
        gzip.open(data_dir / "empirical_graphs.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as empirical_file,
    ):
        for task_index, (task_id, group) in enumerate(groupby(map(json.loads, logs), key=lambda row: row["task_id"])):
            trials, problem = list(group), tasks[task_id]
            empirical = reconstruct_graph(problem, trials, room_map, domain)
            empirical_file.write(json.dumps(empirical, ensure_ascii=False, separators=(",", ":")) + "\n")
            theory = json.loads(next(theories))
            assert theory["task_id"] == task_id
            if task_id == reference_task["task_id"]:
                reference_task["repeat_count"] = len(trials)
                reference_task["problem"] = problem.to_dict()
                reference_task["reference_trial_id"] = trials[0]["trial_id"]
                (data_dir / "reference_trial.json").write_text(
                    json.dumps({"problem": problem.to_dict(), "trial": trials[0]}, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            comparison = compare_graphs(theory, empirical)
            audit = audit_execution(
                problem, trials, room_map, navigator, settings["step_cost"], settings["item_cost"], domain
            )
            comparison["execution_audit"] = audit
            comparisons.append(comparison)
            totals.update(
                execution_issues=len(audit["issues"]),
                navigation_steps=audit["movement_steps"],
                consistent_navigation_steps=audit["consistent_moves"],
            )
            totals["incomplete_calls"] += len(empirical["incomplete_trials"])
            for level in LEVELS:
                expected, actual, aggregate = theory["graphs"][level], empirical["graphs"][level], aggregates[level]
                legal_ids = {edge["id"] for edge in expected["edges"]}
                policy_ids = {edge["id"] for edge in expected["edges"] if edge["policy_reachable"]}
                greedy_ids = {edge["id"] for edge in expected["edges"] if edge["selection_probability"] > 0}
                actual_ids = {edge["id"] for edge in actual["edges"]}
                expected_nodes = {node["id"] for node in expected["nodes"]}
                actual_nodes = {node["id"] for node in actual["nodes"]}
                aggregate["full"].update(
                    theoretical_nodes=len(expected_nodes),
                    theoretical_edges=len(legal_ids),
                    policy_edges=len(policy_ids),
                    observed_legal_nodes=len(expected_nodes & actual_nodes),
                    observed_legal_edges=len(legal_ids & actual_ids),
                    observed_policy_edges=len(policy_ids & actual_ids),
                    illegal_nodes=len(actual_nodes - expected_nodes),
                    illegal_edges=len(actual_ids - legal_ids),
                )
                aggregate["counts"]["programs"] += sum(edge["count"] for edge in actual["edges"])
                aggregate["counts"]["policy_consistent_choices"] += sum(
                    edge["count"] for edge in actual["edges"] if edge["id"] in greedy_ids
                )
                aggregate["theoretical_nodes"].update(node["progress"] for node in expected["nodes"])
                for edge in expected["edges"]:
                    key = edge_key(edge)
                    aggregate["theoretical_edges"][key] = projected_edge(key)
                    if edge["policy_reachable"]:
                        aggregate["supported_edges"][key] = projected_edge(key)
            for trial in trials:
                observed = reconstruct_graph(problem, [trial], room_map, domain)
                event_sequences[
                    tuple(
                        f"{step['operation']['name']}({step['operation']['args'][0]})"
                        for step in trial["steps"]
                        if step["operation"]["name"] in ("Collect", "Deliver") and step["operation_completed"]
                    )
                ] += 1
                call_edges = observed["graphs"]["compressed"]["edges"]
                inferred_regions = tuple(edge["region"] for edge in call_edges)
                region_sequences[inferred_regions] += 1
                recorded_regions = tuple(call["region"] for call in trial.get("region_calls", []))
                totals.update(
                    trials=1,
                    completed=int(trial["terminated"]),
                    physical_steps=trial["total_steps"],
                    total_cost=trial["total_cost"],
                    total_reward=trial["total_reward"],
                    region_call_mismatches=int(inferred_regions != recorded_regions),
                )
                for level, aggregate in aggregates.items():
                    add_observation(aggregate, observed["graphs"][level], trial)
                    aggregate["coverage"].append(
                        {
                            "trial": totals["trials"],
                            "tasks_seen": task_index + 1,
                            "_observed_nodes": set(aggregate["observed_nodes"]),
                            "_observed": set(aggregate["observed_edges"]),
                        }
                    )
    summary = {
        "configuration": settings,
        "scope": {
            "name": "aggregate_cyclic_progress_projection",
            "task_count": len(tasks),
            "trial_count": totals["trials"],
            "repeats": settings["repeats"],
            "repeats_per_task": settings["repeats"],
            "task_ids": list(tasks),
            "theoretical_scope": "同一批保存任务的全部合法节点与边的进度＋区域投影并集",
            "observed_scope": "同一批保存任务的全部真实trial独立重建后投影并集",
        },
        "by_level": {},
        "reference_task": reference_task,
    }
    for level, aggregate in aggregates.items():
        expected_nodes, actual_nodes = aggregate["theoretical_nodes"], aggregate["observed_nodes"]
        expected, actual, supported = (
            aggregate["theoretical_edges"],
            aggregate["observed_edges"],
            aggregate["supported_edges"],
        )
        counts, full = aggregate["counts"], aggregate["full"]
        outgoing = Counter()
        for edge in actual.values():
            outgoing[edge["source"]] += edge["count"]
        for edge in actual.values():
            edge.update(
                frequency=edge["count"] / outgoing[edge["source"]],
                mean_cost=edge["total_cost"] / edge["count"],
                mean_movement_steps=edge["total_movement_steps"] / edge["count"],
            )
        # 曲线的分母固定为这批全部任务的最终理论并集，而不是已看过任务的局部理论图。
        for row in aggregate["coverage"]:
            observed_edges, observed_nodes = row.pop("_observed"), row.pop("_observed_nodes")
            row.update(
                node_count=len(observed_nodes & expected_nodes),
                edge_count=len(observed_edges & expected.keys()),
                theoretical_node_count=len(expected_nodes),
                theoretical_edge_count=len(expected),
                node_coverage=len(observed_nodes & expected_nodes) / len(expected_nodes),
                edge_coverage=len(observed_edges & expected.keys()) / len(expected),
                policy_supported_observed_count=len(observed_edges & supported.keys()),
            )
        counts.update(
            node_coverage=len(expected_nodes & actual_nodes) / len(expected_nodes),
            edge_coverage=len(expected.keys() & actual.keys()) / len(expected),
            policy_edge_coverage=len(supported.keys() & actual.keys()) / len(supported) if supported else 1,
            illegal_nodes=full["illegal_nodes"],
            illegal_edges=full["illegal_edges"],
            policy_consistency=counts["policy_consistent_choices"] / counts["programs"],
        )
        full.update(
            node_coverage=full["observed_legal_nodes"] / full["theoretical_nodes"],
            edge_coverage=full["observed_legal_edges"] / full["theoretical_edges"],
            policy_edge_coverage=full["observed_policy_edges"] / full["policy_edges"] if full["policy_edges"] else 1,
        )
        summary["by_level"][level] = {
            "totals": dict(counts),
            "full_state_totals": dict(full),
            "coverage": aggregate["coverage"],
            "comparison": {
                "missing_nodes": sorted(expected_nodes - actual_nodes),
                "extra_nodes": sorted(actual_nodes - expected_nodes),
                "missing_edges": [expected[key] for key in sorted(expected.keys() - actual.keys())],
                "extra_edges": [projected_edge(key) for key in sorted(actual.keys() - expected.keys())],
                "exact_match": expected_nodes == actual_nodes and expected.keys() == actual.keys(),
            },
            "projection": {
                "theoretical_nodes": sorted(expected_nodes),
                "theoretical_edges": [expected[key] for key in sorted(expected)],
                "observed_nodes": sorted(actual_nodes),
                "observed_edges": [actual[key] for key in sorted(actual)],
                "policy_supported_edges": [supported[key] for key in sorted(supported)],
            },
        }
    totals.update(
        illegal_edges=sum(aggregate["full"]["illegal_edges"] for aggregate in aggregates.values()),
        distinct_event_sequences=len(event_sequences),
        distinct_region_sequences=len(region_sequences),
        navigation_policy_consistency=totals["consistent_navigation_steps"] / totals["navigation_steps"],
    )
    summary.update(
        totals=dict(totals),
        event_sequences=[{"sequence": list(key), "count": count} for key, count in event_sequences.most_common()],
        region_sequences=[{"sequence": list(key), "count": count} for key, count in region_sequences.most_common()],
    )
    payloads = (
        ("summary.json", summary),
        ("comparisons.json", comparisons),
        ("coverage.json", {level: result["coverage"] for level, result in summary["by_level"].items()}),
        (
            "projection_differences.json",
            {
                "scope": summary["scope"],
                "by_level": {level: result["comparison"] for level, result in summary["by_level"].items()},
            },
        ),
    )
    for name, payload in payloads:
        (data_dir / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    displays = build_display_projection(summary)
    (data_dir / "display_projections.json").write_text(
        json.dumps(displays, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    aggregate_displays = {level: result["projection"] for level, result in summary["by_level"].items()}
    aggregate_displays.update(
        scope="aggregate_all_tasks",
        task_id=None,
        task_count=summary["scope"]["task_count"],
        trial_count=summary["totals"]["trials"],
        repeats=summary["scope"]["repeats"],
    )
    (data_dir / "aggregate_projections.json").write_text(
        json.dumps(aggregate_displays, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/location_cognitive_map/cyclic")
    args = parser.parse_args()
    summary = rebuild_analysis(args.data_dir)
    print(f"完成 {summary['totals']['completed']} 局，非法边 {summary['totals']['illegal_edges']}")
    print("经验图与比较结果已保存：", args.data_dir)


if __name__ == "__main__":
    main()

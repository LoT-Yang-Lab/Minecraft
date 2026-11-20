"""步骤5：只从真实日志重建 Basic 认知图，随后读取理论图进行比较。"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from collections import Counter
import gzip
from itertools import groupby

from cognitivemap.delivery import Problem
from script.basic_agent.step2_theory import _edge, _node


def reconstruct_graph(problem, trials):
    """只从实际逐步日志，在交互完成处合并导航与取送，汇总观察到的边。

    不读取决策记录，不调用领域规则、SR 或理论图；零步 Navigate 无逐步
    记录，此时仍直接以交互前盘面作为程序开始状态。
    """
    root = _node(problem.initial_state)
    nodes = {root["id"]: root}
    edges = {}
    trial_count = program_count = 0
    for trial in trials:
        trial_count += 1
        segment = []
        for record in trial["steps"]:
            segment.append(record)
            operation = record["operation"]
            if operation["name"] not in ("Collect", "Deliver") or not record["operation_completed"]:
                continue
            source = _node(segment[0]["state"])
            target = _node(record["next_state"])
            nodes.setdefault(source["id"], source)
            nodes.setdefault(target["id"], target)
            program = "CollectItem" if operation["name"] == "Collect" else "DeliverItem"
            item = operation["args"][0]
            edge = _edge(source, target, program, item)
            if edge["id"] not in edges:
                edge.update(
                    count=0,
                    total_movement_steps=0,
                    total_steps=0,
                    total_cost=0.0,
                    total_reward=0.0,
                )
                edges[edge["id"]] = edge
            edge = edges[edge["id"]]
            edge["count"] += 1
            edge["total_movement_steps"] += sum(r["operation"]["name"] == "Navigate" for r in segment)
            edge["total_steps"] += len(segment)
            edge["total_cost"] += sum(r["cost"] for r in segment)
            edge["total_reward"] += sum(r["reward"] for r in segment)
            program_count += 1
            segment = []
    for edge in edges.values():
        for quantity in ("movement_steps", "steps", "cost", "reward"):
            edge[f"mean_{quantity}"] = edge[f"total_{quantity}"] / edge["count"]
    return {
        "task_id": problem.name,
        "root": root["id"],
        "nodes": list(nodes.values()),
        "edges": list(edges.values()),
        "trial_count": trial_count,
        "program_count": program_count,
        "metadata": {"level": "macro_program_boundary", "source": "physical_execution_log"},
    }


def compare_graphs(theory, empirical):
    """分别比较完整状态和进度投影，策略统计按真实程序执行次数加权。"""
    theoretical_nodes = {node["id"]: node for node in theory["nodes"]}
    theoretical_edges = {edge["id"]: edge for edge in theory["edges"]}
    observed_nodes = {node["id"]: node for node in empirical["nodes"]}
    observed_edges = {edge["id"]: edge for edge in empirical["edges"]}
    policy_edges = {key for key, edge in theoretical_edges.items() if edge["policy_reachable"]}
    actual_count = sum(edge["count"] for edge in observed_edges.values())
    consistent = sum(
        edge["count"]
        for key, edge in observed_edges.items()
        if key in theoretical_edges and theoretical_edges[key]["selection_probability"] > 0
    )

    def coverage(expected_nodes, actual_nodes, expected_edges, actual_edges):
        return {
            "theoretical_nodes": len(expected_nodes),
            "observed_nodes": len(actual_nodes),
            "theoretical_edges": len(expected_edges),
            "observed_edges": len(actual_edges),
            "node_coverage": len(expected_nodes & actual_nodes) / len(expected_nodes),
            "edge_coverage": len(expected_edges & actual_edges) / len(expected_edges) if expected_edges else 1.0,
            "illegal_nodes": sorted(actual_nodes - expected_nodes),
            "illegal_edges": sorted(actual_edges - expected_edges),
        }

    full = coverage(set(theoretical_nodes), set(observed_nodes), set(theoretical_edges), set(observed_edges))
    projected = coverage(
        {node["progress"] for node in theoretical_nodes.values()},
        {node["progress"] for node in observed_nodes.values()},
        {(edge["progress_before"], edge["progress_after"]) for edge in theoretical_edges.values()},
        {(edge["progress_before"], edge["progress_after"]) for edge in observed_edges.values()},
    )
    full["illegal_edge_details"] = [observed_edges[key] for key in full["illegal_edges"]]
    costs = []
    for key in sorted(set(theoretical_edges) & set(observed_edges)):
        expected, observed = theoretical_edges[key], observed_edges[key]
        costs.append(
            {
                "edge_id": key,
                "count": observed["count"],
                "theoretical_cost": expected["cost"],
                "empirical_mean_cost": observed["mean_cost"],
                "difference": observed["mean_cost"] - expected["cost"],
            }
        )
    return {
        "task_id": theory["task_id"],
        "full_state": full,
        "progress_projection": projected,
        "policy_edges": len(policy_edges),
        "observed_policy_edges": len(policy_edges & set(observed_edges)),
        "policy_edge_coverage": len(policy_edges & set(observed_edges)) / len(policy_edges) if policy_edges else 1.0,
        "policy_consistency": consistent / actual_count if actual_count else None,
        "observed_programs": actual_count,
        "missing_policy_edges": sorted(policy_edges - set(observed_edges)),
        "missing_nonpolicy_edges": sorted(set(theoretical_edges) - policy_edges - set(observed_edges)),
        "cost_comparisons": costs,
    }


def rebuild_analysis(data_dir):
    """从磁盘日志独立重建，随后才读取理论图进行比较和投影汇总。"""
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    with (data_dir / "tasks.jsonl").open(encoding="utf-8") as task_file:
        tasks = {payload["name"]: Problem(**payload) for payload in map(json.loads, task_file)}
    theoretical_nodes, observed_nodes = set(), set()
    theoretical_edges, supported_edges, observed_edges = {}, {}, {}
    coverage, by_task = [], []
    totals = Counter()
    full = Counter()
    program_sequences = Counter()

    def projection_edge(edge):
        return edge["progress_before"], edge["progress_after"], edge["program"], edge["item"]

    def projected_record(key):
        source, target, program, item = key
        return {"source": source, "target": target, "program": program, "item": item}

    with (
        gzip.open(data_dir / "trials.jsonl.gz", "rt", encoding="utf-8") as trial_file,
        gzip.open(data_dir / "theoretical_graphs.jsonl.gz", "rt", encoding="utf-8") as theory_file,
        gzip.open(data_dir / "empirical_graphs.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as empirical_file,
    ):
        records = map(json.loads, trial_file)
        for task_id, trial_group in groupby(records, key=lambda trial: trial["task_id"]):
            trials = list(trial_group)
            problem = tasks[task_id]
            # 经验重建的输入到此为止：仅任务配置和实际外部执行记录。
            empirical = reconstruct_graph(problem, trials)
            empirical_file.write(json.dumps(empirical, ensure_ascii=False, separators=(",", ":")) + "\n")
            theory = json.loads(next(theory_file))
            assert theory["task_id"] == task_id
            comparison = compare_graphs(theory, empirical)
            by_task.append({"task_id": task_id, **comparison})

            legal_ids = {edge["id"] for edge in theory["edges"]}
            policy_ids = {edge["id"] for edge in theory["edges"] if edge["policy_reachable"]}
            local_greedy_ids = {edge["id"] for edge in theory["edges"] if edge["selection_probability"] > 0}
            empirical_ids = {edge["id"] for edge in empirical["edges"]}
            legal_node_ids = {node["id"] for node in theory["nodes"]}
            empirical_node_ids = {node["id"] for node in empirical["nodes"]}
            full.update(
                theoretical_nodes=len(legal_node_ids),
                theoretical_edges=len(legal_ids),
                policy_edges=len(policy_ids),
                observed_legal_nodes=len(empirical_node_ids & legal_node_ids),
                observed_legal_edges=len(empirical_ids & legal_ids),
                observed_policy_edges=len(empirical_ids & policy_ids),
                illegal_nodes=len(empirical_node_ids - legal_node_ids),
                illegal_edges=len(empirical_ids - legal_ids),
            )
            theoretical_nodes.update(node["progress"] for node in theory["nodes"])
            for edge in theory["edges"]:
                key = projection_edge(edge)
                theoretical_edges[key] = projected_record(key)
                if edge["policy_reachable"]:
                    supported_edges[key] = projected_record(key)
            totals["policy_consistent_choices"] += sum(
                edge["count"] for edge in empirical["edges"] if edge["id"] in local_greedy_ids
            )
            totals["programs"] += sum(edge["count"] for edge in empirical["edges"])

            for trial in trials:
                # 逐局重建用于累计覆盖；仍不接触理论候选或agent内部决策记录。
                graph = reconstruct_graph(problem, [trial])
                observed_nodes.update(node["progress"] for node in graph["nodes"])
                for edge in graph["edges"]:
                    key = projection_edge(edge)
                    if key not in observed_edges:
                        observed_edges[key] = {
                            **projected_record(key),
                            "count": 0,
                            "total_movement_steps": 0,
                            "total_cost": 0.0,
                        }
                    aggregate = observed_edges[key]
                    for field in ("count", "total_movement_steps", "total_cost"):
                        aggregate[field] += edge[field]
                sequence = tuple(
                    f"{step['operation']['name']}({step['operation']['args'][0]})"
                    for step in trial["steps"]
                    if step["operation"]["name"] in ("Collect", "Deliver") and step["operation_completed"]
                )
                program_sequences[sequence] += 1
                totals.update(
                    trials=1,
                    completed=int(trial["terminated"]),
                    physical_steps=trial["total_steps"],
                    total_cost=trial["total_cost"],
                    total_reward=trial["total_reward"],
                )
                coverage.append(
                    {
                        "trial": totals["trials"],
                        "tasks_seen": len(by_task),
                        "node_count": len(observed_nodes & theoretical_nodes),
                        "edge_count": len(observed_edges.keys() & theoretical_edges.keys()),
                        "_observed": set(observed_edges),
                    }
                )

    outgoing = Counter()
    for edge in observed_edges.values():
        outgoing[edge["source"]] += edge["count"]
    for edge in observed_edges.values():
        edge["frequency"] = edge["count"] / outgoing[edge["source"]]
        edge["mean_cost"] = edge["total_cost"] / edge["count"]
        edge["mean_movement_steps"] = edge["total_movement_steps"] / edge["count"]
    for row in coverage:
        row["policy_supported_observed_count"] = len(row.pop("_observed") & supported_edges.keys())

    totals.update(
        node_coverage=len(observed_nodes & theoretical_nodes) / len(theoretical_nodes),
        edge_coverage=len(observed_edges.keys() & theoretical_edges.keys()) / len(theoretical_edges),
        policy_edge_coverage=len(observed_edges.keys() & supported_edges.keys()) / len(supported_edges),
        illegal_edges=full["illegal_edges"],
        illegal_nodes=full["illegal_nodes"],
        policy_consistency=totals["policy_consistent_choices"] / totals["programs"],
        distinct_event_sequences=len(program_sequences),
    )
    full.update(
        node_coverage=full["observed_legal_nodes"] / full["theoretical_nodes"],
        edge_coverage=full["observed_legal_edges"] / full["theoretical_edges"],
        policy_edge_coverage=full["observed_policy_edges"] / full["policy_edges"],
    )
    summary = {
        "configuration": shared["configuration"],
        "totals": dict(totals),
        "full_state_totals": dict(full),
        "projection": {
            "theoretical_nodes": sorted(theoretical_nodes),
            "theoretical_edges": [theoretical_edges[key] for key in sorted(theoretical_edges)],
            "observed_nodes": sorted(observed_nodes),
            "observed_edges": [observed_edges[key] for key in sorted(observed_edges)],
            "policy_supported_edges": [supported_edges[key] for key in sorted(supported_edges)],
        },
        "coverage": coverage,
        "event_sequences": [
            {"sequence": list(sequence), "count": count} for sequence, count in program_sequences.most_common()
        ],
    }
    for filename, payload in (("summary.json", summary), ("comparisons.json", by_task)):
        (data_dir / filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/basic_cognitive_map")
    args = parser.parse_args()
    summary = rebuild_analysis(args.data_dir)
    totals = summary["totals"]
    print(f"已重建{totals['trials']}局日志；非法边{totals['illegal_edges']}；进度边覆盖率{totals['edge_coverage']:.1%}")
    print(f"数值结果：{args.data_dir / 'summary.json'}")


if __name__ == "__main__":
    main()

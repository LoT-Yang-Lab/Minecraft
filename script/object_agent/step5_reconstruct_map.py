"""步骤5：只用真实日志重建Object认知地图，再与独立理论图比较。"""

import argparse
from collections import Counter
from copy import deepcopy
import gzip
from itertools import groupby
import json

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.delivery import Problem
from script.basic_agent.step5_reconstruct_map import (
    compare_graphs as compare_basic_graphs,
    reconstruct_graph as reconstruct_basic_graph,
)
from script.object_agent.step2_theory import SCHEMAS, _with_schema


def reconstruct_graph(problem, trials):
    """只用任务及真实物理日志重建，完整事件顺序决定所观察到的程序类型。

    不读取 trial 内记录的 schema、Q 或候选决策；不满足完整 Package 或
    Batch 结构的执行单独列出。未观察程序保留真正的空图，不补上理论根。
    """
    groups = {schema: [] for schema in SCHEMAS}
    unclassified = []
    item_ids = set(problem.initial_state["progress"])
    size = len(item_ids)
    trial_count = 0
    for trial in trials:
        trial_count += 1
        events = [
            (record["operation"]["name"], record["operation"]["args"][0])
            for record in trial["steps"]
            if record["operation"]["name"] in ("Collect", "Deliver") and record["operation_completed"]
        ]
        complete = len(events) == 2 * size and all(
            events.count((name, item)) == 1 for item in item_ids for name in ("Collect", "Deliver")
        )
        schema = None
        if complete and all(
            events[index][0] == "Collect" and events[index + 1] == ("Deliver", events[index][1])
            for index in range(0, len(events), 2)
        ):
            schema = "Package"
        elif (
            complete
            and all(name == "Collect" for name, _ in events[:size])
            and all(name == "Deliver" for name, _ in events[size:])
        ):
            schema = "Batch"
        if schema is None:
            unclassified.append(
                {
                    "trial_id": trial.get("trial_id", f"trial_{trial_count}"),
                    "events": [{"operation": name, "item": item} for name, item in events],
                }
            )
        else:
            groups[schema].append(trial)

    graphs = {}
    for schema, observed in groups.items():
        if observed:
            graph = reconstruct_basic_graph(problem, observed)
        else:
            graph = {
                "task_id": problem.name,
                "root": None,
                "nodes": [],
                "edges": [],
                "trial_count": 0,
                "program_count": 0,
                "metadata": {"level": "macro_program_boundary", "source": "physical_execution_log"},
            }
        graph["metadata"]["schema_source"] = "inferred_from_completed_collect_deliver_sequence"
        graphs[schema] = _with_schema(graph, schema)
    return {
        "task_id": problem.name,
        "graphs": graphs,
        "trial_count": trial_count,
        "schema_counts": {schema: len(observed) for schema, observed in groups.items()},
        "unclassified_trials": [row["trial_id"] for row in unclassified],
        "unclassified_details": unclassified,
    }


def compare_graphs(theory, empirical):
    """按程序比较完整状态与进度投影，保留未分类执行和未观察空图。"""
    return {
        "task_id": theory["task_id"],
        "by_schema": {
            schema: compare_basic_graphs(theory["graphs"][schema], empirical["graphs"][schema]) for schema in SCHEMAS
        },
        "unclassified_trials": empirical["unclassified_trials"].copy(),
        "unclassified_details": deepcopy(empirical["unclassified_details"]),
    }


def build_display_projection(summary, compressed=True):
    """合并两种程序的进度显示，经验频率由完整真实事件序列重放得到。

    压缩时跳过恰有一个物品处于携带状态的节点。Batch 的不同内部事件
    顺序会因此合并，不能用显示图路径数推断其 36 种完整事件顺序；原
    计算图仍分别保存程序上下文。此处仅比较理论与经验，不估计策略支持。
    """
    theoretical_nodes, theoretical_edges = set(), set()
    observed_nodes, observed_counts = set(), {}
    by_schema = {}

    def retained(progress):
        return not compressed or progress.count("1") != 1

    for schema in SCHEMAS:
        result = summary["by_schema"][schema]
        projection = result["projection"]
        nodes = {progress for progress in projection["theoretical_nodes"] if retained(progress)}
        outgoing = {}
        for edge in projection["theoretical_edges"]:
            outgoing.setdefault(edge["source"], set()).add(edge["target"])

        # 理论边只沿该程序自己的理论图跨过隐藏节点，不读取经验数据。
        edges = set()
        for source in nodes:
            pending = list(outgoing.get(source, ()))
            visited = set()
            for target in pending:
                if target in nodes:
                    edges.add((schema, source, target))
                elif target not in visited:
                    visited.add(target)
                    pending.extend(outgoing.get(target, ()))
        theoretical_nodes.update(nodes)
        theoretical_edges.update(edges)
        by_schema[schema] = {"nodes": len(nodes), "edges": len(edges)}

        for row in result["event_sequences"]:
            progress = {item: 0 for item in "abc"}
            path = ["000"]
            for event in row["sequence"]:
                operation, item = event[:-1].split("(")
                progress[item] = {"Collect": 1, "Deliver": 2}[operation]
                path.append("".join(str(progress[item]) for item in "abc"))
            # 每条真实路径独立压缩后计数，不能拼接不同 trial 的半段。
            path = [node for node in path if retained(node)]
            observed_nodes.update(path)
            for source, target in zip(path, path[1:]):
                key = (schema, source, target)
                observed_counts[key] = observed_counts.get(key, 0) + row["count"]

    # 同一进度的所有程序共用分母，000 的边宽也反映开局程序选择比例。
    outgoing_counts = {}
    for (_, source, _), count in observed_counts.items():
        outgoing_counts[source] = outgoing_counts.get(source, 0) + count
    return {
        "theoretical_nodes": sorted(theoretical_nodes),
        "theoretical_edges": [
            {"source": source, "target": target, "schema": schema}
            for schema, source, target in sorted(theoretical_edges)
        ],
        "observed_nodes": sorted(observed_nodes),
        "observed_edges": [
            {
                "source": source,
                "target": target,
                "schema": schema,
                "count": count,
                "frequency": count / outgoing_counts[source],
            }
            for (schema, source, target), count in sorted(observed_counts.items())
        ],
        "by_schema": by_schema,
        "compressed": compressed,
    }


def rebuild_analysis(data_dir):
    """只用任务与物理/逻辑序列重建，再逐任务逐程序比较；进度投影只用于显示。"""
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    with (data_dir / "tasks.jsonl").open(encoding="utf-8") as task_file:
        tasks = {payload["name"]: Problem(**payload) for payload in map(json.loads, task_file)}
    aggregates = {
        schema: {
            "theoretical_nodes": set(),
            "theoretical_edges": {},
            "supported_edges": {},
            "observed_nodes": set(),
            "observed_edges": {},
            "coverage": [],
            "counts": Counter(),
            "full": Counter(),
            "sequences": Counter(),
        }
        for schema in SCHEMAS
    }
    totals, comparisons = Counter(), []
    schema_counts = Counter({schema: 0 for schema in SCHEMAS})

    def edge_key(edge):
        return edge["progress_before"], edge["progress_after"], edge["program"], edge["item"]

    def projected_edge(key):
        source, target, program, item = key
        return {"source": source, "target": target, "program": program, "item": item}

    with (
        gzip.open(data_dir / "trials.jsonl.gz", "rt", encoding="utf-8") as trial_file,
        gzip.open(data_dir / "theoretical_graphs.jsonl.gz", "rt", encoding="utf-8") as theory_file,
        gzip.open(data_dir / "empirical_graphs.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as empirical_file,
    ):
        for task_index, (task_id, group) in enumerate(
            groupby(map(json.loads, trial_file), key=lambda row: row["task_id"])
        ):
            trials, problem = list(group), tasks[task_id]
            empirical = reconstruct_graph(problem, trials)
            empirical_file.write(json.dumps(empirical, ensure_ascii=False, separators=(",", ":")) + "\n")
            theory = json.loads(next(theory_file))
            assert theory["task_id"] == task_id
            comparisons.append(compare_graphs(theory, empirical))
            totals["unclassified_trials"] += len(empirical["unclassified_trials"])

            for schema in SCHEMAS:
                expected, actual = theory["graphs"][schema], empirical["graphs"][schema]
                aggregate = aggregates[schema]
                legal_ids = {edge["id"] for edge in expected["edges"]}
                policy_ids = {edge["id"] for edge in expected["edges"] if edge["policy_reachable"]}
                greedy_ids = {edge["id"] for edge in expected["edges"] if edge["selection_probability"] > 0}
                actual_ids = {edge["id"] for edge in actual["edges"]}
                legal_node_ids = {node["id"] for node in expected["nodes"]}
                actual_node_ids = {node["id"] for node in actual["nodes"]}
                aggregate["full"].update(
                    theoretical_nodes=len(legal_node_ids),
                    theoretical_edges=len(legal_ids),
                    policy_edges=len(policy_ids),
                    observed_legal_nodes=len(actual_node_ids & legal_node_ids),
                    observed_legal_edges=len(actual_ids & legal_ids),
                    observed_policy_edges=len(actual_ids & policy_ids),
                    illegal_nodes=len(actual_node_ids - legal_node_ids),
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
                # 程序标签从实际事件推断；与内部选择比较仅作为独立诊断。
                observed = reconstruct_graph(problem, [trial])
                inferred = next((schema for schema in SCHEMAS if observed["schema_counts"][schema]), None)
                totals.update(
                    trials=1,
                    completed=int(trial["terminated"]),
                    physical_steps=trial["total_steps"],
                    total_cost=trial["total_cost"],
                    total_reward=trial["total_reward"],
                    schema_mismatches=int(inferred != trial["recorded_schema"]),
                    schema_selection_consistent=int(
                        inferred is not None and theory["schema_probabilities"][SCHEMAS.index(inferred)] > 0
                    ),
                )
                if inferred is not None:
                    schema_counts[inferred] += 1
                    sequence = tuple(
                        f"{step['operation']['name']}({step['operation']['args'][0]})"
                        for step in trial["steps"]
                        if step["operation"]["name"] in ("Collect", "Deliver") and step["operation_completed"]
                    )
                    aggregates[inferred]["sequences"][sequence] += 1
                for schema in SCHEMAS:
                    graph, aggregate = observed["graphs"][schema], aggregates[schema]
                    aggregate["observed_nodes"].update(node["progress"] for node in graph["nodes"])
                    for edge in graph["edges"]:
                        key = edge_key(edge)
                        if key not in aggregate["observed_edges"]:
                            aggregate["observed_edges"][key] = {
                                **projected_edge(key),
                                "count": 0,
                                "total_cost": 0.0,
                                "total_movement_steps": 0,
                            }
                        for field in ("count", "total_cost", "total_movement_steps"):
                            aggregate["observed_edges"][key][field] += edge[field]
                    aggregate["coverage"].append(
                        {
                            "trial": totals["trials"],
                            "task_count": task_index + 1,
                            "node_count": len(aggregate["observed_nodes"] & aggregate["theoretical_nodes"]),
                            "edge_count": len(
                                aggregate["observed_edges"].keys() & aggregate["theoretical_edges"].keys()
                            ),
                            "_observed": set(aggregate["observed_edges"]),
                        }
                    )

    summary = {"configuration": shared["configuration"], "by_schema": {}}
    for schema, aggregate in aggregates.items():
        counts, full = aggregate["counts"], aggregate["full"]
        expected_nodes, actual_nodes = aggregate["theoretical_nodes"], aggregate["observed_nodes"]
        expected, actual, supported = (
            aggregate["theoretical_edges"],
            aggregate["observed_edges"],
            aggregate["supported_edges"],
        )
        outgoing = Counter()
        for edge in actual.values():
            outgoing[edge["source"]] += edge["count"]
        for edge in actual.values():
            edge["frequency"] = edge["count"] / outgoing[edge["source"]]
            edge["mean_cost"] = edge["total_cost"] / edge["count"]
            edge["mean_movement_steps"] = edge["total_movement_steps"] / edge["count"]
        for row in aggregate["coverage"]:
            row["policy_supported_observed_count"] = len(row.pop("_observed") & supported.keys())
        counts.update(
            trials=schema_counts[schema],
            node_coverage=len(expected_nodes & actual_nodes) / len(expected_nodes),
            edge_coverage=len(expected.keys() & actual.keys()) / len(expected),
            policy_edge_coverage=len(supported.keys() & actual.keys()) / len(supported) if supported else 1.0,
            illegal_nodes=full["illegal_nodes"],
            illegal_edges=full["illegal_edges"],
            policy_consistency=(
                counts["policy_consistent_choices"] / counts["programs"] if counts["programs"] else None
            ),
            distinct_event_sequences=len(aggregate["sequences"]),
        )
        full.update(
            node_coverage=full["observed_legal_nodes"] / full["theoretical_nodes"],
            edge_coverage=full["observed_legal_edges"] / full["theoretical_edges"],
            policy_edge_coverage=(
                full["observed_policy_edges"] / full["policy_edges"] if full["policy_edges"] else 1.0
            ),
        )
        summary["by_schema"][schema] = {
            "totals": dict(counts),
            "full_state_totals": dict(full),
            "projection": {
                "theoretical_nodes": sorted(expected_nodes),
                "theoretical_edges": [expected[key] for key in sorted(expected)],
                "observed_nodes": sorted(actual_nodes),
                "observed_edges": [actual[key] for key in sorted(actual)],
                "policy_supported_edges": [supported[key] for key in sorted(supported)],
            },
            "coverage": aggregate["coverage"],
            "event_sequences": [
                {"sequence": list(sequence), "count": count} for sequence, count in aggregate["sequences"].most_common()
            ],
        }
    totals.update(
        illegal_edges=sum(aggregate["full"]["illegal_edges"] for aggregate in aggregates.values()),
        schema_selection_consistency=totals["schema_selection_consistent"] / totals["trials"],
        programs=sum(aggregate["counts"]["programs"] for aggregate in aggregates.values()),
    )
    summary["totals"] = {
        **dict(totals),
        "schema_counts": dict(schema_counts),
        "schema_frequencies": {schema: schema_counts[schema] / totals["trials"] for schema in SCHEMAS},
    }
    for filename, payload in (("summary.json", summary), ("comparisons.json", comparisons)):
        (data_dir / filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    displays = {
        "full": build_display_projection(summary, compressed=False),
        "compressed": build_display_projection(summary, compressed=True),
    }
    (data_dir / "display_projections.json").write_text(
        json.dumps(displays, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/object_cognitive_map")
    args = parser.parse_args()
    summary = rebuild_analysis(args.data_dir)
    totals = summary["totals"]
    print(
        f"Object重建完成：{totals['completed']}/{totals['trials']}局；非法边{totals['illegal_edges']}；未分类序列{totals['unclassified_trials']}"
    )
    for schema, result in summary["by_schema"].items():
        print(
            f"{schema}：进度节点覆盖{result['totals']['node_coverage']:.2%}，进度边覆盖{result['totals']['edge_coverage']:.2%}"
        )


if __name__ == "__main__":
    main()

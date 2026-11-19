"""复用Basic任务，分析固定参数ObjectAgent的理论图、行为重建图与覆盖率。"""

import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import hashlib
from itertools import groupby
import json
from pathlib import Path
import sys
from time import perf_counter

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.delivery import DeliveryEnv, Domain, ObjectAgent, Problem, RoomMap
from script.analyze_object_cognitive_map.cognitive_map import (
    build_display_projection,
    build_theoretical_graph,
    compare_graphs,
    reconstruct_graph,
)
from script.analyze_object_cognitive_map.plots import plot_comparison

SCHEMAS = ("Package", "Batch")


def collect_trials(args):
    """复用来源任务与地图，重新执行Object；理论和行为分别保存，不修改Basic数据。"""
    source = json.loads((args.source_dir / "configuration.json").read_text(encoding="utf-8"))
    original = (args.source_dir / "tasks.jsonl").read_bytes()
    lines = original.splitlines(keepends=True)
    selected = lines if args.tasks is None else lines[: args.tasks]
    task_bytes = b"".join(selected)
    tasks = [Problem(**json.loads(line)) for line in selected]
    room_map, domain = RoomMap(source["layout"]), Domain(source["matches"])
    agent = ObjectAgent(
        room_map, gamma=args.gamma, arrival_reward=args.arrival_reward, alpha=args.alpha, beta=args.beta
    )
    configuration = {
        "agent": "Object-oriented",
        "tasks": len(tasks),
        "repeats": args.repeats,
        "source_dataset": str(args.source_dir.resolve()),
        "source_task_count": len(lines),
        "source_tasks_sha256": hashlib.sha256(original).hexdigest(),
        "tasks_sha256": hashlib.sha256(task_bytes).hexdigest(),
        "agent_seed": args.seed,
        "alpha": args.alpha,
        "beta": args.beta,
        "gamma": args.gamma,
        "arrival_reward": args.arrival_reward,
        "initial_q": [0.0, 0.0],
        "learning": False,
        "step_cost": args.step_cost,
        "item_cost": args.item_cost,
        "beam_width": 1,
        "schema_probabilities": agent.program_probabilities().tolist(),
        "sampling": "直接复用Basic任务；固定L0中心与原物品/目的地格子，独立重跑Object行为",
        "graph_scale": "程序约束下的单次取件/送件边界；Package和Batch分别保存完整上下文",
        "schema_inference": "经验图仅按完整6事件序列辨认程序；不读取内部schema或候选补边",
    }
    args.data_dir.mkdir(parents=True, exist_ok=True)
    (args.data_dir / "tasks.jsonl").write_bytes(task_bytes)
    (args.data_dir / "configuration.json").write_text(
        json.dumps(
            {"configuration": configuration, "layout": source["layout"], "matches": domain.matches},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    with (
        gzip.open(
            args.data_dir / "theoretical_graphs.jsonl.gz", "wt", encoding="utf-8", compresslevel=3
        ) as theory_file,
        gzip.open(args.data_dir / "trials.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as trial_file,
    ):
        for task_index, problem in enumerate(tasks):
            theory = build_theoretical_graph(
                problem, domain, agent.navigator, args.step_cost, args.item_cost, q=agent.q, beta=args.beta
            )
            for schema, counts in (("Package", (20, 24, 6)), ("Batch", (15, 24, 36))):
                graph = theory["graphs"][schema]
                assert (graph["progress_nodes"], graph["progress_edges"], graph["path_count"]) == counts
            theory_file.write(json.dumps(theory, ensure_ascii=False, separators=(",", ":")) + "\n")
            env = DeliveryEnv(room_map, domain, problem, step_cost=args.step_cost, item_cost=args.item_cost)
            for repeat in range(args.repeats):
                seed = int(np.random.SeedSequence([args.seed, task_index, repeat]).generate_state(1)[0])
                agent.rng = np.random.default_rng(seed)
                agent.reset()
                env.reset()
                while not env.terminated:
                    env.step(agent.act(env))
                settlement = agent.finish_trial(env, learn=False)
                assert np.array_equal(agent.q, [0.0, 0.0])
                steps = []
                for record in env.history:
                    step = asdict(record)
                    step["action"] = record.action.name
                    step["execution_inputs"] = {
                        "navigation_domain": record.region,
                        "active_domain": record.movement_region,
                        "carried_items": sorted(
                            item for item, progress in record.state["progress"].items() if progress == 1
                        ),
                    }
                    steps.append(step)
                trial = {
                    "trial_id": f"{problem.name}_repeat_{repeat + 1:02d}",
                    "task_id": problem.name,
                    "repeat": repeat,
                    "seed": seed,
                    "terminated": env.terminated,
                    "total_steps": len(steps),
                    "total_cost": env.total_cost,
                    "total_reward": env.total_reward,
                    # 内部信息独立保留用于核对；经验图重建不读取这些字段。
                    "recorded_schema": agent.schema,
                    "selection": agent.selection,
                    "settlement": settlement,
                    "steps": steps,
                }
                trial_file.write(json.dumps(trial, ensure_ascii=False, separators=(",", ":")) + "\n")
            if (task_index + 1) % 100 == 0 or task_index + 1 == len(tasks):
                print(
                    f"Object真实执行：{task_index + 1}/{len(tasks)}个任务，{(task_index + 1) * args.repeats}局",
                    flush=True,
                )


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
            policy_consistency=counts["policy_consistent_choices"] / counts["programs"] if counts["programs"] else None,
            distinct_event_sequences=len(aggregate["sequences"]),
        )
        full.update(
            node_coverage=full["observed_legal_nodes"] / full["theoretical_nodes"],
            edge_coverage=full["observed_legal_edges"] / full["theoretical_edges"],
            policy_edge_coverage=full["observed_policy_edges"] / full["policy_edges"] if full["policy_edges"] else 1.0,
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
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "data/basic_cognitive_map")
    parser.add_argument("--tasks", type=int, help="只取来源文件前N个任务；默认复用全部任务")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--arrival-reward", type=float, default=1.0)
    parser.add_argument("--step-cost", type=float, default=0.1)
    parser.add_argument("--item-cost", type=float, default=0.0)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/object_cognitive_map")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/object_agent")
    parser.add_argument("--rebuild-only", action="store_true", help="只用已保存Object日志重建和绘图，不重新执行")
    args = parser.parse_args()
    started = perf_counter()
    if not args.rebuild_only:
        print("阶段1/2：复用Basic任务，展开Object理论图并重新执行", flush=True)
        collect_trials(args)
    print("阶段2/2：纯执行序列重建并逐程序比较", flush=True)
    summary = rebuild_analysis(args.data_dir)
    # 显示层由完整序列推导；理论与经验计算图、覆盖率分母均保持原尺度。
    displays = {
        "full": build_display_projection(summary, compressed=False),
        "compressed": build_display_projection(summary, compressed=True),
    }
    (args.data_dir / "display_projections.json").write_text(
        json.dumps(displays, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    figure = plot_comparison(displays)
    figure.savefig(args.figure_dir / "cognitive_map.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    totals = summary["totals"]
    print(f"Object完成：{totals['completed']}/{totals['trials']}局；程序选择：{totals['schema_counts']}")
    for schema, result in summary["by_schema"].items():
        projection, counts, full = result["projection"], result["totals"], result["full_state_totals"]
        print(
            f"{schema}：理论进度{len(projection['theoretical_nodes'])}节点/{len(projection['theoretical_edges'])}边；"
            f"观察{len(projection['observed_nodes'])}节点/{len(projection['observed_edges'])}边；"
            f"事件顺序{counts['distinct_event_sequences']}种；完整态策略支持边覆盖{full['policy_edge_coverage']:.2%}"
        )
    print(
        f"不符合两类结构的序列：{totals['unclassified_trials']}；非法边：{totals['illegal_edges']}；标签核对差异：{totals['schema_mismatches']}"
    )
    print(f"数据：{args.data_dir}\n图片：{args.figure_dir}\n总耗时：{perf_counter()-started:.1f}秒")


if __name__ == "__main__":
    main()

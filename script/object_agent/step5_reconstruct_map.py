"""步骤5：从外部真实轨迹恢复 Object 认知地图，再核对独立理论图。

输入是步骤3的 configuration.json、tasks.jsonl，步骤4的 trials.jsonl.gz，
以及步骤2的 theoretical_graphs.jsonl.gz。经验图先仅由任务与 steps 重建，
随后理论图才参与比较；内部 Q、候选和 recorded_schema 均不能用来补经验边。

写出 empirical_graphs.jsonl.gz（每题完整经验图）、comparisons.json（逐题差异）、
summary.json（分程序汇总与覆盖统计）、display_projections.json（两种显示图）。
完整状态始终逐题比较；不同任务只有在三位进度投影中才合并。接着运行步骤6绘图。
"""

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

from cognitivemap.environment import Problem
from script.basic_agent.step5_reconstruct_map import (
    completed_event,
    compare_position_graphs as compare_basic_graphs,
    reconstruct_position_graph as reconstruct_basic_graph,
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
        # 只抽取确已成功完成的 Pickup/Deliver；导航步不算事件，失败交互也不算。
        events = [event for record in trial["steps"] if (event := completed_event(record)) is not None]
        # 必须每件物品恰好取一次、送一次，才允许把整局归入某种完整程序。
        # 不能只因一个局部片段是 AB 或 AA，就推断整局为 Package 或 Batch。
        complete = len(events) == 2 * size and all(
            events.count((name, item)) == 1 for item in item_ids for name in ("Pickup", "Deliver")
        )
        # Package 是三对相同物品的“取后立即送”；配对之间的顺序不限。
        # Batch 是前三个全取、后三个全送；各阶段内部的物品顺序不限。
        schema = None
        if complete and all(
            events[index][0] == "Pickup" and events[index + 1] == ("Deliver", events[index][1])
            for index in range(0, len(events), 2)
        ):
            schema = "Package"
        elif (
            complete
            and all(name == "Pickup" for name, _ in events[:size])
            and all(name == "Deliver" for name, _ in events[size:])
        ):
            schema = "Batch"
        if schema is None:
            unclassified.append(
                {
                    "trial_id": trial.get("trial_id", f"trial_{trial_count}"),
                    "events": [{"action_schema": name, "item": item} for name, item in events],
                }
            )
        else:
            groups[schema].append(trial)

    graphs = {}
    for schema, observed in groups.items():
        if observed:
            # 复用 Basic 的物理日志分段：导航起点至下一次成功交互共同构成一条边。
            # 这里传入的只是按实际事件分好的局，不会再次调用 Agent 选择动作。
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
        # 添加程序上下文，使完整图中相同状态的 Package 与 Batch 身份仍然分开。
        graph["metadata"]["schema_source"] = "inferred_from_completed_pickup_deliver_sequence"
        graphs[schema] = _with_schema(graph, schema, problem.goal)
    return {
        "task_id": problem.name,
        "graphs": graphs,
        "trial_count": trial_count,
        "schema_counts": {schema: len(observed) for schema, observed in groups.items()},
        "unclassified_trials": [row["trial_id"] for row in unclassified],
        "unclassified_details": unclassified,
    }


def compare_graphs(theory, empirical):
    """对同一道题的两种程序分别比较节点、边、策略支持及期望/实际成本。

    完整状态含玩家位置和物品位置等信息，进度投影只保留三位0/1/2状态。
    未分类执行单独保留；某程序从未被选时，空经验图不能被理论节点填充。
    """
    comparisons = {}
    for schema in SCHEMAS:
        expected = theory["graphs"][schema]
        applicable = expected["metadata"]["policy_support_applicable"]
        if applicable:
            comparison = compare_basic_graphs(expected, empirical["graphs"][schema])
        else:
            # 共用比较器还会读取局部策略字段。宽束下只借用其合法覆盖与
            # 逐边成本比较；临时空支持用于调用，所有策略统计随后明确记为不适用。
            coverage_input = deepcopy(expected)
            for edge in coverage_input["edges"]:
                edge["selection_probability"] = 0.0
                edge["policy_reachable"] = False
            comparison = compare_basic_graphs(coverage_input, empirical["graphs"][schema])
            for field in (
                "policy_edges",
                "observed_policy_edges",
                "policy_edge_coverage",
                "policy_consistency",
                "missing_policy_edges",
                "missing_nonpolicy_edges",
            ):
                comparison[field] = None
        comparison["policy_support_applicable"] = applicable
        comparisons[schema] = comparison
    return {
        "task_id": theory["task_id"],
        "by_schema": comparisons,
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
        """完整显示保留全部进度；压缩显示隐藏恰有一件正在携带的中间节点。"""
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

        # 经验显示图只能来自实际完整六事件序列。重复出现的相同序列以 count 加权，
        # 而不是把已观察到的边任意拼接，再声称那些新组合也真正执行过。
        for row in result["event_sequences"]:
            progress = {item: 0 for item in "abc"}
            path = ["000"]
            for event in row["sequence"]:
                action_schema, item = event[:-1].split("(")
                progress[item] = {"Pickup": 1, "Deliver": 2}[action_schema]
                path.append("".join(str(progress[item]) for item in "abc"))
            # 每条真实路径独立隐藏中间节点，再把相邻保留节点记为一段显示边。
            # 因而“压缩边”表示实际连续片段，不是修改 Agent 的操作粒度或学习单位。
            path = [node for node in path if retained(node)]
            observed_nodes.update(path)
            for source, target in zip(path, path[1:]):
                key = (schema, source, target)
                observed_counts[key] = observed_counts.get(key, 0) + row["count"]

    # 显示频率的分母是“所有程序从同一进度出发的实际边次数之和”。
    # 所以每个进度的所有出边频率合计为1，000边宽也反映开局程序选择比例。
    # 这是跨具体位置与任务汇总的条件频率，并非某个完整状态下的策略概率。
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
    """逐题重建完整图，汇总投影、经验频率、覆盖过程与实际完整事件顺序。

    完整图的节点标识不带 task_id，因此只在同一道题内做集合交集，再累计
    计数；绝不把不同位置布局的完整图当成一个图。投影显式丢弃具体位置，
    才能跨题合并。覆盖率、选择频率、策略一致率使用各自的分母，含义不同。
    """
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    policy_support_applicable = shared["configuration"]["beam_width"] == 1
    with (data_dir / "tasks.jsonl").open(encoding="utf-8") as task_file:
        tasks = {payload["name"]: Problem(**payload) for payload in map(json.loads, task_file)}
    # 按顶层程序分别存储：完整态计数、进度集合、原始边累计量及整局事件顺序。
    # set/dict 去重后统计“出现过多少种”，Counter 则统计“实际发生多少次”。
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
        """进度投影仍区分取/送操作与物品，避免不同动作仅因端点相同就混成一条。"""
        return edge["progress_before"], edge["progress_after"], edge["program"], edge["item"]

    def projected_edge(key):
        """把投影集合使用的元组键转成可写入 JSON 的边记录。"""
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
            # 到这里经验图已经生成并写盘；现在才读同题理论图做比较，防止理论泄漏。
            theory = json.loads(next(theory_file))
            assert theory["task_id"] == task_id
            comparisons.append(compare_graphs(theory, empirical))
            totals["unclassified_trials"] += len(empirical["unclassified_trials"])

            for schema in SCHEMAS:
                expected, actual = theory["graphs"][schema], empirical["graphs"][schema]
                aggregate = aggregates[schema]
                legal_ids = {edge["id"] for edge in expected["edges"]}
                # legal包括所有合法分支。B=1时，greedy按单次C/D边成本判断，
                # policy还要求从开局沿策略可达。
                # B>1不从局部边估计策略支持，下面的空集合仅供汇总，最终审计记null。
                policy_ids = {edge["id"] for edge in expected["edges"] if edge["policy_reachable"]}
                greedy_ids = {
                    edge["id"]
                    for edge in expected["edges"]
                    if edge["selection_probability"] is not None and edge["selection_probability"] > 0
                }
                actual_ids = {edge["id"] for edge in actual["edges"]}
                legal_node_ids = {node["id"] for node in expected["nodes"]}
                actual_node_ids = {node["id"] for node in actual["nodes"]}
                # 每题先取完整态集合交集，再加到汇总；任务之间不共用节点身份。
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
                # programs 是实际取送子程序调用次数，重复边也按发生次数累计。
                # 策略一致率仅在B=1检查；宽束仍记录真实调用、合法覆盖与成本。
                aggregate["counts"]["programs"] += sum(edge["count"] for edge in actual["edges"])
                aggregate["counts"]["policy_consistent_choices"] += sum(
                    edge["count"] for edge in actual["edges"] if edge["id"] in greedy_ids
                )
                # 三位进度投影才跨题取并集；理论支持与观察边分别存储，不互相补齐。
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
                        f"{event[0]}({event[1]})"
                        for step in trial["steps"]
                        if (event := completed_event(step)) is not None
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
                        # 先累计次数、实际总成本和移动步数，最后再除次数得到加权均值。
                        # 不能直接平均“每题均值”，否则观察次数少的题会被赋予过大权重。
                        for field in ("count", "total_cost", "total_movement_steps"):
                            aggregate["observed_edges"][key][field] += edge[field]
                    # 记录当前已见理论/经验投影交集的数量，不把它误称为成功率。
                    # _observed 暂存截至该局的观察集合，待全部任务的支持集确定后再比。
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
        # summary 中每种程序内部单独计算出边频率，分母为该程序在同一进度的
        # 所有实际调用次数；显示合并图另由 build_display_projection 跨程序归一化。
        outgoing = Counter()
        for edge in actual.values():
            outgoing[edge["source"]] += edge["count"]
        for edge in actual.values():
            edge["frequency"] = edge["count"] / outgoing[edge["source"]]
            edge["mean_cost"] = edge["total_cost"] / edge["count"]
            edge["mean_movement_steps"] = edge["total_movement_steps"] / edge["count"]
        # 用最终全部任务的策略支持并集，回看各时点已经观察了多少条支持边。
        for row in aggregate["coverage"]:
            observed_support = row.pop("_observed") & supported.keys()
            row["policy_supported_observed_count"] = len(observed_support) if policy_support_applicable else None
        # 最终投影覆盖率以全部任务理论并集为分母；策略覆盖率仅以策略支持集为
        # 分母。选择一致率以真实调用总次数为分母，三者不能混为同一个指标。
        count_metrics = dict(counts)
        count_metrics.update(
            trials=schema_counts[schema],
            node_coverage=len(expected_nodes & actual_nodes) / len(expected_nodes),
            edge_coverage=len(expected.keys() & actual.keys()) / len(expected),
            policy_edge_coverage=(
                (len(supported.keys() & actual.keys()) / len(supported) if supported else 1.0)
                if policy_support_applicable
                else None
            ),
            illegal_nodes=full["illegal_nodes"],
            illegal_edges=full["illegal_edges"],
            policy_consistency=(
                counts["policy_consistent_choices"] / counts["programs"]
                if policy_support_applicable and counts["programs"]
                else None
            ),
            policy_support_applicable=policy_support_applicable,
            distinct_event_sequences=len(aggregate["sequences"]),
        )
        # 完整态覆盖率使用“逐题分别比较后相加”的计数，比投影更严格。
        # 不同任务相同进度但不同位置，不能借彼此的观察补足完整态覆盖。
        full_metrics = dict(full)
        full_metrics.update(
            node_coverage=full["observed_legal_nodes"] / full["theoretical_nodes"],
            edge_coverage=full["observed_legal_edges"] / full["theoretical_edges"],
            policy_edge_coverage=(
                (full["observed_policy_edges"] / full["policy_edges"] if full["policy_edges"] else 1.0)
                if policy_support_applicable
                else None
            ),
        )
        if not policy_support_applicable:
            count_metrics["policy_consistent_choices"] = None
            full_metrics.update(
                policy_edges=None,
                observed_policy_edges=None,
            )
        summary["by_schema"][schema] = {
            "totals": count_metrics,
            "full_state_totals": full_metrics,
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
    # 程序选择频率以所有真实 trial 为分母；未分类执行也计入总局数并单列诊断。
    # recorded_schema 仅用于一致性核对，从未参与实际事件的程序分类。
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
    # 原始逐题经验图与分析汇总分别保存；显示压缩不会覆盖完整图或原始日志。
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
    """从已有原始日志重新计算分析文件；不采样新任务、不执行或训练 Agent。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/object_agent/cognitive_map")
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

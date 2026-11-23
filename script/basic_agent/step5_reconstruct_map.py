"""步骤5：只从真实日志重建 Basic 认知图，随后读取理论图进行比较。

输入是任务配置、步骤4的原始日志和步骤2的理论图；先用任务与日志重建
经验图，再与理论比较，输出 empirical_graphs.jsonl.gz、comparisons.json
和 summary.json。经验图的状态、边、次数和成本均来自真实执行，理论
只用于事后检查合法性、贪心一致性和覆盖率，不参与经验边的生成。
"""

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

from cognitivemap.delivery.environment import Problem
from script.basic_agent.step2_theory import _edge, _node


def completed_event(record):
    """只依据实际动作与进度差分识别一次成功取送，不读取规划标签。"""
    action = record["action"]
    expected = {"PICKUP": (0, 1, "Pickup"), "DELIVER": (1, 2, "Deliver")}
    if action["kind"] not in expected:
        return None
    before, after = record["state"]["progress"], record["next_state"]["progress"]
    item = action["item"]
    start, end, name = expected[action["kind"]]
    changed = {key for key in before if before[key] != after[key]}
    if changed == {item} and before[item] == start and after[item] == end:
        return name, item
    return None


def reconstruct_graph(problem, trials):
    """只从实际逐步日志，在交互完成处合并导航与取送，汇总观察到的边。

    不读取决策记录，不调用领域规则、SR 或理论图；零步 Navigate 无逐步
    记录，此时仍直接以交互前盘面作为程序开始状态。

    problem提供本题初态，trials是同一任务的完整物理日志。返回每题经验
    图：节点保存完整盘面，边合并相同的程序边界与物品，并累计执行次数、
    实际步数、成本、奖励及每次执行的均值。未观察到的边不会出现在图中。
    """
    root = _node(problem.initial_state)
    nodes = {root["id"]: root}
    edges = {}
    trial_count = program_count = 0
    for trial in trials:
        trial_count += 1
        segment = []
        for record in trial["steps"]:
            # 一段segment包括目标绑定后的所有移动，以及末尾的成功交互。
            # Navigate完成只表示到达；Pickup/Deliver完成才结束一条宏边。
            segment.append(record)
            event = completed_event(record)
            if event is None:
                continue
            source = _node(segment[0]["state"])
            target = _node(record["next_state"])
            nodes.setdefault(source["id"], source)
            nodes.setdefault(target["id"], target)
            name, item = event
            program = "CollectItem" if name == "Pickup" else "DeliverItem"
            edge = _edge(source, target, program, item)
            if edge["id"] not in edges:
                # 同一宏边多次走到只增计数，不生成重复边；内部导航轨迹可不同。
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
            edge["total_movement_steps"] += sum(r["action"]["kind"] in ("UP", "DOWN", "LEFT", "RIGHT") for r in segment)
            edge["total_steps"] += len(segment)
            edge["total_cost"] += sum(r["cost"] for r in segment)
            edge["total_reward"] += sum(r["reward"] for r in segment)
            program_count += 1
            segment = []
    # 均值分母是该边真实执行次数，既不是总局数，也不是源节点的其他边次数。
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
    """比较同一任务的理论与经验图，返回结构覆盖、策略一致性和成本误差。

    完整状态比较保留位置；进度投影忽略位置，仅保留三物品进度变化。
    理论覆盖率的分母是全部合法节点或边；策略边覆盖率另以“从初态可按
    Basic策略到达的边”为分母。局部贪心一致性按真实程序执行次数加权，
    因此“每次选择都合策略”和“所有理论边都被观察到”是两个不同指标。
    """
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
        """以集合交集计覆盖、集合差计非法；理论空边集的边覆盖记为1。"""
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
    # 投影可合并不同位置的状态或边，因此高投影覆盖不表示每个完整状态
    # 都被采样；三进度串中的0/1/2分别表示未取、携带和已送达。
    projected = coverage(
        {node["progress"] for node in theoretical_nodes.values()},
        {node["progress"] for node in observed_nodes.values()},
        {(edge["progress_before"], edge["progress_after"]) for edge in theoretical_edges.values()},
        {(edge["progress_before"], edge["progress_after"]) for edge in observed_edges.values()},
    )
    full["illegal_edge_details"] = [observed_edges[key] for key in full["illegal_edges"]]
    costs = []
    for key in sorted(set(theoretical_edges) & set(observed_edges)):
        # 只比较同一完整宏边：理论值为并列SR导航动作下的期望成本，
        # 经验值为有限次真实执行均值；抽样误差不自动意味着模型实现错误。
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
    """从 data_dir 的原始日志重建、逐题比较、跨题汇总，并返回摘要。

    输入文件顺序沿用步骤2和4：同一任务的多次执行连续保存，理论一行
    对应一题。完整状态先逐题计数后求和，不把不同任务的相同节点标识
    当成同一盘面；共同进度投影则跨题合并，适合画认知结构的整体形状。
    """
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
        """将完整宏边投影为进度转移，同时保留程序与物品身份。"""
        return edge["progress_before"], edge["progress_after"], edge["program"], edge["item"]

    def projected_record(key):
        """把投影边的元组标识转成后续JSON与绘图使用的字段。"""
        source, target, program, item = key
        return {"source": source, "target": target, "program": program, "item": item}

    with (
        gzip.open(data_dir / "trials.jsonl.gz", "rt", encoding="utf-8") as trial_file,
        gzip.open(data_dir / "theoretical_graphs.jsonl.gz", "rt", encoding="utf-8") as theory_file,
        gzip.open(data_dir / "empirical_graphs.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as empirical_file,
    ):
        records = map(json.loads, trial_file)
        # groupby依赖步骤4按任务连续写入日志；先重建经验，再消费对应理论行。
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
            # 完整态覆盖按“题×状态/边”累计，同一ID出现在不同任务中不合并。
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
            # 一致性分子按边的真实出现次数累加，而非每种边只算一次。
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
                # 序列仅取成功取送事件，导航步不作为新事件；同序列跨局计频数。
                sequence = tuple(
                    f"{event[0]}({event[1]})" for step in trial["steps"] if (event := completed_event(step)) is not None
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
    # 投影边频率以同一进度源节点的全部出边出现次数为分母。这里混合了
    # 不同任务/位置，并非某一完整盘面下的动作概率，也不是整局成功率。
    for edge in observed_edges.values():
        outgoing[edge["source"]] += edge["count"]
    for edge in observed_edges.values():
        edge["frequency"] = edge["count"] / outgoing[edge["source"]]
        edge["mean_cost"] = edge["total_cost"] / edge["count"]
        edge["mean_movement_steps"] = edge["total_movement_steps"] / edge["count"]
    for row in coverage:
        # 支持边分母在所有任务处理完后才确定；逐局保留的观测集合在此
        # 与最终支持边并集求交，避免不同前缀使用不同的支持集合定义。
        row["policy_supported_observed_count"] = len(row.pop("_observed") & supported_edges.keys())

    # 总体投影覆盖用最终理论并集作分母；完整态覆盖则用逐题计数之和。
    # 有限次执行可能漏掉并列分支；合法非贪心边缺失也不能靠理论补入经验。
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
    # summary用于共同投影和总体统计；comparisons保留每个具体任务的细节。
    for filename, payload in (("summary.json", summary), ("comparisons.json", by_task)):
        (data_dir / filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    """重建已有日志并报告非法边与进度投影覆盖，不重新运行Agent。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/basic_cognitive_map")
    args = parser.parse_args()
    summary = rebuild_analysis(args.data_dir)
    totals = summary["totals"]
    print(f"已重建{totals['trials']}局日志；非法边{totals['illegal_edges']}；进度边覆盖率{totals['edge_coverage']:.1%}")
    print(f"数值结果：{args.data_dir / 'summary.json'}")


if __name__ == "__main__":
    main()

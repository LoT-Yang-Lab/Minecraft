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

from cognitivemap.agents import BasicAgent
from cognitivemap.environment import Problem, RoomMap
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


def reconstruct_position_graph(problem, trials):
    """从真实日志恢复宏动作边界的位置状态图，供 Basic/Object 共用。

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


def compare_position_graphs(theory, empirical):
    """比较同一任务的位置状态图；完整状态与进度投影分别计覆盖。

    完整状态比较保留位置；进度投影忽略位置，仅保留三物品进度变化。
    理论覆盖率的分母是全部合法节点或边；策略边覆盖率另以“从初态可按
    调用方策略到达的边”为分母。局部贪心一致性按真实程序执行次数加权，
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


def reconstruct_graph(problem, trials):
    """从真实物理日志恢复与当前搜索图同尺度的进度＋位置节点。"""
    return reconstruct_position_graph(problem, trials)


def compare_graphs(theory, empirical, agent=None):
    """比较实际位置图；可选用 SR 直接复核每个已观察宏边的预测成本。

    图已包含固定边成本。agent 仅用于独立后验复核：按该边源节点的实际
    位置与负载调用 mdp.expected_cost，不调用搜索或另一套边成本接口。
    """
    result = compare_position_graphs(theory, empirical)
    for level in ("full_state", "progress_projection"):
        expected_nodes = (
            {node["id"] for node in theory["nodes"]}
            if level == "full_state"
            else {node["progress"] for node in theory["nodes"]}
        )
        actual_nodes = (
            {node["id"] for node in empirical["nodes"]}
            if level == "full_state"
            else {node["progress"] for node in empirical["nodes"]}
        )
        result[level]["missing_nodes"] = sorted(expected_nodes - actual_nodes)
        result[level]["missing_edges"] = (
            sorted({edge["id"] for edge in theory["edges"]} - {edge["id"] for edge in empirical["edges"]})
            if level == "full_state"
            else sorted(
                {(edge["progress_before"], edge["progress_after"]) for edge in theory["edges"]}
                - {(edge["progress_before"], edge["progress_after"]) for edge in empirical["edges"]}
            )
        )
    result["audited_programs"], result["execution_audits"] = 0, []
    result["policy_consistent_choices"] = sum(
        edge["count"]
        for edge in empirical["edges"]
        if any(
            candidate["id"] == edge["id"] and candidate["selection_probability"] > 0 for candidate in theory["edges"]
        )
    )
    if agent is not None:
        nodes = {node["id"]: node for node in theory["nodes"]}
        expected = {edge["id"]: edge for edge in theory["edges"]}
        for edge in empirical["edges"]:
            if edge["id"] not in expected:
                continue
            source = nodes[edge["source"]]["state"]
            prediction = agent.representation.mdp.expected_cost(
                source["player_pos"],
                expected[edge["id"]]["target_pos"],
                step_cost=agent.step_cost,
                item_cost=agent.item_cost,
                load=sum(stage == 1 for stage in source["progress"].values()),
                interaction_steps=1,
            )
            result["execution_audits"].append(
                dict(
                    edge_id=edge["id"],
                    count=edge["count"],
                    start_position=source["player_pos"],
                    target_position=edge["target_pos"],
                    theoretical_cost=prediction,
                    empirical_mean_cost=edge["mean_cost"],
                    stored_cost=expected[edge["id"]]["cost"],
                )
            )
            result["audited_programs"] += edge["count"]
        if agent.beam_width != 1:
            result["policy_consistency"] = None
    return result


def rebuild_analysis(data_dir):
    """逐题重建位置状态图，另以纯进度投影汇总跨任务频数。

    完整位置图按具体任务分别比较，不把不同任务的物理状态混为一体；
    汇总显示仅合并进度投影。SR 复核使用对应源节点的位置与负载。
    """
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    settings = shared["configuration"]
    with (data_dir / "tasks.jsonl").open(encoding="utf-8") as task_file:
        tasks = {payload["name"]: Problem(**payload) for payload in map(json.loads, task_file)}
    room_map = RoomMap(shared["layout"])
    agent = BasicAgent(
        room_map,
        gamma=settings["gamma"],
        arrival_reward=settings["arrival_reward"],
        step_cost=settings["step_cost"],
        item_cost=settings["item_cost"],
        beam_width=settings["beam_width"],
    )
    theoretical_nodes, observed_nodes = set(), set()
    theoretical_edges, observed_edges = {}, {}
    coverage, comparisons, sequences = [], [], Counter()
    totals, full = Counter(), Counter()
    with (
        gzip.open(data_dir / "trials.jsonl.gz", "rt", encoding="utf-8") as trial_file,
        gzip.open(data_dir / "theoretical_graphs.jsonl.gz", "rt", encoding="utf-8") as theory_file,
        gzip.open(data_dir / "empirical_graphs.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as output,
    ):
        for task_id, group in groupby(map(json.loads, trial_file), key=lambda trial: trial["task_id"]):
            trials, problem = list(group), tasks[task_id]
            empirical = reconstruct_graph(problem, trials)
            output.write(json.dumps(empirical, ensure_ascii=False, separators=(",", ":")) + "\n")
            theory = json.loads(next(theory_file))
            assert theory["task_id"] == task_id
            agent.reset(problem)
            comparison = compare_graphs(theory, empirical, agent=agent)
            comparisons.append(comparison)
            totals["policy_consistent_choices"] += comparison["policy_consistent_choices"]
            totals["audited_programs"] += comparison["audited_programs"]
            totals["programs"] += comparison["observed_programs"]
            metrics = comparison["full_state"]
            totals["illegal_nodes"] += len(metrics["illegal_nodes"])
            totals["illegal_edges"] += len(metrics["illegal_edges"])
            full.update(
                theoretical_nodes=metrics["theoretical_nodes"],
                theoretical_edges=metrics["theoretical_edges"],
                observed_legal_nodes=metrics["observed_nodes"] - len(metrics["illegal_nodes"]),
                observed_legal_edges=metrics["observed_edges"] - len(metrics["illegal_edges"]),
            )
            theoretical_nodes.update(node["progress"] for node in theory["nodes"])
            for edge in theory["edges"]:
                key = (edge["progress_before"], edge["progress_after"], edge["program"], edge["item"])
                theoretical_edges[key] = dict(source=key[0], target=key[1], program=key[2], item=key[3])
            for trial in trials:
                graph = reconstruct_graph(problem, [trial])
                observed_nodes.update(node["progress"] for node in graph["nodes"])
                for edge in graph["edges"]:
                    key = (edge["progress_before"], edge["progress_after"], edge["program"], edge["item"])
                    if key not in observed_edges:
                        observed_edges[key] = {
                            **dict(source=key[0], target=key[1], program=key[2], item=key[3]),
                            "count": 0,
                            "total_movement_steps": 0,
                            "total_cost": 0.0,
                        }
                    for quantity in ("count", "total_movement_steps", "total_cost"):
                        observed_edges[key][quantity] += edge[quantity]
                events = tuple(
                    f"{event[0]}({event[1]})" for step in trial["steps"] if (event := completed_event(step)) is not None
                )
                sequences[events] += 1
                totals.update(
                    trials=1,
                    completed=int(trial["terminated"]),
                    physical_steps=trial["total_steps"],
                    total_cost=trial["total_cost"],
                    total_reward=trial["total_reward"],
                )
                coverage.append(
                    dict(
                        trial=totals["trials"],
                        tasks_seen=len(comparisons),
                        node_count=len(observed_nodes & theoretical_nodes),
                        edge_count=len(observed_edges.keys() & theoretical_edges.keys()),
                    )
                )
    outgoing = Counter()
    for edge in observed_edges.values():
        outgoing[edge["source"]] += edge["count"]
    for edge in observed_edges.values():
        edge["frequency"] = edge["count"] / outgoing[edge["source"]]
        edge["mean_cost"] = edge["total_cost"] / edge["count"]
        edge["mean_movement_steps"] = edge["total_movement_steps"] / edge["count"]
    totals.update(
        node_coverage=len(observed_nodes & theoretical_nodes) / len(theoretical_nodes),
        edge_coverage=len(observed_edges.keys() & theoretical_edges.keys()) / len(theoretical_edges),
        policy_consistency=(
            totals["policy_consistent_choices"] / totals["programs"] if settings["beam_width"] == 1 else None
        ),
        distinct_event_sequences=len(sequences),
    )
    full["node_coverage"] = full["observed_legal_nodes"] / full["theoretical_nodes"]
    full["edge_coverage"] = full["observed_legal_edges"] / full["theoretical_edges"]
    summary = dict(
        configuration={
            **settings,
            "state_scope": "每题搜索节点保留物品进度与玩家位置；完整状态逐题比较",
            "projection_scope": "纯进度投影跨任务汇总，不代替每题完整位置图",
        },
        totals=dict(totals),
        full_state_totals=dict(full),
        projection=dict(
            theoretical_nodes=sorted(theoretical_nodes),
            theoretical_edges=[theoretical_edges[key] for key in sorted(theoretical_edges)],
            observed_nodes=sorted(observed_nodes),
            observed_edges=[observed_edges[key] for key in sorted(observed_edges)],
        ),
        coverage=coverage,
        event_sequences=[dict(sequence=list(sequence), count=count) for sequence, count in sequences.most_common()],
    )
    for filename, value in (("summary.json", summary), ("comparisons.json", comparisons)):
        (data_dir / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    """重建已有日志并报告非法边与进度投影覆盖，不重新运行Agent。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/basic_agent/cognitive_map")
    args = parser.parse_args()
    summary = rebuild_analysis(args.data_dir)
    totals = summary["totals"]
    print(f"已重建{totals['trials']}局日志；非法边{totals['illegal_edges']}；进度边覆盖率{totals['edge_coverage']:.1%}")
    print(f"数值结果：{args.data_dir / 'summary.json'}")


if __name__ == "__main__":
    main()

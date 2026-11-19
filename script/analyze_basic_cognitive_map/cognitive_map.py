"""Basic 的完整程序边界图、执行日志重建及两种状态尺度的对照。"""

from copy import deepcopy

import numpy as np

from cognitivemap.delivery.task import Operation


def _node(state):
    """同一任务内，位置与进度确定交互边界处的完整盘面。"""
    progress = "".join(str(state["progress"][item]) for item in sorted(state["progress"]))
    return {
        "id": f'{state["player_pos"]}:{progress}',
        "state": deepcopy(state),
        "progress": progress,
    }


def _edge(source, target, program, item):
    """理论展开与纯日志重建共用边标识，不涉及状态规则。"""
    return {
        "id": f'{source["id"]}>{target["id"]}:{program}:{item}',
        "source": source["id"],
        "target": target["id"],
        "program": program,
        "item": item,
        "target_pos": int(target["state"]["player_pos"]),
        "progress_before": source["progress"],
        "progress_after": target["progress"],
    }


def build_theoretical_graph(problem, domain, navigator, step_cost=0.1, item_cost=0.0):
    """从初态展开所有合法宏程序，保留完整盘面并另算进度投影。

    一个宏程序含 Navigate 和一次 Collect/Deliver；其内部执行上下文在
    边界处均为空，区域固定为 all。SR 只用于边成本与 Basic 策略概率，
    不剪除任何合法边，因此理论图不依赖某一次实际执行。
    """
    root = _node(problem.initial_state)
    nodes = {root["id"]: root}
    edges = []
    pending = [root]
    for source in pending:
        state = source["state"]
        if domain.is_goal(state, problem.goal):
            continue
        candidates = []
        carried = sorted(item for item, progress in state["progress"].items() if progress == 1)
        for item, destination in sorted(domain.matches.items()):
            progress = state["progress"][item]
            if progress == 0:
                program, target_pos = "CollectItem", state["item_positions"][item]
                interaction = Operation("Collect", (item, f"c{target_pos}"))
            elif progress == 1:
                program, target_pos = "DeliverItem", state["target_positions"][destination]
                interaction = Operation("Deliver", (item, destination, f"c{target_pos}"))
            else:
                continue
            navigation = Operation("Navigate", (f'c{state["player_pos"]}', f"c{target_pos}"))
            # 推演在独立盘面上完成整段逻辑操作，不修改环境或原问题。
            arrived = domain.apply(state, navigation)
            successor = domain.apply(arrived, interaction)
            target = _node(successor)
            if target["id"] not in nodes:
                nodes[target["id"]] = target
                pending.append(target)
            movement = float(
                navigator.expected_steps(target_pos, step_cost, item_cost, len(carried))[state["player_pos"]]
            )
            edge = _edge(source, target, program, item)
            edge.update(
                refinement=[
                    {"name": navigation.name, "args": list(navigation.args)},
                    {"name": interaction.name, "args": list(interaction.args)},
                ],
                carried_items=carried.copy(),
                expected_movement_steps=movement,
                cost=float((step_cost + item_cost * len(carried)) * (movement + 1)),
                selection_probability=0.0,
                policy_reachable=False,
            )
            candidates.append(edge)
        if candidates:
            costs = np.array([edge["cost"] for edge in candidates])
            best = np.isclose(costs, costs.min(), rtol=1e-12, atol=0)
            for edge, selected in zip(candidates, best):
                edge["selection_probability"] = float(selected / np.count_nonzero(best))
        edges.extend(candidates)

    # 每条宏边使一个进度加一，因此按进度和排序就是拓扑次序。
    ordered = sorted(nodes, key=lambda key: sum(map(int, nodes[key]["progress"])))
    outgoing = {key: [] for key in nodes}
    for edge in edges:
        outgoing[edge["source"]].append(edge)
    reachable = {root["id"]}
    for key in ordered:
        for edge in outgoing[key]:
            edge["policy_reachable"] = key in reachable and edge["selection_probability"] > 0
            if edge["policy_reachable"]:
                reachable.add(edge["target"])
    for key, node in nodes.items():
        node["policy_reachable"] = key in reachable
    paths = {}
    for key in reversed(ordered):
        paths[key] = (
            1
            if domain.is_goal(nodes[key]["state"], problem.goal)
            else sum(paths[edge["target"]] for edge in outgoing[key])
        )
    return {
        "task_id": problem.name,
        "root": root["id"],
        "nodes": list(nodes.values()),
        "edges": edges,
        "progress_nodes": len({node["progress"] for node in nodes.values()}),
        "progress_edges": len({(edge["progress_before"], edge["progress_after"]) for edge in edges}),
        "path_count": paths[root["id"]],
        "full_nodes": len(nodes),
        "full_edges": len(edges),
        "metadata": {
            "level": "macro_program_boundary",
            "execution_context": None,
            "region": "all",
            "progress_order": sorted(problem.initial_state["progress"]),
            "step_cost": step_cost,
            "item_cost": item_cost,
            "policy": "Basic B=1; minimum SR expected cost; uniform ties",
        },
    }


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

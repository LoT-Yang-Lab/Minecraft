"""物品导向 Agent 的受程序约束理论图与纯执行日志认知图。"""

from copy import deepcopy

import numpy as np

from script.analyze_basic_cognitive_map.cognitive_map import (
    build_theoretical_graph as build_basic_graph,
    compare_graphs as compare_basic_graphs,
    reconstruct_graph as reconstruct_basic_graph,
)


SCHEMAS = ("Package", "Batch")


def _context(schema, state):
    """交互边界只保留会约束下一条宏程序的执行上下文。"""
    progress = state["progress"]
    carried = sorted(item for item, value in progress.items() if value == 1)
    if all(value == 2 for value in progress.values()):
        stage = "complete"
    elif schema == "Package":
        stage = "deliver" if carried else "collect"
    else:
        stage = "collect" if 0 in progress.values() else "deliver"
    return {
        "schema": schema,
        "stage": stage,
        "bound_item": carried[0] if schema == "Package" and len(carried) == 1 else None,
    }


def _with_schema(graph, schema):
    """让两个程序的同进度状态保持独立，防止投影时拼接出跨程序路径。"""
    graph = deepcopy(graph)
    contexts = {}
    for node in graph["nodes"]:
        contexts[node["id"]] = _context(schema, node["state"])
        node["context"] = contexts[node["id"]].copy()
        node["id"] = f'{schema}|{node["id"]}'
    for edge in graph["edges"]:
        edge["schema"] = schema
        edge["context"] = contexts[edge["source"]].copy()
        edge["source_context"] = contexts[edge["source"]].copy()
        edge["target_context"] = contexts[edge["target"]].copy()
        for field in ("id", "source", "target"):
            edge[field] = f"{schema}|{edge[field]}"
    if graph["root"] is not None:
        graph["root"] = f'{schema}|{graph["root"]}'
    graph["full_nodes"] = len(graph["nodes"])
    graph["full_edges"] = len(graph["edges"])
    graph["progress_nodes"] = len({node["progress"] for node in graph["nodes"]})
    graph["progress_edges"] = len({(edge["progress_before"], edge["progress_after"]) for edge in graph["edges"]})
    graph["metadata"]["schema"] = schema
    return graph


def build_theoretical_graph(problem, domain, navigator, step_cost=0.1, item_cost=0.0, q=None, beta=1.0):
    """展开所有受 Package/Batch 规则允许的边，再计算 B=1 的实际策略支持。

    两个顶层 Q 固定；softmax 概率只影响开局选择与可达性。程序内部重新
    在受约束候选中比较 SR 导航加交互的期望成本，不沿用 Basic 的概率。
    每条边仍是一段 Navigate 加一次 Collect 或 Deliver，不将 AB 对合并。
    """
    q = np.zeros(2, dtype=np.float64) if q is None else np.asarray(q, dtype=np.float64)
    probabilities = np.exp(beta * (q - q.max()))
    probabilities /= probabilities.sum()
    base = build_basic_graph(problem, domain, navigator, step_cost, item_cost)
    base_nodes = {node["id"]: node for node in base["nodes"]}
    outgoing = {key: [] for key in base_nodes}
    for edge in base["edges"]:
        outgoing[edge["source"]].append(edge)

    graphs = {}
    for schema, schema_probability in zip(SCHEMAS, probabilities):
        # 先沿所有受约束合法候选展开；低概率或非贪心边仍属于理论完整图。
        node_ids = {base["root"]}
        pending = [base["root"]]
        edges = []
        for key in pending:
            state = base_nodes[key]["state"]
            context = _context(schema, state)
            candidates = [
                deepcopy(edge)
                for edge in outgoing[key]
                if (
                    context["stage"] == "collect"
                    and edge["program"] == "CollectItem"
                    or context["stage"] == "deliver"
                    and edge["program"] == "DeliverItem"
                    and (schema == "Batch" or edge["item"] == context["bound_item"])
                )
            ]
            if candidates:
                costs = np.array([edge["cost"] for edge in candidates])
                best = np.isclose(costs, costs.min(), rtol=1e-12, atol=0)
                for edge, selected in zip(candidates, best):
                    edge["selection_probability"] = float(selected / np.count_nonzero(best))
                    edge["policy_reachable"] = False
                    if edge["target"] not in node_ids:
                        node_ids.add(edge["target"])
                        pending.append(edge["target"])
                edges.extend(candidates)

        nodes = {key: deepcopy(base_nodes[key]) for key in pending}
        ordered = sorted(nodes, key=lambda key: sum(map(int, nodes[key]["progress"])))
        schema_outgoing = {key: [] for key in nodes}
        for edge in edges:
            schema_outgoing[edge["source"]].append(edge)
        reachable = {base["root"]} if schema_probability > 0 else set()
        for key in ordered:
            for edge in schema_outgoing[key]:
                edge["policy_reachable"] = key in reachable and edge["selection_probability"] > 0
                if edge["policy_reachable"]:
                    reachable.add(edge["target"])
            nodes[key]["policy_reachable"] = key in reachable
        paths = {}
        for key in reversed(ordered):
            paths[key] = (
                1
                if domain.is_goal(nodes[key]["state"], problem.goal)
                else sum(paths[edge["target"]] for edge in schema_outgoing[key])
            )
        graph = {
            "task_id": problem.name,
            "root": base["root"],
            "nodes": list(nodes.values()),
            "edges": edges,
            "path_count": paths[base["root"]],
            "metadata": {
                "level": "macro_program_boundary",
                "region": "all",
                "progress_order": sorted(problem.initial_state["progress"]),
                "step_cost": step_cost,
                "item_cost": item_cost,
                "schema_probability": float(schema_probability),
                "policy": "Object B=1; schema-constrained minimum SR expected cost; uniform ties",
            },
        }
        graphs[schema] = _with_schema(graph, schema)
    path_counts = {schema: graph["path_count"] for schema, graph in graphs.items()}
    return {
        "task_id": problem.name,
        "q": q.tolist(),
        "schema_probabilities": probabilities.tolist(),
        "graphs": graphs,
        "path_counts": path_counts,
        "path_count": sum(path_counts.values()),
    }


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

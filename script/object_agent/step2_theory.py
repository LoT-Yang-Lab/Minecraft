"""步骤2：读取已保存任务，独立枚举Object两类程序的理论认知地图。"""

import argparse
from copy import deepcopy
import gzip
import json

import numpy as np

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.delivery import Domain, ObjectAgent, Problem, RoomMap
from script.basic_agent.step2_theory import build_theoretical_graph as build_basic_graph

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


def generate_theory(data_dir):
    """按已保存配置生成理论图，不执行Agent。"""
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    settings = shared["configuration"]
    room_map, domain = RoomMap(shared["layout"]), Domain(shared["matches"])
    agent = ObjectAgent(
        room_map,
        gamma=settings["gamma"],
        arrival_reward=settings["arrival_reward"],
        alpha=settings["alpha"],
        beta=settings["beta"],
    )
    with (
        (data_dir / "tasks.jsonl").open(encoding="utf-8") as task_file,
        gzip.open(data_dir / "theoretical_graphs.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as output,
    ):
        count = 0
        for payload in map(json.loads, task_file):
            graph = build_theoretical_graph(
                Problem(**payload),
                domain,
                agent.navigator,
                settings["step_cost"],
                settings["item_cost"],
                q=settings["initial_q"],
                beta=settings["beta"],
            )
            for schema, expected in (("Package", (20, 24, 6)), ("Batch", (15, 24, 36))):
                result = graph["graphs"][schema]
                assert (result["progress_nodes"], result["progress_edges"], result["path_count"]) == expected
            output.write(json.dumps(graph, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    print(f"Object理论图：{count}个任务，已保存到{data_dir / 'theoretical_graphs.jsonl.gz'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/object_cognitive_map")
    args = parser.parse_args()
    generate_theory(args.data_dir)


if __name__ == "__main__":
    main()

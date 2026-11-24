"""步骤2：对步骤3生成的每道任务，枚举 Object 两种程序允许的理论认知图。

读取 data/object_cognitive_map/ 下的 configuration.json 和 tasks.jsonl，
写入 theoretical_graphs.jsonl.gz；不运行 Agent，也不读取步骤4的真实轨迹。
因此首次批量分析要按3→2→4→5→6运行，而不是按文件编号直接从2开始。

“理论允许”与“当前贪心策略会选”分别记录：所有合法分支留在理论图中，
当前参数和 B=1 下的可达分支仅附加策略支持标记，不用于删除理论边。
"""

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

from cognitivemap.agents import BasicAgent, Domain, Representation
from cognitivemap.environment import Problem, RoomMap
from script.basic_agent.step2_theory import _edge, _node

SCHEMAS = ("Package", "Batch")


def _context(schema, state):
    """从交互后的物品进度，恢复该程序下一次决策所需的上下文。

    Package 在取到某件物品后绑定它，必须先送达才可选下一件；Batch 只需
    记录“仍在取件”还是“全部取完后送件”。进度2表示已送达，三件都为2才终止。
    """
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
    """复制单程序图，给完整节点和边的标识添加程序前缀及执行上下文。

    相同的物理状态若属于不同顶层程序，其后允许的动作可能不同，因此完整图
    中必须区分。progress_* 另计仅按三位进度合并后的规模，专供投影与显示。
    """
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


def _position_context_graph(problem, domain, mdp, step_cost, item_cost):
    """为尚未迁移的 Object 分析保留独立的位置执行上下文，不复用 Basic 认知图。

    Basic 的运行图使用元组邻接表；Object 的逐任务执行审计仍使用完整
    节点与边的字典格式，因此在这里独立展开，不作为 Basic 的搜索图。
    """
    root = _node(problem.initial_state)
    nodes, pending, edges = {root["id"]: root}, [root], []
    for source in pending:
        state = source["state"]
        if domain.is_goal(state, problem.goal):
            continue
        carried = sorted(item for item, value in state["progress"].items() if value == 1)
        for action in domain.candidate_interactions(state):
            item, cell = action.args
            program = "CollectItem" if action.name == "Pickup" else "DeliverItem"
            position = int(cell[1:])
            navigation, interaction = BasicAgent.refine(
                domain, state, dict(program=program, item=item, target=position)
            )
            successor = domain.result(domain.result(state, navigation), interaction)
            target = _node(successor)
            if target["id"] not in nodes:
                nodes[target["id"]] = target
                pending.append(target)
            movement = float(mdp.expected_steps(position, region="all")[state["player_pos"]])
            edge = _edge(source, target, program, item)
            edge.update(
                refinement=[dict(name=bound.name, args=list(bound.args)) for bound in (navigation, interaction)],
                carried_items=carried.copy(),
                expected_movement_steps=movement,
                cost=float((step_cost + item_cost * len(carried)) * (movement + 1)),
                selection_probability=0.0,
                policy_reachable=False,
            )
            edges.append(edge)
    return dict(root=root["id"], nodes=list(nodes.values()), edges=edges)


def build_theoretical_graph(problem, domain, mdp, step_cost=0.1, item_cost=0.0, q=None, beta=1.0):
    """展开所有受 Package/Batch 规则允许的边，再计算 B=1 的实际策略支持。

    两个顶层 Q 固定；softmax 概率只影响开局选择与可达性。程序内部重新
    在受约束候选中比较 SR 导航加交互的期望成本，不沿用 Basic 的概率。
    每条边仍是一段 Navigate 加一次 Pickup 或 Deliver，不将 AB 对合并。
    """
    # 两项 Q 只描述跨任务共享的程序偏好；减去最大值不改 softmax，只避免指数溢出。
    q = np.zeros(2, dtype=np.float64) if q is None else np.asarray(q, dtype=np.float64)
    probabilities = np.exp(beta * (q - q.max()))
    probabilities /= probabilities.sum()
    # 当前 Object 分析独立展开自己的位置执行上下文，不依赖 Basic 的抽象图格式。
    base = _position_context_graph(problem, domain, mdp, step_cost, item_cost)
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
                # B=1 只比较下一次导航加交互的成本，并列最小值等概率。
                # selected 为 False 的边仍加入 edges；理论合法性不等于贪心可选性。
                costs = np.array([edge["cost"] for edge in candidates])
                best = np.isclose(costs, costs.min(), rtol=1e-12, atol=0)
                for edge, selected in zip(candidates, best):
                    edge["selection_probability"] = float(selected / np.count_nonzero(best))
                    edge["policy_reachable"] = False
                    if edge["target"] not in node_ids:
                        node_ids.add(edge["target"])
                        pending.append(edge["target"])
                edges.extend(candidates)

        # 每次成功取送都会使进度总和增加1，所以按总和排序即可沿有向无环图传播。
        nodes = {key: deepcopy(base_nodes[key]) for key in pending}
        ordered = sorted(nodes, key=lambda key: sum(map(int, nodes[key]["progress"])))
        schema_outgoing = {key: [] for key in nodes}
        for edge in edges:
            schema_outgoing[edge["source"]].append(edge)
        # 必须从本程序入口可达，且每一步均有正选择概率，才算整条策略支持的边。
        # 这比“某节点局部成本最小”更严格：局部最优节点本身也可能无法被访问。
        reachable = {base["root"]} if schema_probability > 0 else set()
        for key in ordered:
            for edge in schema_outgoing[key]:
                edge["policy_reachable"] = key in reachable and edge["selection_probability"] > 0
                if edge["policy_reachable"]:
                    reachable.add(edge["target"])
            nodes[key]["policy_reachable"] = key in reachable
        # 逆拓扑动态规划累计所有合法完整事件顺序；不以贪心概率筛掉候选。
        # 终止节点贡献一条空后缀，其余节点把各合法后继的路径数相加。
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
    """逐任务写入两种程序的理论图，使用步骤3保存的同一套地图与数值参数。

    Representation 在这里提供与执行端一致的 SR 导航器；不会调用 act、学习或采样。
    理论输出每行对应一题，顺序与 tasks.jsonl 相同，供步骤5逐题核对。
    """
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    settings = shared["configuration"]
    room_map = RoomMap(shared["layout"])
    domain = Domain(shared["matches"], room_map)
    representation = Representation(
        room_map,
        gamma=settings["gamma"],
        arrival_reward=settings["arrival_reward"],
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
                representation.mdp,
                settings["step_cost"],
                settings["item_cost"],
                q=settings["initial_q"],
                beta=settings["beta"],
            )
            # 三件物品时，Package 有3!种配对次序，Batch 有3!×3!种先取后送次序。
            # 同时核对进度图节点/边数，用来发现枚举规则发生意外变化。
            for schema, expected in (("Package", (20, 24, 6)), ("Batch", (15, 24, 36))):
                result = graph["graphs"][schema]
                assert (result["progress_nodes"], result["progress_edges"], result["path_count"]) == expected
            output.write(json.dumps(graph, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    print(f"Object理论图：{count}个任务，已保存到{data_dir / 'theoretical_graphs.jsonl.gz'}")


def main():
    """从命令行确定步骤3的输出目录，仅生成理论文件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/object_cognitive_map")
    args = parser.parse_args()
    generate_theory(args.data_dir)


if __name__ == "__main__":
    main()

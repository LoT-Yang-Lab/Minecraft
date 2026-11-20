"""第二步：读取专用任务，枚举完整理论认知地图；不执行 Agent。"""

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

from cognitivemap.delivery import Domain, Operation, Problem, RoomMap, SRNavigator


def _work(state, room_map, matches):
    """HasWork 的直接展开：只包含当前可取物品与背包物品的匹配目的地。"""
    candidates = []
    for item, destination in sorted(matches.items()):
        progress = state["progress"][item]
        if progress == 0:
            program, target = "CollectItem", state["item_positions"][item]
        elif progress == 1:
            program, target = "DeliverItem", state["target_positions"][destination]
        else:
            continue
        room = room_map.cell_rooms[target]
        candidates.append(
            {
                "program": program,
                "item": item,
                "target_pos": target,
                "room": room,
                "region": room_map.room_regions[room],
            }
        )
    return candidates


def _node(state, region=None, room=None, previous_region=None):
    """节点保留真实位置和会影响后续细化的区域、房间与最近返回区域。"""
    progress = "".join(str(state["progress"][item]) for item in sorted(state["progress"]))
    context = {"region": region, "room": room, "previous_region": previous_region}
    return {
        "id": f'{state["player_pos"]}:{progress}|{region or "-"}|{room or "-"}|{previous_region or "-"}',
        "state": deepcopy(state),
        "progress": progress,
        "context": context,
    }


def _after_interaction(state, region, room, room_map, matches, goal=None):
    """零步返回立即归一化；房间返回不释放区域，区域空了才回到顶层。"""
    work = _work(state, room_map, matches)
    completed = goal is not None and all(state["progress"][item] == value for item, value in goal.items())
    if completed or not any(candidate["region"] == region for candidate in work):
        return _node(state, previous_region=region)
    if not any(candidate["room"] == room for candidate in work):
        room = None
    return _node(state, region=region, room=room)


def _edge(source, target, region, program, item=None):
    suffix = f":{item}" if item is not None else ""
    return {
        "id": f'{source["id"]}>{target["id"]}:{region}:{program}{suffix}',
        "source": source["id"],
        "target": target["id"],
        "region": region,
        "program": program,
        "item": item,
        "target_pos": target["state"]["player_pos"],
        "progress_before": source["progress"],
        "progress_after": target["progress"],
        "source_context": source["context"].copy(),
        "target_context": target["context"].copy(),
    }


def _finish_theory(graph, goal):
    """完整图和区域图都按进度递增，支持和路径计数可在拓扑序中精确计算。"""
    nodes = {node["id"]: node for node in graph["nodes"]}
    outgoing = {key: [] for key in nodes}
    for edge in graph["edges"]:
        outgoing[edge["source"]].append(edge)
    ordered = sorted(nodes, key=lambda key: sum(map(int, nodes[key]["progress"])))
    reached = {graph["root"]}
    for key in ordered:
        nodes[key]["policy_reachable"] = key in reached
        for edge in outgoing[key]:
            edge["policy_reachable"] = key in reached and edge["selection_probability"] > 0
            if edge["policy_reachable"]:
                reached.add(edge["target"])
    paths = {}
    for key in reversed(ordered):
        paths[key] = (
            1
            if all(nodes[key]["state"]["progress"][i] == value for i, value in goal.items())
            else sum(paths[edge["target"]] for edge in outgoing[key])
        )
    graph.update(
        full_nodes=len(nodes),
        full_edges=len(graph["edges"]),
        path_count=paths[graph["root"]],
        progress_nodes=len({node["progress"] for node in nodes.values()}),
        progress_edges=len(
            {(edge["progress_before"], edge["progress_after"], edge["region"]) for edge in graph["edges"]}
        ),
    )
    return graph


def _regional_graph(full, goal):
    """完整合法细化压缩成一次区域调用，不跨接不同调用的内部片段。"""
    nodes = {node["id"]: node for node in full["nodes"]}
    outgoing = {key: [] for key in nodes}
    for edge in full["edges"]:
        outgoing[edge["source"]].append(edge)
    boundary = {key: node for key, node in nodes.items() if node["context"]["region"] is None}
    edges = {}
    for source in boundary.values():
        pending = [
            (edge, edge["selection_probability"], edge["cost"], edge["expected_movement_steps"])
            for edge in outgoing[source["id"]]
        ]
        while pending:
            last, probability, cost, movement = pending.pop()
            target = nodes[last["target"]]
            if target["id"] in boundary:
                edge = _edge(source, target, last["region"], "WorkInRegion")
                if edge["id"] not in edges:
                    edge.update(
                        selection_probability=0.0,
                        weighted_cost=0.0,
                        weighted_movement=0.0,
                        minimum_legal_cost=cost,
                        internal_refinements=0,
                    )
                    edges[edge["id"]] = edge
                aggregate = edges[edge["id"]]
                aggregate["selection_probability"] += probability
                aggregate["weighted_cost"] += probability * cost
                aggregate["weighted_movement"] += probability * movement
                aggregate["minimum_legal_cost"] = min(aggregate["minimum_legal_cost"], cost)
                aggregate["internal_refinements"] += 1
            else:
                pending.extend(
                    (
                        edge,
                        probability * edge["selection_probability"],
                        cost + edge["cost"],
                        movement + edge["expected_movement_steps"],
                    )
                    for edge in outgoing[target["id"]]
                )
    for edge in edges.values():
        probability = edge["selection_probability"]
        edge["cost"] = edge.pop("weighted_cost") / probability if probability else edge["minimum_legal_cost"]
        edge["expected_movement_steps"] = edge.pop("weighted_movement") / probability if probability else None
    graph = {
        "task_id": full["task_id"],
        "root": full["root"],
        "nodes": list(boundary.values()),
        "edges": list(edges.values()),
        "metadata": {**full["metadata"], "level": "regional_call_boundary"},
    }
    return _finish_theory(graph, goal)


def build_theoretical_graph(problem, domain, navigator, step_cost=0.1, item_cost=0.0, q=None, beta=1.0):
    """枚举所有合法房间/区域细化；B=1与softmax只标注概率，不删合法边。"""
    room_map = navigator.map
    regions = tuple(room_map.region_cells)
    q = np.zeros(len(regions)) if q is None else np.asarray(q, dtype=float).copy()
    root = _node(problem.initial_state)
    nodes, pending, edges = {root["id"]: root}, [root], []
    for source in pending:
        state, context = source["state"], source["context"]
        if domain.is_goal(state, problem.goal):
            continue
        work = _work(state, room_map, domain.matches)
        if not work:
            continue
        if context["region"] is None:
            available = [
                region
                for region in regions
                if region != context["previous_region"] and any(candidate["region"] == region for candidate in work)
            ]
            logits = beta * q[[regions.index(region) for region in available]]
            weights = np.exp(logits - logits.max())
            probabilities = dict(zip(available, weights / weights.sum()))
        else:
            probabilities = {context["region"]: 1.0}
        for region, regional_probability in probabilities.items():
            candidates = []
            for candidate in work:
                if candidate["region"] != region or context["room"] not in (None, candidate["room"]):
                    continue
                target_pos, item = candidate["target_pos"], candidate["item"]
                navigation = Operation("Navigate", (f'c{state["player_pos"]}', f"c{target_pos}"))
                interaction = (
                    Operation("Collect", (item, f"c{target_pos}"))
                    if candidate["program"] == "CollectItem"
                    else Operation("Deliver", (item, domain.matches[item], f"c{target_pos}"))
                )
                successor = domain.apply(domain.apply(state, navigation), interaction)
                target = _after_interaction(
                    successor, region, candidate["room"], room_map, domain.matches, problem.goal
                )
                if target["id"] not in nodes:
                    nodes[target["id"]] = target
                    pending.append(target)
                load = sum(value == 1 for value in state["progress"].values())
                movement = float(
                    navigator.expected_steps(target_pos, step_cost, item_cost, load, region=region)[state["player_pos"]]
                )
                edge = _edge(source, target, region, candidate["program"], item)
                edge.update(
                    room=candidate["room"],
                    expected_movement_steps=movement,
                    cost=float((step_cost + item_cost * load) * (movement + 1)),
                    region_probability=float(regional_probability),
                    selection_probability=0.0,
                    refinement=[{"name": op.name, "args": list(op.args)} for op in (navigation, interaction)],
                )
                candidates.append(edge)
            costs = np.array([edge["cost"] for edge in candidates])
            best = np.isclose(costs, costs.min(), rtol=1e-12, atol=0)
            for edge, selected in zip(candidates, best):
                edge["selection_probability"] = float(regional_probability * selected / np.count_nonzero(best))
            edges.extend(candidates)
    graph = {
        "task_id": problem.name,
        "root": root["id"],
        "nodes": list(nodes.values()),
        "edges": edges,
        "metadata": {
            "level": "interaction_boundary",
            "step_cost": step_cost,
            "item_cost": item_cost,
            "policy": "Location B=1; room/region commitment; softmax frozen Q; uniform cost ties",
        },
    }
    full = _finish_theory(graph, problem.goal)
    return {
        "task_id": problem.name,
        "q": q.tolist(),
        "regions": list(regions),
        "graphs": {"full": full, "compressed": _regional_graph(full, problem.goal)},
    }


def generate_theory(data_dir):
    """完整合法细化与策略支持分开保存；不按真实采样结果删边。"""
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    settings = shared["configuration"]
    domain = Domain(shared["matches"])
    navigator = SRNavigator(RoomMap(shared["layout"]), settings["gamma"], settings["arrival_reward"])
    with (
        (data_dir / "tasks.jsonl").open(encoding="utf-8") as tasks,
        gzip.open(data_dir / "theoretical_graphs.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as theories,
    ):
        for row in map(json.loads, tasks):
            theory = build_theoretical_graph(
                Problem(**row),
                domain,
                navigator,
                settings["step_cost"],
                settings["item_cost"],
                q=settings["initial_q"],
                beta=settings["beta"],
            )
            theories.write(json.dumps(theory, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/location_cognitive_map/cyclic")
    args = parser.parse_args()
    generate_theory(args.data_dir)
    print("理论图已保存：", args.data_dir)


if __name__ == "__main__":
    main()

"""第2步：读取专用任务，枚举完整理论认知地图；不执行 Agent。

输入是第3步保存的任务、地图及固定参数；输出是 theoretical_graphs.jsonl.gz，
每题同时包含逐次交互的完整图和以整次区域调用为边的压缩图。
完整图保留所有合法细化；B=1、冻结区域 Q 与 softmax 只标注策略概率和可达支持，
不会把合法但当前贪心不选的分支删掉。因此应先运行3，再运行2。
批量理论图的策略支持标注只适用于 B=1；单任务区域调用构图不受束宽限制。
"""

import argparse
from copy import copy, deepcopy
import gzip
import json
import numpy as np

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.agents import Domain, SpatialMDP
from cognitivemap.environment import Problem, RoomMap


def build_regional_call_map(agent, state=None):
    """枚举当前单题所有完整 WorkInRegion 调用，返回可保存为 JSON 的图。

    默认从绑定任务的初态开始，也可显式指定起始状态。完整节点保留进度和
    玩家位置；仅在展示投影时合并同进度节点，不为投影边虚构唯一成本或概率。
    每次区域调用直接读取区域认知图的全部叶节点，不进行搜索、采样或束剪枝，
    因此不受 Agent 当前 beam_width 的限制；同时保留调用内部所有合法单次取送边。
    """
    problem = agent.representation.problem
    initial = problem.initial_state
    start_state = initial if state is None else state
    items = sorted(initial["progress"])
    start = (tuple(start_state["progress"][item] for item in items), start_state["player_pos"])
    required = [(items.index(item), stage) for item, stage in problem.goal.items()]

    # 浅拷贝只隔离调用上下文，继续共用原有任务、地图和 SR，不重新计算空间模型。
    # 即使真实 Agent 正在同一区域工作，理论调用边界也没有任何房间承诺。
    model = copy(agent)
    model.region, model.room = None, None
    regions = sorted(model.representation.mdp.map.region_cells)

    def progress_id(progress):
        """按固定物品顺序生成展示用进度字符串。"""
        return "".join(map(str, progress))

    def node_id(node):
        """完整节点身份同时保留进度与玩家位置。"""
        return f"{progress_id(node[0])}@{node[1]}"

    nodes, pending, edges = {start}, [start], set()
    interaction_edges = set()
    for source in pending:
        progress, position = source
        if all(progress[index] == stage for index, stage in required):
            continue

        # 只从固定任务事实和节点进度恢复假设状态，不沿真实执行状态拼接分支。
        # 尚未取件留在初始位置；携带物品无地图位置；已送达物品位于配对目标。
        current = deepcopy(initial)
        current["player_pos"] = position
        current["progress"] = dict(zip(items, progress))
        for item, stage in zip(items, progress):
            if stage == 0:
                current["item_positions"][item] = initial["item_positions"][item]
            elif stage == 1:
                current["item_positions"][item] = None
            else:
                current["item_positions"][item] = initial["target_positions"][problem.matches[item]]
        for region in regions:
            graph = model.build_cognitive_map(current, region=region)
            # 单次取送边来自完整局部图，保留宏调用起点以区分不同调用上下文。
            for interaction_source, outgoing in graph.items():
                for program, item, target, _ in outgoing:
                    interaction_edges.add((source, interaction_source, target, program, item, region))
            for target, outgoing in graph.items():
                # 没有本区工作时只有起点本身，不能把空调用画成自环。
                # 其余叶节点均表示区域已清空或提前满足了任务目标 G。
                if outgoing or target == source:
                    continue
                edges.add((source, target, region))
                if target not in nodes:
                    nodes.add(target)
                    pending.append(target)

    # 保留完整边界状态图，再单独合并进度投影；排序和去重不依赖遍历次序。
    projected = {(progress_id(source[0]), progress_id(target[0]), region) for source, target, region in edges}
    interaction_projected = {
        (progress_id(source[0]), progress_id(target[0]), program, item, region)
        for _, source, target, program, item, region in interaction_edges
    }
    observed = set()
    for call in getattr(agent, "region_calls", []):
        before, after = call.get("start_state"), call.get("end_state")
        if before is None or after is None:
            continue
        observed.add(
            (
                progress_id(tuple(before["progress"][item] for item in items)),
                progress_id(tuple(after["progress"][item] for item in items)),
                call["region"],
            )
        )
    return {
        "task_id": problem.name,
        "items": items,
        "root": node_id(start),
        "nodes": [
            {"id": node_id(node), "progress": progress_id(node[0]), "position": node[1]} for node in sorted(nodes)
        ],
        "edges": [
            {"source": node_id(source), "target": node_id(target), "region": region}
            for source, target, region in sorted(edges)
        ],
        "projection": {
            "nodes": sorted({progress_id(node[0]) for node in nodes}),
            "edges": [
                {"source": source, "target": target, "region": region} for source, target, region in sorted(projected)
            ],
        },
        "interaction_projection": {
            "nodes": sorted({node for source, target, _, _, _ in interaction_projected for node in (source, target)}),
            "edges": [
                {"source": source, "target": target, "program": program, "item": item, "region": region}
                for source, target, program, item, region in sorted(interaction_projected)
            ],
        },
        "interaction_edges": [
            {
                "source": node_id(source),
                "target": node_id(target),
                "call_source": node_id(call_source),
                "program": program,
                "item": item,
                "region": region,
            }
            for call_source, source, target, program, item, region in sorted(interaction_edges)
        ],
        # 真实调用仅作独立对照，不参与上方理论节点或边的构造。
        "observed_edges": [
            {"source": source, "target": target, "region": region} for source, target, region in sorted(observed)
        ],
    }


def _work(state, room_map, matches):
    """把当前状态展开成可立即规划的取送目标，返回带房间/区域信息的候选列表。

    进度0表示尚未取件，只有取件工作；进度1表示已携带，才激活对应送件工作；
    进度2已经送达，不再产生候选。目的地存在不等于它现在就是合法工作。
    """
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
    """创建交互边界节点，深拷贝物理状态并保留会影响下一步的执行上下文。

    同一进度字符串可能对应不同玩家位置、区域承诺或房间承诺，不能在完整图中合并。
    previous_region 用来禁止刚返回的区域立刻被重选；region=None 表示可在顶层重新选区域。
    显示图中的三位进度只是稍后为了比较文档而构造的投影，不是这里的完整节点身份。
    """
    progress = "".join(str(state["progress"][item]) for item in sorted(state["progress"]))
    context = {"region": region, "room": room, "previous_region": previous_region}
    return {
        "id": f'{state["player_pos"]}:{progress}|{region or "-"}|{room or "-"}|{previous_region or "-"}',
        "state": deepcopy(state),
        "progress": progress,
        "context": context,
    }


def _after_interaction(state, region, room, room_map, matches, goal=None):
    """成功交互后更新承诺，返回下一个可作选择的节点，不额外制造物理动作。

    先重新计算工作，因为取件可能刚刚激活本区域内的送件。区域清空或任务完成时
    回顶层并记录刚返回区域；只有房间清空时仅解除房间承诺，仍留在原区域继续工作。
    """
    work = _work(state, room_map, matches)
    completed = goal is not None and all(state["progress"][item] == value for item, value in goal.items())
    if completed or not any(candidate["region"] == region for candidate in work):
        return _node(state, previous_region=region)
    if not any(candidate["room"] == room for candidate in work):
        room = None
    return _node(state, region=region, room=room)


def _edge(source, target, region, program, item=None):
    """为一次带区域归属的细化创建边；节点相同但区域/操作/物品不同仍是不同边。"""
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
    """补充策略可达标记与合法路径数，返回包含统计量的原图。

    每次交互让总进度严格增加，压缩后的区域调用也至少完成一次交互，因此两种图
    都可以按总进度排序。策略支持只沿正概率边传播；合法路径数则计入所有合法边。
    """
    nodes = {node["id"]: node for node in graph["nodes"]}
    outgoing = {key: [] for key in nodes}
    for edge in graph["edges"]:
        outgoing[edge["source"]].append(edge)
    ordered = sorted(nodes, key=lambda key: sum(map(int, nodes[key]["progress"])))
    # 正概率本身还不够：只有源节点能从根被当前策略到达，这条边才属于策略可达支持。
    reached = {graph["root"]}
    for key in ordered:
        nodes[key]["policy_reachable"] = key in reached
        for edge in outgoing[key]:
            edge["policy_reachable"] = key in reached and edge["selection_probability"] > 0
            if edge["policy_reachable"]:
                reached.add(edge["target"])
    # 逆序做动态计数：终点贡献一条完成路径，非终点累加所有合法后继的完成路径数。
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
    """把完整合法细化压缩成一次 WorkInRegion，输出区域调用边界图。

    只把 region=None 的顶层节点当边界，从该节点沿同一次调用的内部细化走到下一边界。
    概率沿路径相乘，同起终点的不同内部细化合并相加，成本按路径概率加权。
    这里处理的是同一题的理论分支，不把不同起始上下文的片段拼成虚构调用。
    """
    nodes = {node["id"]: node for node in full["nodes"]}
    outgoing = {key: [] for key in nodes}
    for edge in full["edges"]:
        outgoing[edge["source"]].append(edge)
    boundary = {key: node for key, node in nodes.items() if node["context"]["region"] is None}
    edges = {}
    for source in boundary.values():
        # 栈元素携带当前分支累计概率、累计成本和移动步数，直到区域真正返回。
        pending = [
            (edge, edge["selection_probability"], edge["cost"], edge["expected_movement_steps"])
            for edge in outgoing[source["id"]]
        ]
        while pending:
            last, probability, cost, movement = pending.pop()
            target = nodes[last["target"]]
            if target["id"] in boundary:
                # 一个区域调用可能有多种内部事件顺序，但若起点、终点、区域相同就合并为一条边。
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
        # 合法但策略概率为0的边仍保留；其成本用合法细化的最小值表示，移动期望不作虚构。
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
    """按单题初始状态枚举所有合法房间/区域细化，返回 full 与 compressed 两种理论图。

    节点展开只受任务规则、区域承诺和房间承诺限制。导航期望由给定 SR 执行器计算，
    用于给每个合法目标标注成本，再按 B=1 为最低成本候选分配选择概率。
    这不是替 Agent 搜索最优任务路线，概率为0的合法目标仍出现在完整理论图中。
    """
    room_map = navigator.map
    regions = tuple(room_map.region_cells)
    q = np.zeros(len(regions)) if q is None else np.asarray(q, dtype=float).copy()
    root = _node(problem.initial_state)
    nodes, pending, edges = {root["id"]: root}, [root], []
    # 遍历时把新节点追加到 pending，每个完整状态/上下文只展开一次。
    for source in pending:
        state, context = source["state"], source["context"]
        if domain.is_goal(state, problem.goal):
            continue
        work = _work(state, room_map, domain.matches)
        if not work:
            continue
        if context["region"] is None:
            # 顶层只允许有当前工作的区域；刚返回区域被排除。减去最大 logit 保持数值稳定。
            available = [
                region
                for region in regions
                if region != context["previous_region"] and any(candidate["region"] == region for candidate in work)
            ]
            logits = beta * q[[regions.index(region) for region in available]]
            weights = np.exp(logits - logits.max())
            probabilities = dict(zip(available, weights / weights.sum()))
        else:
            # 区域尚未清空时保持承诺，不再次使用 Q 选择另一区域。
            probabilities = {context["region"]: 1.0}
        for region, regional_probability in probabilities.items():
            candidates = []
            for candidate in work:
                # 尚未绑定房间时比较本区所有合法工作；绑定后只能选择该房间的工作。
                if candidate["region"] != region or context["room"] not in (None, candidate["room"]):
                    continue
                target_pos, item = candidate["target_pos"], candidate["item"]
                navigation = domain.ground("Navigate", f'c{state["player_pos"]}', f"c{target_pos}")
                interaction = (
                    domain.ground("Pickup", item, f"c{target_pos}")
                    if candidate["program"] == "CollectItem"
                    else domain.ground("Deliver", item, f"c{target_pos}")
                )
                # 理论边从当前边界直接描述“完成导航＋成功交互”的逻辑结果。
                # 物理移动并未实际发生；其期望步数由下方导航策略单独计算。
                successor = domain.result(domain.result(state, navigation), interaction)
                target = _after_interaction(
                    successor, region, candidate["room"], room_map, domain.matches, problem.goal
                )
                if target["id"] not in nodes:
                    nodes[target["id"]] = target
                    pending.append(target)
                # 本次交互前负载固定；+1把交互本身也作为一个付费物理步计入目标成本。
                load = sum(value == 1 for value in state["progress"].values())
                movement = float(navigator.expected_steps(target_pos, region=region)[state["player_pos"]])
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
            # 相同最低成本的目标均分本区域选择概率；这里只标注，不筛除较贵的合法候选。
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
    """逐题读取第3步的固定输入，流式写出理论图，不读取真实执行结果。

    同一 SpatialMDP 复用固定地图的导航计算；每题图仍保留自己的完整状态身份。
    第5步会按相同任务顺序读取这些理论图，在经验图独立重建之后才进行比较。
    """
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    settings = shared["configuration"]
    if settings.get("beam_width", 1) != 1:
        raise ValueError("Location 理论策略支持仅适用于 beam_width=1；暂不支持更大束宽或不剪枝搜索")
    navigator = SpatialMDP(RoomMap(shared["layout"]), settings["gamma"], settings["arrival_reward"])
    with (
        (data_dir / "tasks.jsonl").open(encoding="utf-8") as tasks,
        gzip.open(data_dir / "theoretical_graphs.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as theories,
    ):
        for row in map(json.loads, tasks):
            problem = Problem(**{**row, "matches": row.get("matches", shared["matches"])})
            theory = build_theoretical_graph(
                problem,
                Domain(problem.matches, navigator.map),
                navigator,
                settings["step_cost"],
                settings["item_cost"],
                q=settings["initial_q"],
                beta=settings["beta"],
            )
            theories.write(json.dumps(theory, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    """读取第3步的任务目录并生成理论文件；不会重采样任务或调用真实执行循环。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/location_cognitive_map/cyclic")
    args = parser.parse_args()
    generate_theory(args.data_dir)
    print("理论图已保存：", args.data_dir)


if __name__ == "__main__":
    main()

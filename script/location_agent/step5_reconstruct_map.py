"""第5步：从真实物理日志重建认知地图，与独立理论图比较并保存绘图输入。

输入为第3步任务/配置、第2步理论图和第4步 trials.jsonl.gz；输出为经验图、
逐题比较、固定分母覆盖曲线、共同进度投影和一条示例轨迹的数据。
交互读取 steps 的物理动作与进度变化，区域归属和边界读取实际 region_calls；不读理论图补经验边。
先逐题保留位置与执行上下文进行比较，再在显示层聚合进度；两种覆盖范围不能混用。
本分析包含 B=1 局部贪心的策略支持检查，暂不支持更大束宽或无剪枝执行。
"""

import argparse
from collections import Counter
from copy import deepcopy
import gzip
from itertools import groupby
import json
import numpy as np

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.agents import Domain, SpatialMDP
from cognitivemap.environment import Problem, RoomMap
from script.basic_agent.step5_reconstruct_map import completed_event, compare_position_graphs as compare_basic_graphs
from script.location_agent.step2_theory import _after_interaction, _edge, _node, _work

LEVELS = ("full", "compressed")


DIRECTIONS = ("UP", "DOWN", "LEFT", "RIGHT")


def _interaction(step):
    """仅在物理取送动作与对应物品的进度增量一致时返回实际事件。"""
    event = completed_event(step)
    if event is None:
        return None
    name, item = event
    return ("CollectItem" if name == "Pickup" else "DeliverItem"), item


def reconstruct_graph(problem, trials, room_map, domain=None):
    """从物理反馈和实际区域调用区间恢复两级经验图，不读取候选或理论边。

    full 的边结束于成功取送；compressed 的边对应实际完成的区域调用。
    每局独立恢复上下文，调用前的接近移动计入所属区域；未结束片段只记录为不完整。
    """
    domain = Domain(problem.matches, room_map) if domain is None else domain
    root = _node(problem.initial_state)
    graphs = {
        level: {
            "task_id": problem.name,
            "root": root["id"],
            "nodes": {root["id"]: root},
            "edges": {},
            "trial_count": 0,
            "program_count": 0,
            "metadata": {"source": "physical_execution_log_and_region_calls", "level": level},
        }
        for level in LEVELS
    }
    incomplete = []

    def record_edge(level, source, target, region, program, item, segment):
        """累计实际连续步骤的次数、移动步数、成本与反馈。"""
        graph = graphs[level]
        graph["nodes"].setdefault(source["id"], source)
        graph["nodes"].setdefault(target["id"], target)
        edge = _edge(source, target, region, program, item)
        if edge["id"] not in graph["edges"]:
            edge.update(count=0, total_movement_steps=0, total_steps=0, total_cost=0.0, total_reward=0.0)
            graph["edges"][edge["id"]] = edge
        aggregate = graph["edges"][edge["id"]]
        aggregate["count"] += 1
        aggregate["total_movement_steps"] += sum(step["action"]["kind"] in DIRECTIONS for step in segment)
        aggregate["total_steps"] += len(segment)
        aggregate["total_cost"] += sum(step["cost"] for step in segment)
        aggregate["total_reward"] += sum(step["reward"] for step in segment)
        graph["program_count"] += 1

    for trial in trials:
        for graph in graphs.values():
            graph["trial_count"] += 1
        source, cursor, unfinished = root, 0, False
        steps = trial["steps"]
        for call in trial.get("region_calls", []):
            start, end, region = call["start_step"], call["end_step"], call["region"]
            stop = len(steps) if end is None else end
            if start != cursor or not start < stop <= len(steps):
                unfinished = True
                break
            call_source, segment = source, []
            for index in range(start, stop):
                step = steps[index]
                segment.append(step)
                event = _interaction(step)
                if event is None:
                    continue
                # 房间承诺从首次成功交互建立，区域调用身份和结束时间来自实际 Agent 日志。
                room = source["context"]["room"] or room_map.cell_rooms[step["next_state"]["player_pos"]]
                if end is not None and index + 1 == end:
                    target = _node(step["next_state"], previous_region=region)
                else:
                    work = _work(step["next_state"], room_map, domain.matches)
                    if not any(candidate["room"] == room for candidate in work):
                        room = None
                    target = _node(step["next_state"], region=region, room=room)
                program, item = event
                record_edge("full", source, target, region, program, item, segment)
                source, segment = target, []
            if end is not None and not segment and source["context"]["region"] is None:
                record_edge("compressed", call_source, source, region, "WorkInRegion", None, steps[start:stop])
            else:
                unfinished = True
            cursor = stop
        if unfinished or cursor != len(steps):
            incomplete.append(trial.get("trial_id", problem.name))
    for graph in graphs.values():
        graph["nodes"] = list(graph["nodes"].values())
        graph["edges"] = list(graph["edges"].values())
        for edge in graph["edges"]:
            for quantity in ("movement_steps", "steps", "cost", "reward"):
                edge[f"mean_{quantity}"] = edge[f"total_{quantity}"] / edge["count"]
    return {"task_id": problem.name, "graphs": graphs, "incomplete_trials": incomplete}


def compare_graphs(theory, empirical):
    """完整执行上下文与整次区域调用分别比较，进度投影不替代完整态校验。"""
    return {
        "task_id": theory["task_id"],
        "by_level": {
            level: compare_basic_graphs(theory["graphs"][level], empirical["graphs"][level])
            for level in ("full", "compressed")
        },
        "incomplete_trials": empirical["incomplete_trials"],
    }


def audit_execution(problem, trials, room_map, navigator, step_cost=0.1, item_cost=0.0, domain=None):
    """分别核对环境物理反馈与 Agent 调用承诺；检查只评价日志，不补经验边。"""
    domain = Domain(problem.matches, room_map) if domain is None else domain
    issues, movement_steps, consistent_moves = [], 0, 0
    for trial in trials:
        steps = trial["steps"]
        expected_state = deepcopy(problem.initial_state)
        context = _node(expected_state)["context"]
        calls, schemas = {}, {}

        def issue(kind, index):
            """记录问题所在的局和物理步。"""
            issues.append({"trial_id": trial.get("trial_id", problem.name), "step": index, "kind": kind})

        for entries, lookup, label in (
            (trial.get("region_calls", []), calls, "region_call"),
            (trial.get("action_schemas", []), schemas, "action_schema"),
        ):
            for entry in entries:
                start, end = entry["start_step"], entry["end_step"]
                if end is None or not 0 <= start <= end <= len(steps):
                    issue(f"{label}_interval", start)
                    continue
                for index in range(start, end):
                    if index in lookup:
                        issue(f"{label}_overlap", index)
                    lookup[index] = entry
                # 同格 Navigate 可以零步结束；其起终点仍需对应当时真实位置。
                if label == "action_schema" and start == end and entry["name"] == "Navigate":
                    state = steps[start]["state"] if start < len(steps) else steps[-1]["next_state"]
                    if tuple(entry["args"]) != (f'c{state["player_pos"]}',) * 2:
                        issue("navigation_completion", start)

        previous_call = None
        for index, record in enumerate(steps):
            state, action = record["state"], record["action"]
            kind, item = action["kind"], action["item"]
            if state != expected_state:
                issue("state_continuity", index)
            if record["index"] != index:
                issue("step_index", index)
            call, schema = calls.get(index), schemas.get(index)
            region = call["region"] if call else None
            if call is None:
                issue("missing_region_call", index)
            elif call is not previous_call:
                if context["region"] is not None:
                    issue("region_commitment", index)
                available = {work["region"] for work in _work(state, room_map, domain.matches)}
                available.discard(context["previous_region"])
                if region not in available:
                    issue("unavailable_region", index)
                context["region"] = region
            if schema is None:
                issue("missing_action_schema", index)
            elif schema["region"] != region:
                issue("movement_domain", index)
            load = sum(value == 1 for value in state["progress"].values())
            expected_cost = step_cost + item_cost * load
            if not np.isclose(record["cost"], expected_cost):
                issue("step_cost", index)
            next_state = deepcopy(state)
            expected_reward = -expected_cost
            if kind in DIRECTIONS:
                movement_steps += 1
                if item is not None or kind not in room_map.actions(state["player_pos"]):
                    issue("illegal_navigation", index)
                else:
                    next_state["player_pos"] = room_map.move(state["player_pos"], kind)
                if schema is not None and schema["name"] == "Navigate":
                    target = int(schema["args"][1][1:])
                    if region not in room_map.region_cells or target not in room_map.region_cells[region]:
                        issue("target_outside_region", index)
                    else:
                        probabilities = navigator.action_probabilities(state["player_pos"], target, region=region)
                        if probabilities[DIRECTIONS.index(kind)] > 0:
                            consistent_moves += 1
                        else:
                            issue("non_sr_action", index)
                    if schema["end_step"] == index + 1 and next_state["player_pos"] != target:
                        issue("navigation_completion", index)
                    if schema["start_step"] == index and schema["args"][0] != f'c{state["player_pos"]}':
                        issue("navigation_source", index)
                else:
                    issue("navigation_schema", index)
                if call is not None and call["end_step"] == index + 1:
                    issue("region_call_boundary", index)
            elif kind in ("PICKUP", "DELIVER"):
                name = "Pickup" if kind == "PICKUP" else "Deliver"
                action_args = (item, f'c{state["player_pos"]}')
                # 先确认日志中的物品存在，再将规则模板绑定为具体动作；非法日志仍记为审计问题。
                ground_action = domain.ground(name, *action_args) if item in domain.matches else None
                if ground_action is None or not domain.is_applicable(state, ground_action):
                    issue("illegal_interaction", index)
                else:
                    next_state = domain.result(state, ground_action)
                    expected_reward += 1.0
                if schema is None or schema["name"] != name or tuple(schema["args"]) != action_args:
                    issue("interaction_schema", index)
                target_room = room_map.cell_rooms[state["player_pos"]]
                if room_map.room_regions.get(target_room) != region:
                    issue("interaction_region", index)
                if context["room"] not in (None, target_room):
                    issue("room_commitment", index)
                node = _after_interaction(
                    next_state, region, context["room"] or target_room, room_map, domain.matches, problem.goal
                )
                context = node["context"]
                if call is not None and (call["end_step"] == index + 1) != (context["region"] is None):
                    issue("region_call_boundary", index)
            else:
                issue("unknown_action", index)
            if next_state != record["next_state"]:
                issue("state_effect", index)
            if not np.isclose(record["reward"], expected_reward):
                issue("step_reward", index)
            if record["terminated"] != domain.is_goal(record["next_state"], problem.goal):
                issue("termination", index)
            expected_state, previous_call = record["next_state"], call
    return {
        "issues": issues,
        "movement_steps": movement_steps,
        "consistent_moves": consistent_moves,
        "navigation_policy_consistency": consistent_moves / movement_steps if movement_steps else 1.0,
    }


def build_task_projection(theory, empirical):
    """把同一题的完整节点压到三位进度，分别保留理论、策略支持和实际观察。

    边仍以“起始进度、结束进度、区域”为身份；同端点不同区域不能合并。
    观察边的 frequency 是该进度节点实际所有出边次数中的占比，不是整批任务占比。
    """
    projections = {}
    for level in ("full", "compressed"):
        expected, observed = theory["graphs"][level], empirical["graphs"][level]
        expected_edges, supported, actual_edges = {}, {}, {}
        for edge in expected["edges"]:
            key = edge["progress_before"], edge["progress_after"], edge["region"]
            expected_edges[key] = {"source": key[0], "target": key[1], "region": key[2]}
            if edge["policy_reachable"]:
                supported[key] = expected_edges[key].copy()
        for edge in observed["edges"]:
            key = edge["progress_before"], edge["progress_after"], edge["region"]
            if key not in actual_edges:
                actual_edges[key] = {"source": key[0], "target": key[1], "region": key[2], "count": 0}
            actual_edges[key]["count"] += edge["count"]
        outgoing = {}
        for edge in actual_edges.values():
            outgoing[edge["source"]] = outgoing.get(edge["source"], 0) + edge["count"]
        for edge in actual_edges.values():
            edge["frequency"] = edge["count"] / outgoing[edge["source"]]
        projections[level] = {
            "theoretical_nodes": sorted({node["progress"] for node in expected["nodes"]}),
            "theoretical_edges": [expected_edges[key] for key in sorted(expected_edges)],
            "observed_nodes": sorted({node["progress"] for node in observed["nodes"]}),
            "observed_edges": [actual_edges[key] for key in sorted(actual_edges)],
            "policy_supported_edges": [supported[key] for key in sorted(supported)],
        }
    return projections


def build_display_projection(summary):
    """取本批全部循环任务的共同进度图作为主图，并附精确差异集合。

    reference_task 只供单局轨迹示例，不决定认知地图主图的任务范围。
    因而主图完全恢复表示跨任务共同投影一致，不表示每道具体题的全部完整状态已被观察。
    """
    displays = {level: deepcopy(summary["by_level"][level]["projection"]) for level in ("full", "compressed")}
    scope = summary["scope"]
    displays.update(
        task_id=None,
        task_count=scope["task_count"],
        trial_count=summary["totals"]["trials"],
        repeats_per_task=scope["repeats"],
        scope="cyclic_task_family",
        projection_comparison={level: compare_projection(displays[level]) for level in ("full", "compressed")},
    )
    return displays


def compare_projection(projection):
    """比较进度＋区域的精确集合；不将投影覆盖率解释为完整状态图覆盖率。"""
    expected_nodes, observed_nodes = set(projection["theoretical_nodes"]), set(projection["observed_nodes"])
    # 必须把 region 放进集合键：端点相同却由不同区域调用产生的边，结构上仍需分别恢复。
    expected_edges = {(edge["source"], edge["target"], edge["region"]) for edge in projection["theoretical_edges"]}
    observed_edges = {(edge["source"], edge["target"], edge["region"]) for edge in projection["observed_edges"]}
    return {
        "theoretical_node_count": len(expected_nodes),
        "observed_node_count": len(observed_nodes),
        "theoretical_edge_count": len(expected_edges),
        "observed_edge_count": len(observed_edges),
        "missing_nodes": sorted(expected_nodes - observed_nodes),
        "extra_nodes": sorted(observed_nodes - expected_nodes),
        "missing_edges": [
            {"source": source, "target": target, "region": region}
            for source, target, region in sorted(expected_edges - observed_edges)
        ],
        "extra_edges": [
            {"source": source, "target": target, "region": region}
            for source, target, region in sorted(observed_edges - expected_edges)
        ],
        "node_coverage": len(expected_nodes & observed_nodes) / len(expected_nodes),
        "edge_coverage": len(expected_edges & observed_edges) / len(expected_edges),
        "exact_match": expected_nodes == observed_nodes and expected_edges == observed_edges,
    }


def rebuild_analysis(data_dir):
    """完整执行“重建→逐题比较/审计→共同投影→保存”，不重跑 Agent。

    同题各局先恢复带位置/承诺的完整图；理论文件只在经验图已经建好后读入比较。
    单局投影随后累加为整批共同进度图，并为每条经验边保存 task_id/trial_id 来源。
    覆盖曲线最后统一使用全部任务理论投影的固定分母，避免随已见任务变化而误读。
    """
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    room_map = RoomMap(shared["layout"])
    settings = shared["configuration"]
    execution_path = data_dir / "execution_configuration.json"
    execution = json.loads(execution_path.read_text(encoding="utf-8")) if execution_path.exists() else settings
    if settings.get("beam_width", 1) != 1 or execution.get("beam_width", 1) != 1:
        raise ValueError("Location 认知地图分析仅适用于 beam_width=1；暂不支持更大束宽或不剪枝搜索")
    navigator = SpatialMDP(room_map, settings["gamma"], settings["arrival_reward"])
    with (data_dir / "tasks.jsonl").open(encoding="utf-8") as task_file:
        tasks = {
            row["name"]: Problem(**{**row, "matches": row.get("matches", shared["matches"])})
            for row in map(json.loads, task_file)
        }
    # 首任务只供轨迹示例；认知地图始终聚合本文件中的全部任务。
    reference_task = {
        "task_id": next(iter(tasks)),
        "repeat_count": 0,
        "selection_rule": "任务文件中的第一题、第一条真实执行；不按覆盖率挑选",
        "scope": "single_example_trajectory",
    }
    # full 是逐次交互层，compressed 是区域调用层；每层分别维护完整态与投影统计。
    # 这里 full 字段统计逐题完整节点身份，不等于外层名为 full 的显示层。
    aggregates = {
        level: {
            "theoretical_nodes": set(),
            "theoretical_edges": {},
            "supported_edges": {},
            "observed_nodes": set(),
            "observed_edges": {},
            "full": Counter(),
            "counts": Counter(),
            "coverage": [],
        }
        for level in LEVELS
    }
    totals, comparisons, event_sequences, region_sequences = Counter(), [], Counter(), Counter()

    def edge_key(edge):
        """从完整边取得进度投影键，保留区域归属。"""
        return edge["progress_before"], edge["progress_after"], edge["region"]

    def projected_edge(key):
        """把集合键写回可保存为 JSON 的投影边结构。"""
        source, target, region = key
        return {"source": source, "target": target, "region": region}

    def add_observation(aggregate, graph, trial):
        """累计一局实际投影计数与成本，并保存可回查到原日志的 source_trials。"""
        aggregate["observed_nodes"].update(node["progress"] for node in graph["nodes"])
        for edge in graph["edges"]:
            key = edge_key(edge)
            if key not in aggregate["observed_edges"]:
                aggregate["observed_edges"][key] = {
                    **projected_edge(key),
                    "count": 0,
                    "total_cost": 0.0,
                    "total_movement_steps": 0,
                    "source_trials": [],
                }
            for field in ("count", "total_cost", "total_movement_steps"):
                aggregate["observed_edges"][key][field] += edge[field]
            # 共同图的一条边可能来自多题多局；每一份出现次数都有原始执行来源。
            aggregate["observed_edges"][key]["source_trials"].append(
                {"task_id": trial["task_id"], "trial_id": trial["trial_id"], "count": edge["count"]}
            )

    with (
        gzip.open(data_dir / "trials.jsonl.gz", "rt", encoding="utf-8") as logs,
        gzip.open(data_dir / "theoretical_graphs.jsonl.gz", "rt", encoding="utf-8") as theories,
        gzip.open(data_dir / "empirical_graphs.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as empirical_file,
    ):
        # 第4步按任务连续写入，groupby 读到同一道题的所有重复局；理论文件保持同一任务顺序。
        for task_index, (task_id, group) in enumerate(groupby(map(json.loads, logs), key=lambda row: row["task_id"])):
            trials, problem = list(group), tasks[task_id]
            if any(trial.get("beam_width", 1) != 1 for trial in trials):
                raise ValueError("Location 认知地图分析仅适用于 beam_width=1；执行日志包含其他束宽")
            domain = Domain(problem.matches, room_map)
            empirical = reconstruct_graph(problem, trials, room_map, domain)
            empirical_file.write(json.dumps(empirical, ensure_ascii=False, separators=(",", ":")) + "\n")
            # 到这里经验图已经凭物理反馈和实际调用区间构建完毕；理论从此处起只用于后验比较。
            theory = json.loads(next(theories))
            assert theory["task_id"] == task_id
            if task_id == reference_task["task_id"]:
                reference_task["repeat_count"] = len(trials)
                reference_task["problem"] = problem.to_dict()
                reference_task["reference_trial_id"] = trials[0]["trial_id"]
                (data_dir / "reference_trial.json").write_text(
                    json.dumps({"problem": problem.to_dict(), "trial": trials[0]}, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            # 完整态非法边/缺失边与执行审计分别记录，不用进度图的高覆盖率代替合法性检查。
            comparison = compare_graphs(theory, empirical)
            audit = audit_execution(
                problem, trials, room_map, navigator, settings["step_cost"], settings["item_cost"], domain
            )
            comparison["execution_audit"] = audit
            comparisons.append(comparison)
            totals.update(
                execution_issues=len(audit["issues"]),
                navigation_steps=audit["movement_steps"],
                consistent_navigation_steps=audit["consistent_moves"],
            )
            totals["incomplete_calls"] += len(empirical["incomplete_trials"])
            for level in LEVELS:
                expected, actual, aggregate = theory["graphs"][level], empirical["graphs"][level], aggregates[level]
                legal_ids = {edge["id"] for edge in expected["edges"]}
                policy_ids = {edge["id"] for edge in expected["edges"] if edge["policy_reachable"]}
                greedy_ids = {edge["id"] for edge in expected["edges"] if edge["selection_probability"] > 0}
                actual_ids = {edge["id"] for edge in actual["edges"]}
                expected_nodes = {node["id"] for node in expected["nodes"]}
                actual_nodes = {node["id"] for node in actual["nodes"]}
                # 先用本题完整节点/边ID比较，再累计各题计数；不同题不会因进度相同而相互补齐。
                aggregate["full"].update(
                    theoretical_nodes=len(expected_nodes),
                    theoretical_edges=len(legal_ids),
                    policy_edges=len(policy_ids),
                    observed_legal_nodes=len(expected_nodes & actual_nodes),
                    observed_legal_edges=len(legal_ids & actual_ids),
                    observed_policy_edges=len(policy_ids & actual_ids),
                    illegal_nodes=len(actual_nodes - expected_nodes),
                    illegal_edges=len(actual_ids - legal_ids),
                )
                aggregate["counts"]["programs"] += sum(edge["count"] for edge in actual["edges"])
                aggregate["counts"]["policy_consistent_choices"] += sum(
                    edge["count"] for edge in actual["edges"] if edge["id"] in greedy_ids
                )
                # 共同进度投影单独累计，只服务文档尺度的跨任务显示与覆盖计算。
                aggregate["theoretical_nodes"].update(node["progress"] for node in expected["nodes"])
                for edge in expected["edges"]:
                    key = edge_key(edge)
                    aggregate["theoretical_edges"][key] = projected_edge(key)
                    if edge["policy_reachable"]:
                        aggregate["supported_edges"][key] = projected_edge(key)
            for trial in trials:
                # 再逐局重建是为了记录随采集进度增长的覆盖；每一局仍是独立片段。
                observed = reconstruct_graph(problem, [trial], room_map, domain)
                event_sequences[
                    tuple(
                        f"{step['action']['kind']}({step['action']['item']})"
                        for step in trial["steps"]
                        if _interaction(step) is not None
                    )
                ] += 1
                call_edges = observed["graphs"]["compressed"]["edges"]
                inferred_regions = tuple(edge["region"] for edge in call_edges)
                region_sequences[inferred_regions] += 1
                # 调用边仍须有真实成功交互结束；对照检查是否存在丢失或未完成的调用。
                recorded_regions = tuple(call["region"] for call in trial.get("region_calls", []))
                totals.update(
                    trials=1,
                    completed=int(trial["terminated"]),
                    physical_steps=trial["total_steps"],
                    total_cost=trial["total_cost"],
                    total_reward=trial["total_reward"],
                    region_call_mismatches=int(inferred_regions != recorded_regions),
                )
                for level, aggregate in aggregates.items():
                    add_observation(aggregate, observed["graphs"][level], trial)
                    # 先存当时观察集合的快照，等全部理论任务读完再统一计算覆盖分母。
                    aggregate["coverage"].append(
                        {
                            "trial": totals["trials"],
                            "tasks_seen": task_index + 1,
                            "_observed_nodes": set(aggregate["observed_nodes"]),
                            "_observed": set(aggregate["observed_edges"]),
                        }
                    )
    summary = {
        "configuration": settings,
        "scope": {
            "name": "aggregate_cyclic_progress_projection",
            "task_count": len(tasks),
            "trial_count": totals["trials"],
            "repeats": settings["repeats"],
            "repeats_per_task": settings["repeats"],
            "task_ids": list(tasks),
            "theoretical_scope": "同一批保存任务的全部合法节点与边的进度＋区域投影并集",
            "observed_scope": "同一批保存任务的全部真实trial独立重建后投影并集",
        },
        "by_level": {},
        "reference_task": reference_task,
    }
    for level, aggregate in aggregates.items():
        expected_nodes, actual_nodes = aggregate["theoretical_nodes"], aggregate["observed_nodes"]
        expected, actual, supported = (
            aggregate["theoretical_edges"],
            aggregate["observed_edges"],
            aggregate["supported_edges"],
        )
        counts, full = aggregate["counts"], aggregate["full"]
        # frequency 按当前源进度的全部真实出边归一化，边宽表达“到此后如何选择”。
        outgoing = Counter()
        for edge in actual.values():
            outgoing[edge["source"]] += edge["count"]
        for edge in actual.values():
            edge.update(
                frequency=edge["count"] / outgoing[edge["source"]],
                mean_cost=edge["total_cost"] / edge["count"],
                mean_movement_steps=edge["total_movement_steps"] / edge["count"],
            )
        # 曲线的分母固定为这批全部任务的最终理论并集，而不是已看过任务的局部理论图。
        for row in aggregate["coverage"]:
            observed_edges, observed_nodes = row.pop("_observed"), row.pop("_observed_nodes")
            row.update(
                node_count=len(observed_nodes & expected_nodes),
                edge_count=len(observed_edges & expected.keys()),
                theoretical_node_count=len(expected_nodes),
                theoretical_edge_count=len(expected),
                node_coverage=len(observed_nodes & expected_nodes) / len(expected_nodes),
                edge_coverage=len(observed_edges & expected.keys()) / len(expected),
                policy_supported_observed_count=len(observed_edges & supported.keys()),
            )
        counts.update(
            node_coverage=len(expected_nodes & actual_nodes) / len(expected_nodes),
            edge_coverage=len(expected.keys() & actual.keys()) / len(expected),
            policy_edge_coverage=len(supported.keys() & actual.keys()) / len(supported) if supported else 1,
            illegal_nodes=full["illegal_nodes"],
            illegal_edges=full["illegal_edges"],
            policy_consistency=counts["policy_consistent_choices"] / counts["programs"],
        )
        # 这组覆盖率对应逐题完整状态身份，通常低于跨任务共同投影覆盖率，应分开解读。
        full.update(
            node_coverage=full["observed_legal_nodes"] / full["theoretical_nodes"],
            edge_coverage=full["observed_legal_edges"] / full["theoretical_edges"],
            policy_edge_coverage=full["observed_policy_edges"] / full["policy_edges"] if full["policy_edges"] else 1,
        )
        summary["by_level"][level] = {
            "totals": dict(counts),
            "full_state_totals": dict(full),
            "coverage": aggregate["coverage"],
            "comparison": {
                "missing_nodes": sorted(expected_nodes - actual_nodes),
                "extra_nodes": sorted(actual_nodes - expected_nodes),
                "missing_edges": [expected[key] for key in sorted(expected.keys() - actual.keys())],
                "extra_edges": [projected_edge(key) for key in sorted(actual.keys() - expected.keys())],
                "exact_match": expected_nodes == actual_nodes and expected.keys() == actual.keys(),
            },
            "projection": {
                "theoretical_nodes": sorted(expected_nodes),
                "theoretical_edges": [expected[key] for key in sorted(expected)],
                "observed_nodes": sorted(actual_nodes),
                "observed_edges": [actual[key] for key in sorted(actual)],
                "policy_supported_edges": [supported[key] for key in sorted(supported)],
            },
        }
    totals.update(
        illegal_edges=sum(aggregate["full"]["illegal_edges"] for aggregate in aggregates.values()),
        distinct_event_sequences=len(event_sequences),
        distinct_region_sequences=len(region_sequences),
        navigation_policy_consistency=totals["consistent_navigation_steps"] / totals["navigation_steps"],
    )
    summary.update(
        totals=dict(totals),
        event_sequences=[{"sequence": list(key), "count": count} for key, count in event_sequences.most_common()],
        region_sequences=[{"sequence": list(key), "count": count} for key, count in region_sequences.most_common()],
    )
    # 原始配置、任务、理论与执行日志只读；本步骤仅写经验图及可重复生成的分析派生结果。
    payloads = (
        ("summary.json", summary),
        ("comparisons.json", comparisons),
        ("coverage.json", {level: result["coverage"] for level, result in summary["by_level"].items()}),
        (
            "projection_differences.json",
            {
                "scope": summary["scope"],
                "by_level": {level: result["comparison"] for level, result in summary["by_level"].items()},
            },
        ),
    )
    for name, payload in payloads:
        (data_dir / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 第6步直接读取此文件绘图，不再运行 Agent，也不会因画图改变统计范围。
    displays = build_display_projection(summary)
    (data_dir / "display_projections.json").write_text(
        json.dumps(displays, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    aggregate_displays = {level: result["projection"] for level, result in summary["by_level"].items()}
    aggregate_displays.update(
        scope="aggregate_all_tasks",
        task_id=None,
        task_count=summary["scope"]["task_count"],
        trial_count=summary["totals"]["trials"],
        repeats=summary["scope"]["repeats"],
    )
    (data_dir / "aggregate_projections.json").write_text(
        json.dumps(aggregate_displays, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main():
    """从已有批量日志重建结果；无需重新执行任务，适合修改显示后重算分析派生文件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/location_cognitive_map/cyclic")
    args = parser.parse_args()
    summary = rebuild_analysis(args.data_dir)
    print(f"完成 {summary['totals']['completed']} 局，非法边 {summary['totals']['illegal_edges']}")
    print("经验图与比较结果已保存：", args.data_dir)


if __name__ == "__main__":
    main()

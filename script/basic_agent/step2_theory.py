"""步骤2：读取已经生成的任务，独立展开 Basic 的完整理论认知地图。"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from copy import deepcopy
import gzip

import numpy as np

from cognitivemap.delivery import BasicAgent, Domain, Problem, RoomMap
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


def generate_theory(data_dir):
    """仅读取任务及其固定配置，写入各任务完整理论图。"""
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    settings = shared["configuration"]
    room_map, domain = RoomMap(shared["layout"]), Domain(shared["matches"])
    navigator = BasicAgent(room_map, gamma=settings["gamma"], arrival_reward=settings["arrival_reward"]).navigator
    with (
        (data_dir / "tasks.jsonl").open(encoding="utf-8") as task_file,
        gzip.open(data_dir / "theoretical_graphs.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as output,
    ):
        count = 0
        for payload in map(json.loads, task_file):
            theory = build_theoretical_graph(
                Problem(**payload), domain, navigator, settings["step_cost"], settings["item_cost"]
            )
            assert (theory["progress_nodes"], theory["progress_edges"], theory["path_count"]) == (27, 54, 90)
            output.write(json.dumps(theory, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    print(f"理论图：{count}个任务，已保存到{data_dir / 'theoretical_graphs.jsonl.gz'}")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/basic_cognitive_map")
    args = parser.parse_args()
    generate_theory(args.data_dir)


if __name__ == "__main__":
    main()

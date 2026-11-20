"""步骤2：从任务定义展开理论图，同时标记 Basic 策略支持的部分。

输入是步骤3生成的 configuration.json 和 tasks.jsonl；输出是逐任务的
theoretical_graphs.jsonl.gz。这里不执行 Agent，也不读取步骤4的行为日志。
编号用于区分职责，首次批量运行须按3→2→4→5→6准备与处理数据。
"""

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
    """把程序返回时的盘面编码成节点，返回标识、完整状态副本和进度串。

    同一任务的初始位置与配对固定，因此边界处的玩家位置和物品进度
    足以作为标识；state 仍完整保存，以便检查物品位置等逻辑内容。
    只用进度串投影时，会合并位置不同的节点，不能当成同一个完整状态。
    """
    progress = "".join(str(state["progress"][item]) for item in sorted(state["progress"]))
    return {
        "id": f'{state["player_pos"]}:{progress}',
        "state": deepcopy(state),
        "progress": progress,
    }


def _edge(source, target, program, item):
    """返回两个完整状态之间的一条取送宏边及其可序列化描述。

    标识还包含程序名称和物品，避免把不同取送操作合并。该函数只编码
    已给定的节点和操作；步骤5复用它不会取得理论候选或推演新的状态。
    """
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

    problem/domain 提供初态、目标和固定配对；navigator 提供当前 SR
    策略到目标的期望移动步数。返回图包含完整节点、合法宏边、进度投影
    规模、合法完整路径数，以及由初态沿 Basic 贪心选择可达的支持标记。
    """
    root = _node(problem.initial_state)
    nodes = {root["id"]: root}
    edges = []
    pending = [root]
    # 列表迭代期间追加新节点，相当于依次展开所有尚未处理的合法边界状态。
    for source in pending:
        state = source["state"]
        if domain.is_goal(state, problem.goal):
            continue
        candidates = []
        carried = sorted(item for item, progress in state["progress"].items() if progress == 1)
        # 每件未取物品允许Collect，每件携带物品允许Deliver；已送达不再候选。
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
            # expected_steps 解的是实际 SR 导航策略的平均到达时间；并列方向
            # 会均匀选择，因此这里不是任选一条路径，也不是几何最短距离。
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
            # B=1 仅比较当前宏边成本；+1为交互步，按交互前负载计费。
            # 所有合法边仍保留；只有最低成本边被赋予非零局部选择概率。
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
    # “本状态局部最优”与“从初态按该策略能到达”是两回事：支持边须同时
    # 满足源节点可达、此边局部概率非零，不能只检查selection_probability。
    for key in ordered:
        for edge in outgoing[key]:
            edge["policy_reachable"] = key in reachable and edge["selection_probability"] > 0
            if edge["policy_reachable"]:
                reachable.add(edge["target"])
    for key, node in nodes.items():
        node["policy_reachable"] = key in reachable
    paths = {}
    # 逆拓扑累加所有合法事件顺序；不按概率加权，不仅统计贪心支持路径。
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
    """读取 data_dir 的批量配置和任务，写出每题完整理论图并返回题数。

    导航器跨任务复用相同地图上的 SR 与期望步数缓存；不包含可学习 Q。
    理论输出顺序与任务文件保持一致，供步骤5和真实日志逐题对应比较。
    """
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
            # 三物品、各先取后送的逻辑投影应有27节点、54边、90条完整顺序。
            # 这是当前任务定义的校验，不代表完整状态图只有这些节点或边。
            assert (theory["progress_nodes"], theory["progress_edges"], theory["path_count"]) == (27, 54, 90)
            output.write(json.dumps(theory, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    print(f"理论图：{count}个任务，已保存到{data_dir / 'theoretical_graphs.jsonl.gz'}")
    return count


def main():
    """选择步骤3的数据目录，执行理论展开；无需先生成真实执行日志。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/basic_cognitive_map")
    args = parser.parse_args()
    generate_theory(args.data_dir)


if __name__ == "__main__":
    main()

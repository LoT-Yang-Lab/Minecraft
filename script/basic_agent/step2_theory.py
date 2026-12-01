"""步骤2：导出 Basic 当前任务的加权位置状态搜索图。

输入是步骤3生成的 configuration.json 和 tasks.jsonl；输出是按任务记录的
theoretical_graphs.jsonl.gz。实际节点保留进度和玩家位置，另计进度投影规模。
这里不执行 Agent，也不读取步骤4的行为日志。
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

from cognitivemap.agents import BasicAgent, Domain, Representation
from cognitivemap.environment import Problem, RoomMap


def _node(state):
    """把宏动作边界的实际盘面编码成位置状态节点。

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
    """编码两个位置状态间的取送宏边；保留程序与物品身份。

    标识还包含程序名称和物品，避免把不同取送操作合并。该函数只编码
    已给定的节点和操作；旧位置日志审计复用它不会推演新的状态。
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


def build_theoretical_graph(problem, domain, mdp, step_cost=0.1, item_cost=0.0):
    """直接导出 Agent 的实际加权邻接表，不另建一套搜索模型。

    节点为 (进度, 位置)，边成本直接取运行时图中的 SR 期望成本。导出
    时还原可读盘面及基础动作展开，便于逐任务核对真实日志。默认 B=1
    的现有局部选择支持只作为分析标记，不删除任何合法候选。
    """
    agent = BasicAgent(
        mdp.map, gamma=mdp.gamma, arrival_reward=mdp.arrival_reward, step_cost=step_cost, item_cost=item_cost
    )
    agent.reset(problem)
    agent.representation.domain, agent.representation.mdp = domain, mdp
    adjacency = agent.build_cognitive_map(problem.initial_state)
    items = sorted(problem.initial_state["progress"])
    start = (tuple(problem.initial_state["progress"][item] for item in items), problem.initial_state["player_pos"])
    nodes = {}
    for node in adjacency:
        progress, position = node
        state = deepcopy(problem.initial_state)
        state["progress"], state["player_pos"] = dict(zip(items, progress)), position
        for item, stage in state["progress"].items():
            state["item_positions"][item] = (
                problem.initial_state["item_positions"][item]
                if stage == 0
                else None if stage == 1 else state["target_positions"][problem.matches[item]]
            )
        nodes[node] = _node(state)
    edges, outgoing = [], {node: [] for node in adjacency}
    for source, candidates in adjacency.items():
        for program, item, successor, cost in candidates:
            target = successor[1]
            actions = BasicAgent.refine(domain, nodes[source]["state"], dict(program=program, item=item, target=target))
            edge = _edge(nodes[source], nodes[successor], program, item)
            edge.update(
                cost=float(cost),
                expected_movement_steps=float(mdp.expected_steps(target, region="all")[source[1]]),
                carried_items=[name for name, stage in zip(items, source[0]) if stage == 1],
                refinement=[dict(name=action.name, args=list(action.args)) for action in actions],
                selection_probability=0.0,
                policy_reachable=False,
            )
            outgoing[source].append(edge)
            edges.append(edge)
        if candidates:
            costs = np.array([edge[3] for edge in candidates])
            best = np.isclose(costs, costs.min(), rtol=1e-12, atol=0)
            for edge, selected in zip(outgoing[source], best):
                edge["selection_probability"] = float(selected / np.count_nonzero(best))
    ordered = sorted(adjacency, key=lambda node: sum(node[0]))
    reached = {nodes[start]["id"]}
    for node in ordered:
        nodes[node]["policy_reachable"] = nodes[node]["id"] in reached
        for edge in outgoing[node]:
            edge["policy_reachable"] = edge["source"] in reached and edge["selection_probability"] > 0
            if edge["policy_reachable"]:
                reached.add(edge["target"])
    paths = {}
    for node in reversed(ordered):
        paths[node] = (
            1 if domain.is_goal(nodes[node]["state"], problem.goal) else sum(paths[edge[2]] for edge in adjacency[node])
        )
    return dict(
        task_id=problem.name,
        root=nodes[start]["id"],
        goals=[nodes[node]["id"] for node in adjacency if domain.is_goal(nodes[node]["state"], problem.goal)],
        nodes=list(nodes.values()),
        edges=edges,
        full_nodes=len(nodes),
        full_edges=len(edges),
        progress_nodes=len({node["progress"] for node in nodes.values()}),
        progress_edges=len({(edge["progress_before"], edge["progress_after"]) for edge in edges}),
        path_count=paths[start],
        metadata=dict(
            level="macro_program_boundary",
            progress_order=items,
            step_cost=step_cost,
            item_cost=item_cost,
            policy="Basic B=1; minimum SR expected cost; uniform ties",
        ),
    )


def generate_theory(data_dir):
    """读取 data_dir 的批量配置和任务，写出每题实际加权位置图并返回题数。

    导航器跨任务复用相同地图上的 SR 与期望步数缓存；不包含可学习 Q。
    理论输出顺序与任务文件保持一致，供步骤5和真实日志逐题对应比较。
    """
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    settings = shared["configuration"]
    room_map = RoomMap(shared["layout"])
    domain = Domain(shared["matches"], room_map)
    mdp = Representation(room_map, gamma=settings["gamma"], arrival_reward=settings["arrival_reward"]).mdp
    with (
        (data_dir / "tasks.jsonl").open(encoding="utf-8") as task_file,
        gzip.open(data_dir / "theoretical_graphs.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as output,
    ):
        count = 0
        for payload in map(json.loads, task_file):
            theory = build_theoretical_graph(
                Problem(**payload), domain, mdp, settings["step_cost"], settings["item_cost"]
            )
            # 标准三物品任务的纯进度投影为27/54；实际位置图规模另存full_*字段。
            assert (theory["progress_nodes"], theory["progress_edges"], theory["path_count"]) == (27, 54, 90)
            output.write(json.dumps(theory, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    print(f"理论图：{count}个任务，已保存到{data_dir / 'theoretical_graphs.jsonl.gz'}")
    return count


def main():
    """选择步骤3的数据目录，执行理论展开；无需先生成真实执行日志。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/basic_agent/cognitive_map")
    args = parser.parse_args()
    generate_theory(args.data_dir)


if __name__ == "__main__":
    main()

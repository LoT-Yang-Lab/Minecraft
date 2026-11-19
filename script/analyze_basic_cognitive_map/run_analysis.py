"""直接运行 Basic 认知地图分析：理论展开、真实执行、日志重建与覆盖比较。

地图和规则保持不变，随机改变外围物品及目的地位置。理论图保留全部合法
程序；经验图在第二阶段重新读取执行日志构建，不从内部候选或理论图补边。
"""

import argparse
from collections import Counter
from dataclasses import asdict
import gzip
from itertools import groupby
import json
from pathlib import Path
import sys
from time import perf_counter

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.delivery import BasicAgent, DeliveryEnv, Domain, Problem, RoomMap
from cognitive_map import build_theoretical_graph, compare_graphs, reconstruct_graph
from plots import plot_comparison


def generate_tasks(room_map, count, seed):
    """外围81格无放回放置六个对象，任务之间去重；玩家固定在L0中心。

    每件物品和每个目的地占不同格子，允许同房间不同格；不施加小三角、
    任务类别或路径优势筛选。这样得到当前任务规则下直接随机采样的任务。
    """
    rng = np.random.default_rng(seed)
    cells = np.array([cell for cell, room in room_map.cell_rooms.items() if room != "L0"])
    start = room_map.cell_ids[tuple(room_map.layout["rooms"]["L0"])]
    tasks, seen = [], set()
    while len(tasks) < count:
        positions = tuple(map(int, rng.choice(cells, 6, replace=False)))
        if positions in seen:
            continue
        seen.add(positions)
        state = {
            "player_pos": start,
            "item_positions": dict(zip(("a", "b", "c"), positions[:3])),
            "target_positions": dict(zip(("goala", "goalb", "goalc"), positions[3:])),
            "progress": {"a": 0, "b": 0, "c": 0},
        }
        tasks.append(Problem(state, name=f"task_{len(tasks) + 1:06d}"))
    return tasks


def collect_trials(args):
    """先保存理论图和独立的真实日志；共用只读SR与预测缓存，逐次重置执行RNG。"""
    layout = json.loads(args.layout.read_text(encoding="utf-8"))
    room_map, domain = RoomMap(layout), Domain()
    tasks = generate_tasks(room_map, args.tasks, args.task_seed)
    agent = BasicAgent(room_map, gamma=args.gamma, arrival_reward=args.arrival_reward)
    configuration = {
        "tasks": args.tasks,
        "repeats": args.repeats,
        "task_seed": args.task_seed,
        "agent_seed": args.seed,
        "step_cost": args.step_cost,
        "item_cost": args.item_cost,
        "gamma": args.gamma,
        "arrival_reward": args.arrival_reward,
        "beam_width": 1,
        "sampling": "L0中心固定；六个对象均匀选择外围六个不同格子；允许房间重复；任务去重",
        "state_scope": "每个具体任务独立建图；节点为程序返回后的完整逻辑状态",
        "projection_scope": "进度投影频率汇总任务和位置，不等同于完整状态下的决策概率",
    }
    args.data_dir.mkdir(parents=True, exist_ok=True)
    (args.data_dir / "configuration.json").write_text(
        json.dumps(
            {"configuration": configuration, "layout": layout, "matches": domain.matches}, ensure_ascii=False, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    with (args.data_dir / "tasks.jsonl").open("w", encoding="utf-8") as task_file:
        for problem in tasks:
            task_file.write(json.dumps(problem.to_dict(), ensure_ascii=False) + "\n")

    with (
        gzip.open(
            args.data_dir / "theoretical_graphs.jsonl.gz", "wt", encoding="utf-8", compresslevel=3
        ) as theory_file,
        gzip.open(args.data_dir / "trials.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as trial_file,
    ):
        for task_index, problem in enumerate(tasks):
            theory = build_theoretical_graph(problem, domain, agent.navigator, args.step_cost, args.item_cost)
            # 标准三物品任务应保留全部合法顺序，而不是只展开本次greedy路径。
            assert (theory["progress_nodes"], theory["progress_edges"], theory["path_count"]) == (27, 54, 90)
            theory_file.write(json.dumps(theory, ensure_ascii=False, separators=(",", ":")) + "\n")
            env = DeliveryEnv(room_map, domain, problem, step_cost=args.step_cost, item_cost=args.item_cost)
            for repeat in range(args.repeats):
                seed = int(np.random.SeedSequence([args.seed, task_index, repeat]).generate_state(1)[0])
                agent.rng = np.random.default_rng(seed)
                agent.reset()
                env.reset()
                while not env.terminated:
                    env.step(agent.act(env))
                steps = []
                for record in env.history:
                    step = asdict(record)
                    step["action"] = record.action.name
                    # u_t的逻辑参数与执行输入分开保存；负载身份可直接核对动作前盘面。
                    step["execution_inputs"] = {
                        "navigation_domain": record.region,
                        "active_domain": record.movement_region,
                        "carried_items": sorted(
                            item for item, progress in record.state["progress"].items() if progress == 1
                        ),
                    }
                    steps.append(step)
                trial = {
                    "trial_id": f"{problem.name}_repeat_{repeat + 1:02d}",
                    "task_id": problem.name,
                    "repeat": repeat,
                    "seed": seed,
                    "terminated": env.terminated,
                    "total_steps": len(steps),
                    "total_cost": env.total_cost,
                    "total_reward": env.total_reward,
                    "steps": steps,
                }
                trial_file.write(json.dumps(trial, ensure_ascii=False, separators=(",", ":")) + "\n")
            if (task_index + 1) % 100 == 0 or task_index + 1 == len(tasks):
                print(
                    f"真实执行：{task_index + 1}/{len(tasks)}个任务，已完成{(task_index + 1) * args.repeats}局",
                    flush=True,
                )


def rebuild_analysis(data_dir):
    """从磁盘日志独立重建，随后才读取理论图进行比较和投影汇总。"""
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    with (data_dir / "tasks.jsonl").open(encoding="utf-8") as task_file:
        tasks = {payload["name"]: Problem(**payload) for payload in map(json.loads, task_file)}
    theoretical_nodes, observed_nodes = set(), set()
    theoretical_edges, supported_edges, observed_edges = {}, {}, {}
    coverage, by_task = [], []
    totals = Counter()
    full = Counter()
    program_sequences = Counter()

    def projection_edge(edge):
        return edge["progress_before"], edge["progress_after"], edge["program"], edge["item"]

    def projected_record(key):
        source, target, program, item = key
        return {"source": source, "target": target, "program": program, "item": item}

    with (
        gzip.open(data_dir / "trials.jsonl.gz", "rt", encoding="utf-8") as trial_file,
        gzip.open(data_dir / "theoretical_graphs.jsonl.gz", "rt", encoding="utf-8") as theory_file,
        gzip.open(data_dir / "empirical_graphs.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as empirical_file,
    ):
        records = map(json.loads, trial_file)
        for task_id, trial_group in groupby(records, key=lambda trial: trial["task_id"]):
            trials = list(trial_group)
            problem = tasks[task_id]
            # 经验重建的输入到此为止：仅任务配置和实际外部执行记录。
            empirical = reconstruct_graph(problem, trials)
            empirical_file.write(json.dumps(empirical, ensure_ascii=False, separators=(",", ":")) + "\n")
            theory = json.loads(next(theory_file))
            assert theory["task_id"] == task_id
            comparison = compare_graphs(theory, empirical)
            by_task.append({"task_id": task_id, **comparison})

            legal_ids = {edge["id"] for edge in theory["edges"]}
            policy_ids = {edge["id"] for edge in theory["edges"] if edge["policy_reachable"]}
            local_greedy_ids = {edge["id"] for edge in theory["edges"] if edge["selection_probability"] > 0}
            empirical_ids = {edge["id"] for edge in empirical["edges"]}
            legal_node_ids = {node["id"] for node in theory["nodes"]}
            empirical_node_ids = {node["id"] for node in empirical["nodes"]}
            full.update(
                theoretical_nodes=len(legal_node_ids),
                theoretical_edges=len(legal_ids),
                policy_edges=len(policy_ids),
                observed_legal_nodes=len(empirical_node_ids & legal_node_ids),
                observed_legal_edges=len(empirical_ids & legal_ids),
                observed_policy_edges=len(empirical_ids & policy_ids),
                illegal_nodes=len(empirical_node_ids - legal_node_ids),
                illegal_edges=len(empirical_ids - legal_ids),
            )
            theoretical_nodes.update(node["progress"] for node in theory["nodes"])
            for edge in theory["edges"]:
                key = projection_edge(edge)
                theoretical_edges[key] = projected_record(key)
                if edge["policy_reachable"]:
                    supported_edges[key] = projected_record(key)
            totals["policy_consistent_choices"] += sum(
                edge["count"] for edge in empirical["edges"] if edge["id"] in local_greedy_ids
            )
            totals["programs"] += sum(edge["count"] for edge in empirical["edges"])

            for trial in trials:
                # 逐局重建用于累计覆盖；仍不接触理论候选或agent内部决策记录。
                graph = reconstruct_graph(problem, [trial])
                observed_nodes.update(node["progress"] for node in graph["nodes"])
                for edge in graph["edges"]:
                    key = projection_edge(edge)
                    if key not in observed_edges:
                        observed_edges[key] = {
                            **projected_record(key),
                            "count": 0,
                            "total_movement_steps": 0,
                            "total_cost": 0.0,
                        }
                    aggregate = observed_edges[key]
                    for field in ("count", "total_movement_steps", "total_cost"):
                        aggregate[field] += edge[field]
                sequence = tuple(
                    f"{step['operation']['name']}({step['operation']['args'][0]})"
                    for step in trial["steps"]
                    if step["operation"]["name"] in ("Collect", "Deliver") and step["operation_completed"]
                )
                program_sequences[sequence] += 1
                totals.update(
                    trials=1,
                    completed=int(trial["terminated"]),
                    physical_steps=trial["total_steps"],
                    total_cost=trial["total_cost"],
                    total_reward=trial["total_reward"],
                )
                coverage.append(
                    {
                        "trial": totals["trials"],
                        "tasks_seen": len(by_task),
                        "node_count": len(observed_nodes & theoretical_nodes),
                        "edge_count": len(observed_edges.keys() & theoretical_edges.keys()),
                        "_observed": set(observed_edges),
                    }
                )

    outgoing = Counter()
    for edge in observed_edges.values():
        outgoing[edge["source"]] += edge["count"]
    for edge in observed_edges.values():
        edge["frequency"] = edge["count"] / outgoing[edge["source"]]
        edge["mean_cost"] = edge["total_cost"] / edge["count"]
        edge["mean_movement_steps"] = edge["total_movement_steps"] / edge["count"]
    for row in coverage:
        row["policy_supported_observed_count"] = len(row.pop("_observed") & supported_edges.keys())

    totals.update(
        node_coverage=len(observed_nodes & theoretical_nodes) / len(theoretical_nodes),
        edge_coverage=len(observed_edges.keys() & theoretical_edges.keys()) / len(theoretical_edges),
        policy_edge_coverage=len(observed_edges.keys() & supported_edges.keys()) / len(supported_edges),
        illegal_edges=full["illegal_edges"],
        illegal_nodes=full["illegal_nodes"],
        policy_consistency=totals["policy_consistent_choices"] / totals["programs"],
        distinct_event_sequences=len(program_sequences),
    )
    full.update(
        node_coverage=full["observed_legal_nodes"] / full["theoretical_nodes"],
        edge_coverage=full["observed_legal_edges"] / full["theoretical_edges"],
        policy_edge_coverage=full["observed_policy_edges"] / full["policy_edges"],
    )
    summary = {
        "configuration": shared["configuration"],
        "totals": dict(totals),
        "full_state_totals": dict(full),
        "projection": {
            "theoretical_nodes": sorted(theoretical_nodes),
            "theoretical_edges": [theoretical_edges[key] for key in sorted(theoretical_edges)],
            "observed_nodes": sorted(observed_nodes),
            "observed_edges": [observed_edges[key] for key in sorted(observed_edges)],
            "policy_supported_edges": [supported_edges[key] for key in sorted(supported_edges)],
        },
        "coverage": coverage,
        "event_sequences": [
            {"sequence": list(sequence), "count": count} for sequence, count in program_sequences.most_common()
        ],
    }
    for filename, payload in (("summary.json", summary), ("comparisons.json", by_task)):
        (data_dir / filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--task-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layout", type=Path, default=ROOT / "data/maps/rooms_pddl_001/grid_layout.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/basic_cognitive_map")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/basic_agent")
    parser.add_argument("--step-cost", type=float, default=0.1)
    parser.add_argument("--item-cost", type=float, default=0.0)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--arrival-reward", type=float, default=1.0)
    parser.add_argument(
        "--rebuild-only", action="store_true", help="只读取已有任务与日志重建、比较和绘图，不重新执行Agent"
    )
    args = parser.parse_args()
    started = perf_counter()
    if not args.rebuild_only:
        print("阶段1/2：理论图枚举、随机任务生成与真实执行", flush=True)
        collect_trials(args)
    print("阶段2/2：从保存的日志重建经验图并比较", flush=True)
    summary = rebuild_analysis(args.data_dir)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    figure = plot_comparison(summary)
    figure.savefig(args.figure_dir / "cognitive_map.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    totals, projection = summary["totals"], summary["projection"]
    print(f"完成：{totals['completed']}/{totals['trials']}局；{totals['programs']}次完整取送程序")
    print(
        f"理论进度图：{len(projection['theoretical_nodes'])}节点、{len(projection['theoretical_edges'])}边、90条合法完整事件顺序"
    )
    print(f"经验进度图：{len(projection['observed_nodes'])}节点、{len(projection['observed_edges'])}边")
    print(f"非法边：{totals['illegal_edges']}；策略一致率：{totals['policy_consistency']:.1%}")
    print(
        f"进度边覆盖率：{totals['edge_coverage']:.1%}；当前样本策略支持边覆盖率：{totals['policy_edge_coverage']:.1%}"
    )
    print(f"数据：{args.data_dir}\n图片：{args.figure_dir}\n总耗时：{perf_counter() - started:.1f}秒")


if __name__ == "__main__":
    main()

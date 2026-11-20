"""诊断认知图覆盖：重复固定任务、改变 SR 折扣、变换循环任务的位置。

直接运行只写覆盖诊断数据，不覆盖正式分析日志或主图。完整状态图始终逐任务
保存；跨任务合并仅用于文档中的进度＋区域投影，不能视为同一任务的完整恢复。
"""

import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.delivery import DeliveryEnv, Domain, LocationAgent, Problem, RoomMap, SRNavigator
from script.location_agent.step2_theory import build_theoretical_graph
from script.location_agent.step5_reconstruct_map import reconstruct_graph
from script.location_agent.step3_generate_tasks import generate_tasks

LEVELS = ("full", "compressed")
CHECKPOINTS = (1, 3, 10, 30, 100, 300)
GAMMAS = (0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99)
SEED = 20261119


def graph_sets(graph, supported=False, projected=False):
    """分别提取同任务完整态集合与展示投影；理论支持必须从根节点可达。"""
    nodes = [node for node in graph["nodes"] if not supported or node["policy_reachable"]]
    edges = [edge for edge in graph["edges"] if not supported or edge["policy_reachable"]]
    if projected:
        return {
            "nodes": {node["progress"] for node in nodes},
            "edges": {(edge["progress_before"], edge["progress_after"], edge["region"]) for edge in edges},
        }
    return {"nodes": {node["id"] for node in nodes}, "edges": {edge["id"] for edge in edges}}


def describe_sets(legal, supported, observed):
    """保存集合及覆盖分母，防止把合法图与当前贪心策略支持图混为一谈。"""
    result = {}
    for quantity in ("nodes", "edges"):
        expected, possible, actual = legal[quantity], supported[quantity], observed[quantity]
        result[quantity] = {
            "theoretical_count": len(expected),
            "policy_supported_count": len(possible),
            "observed_count": len(actual),
            "legal_coverage": len(actual & expected) / len(expected),
            "policy_coverage": len(actual & possible) / len(possible),
            "illegal_count": len(actual - expected),
            "theoretical": sorted(expected),
            "policy_supported": sorted(possible),
            "observed": sorted(actual),
            "unsupported": sorted(expected - possible),
            "unobserved_supported": sorted(possible - actual),
        }
    return result


def merge_observation(aggregate, observation):
    """逐任务累计真实日志重建结果；不从理论图或 Agent 决策补边。"""
    for level in LEVELS:
        graph, incoming = aggregate[level], observation["graphs"][level]
        for node in incoming["nodes"]:
            graph["nodes"].setdefault(node["id"], node)
        for edge in incoming["edges"]:
            if edge["id"] not in graph["edges"]:
                graph["edges"][edge["id"]] = {**edge, "count": 0}
            graph["edges"][edge["id"]]["count"] += edge["count"]


def snapshot(theory, aggregate):
    """同一任务分别报告完整状态与文档显示尺度。"""
    result = {}
    for level in LEVELS:
        expected = theory["graphs"][level]
        observed = {quantity: list(aggregate[level][quantity].values()) for quantity in ("nodes", "edges")}
        result[level] = {
            name: describe_sets(
                graph_sets(expected, projected=projected),
                graph_sets(expected, supported=True, projected=projected),
                graph_sets(observed, projected=projected),
            )
            for name, projected in (("full_state", False), ("progress_projection", True))
        }
    return result


def execute(agent, env, task_index, repeat, experiment):
    """独立种子实际执行；不学习、不改变 Q，真实 steps 是经验图的唯一来源。"""
    seed = int(np.random.SeedSequence([SEED, experiment, task_index, repeat]).generate_state(1)[0])
    agent.rng = np.random.default_rng(seed)
    agent.reset()
    env.reset()
    while not env.terminated:
        env.step(agent.act(env))
    agent.finish_trial(env, learn=False)
    assert np.array_equal(agent.q, [0.0, 0.0, 0.0])
    steps = []
    for record in env.history:
        payload = asdict(record)
        payload["action"] = record.action.name
        steps.append(payload)
    return {
        "trial_id": f"{env.problem.name}_diagnosis_{repeat + 1:03d}",
        "task_id": env.problem.name,
        "seed": seed,
        "terminated": env.terminated,
        "steps": steps,
    }


def empty_observation():
    return {level: {"nodes": {}, "edges": {}} for level in LEVELS}


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/location_cognitive_map/cyclic")
    data_dir = parser.parse_args().data_dir
    source = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    summary = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    problem = Problem(**summary["reference_task"]["problem"])
    room_map, domain = RoomMap(source["layout"]), Domain(source["matches"])
    settings = source["configuration"]
    costs = {name: settings[name] for name in ("step_cost", "item_cost")}
    agent = LocationAgent(
        room_map,
        gamma=settings["gamma"],
        arrival_reward=settings["arrival_reward"],
        alpha=settings["alpha"],
        beta=settings["beta"],
        seed=SEED,
    )
    theory = build_theoretical_graph(problem, domain, agent.navigator, **costs, q=agent.q, beta=agent.beta)
    env = DeliveryEnv(room_map, domain, problem, **costs)
    result = {
        "layout": source["layout"],
        "matches": domain.matches,
        "configuration": {
            "seed": SEED,
            "gamma": settings["gamma"],
            "gammas_compared": list(GAMMAS),
            "q": [0.0, 0.0, 0.0],
            "alpha": settings["alpha"],
            "beta": settings["beta"],
            "learning": False,
            **costs,
            "arrival_reward": settings["arrival_reward"],
            "fixed_task_checkpoints": list(CHECKPOINTS),
            "cycle_tasks": 100,
            "repeats_per_cycle_task": 10,
            "fixed_initial_trials": "先复用首任务已有的真实物理日志，再追加独立新种子",
            "aggregation_scope": "跨任务仅合并进度＋区域边；完整状态图、任务标识及初态分开保存",
        },
        "fixed_task": {"problem": problem.to_dict(), "checkpoints": [], "trials": []},
    }
    original = []
    with gzip.open(data_dir / "trials.jsonl.gz", "rt", encoding="utf-8") as logs:
        for line in logs:
            row = json.loads(line)
            if row["task_id"] == problem.name:
                original.append(row)
    result["configuration"]["fixed_saved_repeats"] = len(original)
    aggregate = empty_observation()
    for repeat in range(max(CHECKPOINTS)):
        trial = original[repeat] if repeat < len(original) else execute(agent, env, 0, repeat, 0)
        merge_observation(aggregate, reconstruct_graph(problem, [trial], room_map, domain))
        result["fixed_task"]["trials"].append({key: trial[key] for key in ("trial_id", "seed")})
        if repeat + 1 in CHECKPOINTS:
            checkpoint = {"repeats": repeat + 1, "graphs": snapshot(theory, aggregate)}
            result["fixed_task"]["checkpoints"].append(checkpoint)
            print(
                f"固定任务 {repeat + 1} 次："
                + ", ".join(
                    f"{level}={checkpoint['graphs'][level]['progress_projection']['edges']['observed_count']}"
                    for level in LEVELS
                ),
                flush=True,
            )

    gamma_results, gamma_union = [], {level: {"nodes": set(), "edges": set()} for level in LEVELS}
    for gamma in GAMMAS:
        navigator = (
            agent.navigator
            if gamma == settings["gamma"]
            else SRNavigator(room_map, gamma=gamma, arrival_reward=agent.navigator.arrival_reward)
        )
        compared = build_theoretical_graph(problem, domain, navigator, **costs, q=agent.q, beta=agent.beta)
        row = {"gamma": gamma, "by_level": {}}
        for level in LEVELS:
            possible = graph_sets(compared["graphs"][level], supported=True, projected=True)
            row["by_level"][level] = {quantity: sorted(values) for quantity, values in possible.items()}
            for quantity in ("nodes", "edges"):
                gamma_union[level][quantity].update(possible[quantity])
        gamma_results.append(row)
    result["gamma_comparison"] = {
        "by_gamma": gamma_results,
        "union": {
            level: {quantity: sorted(values) for quantity, values in sets.items()}
            for level, sets in gamma_union.items()
        },
    }
    print("完成 gamma 理论策略支持比较，开始循环布局任务", flush=True)

    # 与主流程共用本目录唯一的任务生成规则，不维护第二套循环任务定义。
    tasks = generate_tasks(room_map, count=100, seed=SEED)
    combined = {
        level: {name: {"nodes": set(), "edges": set()} for name in ("legal", "supported", "observed")}
        for level in LEVELS
    }
    task_rows = []
    for task_index, task in enumerate(tasks):
        task_theory = build_theoretical_graph(task, domain, agent.navigator, **costs, q=agent.q, beta=agent.beta)
        task_env, observations, seeds = DeliveryEnv(room_map, domain, task, **costs), empty_observation(), []
        for repeat in range(10):
            trial = execute(agent, task_env, task_index, repeat, 1)
            seeds.append(trial["seed"])
            merge_observation(observations, reconstruct_graph(task, [trial], room_map, domain))
        task_summary = snapshot(task_theory, observations)
        task_rows.append({"problem": task.to_dict(), "trial_seeds": seeds, "graphs": task_summary})
        for level in LEVELS:
            expected = task_theory["graphs"][level]
            actual = {quantity: list(observations[level][quantity].values()) for quantity in ("nodes", "edges")}
            for name, graph, supported in (
                ("legal", expected, False),
                ("supported", expected, True),
                ("observed", actual, False),
            ):
                projection = graph_sets(graph, supported=supported, projected=True)
                for quantity in ("nodes", "edges"):
                    combined[level][name][quantity].update(projection[quantity])
        if (task_index + 1) % 20 == 0:
            print(f"循环任务 {task_index + 1}/100；总耗时 {perf_counter() - started:.1f} 秒", flush=True)
    result["cycle_tasks"] = {
        "tasks": task_rows,
        "progress_projection_union": {
            level: describe_sets(sets["legal"], sets["supported"], sets["observed"]) for level, sets in combined.items()
        },
        "full_state_totals": {
            level: {
                f"{scope}_{quantity}": sum(
                    row["graphs"][level]["full_state"][quantity][f"{scope}_count"] for row in task_rows
                )
                for scope in ("theoretical", "policy_supported", "observed")
                for quantity in ("nodes", "edges")
            }
            for level in LEVELS
        },
        "per_task_policy_coverage_distribution": {
            level: dict(
                Counter(round(row["graphs"][level]["full_state"]["edges"]["policy_coverage"], 6) for row in task_rows)
            )
            for level in LEVELS
        },
    }
    result["elapsed_seconds"] = perf_counter() - started
    output = data_dir / "coverage_diagnosis.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"诊断完成：{output}，耗时 {result['elapsed_seconds']:.1f} 秒", flush=True)


if __name__ == "__main__":
    main()

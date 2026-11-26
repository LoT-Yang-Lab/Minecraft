"""在同一 Package → Batch → Mixed 序列上训练三类 Agent，记录实际行为与学习状态。"""

import argparse
import gzip
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cognitivemap.agents import BasicAgent, LocationAgent, ObjectAgent
from cognitivemap.environment import DeliveryEnv
from script.organization_experiment.common import (
    CATEGORIES, DATA_DIR, load_world, make_problem, parse_beam_width, pattern, width_data_dir,
)


AGENTS = {"Basic": BasicAgent, "Object": ObjectAgent, "Location": LocationAgent}
# 与执行核验采用独立的随机流；重复编号从 1 开始。
TRAIN_SEED = 20261126
TRAIN_REPEATS = 100
STEP_COST, ITEM_COST = 0.1, 0.0
SHARED_PARAMS = dict(step_cost=STEP_COST, item_cost=ITEM_COST, gamma=0.9, arrival_reward=1.0)
LEARNING_PARAMS = dict(alpha=0.1, beta=1.0)


def run_repeat(repeat, tasks, per_block, seed, beam_width=1, blocks=CATEGORIES):
    """一次重复内，三个模型对完全相同的盘面序列执行；每个模型的行为随机流独立。"""
    seeds = np.random.SeedSequence([seed, repeat]).spawn(4)
    schedule_rng = np.random.default_rng(seeds[0])
    schedule = []
    for block in blocks:
        group = tasks.loc[tasks["category"] == block]
        order = schedule_rng.permutation(len(group))[:per_block]
        schedule.extend(group.iloc[order].itertuples(index=False))
    room_map, start_cell = load_world()
    problems = [make_problem(row, start_cell) for row in schedule]

    rows, traces = [], []
    # 每个进程只用一个 BLAS 线程，避免多个重复同时解 SR 方程时过度占用 CPU。
    with threadpool_limits(limits=1, user_api="blas"):
        for (name, agent_type), agent_seed in zip(AGENTS.items(), seeds[1:]):
            env = DeliveryEnv(room_map, step_cost=STEP_COST, item_cost=ITEM_COST)
            parameters = {} if name == "Basic" else LEARNING_PARAMS
            agent = agent_type(room_map, seed=agent_seed, beam_width=beam_width, **SHARED_PARAMS, **parameters)
            for trial, (task, problem) in enumerate(zip(schedule, problems), 1):
                # reset 只更换任务、清空局内状态；首次创建的模型在整条序列内保留 Q。
                env.reset(problem)
                agent.reset(problem)
                while not env.terminated:
                    action = agent.act(env.state)
                    _, _, _, info = env.step(action)
                    agent.observe(info["record"])
                settlement = agent.finish_trial(learn=True)

                # 以环境实际执行的六个物理交互归类，保留身份、格子、区域及绝对步号。
                events = []
                for record in env.history:
                    if record.action.kind in ("PICKUP", "DELIVER"):
                        cell = record.next_state["player_pos"]
                        room = room_map.cell_rooms[cell]
                        events.append(dict(step=record.index + 1, kind=record.action.kind, item=record.action.item,
                                           cell=cell, room=room, region=room_map.room_regions[room]))
                behavior = pattern([(event["kind"], event["item"]) for event in events])
                key = dict(repeat=repeat, agent=name, trial=trial, block=task.category,
                           block_trial=(trial - 1) % per_block + 1, task_id=task.task_id)
                row = dict(**key, pattern=behavior, cost=env.total_cost, reward=env.total_reward,
                           completed=env.terminated, steps=len(env.history), first_region=events[0]["region"])
                calls = []
                if name == "Object":
                    calls = [agent.selection]
                    row["program"] = agent.selection["selected"]
                    row["p_package"], row["p_batch"] = agent.selection["probabilities"]
                elif name == "Location":
                    # 选择日志给出当时可选区域和概率，索引区间 [start_step, end_step) 对应物理步。
                    calls = [
                        {**selection, "start_step": call["start_step"], "end_step": call["end_step"]}
                        for selection, call in zip(agent.selections, agent.region_calls, strict=True)
                    ]
                if name != "Basic":
                    for program, before, after in zip(agent.PROGRAMS, settlement["q_before"], settlement["q_after"]):
                        row[f"q_{program.lower()}_before"] = before
                        row[f"q_{program.lower()}_after"] = after
                rows.append(row)

                # 初始盘面、配对和逐步动作/落点足以还原所有物理状态。call 与 Q 另存，便于区分外部行为与内部程序。
                traces.append(dict(
                    **key, initial=problem.initial_state, matches=problem.matches, events=events,
                    steps=[[r.action.kind, r.action.item, r.next_state["player_pos"], r.cost, r.reward]
                           for r in env.history],
                    calls=calls, learning=settlement,
                ))
    return rows, traces


def run_training(tasks, output_dir=None, repeats=TRAIN_REPEATS, per_block=30, seed=TRAIN_SEED, workers=4,
                 beam_width=1, input_path=None):
    """抽取等长且块内不重复的题单，保存所有独立重复的训练与轨迹。"""
    if min(repeats, per_block, workers) < 1 or seed < 0:
        raise ValueError("重复数、每块题数和进程数须为正整数，随机种子须非负")
    if "passed" in tasks:
        if not tasks["passed"].isin([True, False]).all():
            raise ValueError("passed 列应使用布尔值")
        tasks = tasks.loc[tasks["passed"]]
    if tasks["task_id"].duplicated().any() or not tasks["category"].isin(CATEGORIES).all():
        raise ValueError("题单中的任务 ID 必须唯一，类别须为 Package、Batch 或 Mixed")
    tasks = tasks.sort_values("task_id")
    counts = tasks["category"].value_counts().reindex(CATEGORIES, fill_value=0)
    per_block = min(per_block, int(counts.min()))
    if per_block == 0:
        raise ValueError("至少一个类别没有达标题，无法构造三个阶段")
    if beam_width is not None and (type(beam_width) is not int or beam_width != 1):
        raise ValueError("此实验比较 beam_width=1 或 None（不限宽）")
    output_dir = width_data_dir(beam_width) if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runner = partial(run_repeat, tasks=tasks, per_block=per_block, seed=seed, beam_width=beam_width)

    # 每个进程负责一个完整重复，按重复编号写出。所有重复成功后再替换旧结果。
    with tempfile.TemporaryDirectory(dir=output_dir) as tmp:
        tmp = Path(tmp)
        rows = []
        with gzip.open(tmp / "training_traces.jsonl.gz", "wt", encoding="utf-8", compresslevel=4) as trace_file:
            parallel = ProcessPoolExecutor(max_workers=min(workers, repeats)) if workers > 1 and repeats > 1 else None
            try:
                repeat_ids = range(1, repeats + 1)
                results = parallel.map(runner, repeat_ids) if parallel else map(runner, repeat_ids)
                for repeat, (trial_rows, traces) in enumerate(results, 1):
                    rows.extend(trial_rows)
                    for trace in traces:
                        trace_file.write(json.dumps(trace, separators=(",", ":"), allow_nan=False) + "\n")
                    print(f"已完成第 {repeat}/{repeats} 次重复，每个 Agent 经历 {3 * per_block} 局。", flush=True)
            finally:
                if parallel:
                    parallel.shutdown()
        results = pd.DataFrame(rows)
        results.to_csv(tmp / "training_trials.csv", index=False)
        manifest = dict(blocks=CATEGORIES, available=counts.to_dict(), tasks_per_block=per_block, repeats=repeats,
                        seed=seed, **SHARED_PARAMS, beam_width=beam_width, **LEARNING_PARAMS, q_initial=0,
                        task_source=str(input_path) if input_path is not None else "调用者传入的题单",
                        task_order="按题号排序后，用各重复的独立题序随机流在每个 block 内不放回打乱；"
                                   "相同题单、块长和种子产生相同题序，搜索宽度不参与排题。",
                        step_columns=["action", "item", "next_cell", "cost", "reward"])
        (tmp / "training_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for path in tmp.iterdir():
            path.replace(output_dir / path.name)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA_DIR / "training_tasks.csv",
                        help="三类达标题单；若含 passed 列，只取真值")
    parser.add_argument("--beam-width", type=parse_beam_width, default=1, metavar="{1,unlimited}",
                        help="共同搜索宽度；两种宽度默认读取同一份题单")
    parser.add_argument("--output-dir", type=Path, help="默认按搜索宽度分别保存")
    parser.add_argument("--repeats", type=int, default=TRAIN_REPEATS)
    parser.add_argument("--per-block", type=int, default=30, help="每段不放回抽题数的上限")
    parser.add_argument("--seed", type=int, default=TRAIN_SEED)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run_training(pd.read_csv(args.input), args.output_dir, args.repeats, args.per_block, args.seed, args.workers,
                 beam_width=args.beam_width, input_path=args.input)


if __name__ == "__main__":
    main()

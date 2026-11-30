"""利用 3–2–1 静态收益与确定性轨迹，统计不同优势门槛下的 Object 题与占房布局。"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cognitivemap.environment import DeliveryEnv
from script.organization_experiment.common import pattern
from script.world_executions.conditions import CONDITIONS, PRIORITIES, make_agents
from script.world_executions.recording import record_trial
from script.world_executions.screen_region_321 import MAX_STEPS, OUTPUT
from script.world_executions.step1_run import PARAMS
from script.world_executions.step2_select_object_tasks import FIELDS, ROOMS
from script.world_executions.step8_plot_structure_members import occupancy_groups
from script.world_executions.worlds import CELL_FIELDS, enumerate_worlds, load_map, make_problem


def init_replay():
    global room_map, environment, agents
    room_map = load_map()
    environment = DeliveryEnv(room_map, step_cost=PARAMS["step_cost"], item_cost=PARAMS["item_cost"])
    agents = make_agents(room_map, **PARAMS)


def screen_candidate(args):
    world, target, expected_steps = args
    problem = make_problem(world, room_map)
    # 先重放 Basic。一旦某次执行产生 Package 或 Batch，该题就不满足 Object 行为判据。
    for condition in ("Basic", *PRIORITIES):
        trace = record_trial(environment, agents[condition], problem, world_id=world.world_id,
                             condition=condition, max_steps=MAX_STEPS)
        if not trace["completed"] or trace["n_steps"] != expected_steps[CONDITIONS.index(condition)]:
            raise ValueError(f"任务 {world.world_id} 的 {condition} 重放与已保存执行不符")
        events = ((event["action"], event["item"]) for event in trace["interactions"])
        if pattern(events) != "Mixed":
            return None
    # 六次交互合计奖励 6，负载成本为零。以整数步数作差后再换算成收益。
    basic, package, batch = expected_steps[:3]
    chosen, other = (package, batch) if target == "Package" else (batch, package)
    result = dict(world_id=world.world_id, **dict(zip(ROOMS, world.rooms)), **dict(zip(CELL_FIELDS, world.cells)),
                  reward_basic=(60 - basic) / 10, reward_package=(60 - package) / 10,
                  reward_batch=(60 - batch) / 10, advantage_over_basic=(basic - chosen) / 10,
                  advantage_over_other_program=(other - chosen) / 10, advantage=(min(basic, other) - chosen) / 10)
    return target, result


def generate(data_dir, workers):
    runs = pd.read_csv(data_dir / "execution_summary.csv.gz",
                       usecols=["world_id", "condition", "completed", "n_steps", "total_reward"])
    if not runs.completed.all() or not np.allclose(runs.total_reward, 6 - 0.1 * runs.n_steps):
        raise ValueError("本实验要求所有执行完成、每步成本 0.1 且负载成本为零")
    steps = runs.pivot(index="world_id", columns="condition", values="n_steps").loc[:, list(CONDITIONS)]
    if steps.isna().any().any() or not np.array_equal(steps.index, np.arange(233280)):
        raise ValueError("执行摘要没有覆盖全部 3–2–1 布局及九种条件")
    candidates = {}
    for target, other in (("Package", "Batch"), ("Batch", "Package")):
        eligible = steps[target] < steps[["Basic", other]].min(axis=1)
        for row in steps[eligible].itertuples(index=True, name=None):
            candidates[row[0]] = (target, row[1:])

    worlds = enumerate_worlds(load_map(), max_per_room=2, region_counts=(3, 2, 1))
    inputs = ((world, *candidates[world.world_id]) for world in worlds if world.world_id in candidates)
    banks = {"Package": [], "Batch": []}
    with threadpool_limits(limits=1), Pool(workers, initializer=init_replay) as pool:
        for outcome in pool.imap(screen_candidate, inputs, chunksize=64):
            if outcome:
                target, row = outcome
                banks[target].append(row)

    output = data_dir / "object_tasks"
    output.mkdir(exist_ok=True)
    counts = []
    highest = max((round(r["advantage"] * 10) for rows in banks.values() for r in rows), default=0)
    for target, rows in banks.items():
        bank = pd.DataFrame(rows, columns=FIELDS)
        bank.to_csv(output / f"{target.lower()}_tasks.csv", index=False)
        for unit in range(1, highest + 2):
            threshold = unit / 10
            kept = bank[bank.advantage >= threshold]
            counts.append(dict(threshold=threshold, program=target, tasks=len(kept),
                               occupancy_layouts=len(occupancy_groups(kept))))
    table = pd.DataFrame(counts).sort_values(["threshold", "program"], ascending=[True, False])
    table.to_csv(data_dir / "object_threshold_counts.csv", index=False)
    print(table.pivot(index="threshold", columns="program", values=["tasks", "occupancy_layouts"]).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    generate(args.data_dir, args.workers)

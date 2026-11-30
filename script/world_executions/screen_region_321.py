"""枚举 3–2–1 分配，逐题执行九种条件，筛出区域组织行为可辨识且目标区收益占优的任务。"""

import argparse
import csv
from collections import Counter
import gzip
import hashlib
from itertools import islice
import json
from multiprocessing import Pool
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from threadpoolctl import threadpool_limits

from script.world_executions.conditions import CONDITIONS, PRIORITIES, make_agents
from script.world_executions.step1_run import DATA, PARAMS
from script.world_executions.step4_select_region_tasks import FIELDS, ITEMS, ROOM_FIELDS, premature_switches
from script.world_executions.worlds import CELL_FIELDS, MAP_PATH, PLACEMENT_SEED, enumerate_worlds, load_map, make_problem
from cognitivemap.environment import DeliveryEnv


REGIONS = ("R1", "R2", "R3")
TARGETS = REGIONS[:2]
OUTPUT = DATA / "per_region_321_max_per_room_2"
TASK_FIELDS = (*FIELDS, "target_endpoint_count", "region_counts", "opening_region_count")
OUTCOME_FIELDS = ("world_id", "condition", "completed", "n_steps", "total_reward", "n_premature",
                  "attributed_R1", "attributed_R2", "attributed_R3")
MAX_STEPS = 512


class Outcome(NamedTuple):
    completed: bool
    n_steps: int
    reward: float
    premature: int
    regional: tuple


def target_template(pickups, destinations, target):
    """目标区允许额外端点；同时符合两种配置时保留两个标签。"""
    picked = {i for i in ITEMS if pickups[i] == target}
    delivered = {i for i in ITEMS if destinations[i] == target}
    types = []
    if len(picked) >= 2:
        types.append("two_pickups")
    if picked & delivered:
        types.append("matched_pair")
    return "|".join(types)


def init_worker():
    """每个进程共享地图和空间缓存；每个条件在新题前分别 reset。"""
    global room_map, env, agents
    room_map = load_map()
    env = DeliveryEnv(room_map, step_cost=PARAMS["step_cost"], item_cost=PARAMS["item_cost"])
    agents = make_agents(room_map, **PARAMS)


def simulate(condition, problem, pickups, destinations):
    """走完每个真实物理动作，保留筛选所需的交互、整局收益和调用归属收益。"""
    agent = agents[condition]
    env.reset(problem)
    agent.reset(problem)
    events = []
    while not env.terminated and len(env.history) < MAX_STEPS:
        action = agent.act(env.state)
        _, _, _, info = env.step(action)
        record = info["record"]
        agent.observe(record)
        if action.item is not None:
            room = room_map.cell_rooms[record.next_state["player_pos"]]
            events.append(dict(action=action.kind, item=action.item, region=room_map.room_regions[room]))
    net = round(env.total_reward, 1)
    regional = (None, None, None)
    if env.terminated:
        settlement = agent.finish_trial(learn=False)
        if condition in PRIORITIES:
            regional = tuple(round(settlement["returns"].get(r, 0.0), 1) for r in REGIONS)
            if round(sum(regional), 1) != net:
                raise ValueError("三区归属收益之和与整局收益不符")
    return Outcome(env.terminated, len(env.history), net, premature_switches(events, pickups, destinations), regional)


def screen_batch(worlds):
    counts = Counter()
    outcomes, tasks = [], []
    for world in worlds:
        zones = [room_map.room_regions[r] for r in world.rooms]
        pickups = dict(zip(ITEMS, zones[:3], strict=True))
        destinations = dict(zip(ITEMS, zones[3:], strict=True))
        problem = make_problem(world, room_map)
        records = {c: simulate(c, problem, pickups, destinations) for c in CONDITIONS}
        for condition, result in records.items():
            outcomes.append((world.world_id, condition, result.completed, result.n_steps,
                             result.reward, result.premature, *result.regional))
        counts["worlds"] += 1
        if not all(result.completed for result in records.values()):
            continue
        counts["all_completed"] += 1
        if len(set(pickups.values())) < 2:
            continue
        counts["multiple_opening_regions"] += 1
        if any(records[p].premature for p in PRIORITIES) or any(records[c].premature == 0 for c in ("Basic", "Package", "Batch")):
            continue
        counts["behavior"] += 1
        basic = records["Basic"].reward
        if max(records[p].reward for p in PRIORITIES) <= basic:
            continue
        counts["above_basic"] += 1
        for index, target in enumerate(TARGETS):
            config = target_template(pickups, destinations, target)
            if not config:
                continue
            counts[f"{target}_template"] += 1
            # 每项收益都已还原到单步成本的十分位。最终作差仍取十分位，保证含等号的阈值准确。
            margins = []
            for p in PRIORITIES:
                regional = records[p].regional
                margins.append(regional[index] - max(v for i, v in enumerate(regional) if i != index))
            margin = round(min(margins), 1)
            if margin <= 0:
                continue
            counts[f"{target}_regional_advantage"] += 1
            first = [p for p in PRIORITIES if p[0] == target[1]]
            best = max(records[p].reward for p in first)
            if best <= basic:
                continue
            counts[f"{target}_selected"] += 1
            tasks.append(dict(world_id=world.world_id, **dict(zip(ROOM_FIELDS, world.rooms, strict=True)),
                              **dict(zip(CELL_FIELDS, world.cells, strict=True)), target_region=target,
                              target_configuration=config, min_region_advantage=margin, reward_basic=basic,
                              best_target_first_priorities="|".join(p for p in first if records[p].reward == best),
                              best_target_first_reward=best, target_first_advantage=round(best - basic, 1),
                              target_endpoint_count=zones.count(target),
                              region_counts="-".join(str(zones.count(r)) for r in REGIONS),
                              opening_region_count=len(set(pickups.values()))))
    return counts, outcomes, tasks


def batches(source, size):
    while chunk := list(islice(source, size)):
        yield chunk


def generate(output=OUTPUT, workers=12):
    """以稳定的世界序号发布结果，执行摘要可独立复核筛选，无需写出全部物理动作。"""
    if workers < 1:
        raise ValueError("进程数应为正整数")
    output = Path(output)
    tasks_dir = output / "region_tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    worlds = enumerate_worlds(load_map(), max_per_room=2, region_counts=(3, 2, 1))
    counts = Counter()
    selected = []
    with TemporaryDirectory(dir=output) as temporary:
        temp = Path(temporary)
        with gzip.open(temp / "execution_summary.csv.gz", "wt", compresslevel=1, newline="") as f:
            writer = csv.writer(f)
            writer.writerow(OUTCOME_FIELDS)
            with threadpool_limits(limits=1), Pool(workers, initializer=init_worker) as pool:
                for i, (tally, outcomes, tasks) in enumerate(pool.imap(screen_batch, batches(worlds, 96)), 1):
                    counts.update(tally)
                    writer.writerows(outcomes)
                    selected.extend(tasks)
                    if i % 100 == 0:
                        print(f"已执行 {counts['worlds']:,} 题，R1 {counts['R1_selected']:,} 题，R2 {counts['R2_selected']:,} 题。", flush=True)
        if counts["worlds"] != 233280:
            raise RuntimeError(f"预期 233280 种可行分配，实际 {counts['worlds']} 种")
        for target in TARGETS:
            path = temp / f"{target.lower()}_tasks.csv"
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=TASK_FIELDS)
                writer.writeheader()
                writer.writerows(task for task in selected if task["target_region"] == target)
            path.replace(tasks_dir / path.name)
        metadata = dict(counts=dict(counts), conditions=list(CONDITIONS), executions=counts["worlds"] * len(CONDITIONS),
                        endpoint_counts=[3, 2, 1], region_permutations=6, max_per_room=2, minimum_opening_regions=2,
                        min_advantage_exclusive=0, placement_seed=PLACEMENT_SEED, samples_per_assignment=1,
                        placement_rule="singleton_center_shared_room_sample_without_replacement",
                        map_file=MAP_PATH.name, map_sha256=hashlib.sha256(MAP_PATH.read_bytes()).hexdigest(),
                        agent_parameters=PARAMS, beam_width=1, fixed_ties=True, learning=False, max_steps=MAX_STEPS,
                        income_precision=0.1)
        (temp / "screening_summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for path in temp.iterdir():
            path.replace(output / path.name)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    print(dict(generate(args.output_dir, args.workers)))

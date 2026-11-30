"""按占房布局抽取 Package 和 Batch 两个训练块，在同一组题上逐局运行三类 Agent。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from cognitivemap.agents import BasicAgent, LocationAgent, ObjectAgent
from cognitivemap.environment import DeliveryEnv
from script.organization_experiment.common import pattern
from script.world_executions.worlds import CELL_FIELDS, World, cells_from_record, load_map, make_problem
from script.world_executions.step1_run import DATA, PARAMS
from script.world_executions.step4_select_region_tasks import ITEMS, premature_switches
from script.world_executions.step8_plot_structure_members import occupancy_groups

BLOCKS = ("Package", "Batch")
DEFAULT_ALPHA = 0.1
BETA = 1.0
SEED = 20261126
AGENTS = {"Basic": BasicAgent, "Object": ObjectAgent, "Location": LocationAgent}
ROOM_FIELDS = ("p_a", "p_b", "p_c", "d_a", "d_b", "d_c")


def sample_schedules(data_dir, repeats, per_block, seed, *, with_replacement=False,
                     blocks=BLOCKS, bank_name="object_tasks"):
    """先均匀抽取占房布局，再均匀抽取该布局中的一题。布局编号与第八步图一致。"""
    room_map = load_map()
    centers = {room: room_map.cell_ids[tuple(xy)] for room, xy in room_map.layout["rooms"].items()}
    pools = {}
    for block in blocks:
        candidates = pd.read_csv(data_dir / bank_name / f"{block.lower()}_tasks.csv")
        # 旧版单端点题单只记房间，交互格固定在中心。同房任务必须使用筛选时记录的格子。
        if candidates.empty:
            raise ValueError(f"{block} 题库为空")
        candidates[list(CELL_FIELDS)] = [cells_from_record(row, centers) for row in candidates.to_dict("records")]
        pools[block] = list(occupancy_groups(candidates).values())
        if not with_replacement and len(pools[block]) < per_block:
            raise ValueError(f"{block} 只有 {len(pools[block])} 个布局，无法不放回抽取 {per_block} 个")
    records = []
    for repeat in range(1, repeats + 1):
        rng = np.random.default_rng([seed, repeat, 0])
        for block_index, block in enumerate(blocks):
            groups = pools[block]
            draws = rng.choice(len(groups), size=per_block, replace=with_replacement)
            for block_trial, i in enumerate(draws, 1):
                group = groups[i]
                task = group[rng.integers(len(group))]
                records.append(dict(repeat=repeat, trial=per_block * block_index + block_trial, block=block,
                                    block_trial=block_trial, layout_id=int(i + 1), world_id=int(task.world_id),
                                    **{key: getattr(task, key) for key in ROOM_FIELDS},
                                    **{key: int(getattr(task, key)) for key in CELL_FIELDS}))
    return pd.DataFrame(records)


def reverse_schedule(schedule, per_block, blocks):
    """交换两个完整训练块，保留每个块内的题目、坐标与先后顺序。"""
    first, second = blocks
    expected = schedule["block_trial"] + per_block * schedule["block"].eq(second)
    if not schedule["trial"].eq(expected).all():
        raise ValueError(f"反序实验需要以 {first} → {second} 的原始排程为输入")
    new_trial = schedule["block_trial"] + per_block * schedule["block"].eq(first)
    return schedule.assign(trial=new_trial).sort_values(["repeat", "trial"]).reset_index(drop=True)


def batch_first_schedule(schedule, per_block):
    """由 Package → Batch 的原始排程生成反序排程。"""
    return reverse_schedule(schedule, per_block, BLOCKS)


def problem_from_row(row, room_map):
    """当前题单记录交互格；历史单房单点排程可从房间中心还原。"""
    rooms = tuple(row[key] for key in ROOM_FIELDS)
    cells = tuple(row[key] for key in CELL_FIELDS) if CELL_FIELDS[0] in row else None
    return make_problem(World(row["world_id"], rooms, cells), room_map)


def run_repeat(schedule, seed, alpha=DEFAULT_ALPHA, problem_factory=problem_from_row, region_measures=False):
    """每个重复重新创建三个 Agent，各自拥有随机流；试次只重置盘面，保留学习状态。"""
    room_map = load_map()
    repeat = schedule[0]["repeat"]
    problems = [problem_factory(row, room_map) for row in schedule]
    results = []
    for stream, (name, cls) in enumerate(AGENTS.items(), start=1):
        env = DeliveryEnv(room_map, step_cost=PARAMS["step_cost"], item_cost=PARAMS["item_cost"])
        agent = cls(room_map, seed=np.random.SeedSequence([seed, repeat, stream]), **PARAMS,
                    beam_width=1, fixed_ties=True, **({} if name == "Basic" else dict(alpha=alpha, beta=BETA)))
        for row, problem in zip(schedule, problems):
            env.reset(problem)
            agent.reset(problem)
            while not env.terminated:
                if len(env.history) >= 512:
                    raise RuntimeError(f"第 {repeat} 次重复 {name} 第 {row['trial']} 局超时")
                _, _, _, info = env.step(agent.act(env.state))
                agent.observe(info["record"])
            settlement = agent.finish_trial(learn=True)
            events = [(r.action.kind, r.action.item) for r in env.history if r.action.item is not None]
            result = {k: row[k] for k in ("repeat", "trial", "block", "block_trial", "layout_id", "world_id")}
            result.update(agent=name, n_steps=len(env.history), reward=env.total_reward, behavior=pattern(events),
                          events=json.dumps(events, separators=(",", ":")))
            if name != "Basic":
                result.update(q_before=json.dumps(settlement["q_before"]), q_after=json.dumps(settlement["q_after"]))
            if name == "Object":
                result["programs"] = json.dumps([agent.schema])
                result["p_package_after"], result["p_batch_after"] = agent.program_probabilities()
            elif name == "Location":
                result["programs"] = json.dumps([c["region"] for c in agent.region_calls])
                result["region_returns"] = json.dumps(settlement["returns"])
            if region_measures:
                pickups = {i: room_map.room_regions[row[f"p_{i}"]] for i in ITEMS}
                destinations = {i: room_map.room_regions[row[f"d_{i}"]] for i in ITEMS}
                interactions = [
                    dict(action=action, item=item, region=(pickups if action == "PICKUP" else destinations)[item])
                    for action, item in events
                ]
                result["first_region"] = interactions[0]["region"]
                result["n_premature"] = premature_switches(interactions, pickups, destinations)
                result["available_regions"] = "|".join(sorted(set(pickups.values())))
                if name == "Location":
                    result["opening_probabilities"] = json.dumps(agent.selections[0]["probabilities"])
            results.append(result)
    return results


def train(data_dir, output, repeats, per_block, seed, workers, *, with_replacement=False,
          alpha=DEFAULT_ALPHA, baseline_schedule=None, problem_factory=problem_from_row, reverse_blocks=False,
          blocks=BLOCKS, bank_name="object_tasks", region_measures=False):
    if min(repeats, per_block, workers) < 1 or seed < 0:
        raise ValueError("重复数、每块题数和并行数须为正数，随机种子须为非负整数")
    if not 0 <= alpha <= 1:
        raise ValueError("学习率须在 0 到 1 之间")
    if baseline_schedule is None:
        schedule = sample_schedules(data_dir, repeats, per_block, seed, with_replacement=with_replacement,
                                    blocks=blocks, bank_name=bank_name)
    else:
        # 使用基准实验的原始题序和实际坐标，保证两个学习率逐题配对。
        schedule = pd.read_csv(baseline_schedule)
        sizes = schedule.groupby(["repeat", "block"]).size().unstack()
        if (len(sizes) != repeats or set(sizes.columns) != set(blocks)
                or not sizes.eq(per_block).all().all() or schedule.duplicated(["repeat", "trial"]).any()):
            raise ValueError("基准排程与请求的重复数或阶段长度不符")
        schedule = schedule.sort_values(["repeat", "trial"])
    if reverse_blocks:
        schedule = reverse_schedule(schedule, per_block, blocks)
    output.mkdir(parents=True, exist_ok=True)
    batches = [g.to_dict("records") for _, g in schedule.groupby("repeat")]
    worker = partial(run_repeat, seed=seed, alpha=alpha, problem_factory=problem_factory, region_measures=region_measures)
    # 仅独立重复间并行，每个重复内部始终按 trial 顺序更新。
    with TemporaryDirectory(dir=output) as temp, threadpool_limits(limits=1, user_api="blas"):
        temp = Path(temp)
        all_rows = []
        with ProcessPoolExecutor(max_workers=min(workers, repeats)) as pool:
            for i, batch in enumerate(pool.map(worker, batches), 1):
                all_rows.extend(batch)
                if i % 25 == 0 or i == repeats:
                    print(f"已完成 {i}/{repeats} 次重复", flush=True)
        schedule.to_csv(temp / "schedule.csv", index=False)
        pd.DataFrame(all_rows).to_csv(temp / "trials.csv", index=False)
        params = dict(blocks=blocks[::-1] if reverse_blocks else blocks, repeats=repeats, trials_per_block=per_block, seed=seed,
                      layout_sampling_with_replacement=with_replacement,
                      **PARAMS, alpha=alpha, beta=BETA, fixed_ties=True, beam_width=1, initial_q=0)
        (temp / "settings.json").write_text(json.dumps(params, indent=2) + "\n")
        for path in temp.iterdir():
            path.replace(output / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--with-replacement", action="store_true", help="每局独立抽布局，允许同一布局或具体题再次出现")
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--per-block", type=int, default=30)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reverse-blocks", action="store_true", help="从相同题序生成 Batch → Package 训练块")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--baseline-schedule", type=Path, help="直接重用已保存的题序")
    parser.add_argument("--shared-center-pilot", action="store_true", help="重放历史同中心格试验")
    args = parser.parse_args()
    factory = problem_from_row
    if args.shared_center_pilot:
        if args.baseline_schedule is None:
            parser.error("重放同格试跑须指定历史 --baseline-schedule")
        from script.world_executions.shared_center_pilot import make_shared_center_pilot_problem
        factory = make_shared_center_pilot_problem
    name = f"object_learning_{args.per_block}_with_replacement" if args.with_replacement else "object_learning"
    output = args.data_dir / name
    if args.reverse_blocks:
        output = output / "batch_then_package"
    if args.alpha != DEFAULT_ALPHA:
        output = output / ("alpha_" + str(args.alpha).replace(".", "p"))
    train(args.data_dir, args.output_dir or output, args.repeats, args.per_block, args.seed,
          args.workers, with_replacement=args.with_replacement, alpha=args.alpha,
          baseline_schedule=args.baseline_schedule, problem_factory=factory, reverse_blocks=args.reverse_blocks)

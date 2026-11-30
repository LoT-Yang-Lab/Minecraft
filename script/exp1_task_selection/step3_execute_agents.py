"""在实验一指定的地图上，逐题执行 Basic、固定 Package、固定 Batch，输出每局一行。

sequence 按真实交互顺序记录六个字母，大写是取件，小写是对应的投放。
pattern 为序列的实际类别，n_steps 是移动与取送的总动作数，V 是未折扣的环境总收益。
每次取送得 1 分，每个动作耗费 0.1 分。环境与规划共用负载成本（默认 0），束宽为 1。
"""

import argparse
import csv
import hashlib
import sys
from collections import Counter
from decimal import Decimal
from functools import partial
from math import isfinite
from multiprocessing import Pool
from pathlib import Path
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.environment import DeliveryEnv
from script.exp1_task_selection.experiment_map import MAP_PATH, load_map
from script.exp1_task_selection.step1_generate_layouts import DEFAULT_OUTPUT as LAYOUT_TABLE
from script.exp1_task_selection.step2_classify_shortest_patterns import ROOM_FIELDS
from script.organization_experiment.common import pattern
from script.world_executions.conditions import make_agents
from script.world_executions.recording import record_trial
from script.world_executions.worlds import World, make_problem


DEFAULT_OUTPUT = LAYOUT_TABLE.with_name("task_executions.csv")
CONDITIONS = ("Basic", "Package", "Batch")
FIELDS = ("level1", "condition", "sequence", "pattern", "n_steps", "V", "map_sha256")


def execute_batch(worlds, *, item_cost=0.0):
    """批内复用地图与 SR 缓存。每个具体任务都新建 problem，三个执行条件各自重新开局。"""
    room_map = load_map()
    env = DeliveryEnv(room_map, step_cost=0.1, item_cost=item_cost)
    decimals = max(1, -Decimal(str(item_cost)).as_tuple().exponent)
    agents = make_agents(room_map, step_cost=env.step_cost, item_cost=env.item_cost)
    rows = []
    for world in worlds:
        problem = make_problem(world, room_map)
        for condition in CONDITIONS:
            # record_trial 通过 act → env.step → observe 真正执行，成功结束后按 learn=False 结算。
            trial = record_trial(env, agents[condition], problem, world_id=world.world_id,
                                 condition=condition, max_steps=512)
            if not trial["completed"]:
                raise RuntimeError(f"任务 {world.world_id} 的 {condition} 在 512 步内未完成")

            events = [(event["action"], event["item"]) for event in trial["interactions"]]
            actual_pattern = pattern(events)
            if condition != "Basic" and actual_pattern != condition:
                raise ValueError(f"任务 {world.world_id} 的 {condition} 实际走出了 {actual_pattern}")
            sequence = " ".join(item.upper() if action == "PICKUP" else item.lower() for action, item in events)
            # 每步负载是整数，按成本的小数位数保存即可精确区分并列与严格胜出。
            rows.append((world.world_id, condition, sequence, actual_pattern, trial["n_steps"],
                         f'{trial["total_reward"]:.{decimals}f}'))
    return rows


def execute_tasks(input_path: Path, output_path: Path, workers: int, *, item_cost=0.0):
    """按第一步的 level1 顺序输出；临时文件在全部执行成功后才替换上次的完整结果。"""
    if input_path.resolve() == output_path.resolve():
        raise ValueError("实际执行结果需要与输入题库分开保存")
    if workers < 1:
        raise ValueError("工作进程数必须大于零")
    if not isfinite(item_cost) or item_cost < 0:
        raise ValueError("负载成本必须为有限非负数")
    with input_path.open(encoding="utf-8", newline="") as stream:
        worlds = [
            World(int(row["level1"]), tuple(row[field] for field in ROOM_FIELDS))
            for row in csv.DictReader(stream)
        ]
    if not worlds or len({world.world_id for world in worlds}) != len(worlds):
        raise ValueError("输入题库必须包含任务，且每个 level1 编号只出现一次")
    batches = [worlds[i:i + 96] for i in range(0, len(worlds), 96)]
    map_hash = hashlib.sha256(MAP_PATH.read_bytes()).hexdigest()
    counts = Counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as directory:
        table = Path(directory) / output_path.name
        with table.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            with threadpool_limits(limits=1), Pool(min(workers, len(batches))) as pool:
                run_batch = partial(execute_batch, item_cost=item_cost)
                for number, rows in enumerate(pool.imap(run_batch, batches), 1):
                    for row in rows:
                        writer.writerow((*row, map_hash))
                        counts[row[1], row[3]] += 1
                    if number % 32 == 0 or number == len(batches):
                        print(f"已完成 {min(number * 96, len(worlds)):,}/{len(worlds):,} 道任务", flush=True)
        table.replace(output_path)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=LAYOUT_TABLE, help="第一步生成的任务表")
    parser.add_argument("--output", type=Path, help="每题三行的实际执行 CSV，默认写在输入任务表旁")
    parser.add_argument("--workers", type=int, default=12, help="并行执行的进程数")
    parser.add_argument("--item-cost", type=float, default=0.0, help="每步每件在手物品的额外成本")
    args = parser.parse_args()
    output = args.output or args.input.with_name(DEFAULT_OUTPUT.name)
    counts = execute_tasks(args.input, output, args.workers, item_cost=args.item_cost)
    print(f"{output}：{counts.total():,} 局")
    for (condition, actual_pattern), count in sorted(counts.items()):
        print(f"{condition} → {actual_pattern}：{count:,}")

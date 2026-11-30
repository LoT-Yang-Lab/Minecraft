"""对格子预筛题运行 Basic、固定 Package、固定 Batch，逐成本保存序列、步数和收益。"""

import argparse
import csv
import hashlib
import io
import json
import sys
from contextlib import ExitStack
from functools import lru_cache, partial
from itertools import cycle
from multiprocessing import Pool
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from script.exp1_cell_task_selection.fixed_rollouts import navigation_tables, rollout_batch
from script.exp1_task_selection.experiment_map import MAP_PATH, load_map
from script.exp1_task_selection.step3_execute_agents import CONDITIONS, execute_batch
from script.organization_experiment.common import pattern
from script.world_executions.worlds import CELL_FIELDS, World


DATA_DIR = ROOT / "data/exp1_cell_task_selection"
COST_DIRS = {0.0: "item_cost_0", 0.02: "item_cost_0p02"}
EXECUTION_FIELDS = ("level0", "condition", "sequence", "pattern", "n_steps", "V")


def world_batches(input_path, cell_rooms, batch_size=384):
    """只读入一个批次。按原 A、B、C、a、b、c 顺序绑定格子，不在执行前将配对规范化。"""
    with input_path.open(encoding="utf-8", newline="") as stream:
        batch = []
        for row in csv.DictReader(stream):
            cells = tuple(int(row[field]) for field in CELL_FIELDS)
            rooms = tuple(cell_rooms[cell] for cell in cells)
            batch.append(World(int(row["level0"]), rooms, cells))
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch


def publish_execution(table, output_dir, item_cost, workers, pool_hash, n_tasks, engine):
    """记录所用执行方式；整张临时表成功写完后才替换正式文件。"""
    manifest = {
        "theoretical_pool_sha256": pool_hash, "map_sha256": hashlib.sha256(MAP_PATH.read_bytes()).hexdigest(),
        "engine": engine, "item_cost": item_cost, "step_cost": 0.1, "workers": workers,
        "beam_width": 1, "fixed_ties": True, "learning": False,
        "conditions": list(CONDITIONS), "task_count": n_tasks, "executions": n_tasks * len(CONDITIONS),
    }
    metadata = table.with_suffix(".json")
    metadata.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    output_dir.mkdir(parents=True, exist_ok=True)
    table.replace(output_dir / "task_executions.csv")
    metadata.replace(output_dir / "execution_manifest.json")
    print(f"item_cost={item_cost:g}：已保存 {manifest['executions']:,} 局", flush=True)


def execute_cost(input_path, output_dir, *, item_cost, workers, pool_hash):
    """同一成本下逐题执行三次。按输入顺序写结果，供第三步顺序匹配，避免全表装入内存。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    room_map = load_map()
    run_batch = partial(execute_batch, item_cost=item_cost)
    n_runs = 0
    with TemporaryDirectory(dir=output_dir) as tmp:
        table = Path(tmp) / "task_executions.csv"
        with table.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(EXECUTION_FIELDS)
            with threadpool_limits(limits=1), Pool(workers) as pool:
                batches = world_batches(input_path, room_map.cell_rooms)
                for number, rows in enumerate(pool.imap(run_batch, batches), 1):
                    writer.writerows(rows)
                    n_runs += len(rows)
                    if number % 200 == 0:
                        print(f"item_cost={item_cost:g}：已完成 {n_runs // len(CONDITIONS):,} 题", flush=True)
        publish_execution(table, output_dir, item_cost, workers, pool_hash, n_runs // len(CONDITIONS), "stepwise")


@lru_cache(maxsize=90)
def describe_sequence(order):
    """将六次事件还原为与逐步执行相同的字符串，并使用同一个行为分类函数。"""
    letters = ["ABCabc"[event] for event in order]
    interactions = [("PICKUP" if letter.isupper() else "DELIVER", letter.lower()) for letter in letters]
    return " ".join(letters), pattern(interactions)


def event_csv_batch(batch, *, navigation, costs):
    """每题计算三种执行序列一次；各负载成本独立结算。返回按原题序写好的 CSV 数据块。"""
    identifiers, cells = batch
    events, n_steps, load_steps = rollout_batch(cells, navigation)
    sequences, patterns = zip(*(describe_sequence(tuple(order)) for order in events.reshape(-1, 6).tolist()))
    identifiers = np.repeat(identifiers, len(CONDITIONS)).tolist()
    steps = n_steps.ravel().tolist()
    # 六次成功取送共得 6 分，每个动作耗 0.10 分。用 0.01 分作整数单位分别结算两种成本。
    base_return = 600 - 10 * n_steps.ravel().astype(np.int32)
    carried = load_steps.ravel().astype(np.int32)
    contents = []
    for cost in costs:
        cents = base_return - round(100 * cost) * carried
        precision = 1 if cost == 0 else 2
        formatted = {v: f"{v / 100:.{precision}f}" for v in np.unique(cents).tolist()}
        values = map(formatted.__getitem__, cents.tolist())
        stream = io.StringIO(newline="")
        csv.writer(stream).writerows(zip(identifiers, cycle(CONDITIONS), sequences, patterns, steps, values))
        contents.append(stream.getvalue().encode("ascii"))
    return len(cells), contents


def execute_events(input_path, data_dir, *, costs, workers, pool_hash):
    """预计算一次固定 SR 导航；分批读取格子任务，按题序同时写出所需成本的执行表。"""
    with threadpool_limits(limits=1), TemporaryDirectory(dir=data_dir) as tmp:
        navigation = navigation_tables(load_map())
        run_batch = partial(event_csv_batch, navigation=navigation, costs=costs)
        tables = [Path(tmp) / f"{COST_DIRS[cost]}.csv" for cost in costs]
        columns = ["level0", *CELL_FIELDS]
        n_tasks = 0
        with ExitStack() as files:
            streams = [files.enter_context(path.open("wb")) for path in tables]
            for stream in streams:
                stream.write((",".join(EXECUTION_FIELDS) + "\r\n").encode("ascii"))
            reader = files.enter_context(pd.read_csv(input_path, usecols=columns, chunksize=4096))
            batches = ((frame["level0"].to_numpy(), frame[list(CELL_FIELDS)].to_numpy())
                       for frame in reader if len(frame))
            if workers == 1:
                completed_batches = map(run_batch, batches)
            else:
                pool = files.enter_context(Pool(workers))
                completed_batches = pool.imap(run_batch, batches)
            for number, (count, contents) in enumerate(completed_batches, 1):
                for stream, contents_for_cost in zip(streams, contents, strict=True):
                    stream.write(contents_for_cost)
                n_tasks += count
                if number % 200 == 0:
                    print(f"已完成 {n_tasks:,} 题的三种策略", flush=True)
        for cost, table in zip(costs, tables, strict=True):
            publish_execution(table, data_dir / COST_DIRS[cost], cost, workers, pool_hash, n_tasks, "events")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--workers", type=int, default=200, help="并行工作进程数")
    parser.add_argument("--engine", choices=("stepwise", "events"), default="stepwise",
                        help="stepwise 为原版逐格执行；events 对固定 SR、束宽 1 的筛选按六次取送批量求值")
    parser.add_argument("--item-cost", type=float, choices=COST_DIRS, help="单独重跑该成本；默认输出 0 和 0.02")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 必须为正整数")
    input_path = args.data_dir / "theoretical_pool.csv"
    digest = hashlib.sha256()
    with input_path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    costs = tuple(COST_DIRS) if args.item_cost is None else (args.item_cost,)
    if args.engine == "events":
        execute_events(input_path, args.data_dir, costs=costs, workers=args.workers, pool_hash=digest.hexdigest())
    else:
        for cost in costs:
            execute_cost(input_path, args.data_dir / COST_DIRS[cost], item_cost=cost,
                         workers=args.workers, pool_hash=digest.hexdigest())

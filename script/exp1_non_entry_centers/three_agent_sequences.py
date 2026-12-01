"""用已保存的题序执行三区域学习，并记录 Basic 与两个固定 Object 程序的真实序列。"""

import argparse
import csv
import gzip
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.agents import LocationAgent
from cognitivemap.environment import DeliveryEnv
from script.exp1_non_entry_centers.train_object_lambda_learning import (
    BETA, BLOCK_SIZE, ORDERS, OUTPUT, REPEATS, SEED, STEP_COST, load_bank,
)
from script.organization_experiment.common import pattern
from script.world_executions.conditions import make_agents

RESULTS = OUTPUT / "learning_rates"
RATES = (0.1, 0.2, 0.3)
FIXED_TABLE = RESULTS / "fixed_sequences.csv.gz"
LOCATION_TABLE = RESULTS / "location_trials.csv.gz"


def execute_trial(agent, env, problem, *, learn):
    """从真实取送事件读取序列。一次成功交付收尾后才结算本次收益。"""
    env.reset(problem)
    agent.reset(problem)
    events = []
    while not env.terminated:
        if len(env.history) >= 512:
            raise RuntimeError("任务在 512 个动作内未完成")
        action = agent.act(env.state)
        _, _, _, info = env.step(action)
        agent.observe(info["record"])
        if action.kind in ("PICKUP", "DELIVER"):
            events.append((action.kind, action.item))
    agent.finish_trial(learn=learn)
    sequence = "".join(item.upper() if kind == "PICKUP" else item.lower() for kind, item in events)
    return sequence, pattern(events), len(env.history), env.total_reward


def fixed_sequences(tick):
    """固定导航及搜索并列规则时，每个条件在同一具体布局上产生确定的路线。"""
    room_map, problems, _ = load_bank(tick)
    costs = dict(step_cost=STEP_COST, item_cost=tick / 100)
    env = DeliveryEnv(room_map, **costs)
    agents = make_agents(room_map, **costs)
    rows = []
    for layout_id, problem in problems.items():
        for condition in ("Basic", "Package", "Batch"):
            outcome = execute_trial(agents[condition], env, problem, learn=False)
            if condition != "Basic" and outcome[1] != condition:
                raise ValueError("固定程序与实际取送类型不一致")
            rows.append((tick / 10, layout_id, condition, *outcome))
    return rows


def location_jobs():
    """同一 λ、顺序和 repeat 的三个学习率均使用原始 Object 训练记录中的题序。"""
    for order, bands in ORDERS.items():
        original = OUTPUT if order == "negative_first" else OUTPUT / order
        with gzip.open(original / "trials.csv.gz", "rt", newline="") as stream:
            reader = csv.DictReader(stream)
            groups = groupby(reader, key=lambda row: (round(10 * float(row["lambda"])), int(row["repeat"])))
            for (tick, repeat), rows in groups:
                layout_ids = []
                for index, row in enumerate(rows):
                    if int(row["trial"]) != index + 1 or int(row["advantage_band"]) != bands[index // BLOCK_SIZE]:
                        raise ValueError("原始逐局记录中的试次或优势档顺序错误")
                    layout_ids.append(int(row["delivery_pair_layout_id"]))
                if len(layout_ids) != len(bands) * BLOCK_SIZE:
                    raise ValueError("题序长度与九个训练块不一致")
                for alpha in RATES:
                    yield tick, repeat, order, alpha, layout_ids


def location_repeat(job):
    tick, repeat, order, alpha, layout_ids = job
    room_map, problems, _ = load_bank(tick)
    costs = dict(step_cost=STEP_COST, item_cost=tick / 100)
    env = DeliveryEnv(room_map, **costs)
    # 复用 Object 实验的 agent 初始随机流；不同 α 的同一重复也由相同种子出发。
    _, seed = np.random.SeedSequence([SEED, tick, repeat]).spawn(2)
    agent = LocationAgent(room_map, seed=seed, alpha=alpha, beta=BETA, beam_width=1,
                          fixed_ties=True, **costs)
    rows = []
    for trial, layout_id in enumerate(layout_ids, 1):
        outcome = execute_trial(agent, env, problems[layout_id], learn=True)
        rows.append((alpha, tick / 10, order, repeat, trial, layout_id, *outcome))
    return rows


def ensure_sequences(workers):
    """复用已完整生成的轨迹表；失败时丢弃临时表，下次仅补跑缺失部分。"""
    if workers < 1:
        raise ValueError("进程数必须大于零")
    RESULTS.mkdir(parents=True, exist_ok=True)
    tables = [
        (FIXED_TABLE, fixed_sequences, range(11), ("lambda", "delivery_pair_layout_id", "condition"),
         11 * 78 * 3, min(workers, 11)),
        (LOCATION_TABLE, location_repeat, location_jobs(),
         ("alpha", "lambda", "order", "repeat", "trial", "delivery_pair_layout_id"),
         len(RATES) * 11 * REPEATS * BLOCK_SIZE * sum(map(len, ORDERS.values())), workers),
    ]
    for path, simulate, jobs, keys, expected, pool_size in tables:
        if path.is_file():
            continue
        with TemporaryDirectory(dir=RESULTS) as tmp, threadpool_limits(limits=1):
            temporary = Path(tmp) / path.name
            with gzip.open(temporary, "wt", newline="", compresslevel=1) as stream, \
                    ProcessPoolExecutor(max_workers=pool_size) as pool:
                writer = csv.writer(stream)
                writer.writerow((*keys, "sequence", "pattern", "n_steps", "reward"))
                n_rows = 0
                for batch in pool.map(simulate, jobs):
                    writer.writerows(batch)
                    n_rows += len(batch)
                if n_rows != expected:
                    raise ValueError(f"{path.name} 预期 {expected} 条记录，实际 {n_rows} 条")
            temporary.replace(path)
            print(f"{path.name}：{n_rows:,} 条", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=32)
    ensure_sequences(parser.parse_args().workers)

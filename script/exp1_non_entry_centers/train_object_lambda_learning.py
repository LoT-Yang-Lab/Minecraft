"""按九个优势档训练块运行 Object，汇总各 λ 下训练全程实际选择 Package 的比例。"""

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.agents import ObjectAgent
from cognitivemap.environment import DeliveryEnv
from script.exp1_non_entry_centers.build_lambda_datasets import DATASET_DIR, write_csv
from script.exp1_non_entry_centers.count_tasks import OUTPUT_DIR, ROOM_FIELDS
from script.exp1_non_entry_centers.optimal_costs import STEP_COST
from script.exp1_non_entry_centers.plot_object_lambda_learning import plot_package_rate
from script.exp1_task_selection.experiment_map import load_map
from script.world_executions.worlds import CELL_FIELDS, World, make_problem

BLOCKS = (-2, -1, 0, 1, 2, 1, 0, -1, -2)
ORDERS = {"negative_first": BLOCKS, "positive_first": tuple(-band for band in BLOCKS)}
BLOCK_SIZE = 6
REPEATS = 200
SEED = 20261130
ALPHA = 0.1
BETA = 1.0
OUTPUT = OUTPUT_DIR / "object_lambda_learning"
FIGURE = ROOT / "figures/exp1_non_entry_centers/object_lambda_learning/package_choice_by_lambda.png"


@lru_cache(maxsize=None)
def load_bank(tick):
    """读取此 λ 自己的分档，用 CSV 记录的具体取送格子还原任务。"""
    room_map = load_map()
    pools = defaultdict(lambda: defaultdict(list))
    problems = {}
    table = DATASET_DIR / f"lambda_{tick / 10:.1f}.csv"
    with table.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            layout_id = int(row["delivery_pair_layout_id"])
            if layout_id in problems or float(row["lambda"]) != tick / 10 or float(row["item_cost"]) != tick / 100:
                raise ValueError(f"{table.name} 中取送配对布局重复或成本参数不一致")
            rooms = tuple(row[key] for key in ROOM_FIELDS)
            cells = tuple(int(row[key]) for key in CELL_FIELDS)
            problems[layout_id] = make_problem(World(layout_id, rooms, cells), room_map)
            pools[int(row["advantage_band"])][row["structure_group"]].append(row)
    if set(pools) != set(BLOCKS) or len(problems) != 78:
        raise ValueError(f"{table.name} 应包含 78 道题和五个优势档")
    return room_map, problems, pools


def sample_block(groups, rng):
    """结构数不能整除 6 时，随机分配余下名额；每种结构内抽完一轮才再次抽取。"""
    names = sorted(groups)
    quota, extra = divmod(BLOCK_SIZE, len(names))
    slots = names * quota + [names[i] for i in rng.permutation(len(names))[:extra]]
    rng.shuffle(slots)
    remaining = defaultdict(list)
    for group in slots:
        if not remaining[group]:
            remaining[group] = list(rng.permutation(len(groups[group])))
        yield groups[group][remaining[group].pop()]


def paired_blocks(pools, rng, order):
    """沿用原题序生成各档题块。同档第 k 次出现在两种顺序中共用整块六题。"""
    blocks_by_band = defaultdict(list)
    for band in BLOCKS:
        blocks_by_band[band].append(list(sample_block(pools[band], rng)))
    # 新顺序里 +2 出现两次，而原顺序只有一次，因此只需额外抽第二个 +2 块。
    used = defaultdict(int)
    for band in ORDERS[order]:
        index = used[band]
        if index == len(blocks_by_band[band]):
            blocks_by_band[band].append(list(sample_block(pools[band], rng)))
        yield band, blocks_by_band[band][index]
        used[band] += 1


def run_repeat(job, *, order="negative_first", alpha=ALPHA):
    """每个 repeat 新建 Agent。reset 只重置当前任务，程序 Q 贯穿 54 局。"""
    tick, repeat = job
    room_map, problems, pools = load_bank(tick)
    task_seed, agent_seed = np.random.SeedSequence([SEED, tick, repeat]).spawn(2)
    rng = np.random.default_rng(task_seed)
    costs = dict(step_cost=STEP_COST, item_cost=tick / 100)
    env = DeliveryEnv(room_map, **costs)
    agent = ObjectAgent(room_map, seed=agent_seed, alpha=alpha, beta=BETA,
                        beam_width=1, fixed_ties=True, **costs)
    rows = []
    for block, (band, tasks) in enumerate(paired_blocks(pools, rng, order), 1):
        for within, task in enumerate(tasks, 1):
            layout_id = int(task["delivery_pair_layout_id"])
            env.reset(problems[layout_id])
            agent.reset(problems[layout_id])
            while not env.terminated:
                if len(env.history) >= 512:
                    raise RuntimeError(f"λ={tick/10}、repeat={repeat}、取送配对布局 {layout_id} 执行超时")
                _, _, _, info = env.step(agent.act(env.state))
                agent.observe(info["record"])
            learning = agent.finish_trial(learn=True)
            rows.append({
                "lambda": tick / 10, "repeat": repeat, "trial": len(rows) + 1,
                "block": block, "block_trial": within, "advantage_band": band,
                "structure_group": task["structure_group"], "delivery_pair_layout_id": layout_id,
                "advantage": task["advantage"],
                "p_package_before": agent.selection["probabilities"][0],
                "program": agent.schema, "n_steps": len(env.history),
                "reward": env.total_reward, "q_package_before": learning["q_before"][0],
                "q_batch_before": learning["q_before"][1], "q_package_after": agent.q[0],
                "q_batch_after": agent.q[1], "p_package_after": agent.program_probabilities()[0],
            })
    return rows


def summarize(tick, rates, trials):
    average = mean(rates)
    critical = student_t.ppf(0.975, len(rates) - 1)
    margin = critical * stdev(rates) / np.sqrt(len(rates))
    return {"lambda": tick / 10, "repeats": len(rates), "trials": trials,
            "package_rate": average, "ci_low": average - margin, "ci_high": average + margin}


def train_order(workers, order, output, *, alpha=ALPHA):
    jobs = [(tick, repeat) for tick in range(11) for repeat in range(1, REPEATS + 1)]
    output.mkdir(parents=True, exist_ok=True)
    repeats, summary = [], []
    with TemporaryDirectory(dir=output) as tmp, threadpool_limits(limits=1):
        temp = Path(tmp)
        with (gzip.open(temp / "trials.csv.gz", "wt", newline="", encoding="utf-8", compresslevel=1) as stream,
              ProcessPoolExecutor(max_workers=workers) as pool):
            writer = None
            simulate = partial(run_repeat, order=order, alpha=alpha)
            for (tick, repeat), rows in zip(jobs, pool.map(simulate, jobs), strict=True):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                    writer.writeheader()
                writer.writerows(rows)
                n_package = sum(row["program"] == "Package" for row in rows)
                repeats.append({"lambda": tick / 10, "repeat": repeat, "trials": len(rows),
                                "package_choices": n_package, "package_rate": n_package / len(rows),
                                "p_package_final": rows[-1]["p_package_after"]})
                if repeat == REPEATS:
                    # 每个独立 repeat 贡献一个选择率；误差条只度量这些重复的均值不确定性。
                    rates = [row["package_rate"] for row in repeats[-REPEATS:]]
                    summary.append(summarize(tick, rates, REPEATS * len(rows)))
                    print(f"{order}，λ={tick / 10:.1f}，Package 选择率 {mean(rates):.2%}", flush=True)
        write_csv(temp / "repeats.csv", repeats)
        write_csv(temp / "summary.csv", summary)
        settings = dict(seed=SEED, alpha=alpha, beta=BETA, initial_q=[0, 0], beam_width=1,
                        fixed_ties=True, step_cost=STEP_COST, item_cost="lambda * step_cost",
                        repeats=REPEATS, blocks=ORDERS[order], block_size=BLOCK_SIZE,
                        source=f"{DATASET_DIR.name}/lambda_*.csv",
                        sampling="各结构均分名额、余数随机分配，结构内抽完才重复；每块重新抽样",
                        pairing="同一 λ、repeat 的两种顺序复用同档同次题块和 Agent 初始随机种子，各自从零学习",
                        measure="每个 repeat 的实际 Package 次数 / 54，跨 repeat 均值和双侧 95% t 区间")
        (temp / "settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
        for path in temp.iterdir():
            path.replace(output / path.name)
    return repeats, summary


def train(workers):
    negative, first_summary = train_order(workers, "negative_first", OUTPUT)
    positive, second_summary = train_order(workers, "positive_first", OUTPUT / "positive_first")
    combined = [{"order": order, **row} for order, rows in
                (("negative_first", first_summary), ("positive_first", second_summary)) for row in rows]
    # 同一 repeat 两次实际选择率的均值是一个观测，保留其配对关系来计算均值曲线的区间。
    paired = defaultdict(list)
    for first, second in zip(negative, positive, strict=True):
        if (first["lambda"], first["repeat"]) != (second["lambda"], second["repeat"]):
            raise ValueError("两种训练顺序的 repeat 配对不一致")
        paired[first["lambda"]].append((first["package_rate"] + second["package_rate"]) / 2)
    for tick in range(11):
        n_trials = 2 * REPEATS * len(BLOCKS) * BLOCK_SIZE
        combined.append({"order": "mean", **summarize(tick, paired[tick / 10], n_trials)})
    write_csv(OUTPUT / "order_summary.csv", combined)
    plot_package_rate(OUTPUT / "order_summary.csv", FIGURE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=32)
    train(parser.parse_args().workers)

"""在指定搜索宽度下，逐题核验区域归属回报及固定 Package／Batch 的执行成本。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from cognitivemap.agents import LocationAgent
from cognitivemap.environment import DeliveryEnv
from script.organization_experiment.audit import ExecutionAuditor
from script.organization_experiment.common import load_world, make_problem, parse_beam_width
from script.organization_experiment.train import SHARED_PARAMS

DATA = ROOT / "data/spatial_experiment"
SCENARIOS = {
    "neutral": (0, 0, 0), "R1_bias": (1, 0, 0), "R2_bias": (0, 1, 0), "R3_bias": (0, 0, 1),
}
REGIONS = LocationAgent.PROGRAMS


def regional_returns(agent, env, problem, q, rng):
    """固定 Q 完整逐格执行一题，以当前区域程序的调用区间归属回报。"""
    env.reset(problem)
    agent.reset(problem)
    agent.q[:] = q
    agent.rng = rng
    while not env.terminated:
        action = agent.act(env.state)
        _, _, _, info = env.step(action)
        agent.observe(info["record"])

    settlement = agent.finish_trial(learn=False)
    returns = [settlement["returns"][region] for region in REGIONS]
    # 每区两个交互点，完整配送共六个。跨区导航以及重访的步骤都必须恰好记账一次。
    if not (np.array_equal(agent.q, q)
            and math.isclose(sum(returns), env.total_reward, abs_tol=1e-9)
            and math.isclose(env.total_reward, 6 - env.total_cost, abs_tol=1e-9)):
        raise ValueError(f"{problem.name} 的冻结 Q 或反馈归属与环境不符")
    return returns


def audit_partition(tasks, *, repeats, seed, beam_width=1):
    """一批题只加载一次地图和 SR 缓存。抽样种子只依赖题号、Q 条件和重复编号。"""
    location_rows, object_rows = [], []
    with threadpool_limits(limits=1, user_api="blas"):
        room_map, start = load_world()
        env = DeliveryEnv(room_map, step_cost=SHARED_PARAMS["step_cost"], item_cost=SHARED_PARAMS["item_cost"])
        agent = LocationAgent(room_map, beta=1, beam_width=beam_width, **SHARED_PARAMS)
        auditor = ExecutionAuditor(room_map, start, env.step_cost, env.item_cost, beam_width=beam_width)
        for task in tasks.itertuples(index=False):
            problem = make_problem(task, start)
            key = dict(task_id=task.task_id, layout_id=task.layout_id, outcome=task.outcome,
                       template=task.template, template_region=task.template_region)
            # 对两个固定程序的并列目标、导航方向积分，得到该题精确执行成本期望。
            costs = {}
            for program in ("Package", "Batch"):
                mean, sd, _, _ = auditor.evaluate_problem(problem, program)
                costs[f"cost_{program.lower()}"] = mean
                costs[f"sd_cost_{program.lower()}"] = sd
            object_rows.append({**key, **costs})

            # 同一题分别使用无偏和偏向各区的冻结 Q。真实执行从 L0 开始，重复到三件均送达。
            for index, (scenario, q) in enumerate(SCENARIOS.items()):
                values = np.empty((repeats, len(REGIONS)))
                for repeat in range(repeats):
                    rng = np.random.default_rng([seed, task.task_id, index, repeat])
                    values[repeat] = regional_returns(agent, env, problem, q, rng)
                means = values.mean(axis=0)
                sds = values.std(axis=0, ddof=1)
                # 回报来自同一局的三个调用汇总，作差时保留协方差。差值的标准误可用于
                # 区分固定题单上的蒙特卡洛误差与不同任务之间的布局差异。
                paired = values[:, [REGIONS.index(task.outcome)]] - values
                paired_sds = paired.std(axis=0, ddof=1)
                for j, region in enumerate(REGIONS):
                    location_rows.append(dict(**key, scenario=scenario, region=region, repeats=repeats,
                                              mean_return=means[j], sd_return=sds[j],
                                              se_return=sds[j] / math.sqrt(repeats),
                                              sd_target_minus_region=paired_sds[j],
                                              se_target_minus_region=paired_sds[j] / math.sqrt(repeats)))
    return location_rows, object_rows


def run_audit(input_path, output_dir=None, repeats=100, seed=2026112605, workers=24, beam_width=1):
    if repeats < 2 or workers < 1 or seed < 0:
        raise ValueError("冻结执行至少需两次重复，进程数须为正数，种子须非负")
    tasks = pd.read_csv(input_path)
    if tasks.empty or tasks.task_id.duplicated().any() or not tasks.outcome.isin(REGIONS).all():
        raise ValueError("题库应包含不重复的具体任务且每行具有一个有利区域标签")
    workers = min(workers, len(tasks))
    partitions = [tasks.iloc[rows] for rows in np.array_split(np.arange(len(tasks)), workers)]
    evaluate = partial(audit_partition, repeats=repeats, seed=seed, beam_width=beam_width)
    if workers == 1:
        results = [evaluate(partitions[0])]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(evaluate, partitions))

    location = pd.DataFrame([row for batch, _ in results for row in batch])
    objects = pd.DataFrame([row for _, batch in results for row in batch])
    manifest = dict(task_file=str(input_path), task_sha256=hashlib.sha256(Path(input_path).read_bytes()).hexdigest(),
                    n_tasks=len(tasks), repeats=repeats, seed=seed, beam_width=beam_width, beta=1, **SHARED_PARAMS,
                    q_states=SCENARIOS, region_order=REGIONS,
                    location_method="每题每个冻结偏好独立完整执行，按区域程序调用区间加总净回报",
                    object_method="固定程序，积分并列首片段与导航随机性，计算单局成本的精确均值及标准差")
    if output_dir is None:
        output_dir = DATA / "experiment"
        if beam_width is None:
            output_dir = output_dir / "unlimited"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir) as tmp:
        tmp = Path(tmp)
        location.to_csv(tmp / "audit_location.csv", index=False)
        objects.to_csv(tmp / "audit_object.csv", index=False)
        (tmp / "audit_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
        for path in tmp.iterdir():
            path.replace(output_dir / path.name)
    return location, objects


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA / "advantage_6/selected_30_per_region.csv")
    parser.add_argument("--beam-width", type=parse_beam_width, default=1, metavar="{1,unlimited}")
    parser.add_argument("--output-dir", type=Path, help="默认按搜索宽度分别保存")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026112605)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    location, objects = run_audit(args.input, args.output_dir, args.repeats, args.seed, args.workers,
                                  beam_width=args.beam_width)
    print(location.pivot_table(index=["scenario", "outcome"], columns="region", values="mean_return").round(4))
    print(objects.groupby("outcome")[["cost_package", "cost_batch"]].mean().round(4))

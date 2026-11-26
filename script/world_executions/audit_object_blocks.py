"""在实际抽取的 Object 训练题上，核验六种固定优先级的区域归属回报。"""

import argparse
from itertools import combinations, permutations
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from scipy.stats import t

DATA = Path(__file__).resolve().parents[2] / "data/world_executions"
REGIONS = ("R1", "R2", "R3")
PRIORITIES = tuple("".join(order) for order in permutations("123"))


def audit_blocks(schedule_path, database, output_path):
    """先在 repeat 内求 block 均值，再对独立 repeat 的配对统计量给出逐项 95% t 区间。"""
    schedule = pd.read_csv(schedule_path, usecols=["repeat", "trial", "block", "world_id"])
    if schedule.empty or schedule.isna().any().any() or schedule.duplicated(["repeat", "trial"]).any():
        raise ValueError("排程须包含唯一且完整的 repeat、trial 键")
    sizes = schedule.groupby(["repeat", "block"]).size().unstack()
    if set(sizes.columns) != {"Package", "Batch"} or sizes.isna().any().any() or not sizes.eq(sizes.iloc[0, 0]).all().all():
        raise ValueError("各 repeat 均应有 Package、Batch 两个等长 block")

    # 只查实际抽中的世界；同一题在不同 repeat 出现的次数，按真实排程计入统计。
    returns = []
    with sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True) as db:
        for world_id in schedule.world_id.unique():
            rows = db.execute("""
                SELECT condition, completed, total_reward, json_extract(trace, '$.region_returns.R1'),
                       json_extract(trace, '$.region_returns.R2'), json_extract(trace, '$.region_returns.R3')
                FROM executions JOIN trajectories USING (world_id, condition)
                WHERE world_id=? AND condition IN ('123','132','213','231','312','321')
            """, (int(world_id),)).fetchall()
            if {row[0] for row in rows} != set(PRIORITIES):
                raise ValueError(f"布局 {world_id} 缺少区域优先级记录")
            for priority, completed, total, *regional in rows:
                if not completed or any(v is None for v in regional) or not np.isclose(sum(regional), total):
                    raise ValueError(f"布局 {world_id} 的优先级 {priority} 记录不完整或归属回报和不符")
                returns.append((world_id, priority, *regional))

    rewards = pd.DataFrame(returns, columns=["world_id", "priority", *REGIONS])
    joined = schedule.merge(rewards, on="world_id")
    estimates = joined.groupby(["priority", "repeat", "block"])[list(REGIONS)].mean()
    # 区内对照和跨 block 对照都先成对作差，以保留同一重复内各测量的相关性。
    for a, b in combinations(REGIONS, 2):
        estimates[f"{a}-{b}"] = estimates[a] - estimates[b]
    n = len(sizes)
    cutoff = t.ppf(0.975, n - 1) if n > 1 else np.nan
    summaries = []
    for priority, group in estimates.groupby(level="priority"):
        paired = group.droplevel("priority").unstack("block")
        for measure in estimates.columns:
            package = paired[measure]["Package"]
            batch = paired[measure]["Batch"]
            result = {"priority": priority, "measure": measure, "n_repeats": n}
            for name, values in (("package", package), ("batch", batch), ("batch_minus_package", batch - package)):
                mean = values.mean()
                half_width = values.sem() * cutoff
                result.update({f"{name}_mean": mean, f"{name}_low95": mean - half_width,
                               f"{name}_high95": mean + half_width})
            summaries.append(result)

    audit = pd.DataFrame(summaries)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(output_path, index=False, float_format="%.8f")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", type=Path, default=DATA / "object_learning/schedule.csv")
    parser.add_argument("--database", type=Path, default=DATA / "runs.sqlite3")
    parser.add_argument("--output", type=Path, default=DATA / "object_learning/regional_reward_audit.csv")
    args = parser.parse_args()
    result = audit_blocks(args.schedule, args.database, args.output)
    print(f"已生成 {len(result)} 项区域回报核验统计，输出 {args.output}")

"""按实际 R1、R2 排程，对照同一固定取送程序在两个训练块中的整局收益分布。"""

import argparse
from pathlib import Path
import sqlite3
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from script.world_executions.audit_object_blocks import read_summary


def read_object_returns(world_ids, database):
    if Path(database).suffix == ".gz":
        records = read_summary(database, world_ids, ["Package", "Batch"])
        return records.rename(columns={"condition": "program", "total_reward": "reward"})[
            ["world_id", "program", "reward"]
        ]
    with sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True) as db:
        records = []
        for world_id in world_ids:
            values = db.execute(
                """SELECT condition, total_reward FROM executions WHERE world_id = ?
                   AND condition IN ('Package', 'Batch') AND completed = 1""", (int(world_id),)
            ).fetchall()
            if len(values) != 2:
                raise ValueError(f"题目 {world_id} 缺少已完成的固定程序记录")
            records.extend((world_id, program, round(reward, 10)) for program, reward in values)
    return pd.DataFrame(records, columns=["world_id", "program", "reward"])


def audit(schedule_path, database):
    schedule = pd.read_csv(schedule_path, usecols=["repeat", "trial", "block", "world_id"])
    if set(schedule.block) != {"R1", "R2"} or schedule.duplicated(["repeat", "trial"]).any():
        raise ValueError("请提供含 R1、R2 两块、每局一行的训练排程")

    # 同一题可能被抽到多次。固定程序的收益查一次，统计时按实际抽样频数加权。
    counts = schedule.groupby(["block", "world_id"]).size().rename("draws").reset_index()
    fixed_returns = read_object_returns(counts.world_id.unique(), database)
    rows = counts.merge(fixed_returns, on="world_id")

    # 一行是同一训练块、同一固定程序得到某一净回报的概率质量。
    dist = rows.groupby(["block", "program", "reward"]).draws.sum().reset_index()
    dist["proportion"] = dist.draws / dist.groupby(["block", "program"]).draws.transform("sum")
    return dist


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.schedule, args.database)
    result.to_csv(args.schedule.with_name("object_reward_audit.csv"), index=False)

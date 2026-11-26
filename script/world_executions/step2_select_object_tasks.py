"""从九条件静态执行记录中筛选 Object 可辨识且程序收益严格占优的全部布局。"""

import argparse
import csv
from decimal import Decimal
from itertools import groupby
import json
from math import isclose
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from script.organization_experiment.common import pattern
from script.world_executions.conditions import CONDITIONS, PRIORITIES
from script.world_executions.worlds import CELL_FIELDS

DATA = ROOT / "data/world_executions"
PROGRAMS = ("Basic", "Package", "Batch")
ROOMS = ("p_a", "p_b", "p_c", "d_a", "d_b", "d_c")
FIELDS = ("world_id", *ROOMS, *CELL_FIELDS, "reward_basic", "reward_package", "reward_batch",
          "advantage_over_basic", "advantage_over_other_program", "advantage")


def select_tasks(database, output, threshold=Decimal("0")):
    """先逐布局检查九条轨迹，再比较同一布局上的整局净收益。"""
    threshold = Decimal(str(threshold))
    if not threshold.is_finite() or threshold < 0:
        raise ValueError("阈值须为有限的非负数")
    selected = {"Package": [], "Batch": []}
    complete = identifiable = 0
    with sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        params = json.loads(db.execute("SELECT value FROM metadata WHERE key='agent_parameters'").fetchone()[0],
                            parse_float=Decimal)
        world_rows = db.execute("SELECT * FROM worlds")
        has_cells = CELL_FIELDS[0] in {column[0] for column in world_rows.description}
        worlds = {row["world_id"]: dict(row) for row in world_rows}
        # 从真实轨迹读取成功取送事件。只有负载计费时才需要读取每个动作之前的背包进度。
        runs = db.execute("""
            SELECT world_id, condition, completed, n_steps, total_reward,
                   json_extract(trace, '$.interactions') AS events,
                   CASE WHEN ? THEN json_extract(trace, '$.states') END AS states
            FROM executions JOIN trajectories USING (world_id, condition)
            ORDER BY world_id, condition
        """, (bool(params["item_cost"]),))
        for world_id, group in groupby(runs, key=lambda row: row["world_id"]):
            rows = {row["condition"]: row for row in group}
            if rows.keys() != set(CONDITIONS) or not all(row["completed"] for row in rows.values()):
                continue
            complete += 1
            patterns = {}
            for condition, row in rows.items():
                events = json.loads(row["events"])
                patterns[condition] = pattern((e["action"], e["item"]) for e in events)
            if patterns["Package"] != "Package" or patterns["Batch"] != "Batch":
                raise ValueError(f"布局 {world_id} 的固定 Object 程序与记录的取送顺序不符")
            if any(patterns[g] != "Mixed" for g in ("Basic", *PRIORITIES)):
                continue
            identifiable += 1

            # 从实际步数和负载精确恢复净收益，再核对原始回报。严格比较时等收益的
            # 路线不能因逐步浮点累加的末位差异被误选。
            rewards = {}
            for g in PROGRAMS:
                row = rows[g]
                reward = 6 - params["step_cost"] * row["n_steps"]
                if params["item_cost"]:
                    states = json.loads(row["states"])
                    carried_steps = sum(state[1:].count(1) for state in states[:-1])
                    reward -= params["item_cost"] * carried_steps
                if not isclose(float(reward), row["total_reward"], rel_tol=0, abs_tol=1e-9):
                    raise ValueError(f"布局 {world_id} 条件 {g} 的步数、成本与记录收益不符")
                rewards[g] = reward
            for target, other in (("Package", "Batch"), ("Batch", "Package")):
                over_basic = rewards[target] - rewards["Basic"]
                over_other = rewards[target] - rewards[other]
                advantage = min(over_basic, over_other)
                if advantage > threshold:
                    selected[target].append({
                        **worlds[world_id],
                        "reward_basic": rewards["Basic"],
                        "reward_package": rewards["Package"],
                        "reward_batch": rewards["Batch"],
                        "advantage_over_basic": over_basic,
                        "advantage_over_other_program": over_other,
                        "advantage": advantage,
                    })

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for target, rows in selected.items():
        path = output / f"{target.lower()}_tasks.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[f for f in FIELDS if has_cells or f not in CELL_FIELDS])
            writer.writeheader()
            writer.writerows(rows)
    counts = {target: len(rows) for target, rows in selected.items()}
    print(f"全部布局 {len(worlds):,}，九条件均完成 {complete:,}，通过行为筛选 {identifiable:,}。")
    print(f"收益优势严格大于 {threshold}：Package {counts['Package']:,}，Batch {counts['Batch']:,}。")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATA / "runs.sqlite3")
    parser.add_argument("--threshold", type=Decimal, default=Decimal("0"), help="相对最强竞争者的收益优势须严格大于此值")
    parser.add_argument("--output-dir", type=Path, default=DATA / "object_tasks")
    args = parser.parse_args()
    select_tasks(args.database, args.output_dir, args.threshold)

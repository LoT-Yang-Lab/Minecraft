"""从九条件静态轨迹筛选区域组织可辨识、目标区收益严格占优的 R1 和 R2 布局。"""

import argparse
import csv
from collections import Counter
from decimal import Decimal
from itertools import groupby, pairwise
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from script.world_executions.conditions import CONDITIONS, PRIORITIES
from script.world_executions.worlds import CELL_FIELDS

DATA = ROOT / "data/world_executions"
ITEMS = ("a", "b", "c")
ROOM_FIELDS = ("p_a", "p_b", "p_c", "d_a", "d_b", "d_c")
FIELDS = ("world_id", *ROOM_FIELDS, *CELL_FIELDS, "target_region", "target_configuration",
          "min_region_advantage", "reward_basic", "best_target_first_priorities",
          "best_target_first_reward", "target_first_advantage")


def premature_switches(events, pickups, destinations):
    """按相邻的真实交互计数。刚完成取件所解锁的送件也算当前可做的工作。"""
    remaining = set(ITEMS)
    carried = set()
    count = 0
    for event, following in pairwise(events):
        item = event["item"]
        if event["action"] == "PICKUP":
            remaining.remove(item)
            carried.add(item)
        else:
            carried.remove(item)
        region = event["region"]
        if following["region"] == region:
            continue
        if any(pickups[i] == region for i in remaining) or any(destinations[i] == region for i in carried):
            count += 1
    return count


def select_tasks(database, output):
    selected = {"R1": [], "R2": []}
    counts = Counter()
    with sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        metadata = {r["key"]: json.loads(r["value"], parse_float=Decimal) for r in db.execute("SELECT * FROM metadata")}
        regions = {room: zone for zone, rooms in metadata["map"]["regions"].items() for room in rooms}
        params = metadata["agent_parameters"]
        # 单步奖励由整数交互奖励和两个成本系数组成。按成本的小数位数还原记录值，
        # 使重复累加产生的 1e-15 级尾差不会让收益相同的布局通过严格门槛。
        precision = min(0, *(Decimal(params[k]).as_tuple().exponent for k in ("step_cost", "item_cost")))
        unit = Decimal(1).scaleb(precision)
        world_rows = db.execute("SELECT * FROM worlds")
        has_cells = CELL_FIELDS[0] in {column[0] for column in world_rows.description}
        worlds = {r["world_id"]: dict(r) for r in world_rows}
        runs = db.execute("""
            SELECT world_id, condition, completed, total_reward,
                   json_extract(trace, '$.interactions') AS events,
                   json_extract(trace, '$.region_returns') AS region_returns
            FROM executions JOIN trajectories USING (world_id, condition)
            ORDER BY world_id, condition
        """)
        for world_id, group in groupby(runs, key=lambda r: r["world_id"]):
            rows = {r["condition"]: r for r in group}
            if rows.keys() != set(CONDITIONS) or not all(r["completed"] for r in rows.values()):
                continue
            counts["complete"] += 1
            world = worlds[world_id]
            pickups = {i: regions[world[f"p_{i}"]] for i in ITEMS}
            destinations = {i: regions[world[f"d_{i}"]] for i in ITEMS}
            switches = {g: premature_switches(json.loads(r["events"]), pickups, destinations) for g, r in rows.items()}
            if any(switches[p] for p in PRIORITIES) or any(switches[g] == 0 for g in ("Basic", "Package", "Batch")):
                continue
            counts["behavior"] += 1

            total = {g: Decimal(str(r["total_reward"])).quantize(unit) for g, r in rows.items()}
            if max(total[p] for p in PRIORITIES) <= total["Basic"]:
                continue
            counts["above_basic"] += 1
            regional = {}
            for p in PRIORITIES:
                raw = json.loads(rows[p]["region_returns"], parse_float=Decimal)
                regional[p] = {zone: Decimal(value).quantize(unit) for zone, value in raw.items()}
                if sum(regional[p].values()) != total[p]:
                    raise ValueError(f"布局 {world_id} 优先级 {p} 的三区回报之和与整局收益不符")

            for target in selected:
                pick = {i for i in ITEMS if pickups[i] == target}
                drop = {i for i in ITEMS if destinations[i] == target}
                if len(pick) == 2:
                    configuration = "two_pickups"
                elif len(pick) == 1 and pick == drop:
                    configuration = "matched_pair"
                else:
                    continue
                # 在每局之内比较目标区与回报最高的其他区，再取六局中最小的差。
                margin = min(v[target] - max(x for zone, x in v.items() if zone != target)
                             for v in regional.values())
                if margin <= 0:
                    continue
                counts[target, "before_target_first"] += 1

                # 以上两种配置在开局都有合法取件；目标区排首位就会实际先去该区。
                first = [p for p in PRIORITIES if f"R{p[0]}" == target]
                best = max(total[p] for p in first)
                if best <= total["Basic"]:
                    continue
                selected[target].append(dict(
                    **world, target_region=target, target_configuration=configuration,
                    min_region_advantage=margin, reward_basic=total["Basic"],
                    best_target_first_priorities="|".join(p for p in first if total[p] == best),
                    best_target_first_reward=best, target_first_advantage=best - total["Basic"],
                ))

    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    print(f"九条件均完成 {counts['complete']:,}，行为可辨识 {counts['behavior']:,}，"
          f"至少一种优先级整局胜过 Basic {counts['above_basic']:,}。")
    for target, records in selected.items():
        path = output / f"{target.lower()}_tasks.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[f for f in FIELDS if has_cells or f not in CELL_FIELDS])
            writer.writeheader()
            writer.writerows(records)
        print(f"{target} 开局配置和六种区域回报均达标 {counts[target, 'before_target_first']}，"
              f"再要求目标区优先胜过 Basic 后保留 {len(records)}。")
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATA / "runs.sqlite3")
    parser.add_argument("--output-dir", type=Path, default=DATA / "region_tasks")
    args = parser.parse_args()
    select_tasks(args.database, args.output_dir)

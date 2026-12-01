"""给入口留空、Basic 走出 Mixed 的取送配对布局按 λ 和成本差五等分建立题库。"""

import csv
import random
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from script.exp1_entry_allowed_centers.screen_basic_mixed import BASIC_TABLE, execute_tasks
from script.exp1_non_entry_centers.count_tasks import OUTPUT_DIR, ROOM_FIELDS
from script.exp1_non_entry_centers.optimal_costs import STEP_COST, build_data
from script.task_screening.step1_generate_tasks import NAMES
from script.world_executions.worlds import CELL_FIELDS

SEED = 0
PLACEMENT_FIELDS = ("delivery_pair_layout_id", "structure_group", "layout_type", *ROOM_FIELDS, *CELL_FIELDS)
DATASET_DIR = OUTPUT_DIR / "basic_mixed_lambda_bands"


def select_tasks():
    """每个入选布局有六种整对换号。用原 Basic 复核后，在合格成员中等概率抽一题。"""
    task_table = OUTPUT_DIR / "tasks.csv"
    with task_table.open(encoding="utf-8", newline="") as stream:
        by_placement = {tuple(row[field] for field in ROOM_FIELDS): row for row in csv.DictReader(stream)}
    with (OUTPUT_DIR / BASIC_TABLE).open(encoding="utf-8", newline="") as stream:
        kept_ids = {int(row["delivery_pair_layout_id"]) for row in csv.DictReader(stream)
                    if row["basic_pattern"] == "Mixed"}

    # 求最大成本必须保留全部取送序列。整对换号只改变顺序中的字母，成本集合相同。
    layouts = build_data(task_table, by_pair_layout=True, keep_all_sequences=True)["tasks"]
    kept = [layout for layout in layouts if layout["delivery_pair_layout_id"] in kept_ids]
    if not kept or len(kept) != len(kept_ids):
        raise ValueError("Basic 筛选表中的 Mixed 布局与任务表不一致")
    trials = []
    for layout in kept:
        for rooms in layout["placements"]:
            trials.append((layout["delivery_pair_layout_id"], layout["g"], rooms))
    eligible = defaultdict(list)
    for record in execute_tasks(trials):
        if record["basic_pattern"] == "Mixed":
            eligible[record["delivery_pair_layout_id"]].append(record)

    rng = random.Random(SEED)
    selected = []
    for layout in kept:
        layout_id = layout["delivery_pair_layout_id"]
        members = eligible[layout_id]
        if not members:
            raise ValueError(f"取送配对布局 {layout_id} 的六道题均未复现 Mixed")
        record = rng.choice(members)
        source = by_placement[tuple(record[field] for field in ROOM_FIELDS)]
        task = {field: source[field] for field in PLACEMENT_FIELDS}
        task["basic_sequence"] = record["basic_sequence"]
        selected.append((task, layout["modes"]))
    return selected


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def lowest_cost_patterns(names, costs):
    """按统一类别顺序列出所有达到最低整数成本的模式，包含并列。"""
    minimum = min(costs)
    return "|".join(name for name, cost in zip(names, costs, strict=True) if cost == minimum)


def main():
    selected = select_tasks()
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    # λ=t/10 时，成本 = (10×动作数 + t×负载步数) × step_cost/10。
    # 比较和分档全程用整数，避免恰落分界线的布局被浮点误差分到相邻档。
    unit = Decimal(str(STEP_COST)) / 10
    for t in range(11):
        lam = f"{t / 10:.1f}"
        costs = []
        for task, modes in selected:
            package, batch, mixed = [
                [10 * steps + t * load for steps, load, _ in paths] for paths in modes
            ]
            vp, vb, vm = min(package), min(batch), min(mixed)
            max_package_batch = max(max(package), max(batch))
            costs.append((task, vp, vb, vm, max_package_batch))
        gaps = [vb - vp for _, vp, vb, _, _ in costs]
        low, high = min(gaps), max(gaps)
        span = high - low
        rows = []
        counts = Counter()
        for task, vp, vb, vm, max_package_batch in costs:
            gap = vb - vp
            # 四个内边界上的任务进入较高档，最大值仍归入 +2 档。
            band = min(4, 5 * (gap - low) // span) - 2 if span else 0
            rows.append({**task, "lambda": lam, "item_cost": t * unit,
                         "vp": vp * unit, "vb": vb * unit, "advantage": gap * unit,
                         "advantage_band": band,
                         "best_of_package_batch": lowest_cost_patterns(NAMES[:2], (vp, vb)),
                         "best_of_package_batch_mixed": lowest_cost_patterns(NAMES, (vp, vb, vm)),
                         "max_package_batch_cost": max_package_batch * unit})
            counts[band] += 1
        write_csv(DATASET_DIR / f"lambda_{lam}.csv", rows)
        summary.append({"lambda": lam, "min_advantage": low * unit,
                        **{f"cut_{i}": (5 * low + i * span) * unit / 5 for i in range(1, 5)},
                        "max_advantage": high * unit,
                        **{f"n_{band}": counts[band] for band in range(-2, 3)}})
    write_csv(DATASET_DIR / "band_summary.csv", summary)
    print(f"已生成 11 份数据，每份 {len(selected)} 个布局：{DATASET_DIR}")


if __name__ == "__main__":
    main()

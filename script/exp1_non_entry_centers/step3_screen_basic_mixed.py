"""对入口房间留空的 2–2–2 配对布局执行 Basic，筛选实际序列为 Mixed 的布局。"""

import argparse
import csv
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.agents import BasicAgent
from cognitivemap.environment import DeliveryEnv
from script.exp1_non_entry_centers.step1_count_tasks import OUTPUT_DIR, ROOM_FIELDS, generate_task_set
from script.exp1_non_entry_centers.execution import execute_trial
from script.exp1_non_entry_centers.step2_optimal_costs import STEP_COST, build_data, save_cost_figure
from script.exp1_non_entry_centers.worlds import World, load_map, make_problem

ITEM_COST = 0.0
BEAM_WIDTH = 1
BASIC_TABLE = "basic_pair_layouts_item_cost_0.csv"
FIGURE = ROOT / "figures/exp1_non_entry_centers/optimal_costs_basic_mixed.html"


def execute_tasks(tasks):
    """每批复用空间模型，每道题独立执行六次取送交互。"""
    room_map = load_map()
    env = DeliveryEnv(room_map, step_cost=STEP_COST, item_cost=ITEM_COST)
    agent = BasicAgent(room_map, step_cost=STEP_COST, item_cost=ITEM_COST,
                       beam_width=BEAM_WIDTH, fixed_ties=True)
    records = []
    for layout_id, group, rooms in tasks:
        world = World(layout_id, tuple(rooms))
        sequence, category, n_steps, _ = execute_trial(agent, env, make_problem(world, room_map), learn=False)
        records.append(dict(delivery_pair_layout_id=layout_id, **dict(zip(ROOM_FIELDS, rooms, strict=True)),
                            structure_group=group, basic_sequence=sequence, basic_pattern=category,
                            n_steps=n_steps, total_cost=round(env.total_cost, 1), step_cost=STEP_COST,
                            item_cost=ITEM_COST, beam_width=BEAM_WIDTH, fixed_ties=True))
    return records


def execute_layouts(layouts):
    """每个配对布局执行六个取送房间按字典序最靠前的具体任务。"""
    return execute_tasks((layout["delivery_pair_layout_id"], layout["g"], layout["rooms"])
                         for layout in layouts)


def screen(workers):
    if workers < 1:
        raise ValueError("进程数须为正数")
    source = OUTPUT_DIR / "tasks.csv"
    has_pair_layouts = False
    if source.is_file():
        with source.open(encoding="utf-8", newline="") as stream:
            has_pair_layouts = "delivery_pair_layout_id" in next(csv.reader(stream), [])
    if not has_pair_layouts:
        generate_task_set(OUTPUT_DIR)
    data = build_data(source, by_pair_layout=True)
    layouts = data["tasks"]
    chunks = [layouts[i:i + 96] for i in range(0, len(layouts), 96)]
    with threadpool_limits(limits=1), Pool(min(workers, len(chunks))) as pool:
        records = [record for batch in pool.imap(execute_layouts, chunks) for record in batch]

    table = OUTPUT_DIR / BASIC_TABLE
    with TemporaryDirectory(dir=OUTPUT_DIR) as directory:
        temp = Path(directory) / table.name
        with temp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        temp.replace(table)
    kept = []
    for layout, record in zip(layouts, records, strict=True):
        if record["basic_pattern"] == "Mixed":
            layout["basic"] = {"sequence": record["basic_sequence"], "nSteps": record["n_steps"]}
            kept.append(layout)
    data["tasks"] = kept
    data["basicScreen"] = {"total": len(layouts), "beamWidth": BEAM_WIDTH,
                           "stepCost": STEP_COST, "itemCost": ITEM_COST}
    data["showAdvantageBands"] = True
    save_cost_figure(data, FIGURE, "入口房间留空")
    print(table)
    print(dict(Counter(record["basic_pattern"] for record in records)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12, help="并行执行进程数")
    screen(parser.parse_args().workers)

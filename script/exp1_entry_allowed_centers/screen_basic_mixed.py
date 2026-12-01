"""2–2–2 中心格任务：每个取送配对布局用 Basic 执行一次，只画实际序列为 Mixed 的布局。"""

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
from script.exp1_non_entry_centers.count_tasks import ROOM_FIELDS, generate_task_set
from script.exp1_non_entry_centers.optimal_costs import STEP_COST, build_data, save_cost_figure
from script.exp1_task_selection.experiment_map import load_map
from script.organization_experiment.common import pattern
from script.world_executions.recording import record_trial
from script.world_executions.worlds import World, make_problem


ITEM_COST = 0.0
BEAM_WIDTH = 1
BASIC_TABLE = "basic_pair_layouts_item_cost_0.csv"


def execute_tasks(tasks):
    """每批复用空间模型；逐题重置环境，从真实的六次取送交互判定序列类别。"""
    room_map = load_map()
    env = DeliveryEnv(room_map, step_cost=STEP_COST, item_cost=ITEM_COST)
    agent = BasicAgent(room_map, step_cost=STEP_COST, item_cost=ITEM_COST,
                       beam_width=BEAM_WIDTH, fixed_ties=True)
    records = []
    for layout_id, group, rooms in tasks:
        world = World(layout_id, tuple(rooms))  # 六个有序取送房间指定本次实际执行的换号版本
        trial = record_trial(env, agent, make_problem(world, room_map), world_id=layout_id,
                             condition="Basic", max_steps=512)
        if not trial["completed"]:
            raise RuntimeError(f"取送配对布局 {layout_id} 未完成，端点房间为 {rooms}")
        events = [(event["action"], event["item"]) for event in trial["interactions"]]
        category = pattern(events)
        sequence = "".join(item.upper() if action == "PICKUP" else item.lower() for action, item in events)
        records.append(dict(delivery_pair_layout_id=layout_id, **dict(zip(ROOM_FIELDS, rooms, strict=True)),
                            structure_group=group,
                            basic_sequence=sequence, basic_pattern=category, n_steps=trial["n_steps"],
                            total_cost=round(trial["total_cost"], 1), step_cost=STEP_COST,
                            item_cost=ITEM_COST, beam_width=BEAM_WIDTH, fixed_ties=True))
    return records


def execute_layouts(layouts):
    """每个配对布局执行六个取送房间按字典序最靠前的具体任务。"""
    return execute_tasks((layout["delivery_pair_layout_id"], layout["g"], layout["rooms"])
                         for layout in layouts)


def screen(workers, *, allow_entry=True):
    if workers < 1:
        raise ValueError("进程数须为正数")
    condition = "exp1_entry_allowed_centers" if allow_entry else "exp1_non_entry_centers"
    placement = "入口房间可放置" if allow_entry else "入口房间留空"
    data_dir = ROOT / "data" / condition
    figure = ROOT / "figures" / condition / "optimal_costs_basic_mixed.html"
    source = data_dir / "tasks.csv"
    has_pair_layouts = False
    if source.is_file():
        with source.open(encoding="utf-8", newline="") as stream:
            has_pair_layouts = "delivery_pair_layout_id" in next(csv.reader(stream), [])
    if not has_pair_layouts:
        generate_task_set(data_dir, allow_entry=allow_entry)
    data = build_data(source, by_pair_layout=True)
    layouts = data["tasks"]
    chunks = [layouts[i:i + 96] for i in range(0, len(layouts), 96)]
    with threadpool_limits(limits=1), Pool(min(workers, len(chunks))) as pool:
        records = [record for batch in pool.imap(execute_layouts, chunks) for record in batch]

    # 记录全部试次。绘图子集只在此处确定一次，后续 λ 的每一档共享该子集。
    table = data_dir / BASIC_TABLE
    with TemporaryDirectory(dir=data_dir) as directory:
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
    data["showAdvantageBands"] = not allow_entry
    save_cost_figure(data, figure, placement)
    print(table)
    print(dict(Counter(record["basic_pattern"] for record in records)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12, help="并行执行进程数")
    parser.add_argument("--exclude-entry", action="store_true", help="使用三个入口房间均留空的题库")
    args = parser.parse_args()
    screen(args.workers, allow_entry=not args.exclude_entry)

"""步骤3：生成 Basic 专用随机任务，保存批量执行所用的全部参数。

仅生成任务，不展开理论图、不执行 Agent；参数在这里统一确定。
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from cognitivemap.delivery import Domain, Problem, RoomMap


def generate_tasks(room_map, count, seed):
    """外围81格无放回放置六个对象，任务之间去重；玩家固定在L0中心。

    每件物品和每个目的地占不同格子，允许同房间不同格；不施加小三角、
    任务类别或路径优势筛选。这样得到当前任务规则下直接随机采样的任务。
    """
    rng = np.random.default_rng(seed)
    cells = np.array([cell for cell, room in room_map.cell_rooms.items() if room != "L0"])
    start = room_map.cell_ids[tuple(room_map.layout["rooms"]["L0"])]
    tasks, seen = [], set()
    while len(tasks) < count:
        positions = tuple(map(int, rng.choice(cells, 6, replace=False)))
        if positions in seen:
            continue
        seen.add(positions)
        state = {
            "player_pos": start,
            "item_positions": dict(zip(("a", "b", "c"), positions[:3])),
            "target_positions": dict(zip(("goala", "goalb", "goalc"), positions[3:])),
            "progress": {"a": 0, "b": 0, "c": 0},
        }
        tasks.append(Problem(state, name=f"task_{len(tasks) + 1:06d}"))
    return tasks


def prepare_tasks(args):
    """保存专用任务及完整批量参数；不执行其他分析阶段。"""
    layout = json.loads(args.layout.read_text(encoding="utf-8"))
    room_map, domain = RoomMap(layout), Domain()
    tasks = generate_tasks(room_map, args.tasks, args.task_seed)
    configuration = {
        "tasks": args.tasks,
        "repeats": args.repeats,
        "task_seed": args.task_seed,
        "agent_seed": args.seed,
        "step_cost": args.step_cost,
        "item_cost": args.item_cost,
        "gamma": args.gamma,
        "arrival_reward": args.arrival_reward,
        "beam_width": 1,
        "sampling": "L0中心固定；六个对象均匀选择外围六个不同格子；允许房间重复；任务去重",
        "state_scope": "每个具体任务独立建图；节点为程序返回后的完整逻辑状态",
        "projection_scope": "进度投影频率汇总任务和位置，不等同于完整状态下的决策概率",
    }
    args.data_dir.mkdir(parents=True, exist_ok=True)
    (args.data_dir / "configuration.json").write_text(
        json.dumps(
            {"configuration": configuration, "layout": layout, "matches": domain.matches}, ensure_ascii=False, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    with (args.data_dir / "tasks.jsonl").open("w", encoding="utf-8") as output:
        for task in tasks:
            output.write(json.dumps(task.to_dict(), ensure_ascii=False) + "\n")
    print(f"已生成{len(tasks)}题，每题配置{args.repeats}次执行：{args.data_dir}")
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--task-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layout", type=Path, default=ROOT / "data/maps/rooms_pddl_001/grid_layout.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/basic_cognitive_map")
    parser.add_argument("--step-cost", type=float, default=0.1)
    parser.add_argument("--item-cost", type=float, default=0.0)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--arrival-reward", type=float, default=1.0)
    args = parser.parse_args()
    prepare_tasks(args)


if __name__ == "__main__":
    main()

"""步骤3：生成 Basic 专用随机任务，保存批量执行所用的全部参数。

仅生成任务，不展开理论图、不执行 Agent；参数在这里统一确定。
输入为固定地图和抽样参数，输出为 configuration.json 与 tasks.jsonl。
后续理论展开、真实执行、日志重建均读取这份配置，避免阶段间参数不一致。
所以首次批量执行应从本步开始，完整依赖顺序为3→2→4→5→6。
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from cognitivemap.delivery.environment import Problem, RoomMap


def generate_tasks(room_map, count, seed):
    """外围81格无放回放置六个对象，任务之间去重；玩家固定在L0中心。

    每件物品和每个目的地占不同格子，允许同房间不同格；不施加小三角、
    任务类别或路径优势筛选。这样得到当前任务规则下直接随机采样的任务。

    room_map 给出地图格子与房间归属，count 为不同任务数，seed 控制位置
    抽样。返回 Problem 列表，每题初始进度均为000，目标默认为全部送达。
    位置元组按a、b、c、goala、goalb、goalc固定次序去重，保留物品身份。
    """
    rng = np.random.default_rng(seed)
    cells = np.array([cell for cell, room in room_map.cell_rooms.items() if room != "L0"])
    start = room_map.cell_ids[tuple(room_map.layout["rooms"]["L0"])]
    tasks, seen = [], set()
    while len(tasks) < count:
        # replace=False约束同一道题的六对象不重格；seen约束跨题不完全重复。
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
        # Problem保存初态副本；后续执行修改环境状态，不会改变这份任务定义。
        tasks.append(Problem(state, name=f"task_{len(tasks) + 1:06d}"))
    return tasks


def prepare_tasks(args):
    """按 args 的地图、种子和数量生成任务，写盘并返回 Problem 列表。

    data_dir 同时保存地图内容、配对和后续执行参数；repeats是每题计划
    执行次数，此步不复制任务、更不执行它们。重新运行会覆盖这两份文件，
    后续已有理论图与日志需按新配置重新生成，不能与旧结果混用。
    """
    layout = json.loads(args.layout.read_text(encoding="utf-8"))
    room_map = RoomMap(layout)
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
    # 配置保存地图本身而不只存路径，便于后续阶段复现当时使用的空间结构。
    args.data_dir.mkdir(parents=True, exist_ok=True)
    (args.data_dir / "configuration.json").write_text(
        json.dumps(
            {"configuration": configuration, "layout": layout, "matches": tasks[0].matches},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    with (args.data_dir / "tasks.jsonl").open("w", encoding="utf-8") as output:
        # JSONL一行一题；后续按同一文件顺序生成理论图与执行日志。
        for task in tasks:
            output.write(json.dumps(task.to_dict(), ensure_ascii=False) + "\n")
    print(f"已生成{len(tasks)}题，每题配置{args.repeats}次执行：{args.data_dir}")
    return tasks


def main():
    """接收批量任务与固定执行参数，准备后续各阶段共同读取的数据。"""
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

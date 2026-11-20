"""第三步：独立生成 Location 循环任务，保存地图、任务与全部执行参数。"""

import argparse
import hashlib
import json
import numpy as np

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.delivery import Domain, Problem, RoomMap


def generate_tasks(room_map, count=100, seed=20261119):
    """固定区域循环关系，独立随机改变房间和格子，不按覆盖结果筛选。

    a 在 R1 取、R2 送；b 在 R2 取、R3 送；c 在 R3 取、R1 送。
    每个区域从27格中无放回抽两格，放本区物品和上一区物品的目的地。
    玩家始终位于中央 L0 的中心格子；只排除完全重复的六对象布局。
    """
    rng = np.random.default_rng(seed)
    items, regions = ("a", "b", "c"), ("R1", "R2", "R3")
    center = tuple(room_map.layout["rooms"][room_map.layout["player_room"]])
    player = room_map.cell_ids[center]
    tasks, seen = [], set()
    while len(tasks) < count:
        state = {
            "player_pos": player,
            "item_positions": {},
            "target_positions": {},
            "progress": dict.fromkeys(items, 0),
        }
        for index, region in enumerate(regions):
            pickup, dropoff = map(int, rng.choice(room_map.region_cells[region], size=2, replace=False))
            state["item_positions"][items[index]] = pickup
            state["target_positions"][f"goal{items[(index - 1) % 3]}"] = dropoff
        signature = tuple(state["item_positions"].values()) + tuple(state["target_positions"].values())
        if signature not in seen:
            seen.add(signature)
            tasks.append(Problem(state, name=f"cycle_{len(tasks) + 1:06d}"))
    return tasks


def prepare_tasks(args):
    """只生成任务和配置，不调用理论枚举、不实际执行 Agent。"""
    layout_bytes = args.layout.read_bytes()
    layout = json.loads(layout_bytes)
    room_map, domain = RoomMap(layout), Domain()
    tasks = generate_tasks(room_map, count=args.tasks, seed=args.task_seed)
    task_bytes = "".join(
        json.dumps(problem.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n" for problem in tasks
    ).encode("utf-8")
    configuration = {
        "agent": "Location-oriented",
        "tasks": len(tasks),
        "repeats": args.repeats,
        "layout_source": str(args.layout.resolve()),
        "layout_sha256": hashlib.sha256(layout_bytes).hexdigest(),
        "tasks_sha256": hashlib.sha256(task_bytes).hexdigest(),
        "task_seed": args.task_seed,
        "agent_seed": args.seed,
        "trial_seed_rule": "SeedSequence([agent_seed, 1, task_index, repeat])",
        "alpha": args.alpha,
        "beta": args.beta,
        "gamma": args.gamma,
        "arrival_reward": args.arrival_reward,
        "initial_q": [0.0, 0.0, 0.0],
        "learning": False,
        "step_cost": args.step_cost,
        "item_cost": args.item_cost,
        "beam_width": 1,
        "sampling": "Location专用循环任务：a:R1→R2、b:R2→R3、c:R3→R1；每区两格独立抽样；玩家固定L0中心",
        "task_selection": "仅排除完全重复布局；不按理论覆盖、策略支持或真实结果筛选",
        "full_graph": "位置/进度/区域/房间承诺/最近返回区域；完整合法细化，不以贪心删边",
        "regional_graph": "一次WorkInRegion含接近和全部房间工作；区域无当前工作时返回",
        "empirical_source": "只读取真实steps中的状态、操作和环境region，不读取Agent候选或调用日志",
        "projection": "同一批循环任务的理论与经验图分别聚合到进度＋区域；主图使用全部任务",
        "trajectory_scope": "首任务的首条真实trial，仅作为单次执行示例",
    }
    args.data_dir.mkdir(parents=True, exist_ok=True)
    (args.data_dir / "tasks.jsonl").write_bytes(task_bytes)
    (args.data_dir / "configuration.json").write_text(
        json.dumps(
            {"configuration": configuration, "layout": layout, "matches": domain.matches},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, default=ROOT / "data/maps/rooms_pddl_001/grid_layout.json")
    parser.add_argument("--tasks", type=int, default=100, help="独立生成循环任务数")
    parser.add_argument("--task-seed", type=int, default=20261119, help="物品与目的地位置采样种子")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261119, help="Agent独立trial种子的基础值")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--arrival-reward", type=float, default=1.0)
    parser.add_argument("--step-cost", type=float, default=0.1)
    parser.add_argument("--item-cost", type=float, default=0.0)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/location_cognitive_map/cyclic")
    args = parser.parse_args()
    prepare_tasks(args)
    print(f"专用任务与执行参数已保存：{args.data_dir}，共 {args.tasks} 题，每题 {args.repeats} 次")


if __name__ == "__main__":
    main()

"""第3步：为 LocationAgent 独立生成循环任务，保存地图、任务与全部执行参数。

输入为固定地图与采样参数；输出为 tasks.jsonl 和 configuration.json。
文件编号按功能划分，首次批量运行顺序是 3→2→4→5→6：先有具体任务，
才能枚举相应理论图；真实日志随后用于重建，最后绘图。第1步示例可单独运行。
本任务族只用于 Location 分析，不复用或改写 Basic/Object 的采样数据。
"""

import argparse
import hashlib
import json
import numpy as np

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.environment import Problem, RoomMap


def parse_beam_width(value):
    """读取正整数束宽，none/all 表示搜索每层均不剪枝。"""
    if value.lower() in ("none", "all"):
        return None
    try:
        width = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("束宽必须为正整数或 none") from error
    if width < 1:
        raise argparse.ArgumentTypeError("束宽必须为正整数或 none")
    return width


def generate_tasks(room_map, count=100, seed=20261119):
    """固定区域循环关系，独立随机改变房间和格子，不按覆盖结果筛选。

    a 在 R1 取、R2 送；b 在 R2 取、R3 送；c 在 R3 取、R1 送。
    每个区域从27格中无放回抽两格，放本区物品和上一区物品的目的地。
    玩家始终位于中央 L0 的中心格子；只排除完全重复的六对象布局。
    """
    rng = np.random.default_rng(seed)
    items, regions = ("a", "b", "c"), ("R1", "R2", "R3")
    # layout 的房间坐标是房间中心，换成 cell 编号后作为所有任务共同的初始玩家位置。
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
        # 每个区域独立抽样。无放回保证本区域的取件点与送件点不占同一个格子，
        # 并未要求它们在不同房间，也未要求“某一题能恢复多少理论边”。
        for index, region in enumerate(regions):
            pickup, dropoff = map(int, rng.choice(room_map.region_cells[region], size=2, replace=False))
            state["item_positions"][items[index]] = pickup
            # 上一区物品的目的地放在本区：R1 放 goalc、R2 放 goala、R3 放 goalb。
            state["target_positions"][f"goal{items[(index - 1) % 3]}"] = dropoff
        signature = tuple(state["item_positions"].values()) + tuple(state["target_positions"].values())
        # 仅排除六个对象位置完全相同的重复题，不用收益、理论图或实际执行结果挑题。
        if signature not in seen:
            seen.add(signature)
            tasks.append(Problem(state, name=f"cycle_{len(tasks) + 1:06d}"))
    return tasks


def prepare_tasks(args):
    """把一批 Problem 序列化为逐行 JSON，并把后续各阶段所需的参数一起固定下来。

    task_seed 决定任务位置，seed 决定后续每次 Agent 执行的随机性，二者职责不同。
    保存地图内容和输入哈希，可以核对理论图与日志是否来自同一批任务与同一张地图。
    本阶段不调用理论枚举、不实际执行 Agent，也不读取任何已生成的覆盖结果。
    """
    layout_bytes = args.layout.read_bytes()
    layout = json.loads(layout_bytes)
    room_map = RoomMap(layout)
    tasks = generate_tasks(room_map, count=args.tasks, seed=args.task_seed)
    # 先确定最终写出的字节，再计算哈希，避免“逻辑相同但序列化不同”造成来源难核对。
    task_bytes = "".join(
        json.dumps(problem.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n" for problem in tasks
    ).encode("utf-8")
    # 记录完整实验约定：Q 冻结为零，束宽默认1，任务族关系固定。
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
        "beam_width": getattr(args, "beam_width", 1),
        "search_algorithm": "layer_synchronous_beam",
        "sampling": "Location专用循环任务：a:R1→R2、b:R2→R3、c:R3→R1；每区两格独立抽样；玩家固定L0中心",
        "task_selection": "仅排除完全重复布局；不按理论覆盖、策略支持或真实结果筛选",
        "full_graph": "位置/进度/区域/房间承诺/最近返回区域；完整合法细化，不以贪心删边",
        "regional_graph": "一次WorkInRegion含接近和全部房间工作；区域无当前工作时返回",
        "empirical_source": "取送事件只读取真实steps的动作与进度变化；区域身份和边界读取实际region_calls，不读取Agent候选补边",
        "projection": "同一批循环任务的理论与经验图分别聚合到进度＋区域；主图使用全部任务",
        "trajectory_scope": "首任务的首条真实trial，仅作为单次执行示例",
    }
    # 保存地图副本而非只保存原始文件名，后续步骤可以只依赖这个分析数据目录。
    args.data_dir.mkdir(parents=True, exist_ok=True)
    (args.data_dir / "tasks.jsonl").write_bytes(task_bytes)
    (args.data_dir / "configuration.json").write_text(
        json.dumps(
            {"configuration": configuration, "layout": layout, "matches": tasks[0].matches},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main():
    """读取默认或命令行参数并生成专用任务；直接运行默认生成100题、每题计划执行10次。"""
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
    parser.add_argument("--beam-width", type=parse_beam_width, default=1, help="搜索束宽，默认1；none表示不剪枝")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/location_cognitive_map/cyclic")
    args = parser.parse_args()
    prepare_tasks(args)
    print(f"专用任务与执行参数已保存：{args.data_dir}，共 {args.tasks} 题，每题 {args.repeats} 次")


if __name__ == "__main__":
    main()

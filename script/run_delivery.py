"""直接运行配送环境，展示事件、物理动作、位置与真实收益。

完整流程：读取固定地图 → 构建本局任务 → 创建环境 → 启动操作 →
逐步移动或交互 → 保存配置与执行轨迹。
演示只按指定 Package／Batch 顺序执行，不学习、不搜索全局最优事件顺序。
"""

import argparse
import json
from pathlib import Path
import sys

# 默认路径相对于项目确定，在编辑器中直接点击运行也能找到示例数据。
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.delivery import Action, DeliveryEnv, Domain, Operation, Problem, RoomMap

EXAMPLE = ROOT / "data/maps/rooms_pddl_001"


def run_task(env, order="package"):
    """在真实环境中完成一个固定顺序：每个目标之间沿地图最短路移动。"""
    room_map = env.map
    items = tuple(sorted(env.domain.matches))
    if order == "package":
        sequence = [(name, item) for item in items for name in ("Collect", "Deliver")]
    else:
        sequence = [(name, item) for name in ("Collect", "Deliver") for item in items]
    events = []
    for name, item in sequence:
        if env.terminated:
            break
        # 初态可以已有携带或已送达物品，固定顺序只执行尚未完成的事件。
        progress = env.state["progress"][item]
        if (name == "Collect" and progress != 0) or (name == "Deliver" and progress == 2):
            continue
        # 目标从环境的当前盘面读取；配对是 Domain 中的固定规则。
        entity = item if name == "Collect" else env.domain.matches[item]
        positions = env.state["item_positions"] if name == "Collect" else env.state["target_positions"]
        target = positions[entity]
        operation = Operation("Navigate", (f"c{env.player_pos}", f"c{target}"))
        env.start(operation)
        while not env.operation_completed and not env.terminated:
            position = env.player_pos
            region = env.movement_region
            # Agent／调用方选择方向；地图只返回合法移动及落点，环境负责真实执行。
            direction = min(
                room_map.actions(position, region),
                key=lambda a: room_map.distances[room_map.move(position, a, region), target],
            )
            env.step(direction)
        if env.terminated:
            break
        # 到达不会自动取送；指定对象后执行一次 INTERACT，才改变其任务阶段。
        cell = f"c{env.player_pos}"
        args = (item, cell) if name == "Collect" else (item, entity, cell)
        interaction = Operation(name, args)
        env.start(interaction)
        env.step(Action.INTERACT)
        events.append(interaction)
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, default=EXAMPLE / "grid_layout.json")
    parser.add_argument("--problem", type=Path, default=EXAMPLE / "problem.json")
    parser.add_argument("--order", choices=("package", "batch"), default="package")
    parser.add_argument("--step-cost", type=float, default=0.1)
    parser.add_argument("--item-cost", type=float, default=0.0)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/delivery_run")
    args = parser.parse_args()

    # 地图和规则独立于问题创建；Problem 只读取本局初态和逻辑目标。
    room_map = RoomMap(json.loads(args.layout.read_text(encoding="utf-8")))
    problem = Problem.from_file(args.problem)
    env = DeliveryEnv(room_map, Domain(), problem, step_cost=args.step_cost, item_cost=args.item_cost)
    events = run_task(env, args.order)
    env.save(args.output_dir)

    positions = [problem.initial_state["player_pos"], *(r.next_position for r in env.history)]
    print(
        f"地图：{len(room_map.room_cells)}个房间，{len(room_map.cells)}个格，{len(room_map.layout['doors'])}对一步门传送"
    )
    print("事件：", " → ".join(str(event) for event in events))
    print("动作：", [r.action.name for r in env.history])
    print("位置（行，列，含起点）：", [room_map.cells[z].tolist() for z in positions])
    print(f"进度：{env.progress}；完成：{env.terminated}；物理步数：{len(env.history)}")
    print(f"总成本：{env.total_cost:.3f}；外部收益：{env.total_reward:.3f} = {len(events)} − 总成本")
    print(f"任务配置与完整轨迹：{args.output_dir}")


if __name__ == "__main__":
    main()

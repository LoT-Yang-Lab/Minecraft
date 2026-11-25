"""手写六种物理动作的执行示例，逐步查看真实状态与奖励。

固定读取 rooms_pddl_001，按取 a、送 a、取 b、送 b、取 c、送 c 的顺序执行。
PLAN 针对该初态列出 30 个按键；更换地图或位置时需同步修改按键。
"""

import argparse
import json
from pathlib import Path
import sys

# 路径相对于项目确定，直接运行脚本也能读取默认示例。
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.environment import Action, DeliveryEnv, Problem, RoomMap

EXAMPLE = ROOT / "data/maps/rooms_pddl_001"

# 每个方向或取送动作都直接对应一个物理步；门传送同样只占一步。
PLAN = (
    Action("UP"),
    Action("UP"),
    Action("UP"),
    Action("PICKUP", "a"),
    Action("RIGHT"),
    Action("RIGHT"),
    Action("UP"),
    Action("DELIVER", "a"),
    Action("RIGHT"),
    Action("RIGHT"),
    Action("DOWN"),
    Action("LEFT"),
    Action("LEFT"),
    Action("LEFT"),
    Action("PICKUP", "b"),
    Action("DOWN"),
    Action("DOWN"),
    Action("DOWN"),
    Action("DELIVER", "b"),
    Action("LEFT"),
    Action("LEFT"),
    Action("UP"),
    Action("LEFT"),
    Action("UP"),
    Action("UP"),
    Action("PICKUP", "c"),
    Action("LEFT"),
    Action("LEFT"),
    Action("LEFT"),
    Action("DELIVER", "c"),
)


def run_task(env):
    """逐个执行预写动作；环境保存真实状态、历史与累计反馈。"""
    for action in PLAN:
        if env.terminated:
            break
        previous = env.player_pos
        state, reward, terminated, _ = env.step(action)
        label = action.kind if action.item is None else f"{action.kind}({action.item})"
        print(
            f"步{len(env.history):02d} {label}：c{previous} → c{state['player_pos']}；"
            f"reward={reward:+.2f}；进度={state['progress']}；任务完成={terminated}"
        )


def main():
    """读取示例、重置环境、执行物理动作并保存三份真实结果文件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step-cost", type=float, default=0.1)
    parser.add_argument("--item-cost", type=float, default=0.0)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/task_example")
    args = parser.parse_args()

    room_map = RoomMap(json.loads((EXAMPLE / "grid_layout.json").read_text(encoding="utf-8")))
    problem = Problem.from_file(EXAMPLE / "problem.json")
    env = DeliveryEnv(room_map, step_cost=args.step_cost, item_cost=args.item_cost)
    print("初始状态：", env.reset(problem))
    print("任务目标：", problem.goal)
    run_task(env)
    env.save(args.data_dir)
    print(f"\n完成：{env.terminated}；最终进度：{env.progress}；物理步数：{len(env.history)}")
    print(f"总成本：{env.total_cost:.2f}；总收益：{env.total_reward:.2f}")
    print(f"地图、任务与逐步日志：{args.data_dir}")


if __name__ == "__main__":
    main()

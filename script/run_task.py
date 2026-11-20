"""不使用 Agent 的任务执行示例：手写操作和方向键，观察环境的状态与奖励。

示例固定读取 rooms_pddl_001 的地图和 problem.json，按取a→送a→取b→送b→取c→送c执行。
下方 PLAN 是针对这份初态写好的按键；更换地图或物品位置时，也需要手动修改按键。
环境只负责检查规则、执行动作、维护状态和返回奖励，不选择顺序或方向。
"""

import argparse
import json
from pathlib import Path
import sys

# 路径相对于项目确定，在编辑器中直接点击运行也能读取默认示例。
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.delivery import Action, DeliveryEnv, Domain, Operation, Problem, RoomMap

EXAMPLE = ROOT / "data/maps/rooms_pddl_001"

# 每行明确给出一次取送事件，以及到该事件位置前要按的方向键。
# 门传送与普通移动一样，都由 env.step 执行，每次按键计一个物理步。
PLAN = (
    ("Collect", "a", "UP UP UP"),
    ("Deliver", "a", "UP UP UP"),
    ("Collect", "b", "RIGHT RIGHT DOWN"),
    ("Deliver", "b", "RIGHT RIGHT DOWN"),
    ("Collect", "c", "LEFT LEFT LEFT"),
    ("Deliver", "c", "LEFT LEFT UP"),
)


def run_task(env):
    """直接把PLAN交给环境，执行结果保留在env.state、env.history和累计反馈中。

    目标格从当前任务读取，方向键则逐字使用PLAN；没有策略选择、路径搜索、SR或学习。
    每个事件先完成Navigate，再另起一次Collect/Deliver并执行INTERACT。
    """
    for name, item, directions in PLAN:
        destination = env.domain.matches[item]
        # 配对关系来自Domain；取件查物品位置，送件查独立保存的目的地位置。
        target = env.state["item_positions"][item] if name == "Collect" else env.state["target_positions"][destination]

        # 1. 启动一次逻辑导航。start 检查操作前提，不消耗物理步。
        # 导航途中只调用 step；最后一个按键到达终点时，环境才完成本次 Navigate。
        operation = Operation("Navigate", (f"c{env.player_pos}", f"c{target}"))
        env.start(operation)
        print(f"\n启动操作：{operation}")
        for direction in directions.split():
            previous = env.player_pos
            state, reward, terminated, info = env.step(Action[direction])
            print(
                f"  步{len(env.history):02d} {direction:5s}：c{previous} → c{state['player_pos']}；"
                f"reward={reward:+.2f}；导航完成={info['operation_completed']}"
            )

        # 2. 到达后再启动 Collect 或 Deliver，并单独执行一个 INTERACT 物理步。
        # 成功取件后 progress=1、物品地图位置为 None；成功送达后 progress=2。
        arguments = (item, f"c{target}") if name == "Collect" else (item, destination, f"c{target}")
        operation = Operation(name, arguments)
        env.start(operation)
        print(f"启动操作：{operation}")
        state, reward, terminated, info = env.step(Action.INTERACT)
        print(
            f"  步{len(env.history):02d} INTERACT：reward={reward:+.2f}；"
            f"进度={state['progress']}；物品位置={state['item_positions']}；任务完成={terminated}"
        )


def main():
    """读取固定示例，创建环境，运行手写计划并把真实结果保存到指定目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step-cost", type=float, default=0.1)
    # 负载成本按动作前携带件数计费；默认0便于先观察单步固定成本的最小例子。
    parser.add_argument("--item-cost", type=float, default=0.0)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/task_example")
    args = parser.parse_args()

    # 地图描述空间，Domain 描述规则，Problem 描述初态与目标；环境组合三者执行。
    room_map = RoomMap(json.loads((EXAMPLE / "grid_layout.json").read_text(encoding="utf-8")))
    problem = Problem.from_file(EXAMPLE / "problem.json")
    env = DeliveryEnv(room_map, Domain(), problem, step_cost=args.step_cost, item_cost=args.item_cost)
    print("初始状态：", env.state)
    print("任务目标：", problem.goal)
    run_task(env)

    # 只保存环境产生的真实记录，没有 Agent 的候选、选择或学习日志。
    # 三份文件分别保存固定地图、本局初态与目标、含状态/成本/reward的物理步骤。
    env.save(args.data_dir)
    print(f"\n完成：{env.terminated}；最终进度：{env.progress}；物理步数：{len(env.history)}")
    print(f"总成本：{env.total_cost:.2f}；总收益：{env.total_reward:.2f}")
    print(f"地图、任务与逐步日志：{args.data_dir}")


if __name__ == "__main__":
    main()

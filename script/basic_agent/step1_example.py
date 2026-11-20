"""步骤1：用固定参数执行一个 Basic 示例，查看选择、轨迹和真实收益。

本文件可以独立运行：读取地图和单局任务，创建环境与 Agent，执行到全部
送达，再保存环境日志、Agent 决策日志和轨迹图；不依赖步骤2至步骤6。
Basic 没有程序 Q，也不学习参数。默认 B=1 表示每次只比较下一段
“导航＋一次取件或送件”的期望成本，不搜索后续的完整取送顺序。

批量认知地图分析则需先生成任务，依赖顺序为3→2→4→5→6。
"""

import argparse
import json
from pathlib import Path
import sys

from matplotlib import pyplot as plt

# 默认路径相对于项目确定，在编辑器中直接点击运行也能找到示例数据。
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.delivery import Action, BasicAgent, DeliveryEnv, Domain, Problem, RoomMap
from cognitivemap.delivery.visualization import plot_delivery

EXAMPLE = ROOT / "data/maps/rooms_pddl_001"


def run_task(env, agent):
    """在给定环境中执行到终止，返回本次运行完成的取送操作列表。

    env 应处于待执行任务的当前状态；此处只重置 Agent 的目标、阶段和
    决策记录，不重置环境。agent.act 启动逻辑操作并返回一个物理动作，
    env.step 才真正推进状态、记录成本与奖励，并判断任务是否完成。
    """
    agent.reset()
    # 仅收集本次调用新增的交互；即使环境已有历史，也不会混入旧事件。
    first_step = len(env.history)
    while not env.terminated:
        env.step(agent.act(env))
    return [record.operation for record in env.history[first_step:] if record.action == Action.INTERACT]


def main():
    """读取示例参数，运行一局，并写出可独立核对的日志与轨迹图。"""
    # 固定默认值使直接点击即可复现；命令行参数用于明确改变示例条件。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, default=EXAMPLE / "grid_layout.json")
    parser.add_argument("--problem", type=Path, default=EXAMPLE / "problem.json")
    parser.add_argument("--step-cost", type=float, default=0.1)
    parser.add_argument("--item-cost", type=float, default=0.0)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--arrival-reward", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/delivery_run")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/basic_agent")
    args = parser.parse_args()

    # 地图和规则独立于问题创建；Problem 只读取本局初态和逻辑目标。
    room_map = RoomMap(json.loads(args.layout.read_text(encoding="utf-8")))
    problem = Problem.from_file(args.problem)
    env = DeliveryEnv(room_map, Domain(), problem, step_cost=args.step_cost, item_cost=args.item_cost)
    agent = BasicAgent(room_map, gamma=args.gamma, arrival_reward=args.arrival_reward, seed=args.seed)
    events = run_task(env, agent)
    # 环境日志是实际执行的依据；决策日志另外说明“为什么选择这个目标”。
    env.save(args.data_dir)
    # 决策日志独立于环境轨迹：记录候选与成本，便于核对每一次局部贪心选择。
    (args.data_dir / "agent_trace.json").write_text(
        json.dumps(
            {
                "agent": "Basic",
                "parameters": {
                    "gamma": args.gamma,
                    "arrival_reward": args.arrival_reward,
                    "seed": args.seed,
                    "beam_width": 1,
                    "tie_rtol": 1e-12,
                    "tie_atol": 0.0,
                },
                "decisions": agent.decisions,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    # 图独立保存在 figures，data 只保存地图、任务与数值执行记录。
    figure = plot_delivery(env, agent_label="Basic")
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure_dir / "task_trajectory.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)

    # 每个 next_position 对应一个实际物理动作，起点另补在序列最前面。
    # 本例的每次成功取送产生1单位奖励；导航到达奖励仅供 SR 内部选动作。
    positions = [problem.initial_state["player_pos"], *(r.next_position for r in env.history)]
    print(
        f"地图：{len(room_map.room_cells)}个房间，{len(room_map.cells)}个格，{len(room_map.layout['doors'])}对一步门传送"
    )
    print("程序：", " → ".join(f"{d['selected']['program']}({d['selected']['item']})" for d in agent.decisions))
    print("事件：", " → ".join(str(event) for event in events))
    print("动作：", [r.action.name for r in env.history])
    print("位置（行，列，含起点）：", [room_map.cells[z].tolist() for z in positions])
    print(f"进度：{env.progress}；完成：{env.terminated}；物理步数：{len(env.history)}")
    print(f"总成本：{env.total_cost:.3f}；外部收益：{env.total_reward:.3f} = {len(events)} − 总成本")
    print(f"任务配置与完整轨迹：{args.data_dir}")
    print(f"任务与轨迹图：{args.figure_dir / 'task_trajectory.png'}")


if __name__ == "__main__":
    main()

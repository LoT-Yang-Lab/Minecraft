"""第1步：用固定参数演示 LocationAgent 完成一题，适合先阅读执行过程。

默认使用固定地图、任务和随机种子，三个区域Q从零开始，演示不学习。
--learn开启成功终局的区域收益更新；所有实际动作、区域调用与内部选择分别保存。

输入为地图 JSON、单题 Problem JSON 和命令行参数；输出为逐步打印、真实执行日志、
Agent 内部记录和 task_trajectory.png。此例独立于第2～6步的批量认知地图分析，
不会因为运行了示例而自动生成批量任务或理论图。
"""

import argparse
import json
from pathlib import Path
import sys

from matplotlib import pyplot as plt

# 从脚本位置找到项目根目录，使“直接点击运行”和在项目根目录运行得到相同的默认路径。
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.delivery.agents import LocationAgent
from cognitivemap.delivery.environment import DeliveryEnv, Problem, RoomMap
from cognitivemap.delivery.environment.visualization import plot_delivery

EXAMPLE = ROOT / "data/maps/rooms_pddl_001"


def run_task(env, agent, learn=False):
    """执行到任务完成，返回终局结算记录；同时打印区域、目标和物理动作三个尺度。

    agent.act 负责决定下一次物理动作，env.step 才真正改变环境并计算奖励。
    区域/房间的内部选择记录只用来解释行为，不代替环境的实际执行记录。
    reset 清空上一局的执行上下文；是否更新已有 Q 由最终的 learn 参数控制。
    """
    agent.reset(env.problem)
    while not env.terminated:
        # 一次 act 可能新选区域、新选取送目标，也可能只是继续朝已有目标移动。
        # 比较记录长度，只在发生新选择时打印，避免每个移动步重复输出相同决策。
        previous_selections, previous_decisions = len(agent.selections), len(agent.decisions)
        action = agent.act(env.state)
        if len(agent.selections) != previous_selections:
            selection = agent.selections[-1]
            probabilities = "，".join(
                f"{region}={probability:.3f}" for region, probability in zip(agent.PROGRAMS, selection["probabilities"])
            )
            print(f"\n区域Q：{selection['q']}；可用区域：{selection['available']}")
            print(f"区域概率：{probabilities}；选择：{selection['selected']}")
        if len(agent.decisions) != previous_decisions:
            decision = agent.decisions[-1]
            selected = decision["selected"]
            candidates = "；".join(
                f"{candidate['room']}:{candidate['program']}({candidate['item']})={candidate['cost']:.3f}"
                for candidate in decision["candidates"]
            )
            print(f"候选期望成本：{candidates}")
            print(
                f"选择：{selected['program']}({selected['item']})，"
                f"目标{selected['room']}:c{selected['target']}；当前区域={agent.region}"
            )
        # 环境每次只推进一个物理步。即使 Navigate 尚未完成，本步成本也立即计入 reward。
        _, reward, _, info = env.step(action)
        record = info["record"]
        agent.observe(record)
        position, next_position = record.state["player_pos"], record.next_state["player_pos"]
        before_room, after_room = env.map.cell_rooms[position], env.map.cell_rooms[next_position]
        completed = (
            f"；完成{action.kind}({action.item})" if record.state["progress"] != record.next_state["progress"] else ""
        )
        print(
            f"t={record.index + 1:02d}  {before_room}:c{position} "
            f"--{action.kind}--> {after_room}:c{next_position}  "
            f"进度={''.join(map(str, env.progress))}，当前区域={agent.region}，"
            f"reward={reward:+.3f}{completed}"
        )
    # 最终step后显式结算，关闭最后一次区域调用并保留其完整步骤区间。
    return agent.finish_trial(learn=learn)


def main():
    """加载一题、构建环境与 Agent、执行并分别保存环境事实和内部决策解释。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, default=EXAMPLE / "grid_layout.json")
    parser.add_argument("--problem", type=Path, default=EXAMPLE / "problem.json")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--arrival-reward", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--step-cost", type=float, default=0.1)
    parser.add_argument("--item-cost", type=float, default=0.0)
    parser.add_argument("--learn", action="store_true", help="成功完成后更新本局使用过的区域Q；默认不学习")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/location_delivery_run")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/location_agent")
    args = parser.parse_args()

    # RoomMap 是固定空间；Problem 提供本题配对、物品位置和目标。
    room_map = RoomMap(json.loads(args.layout.read_text(encoding="utf-8")))
    env = DeliveryEnv(
        room_map,
        step_cost=args.step_cost,
        item_cost=args.item_cost,
    )
    env.reset(Problem.from_file(args.problem))
    agent = LocationAgent(
        room_map,
        gamma=args.gamma,
        arrival_reward=args.arrival_reward,
        alpha=args.alpha,
        beta=args.beta,
        seed=args.seed,
        step_cost=args.step_cost,
        item_cost=args.item_cost,
    )
    # 同时保存默认值和实际使用值，后续看图或复查日志时无需猜测当时的运行参数。
    parameters = {
        "alpha": args.alpha,
        "beta": args.beta,
        "gamma": args.gamma,
        "arrival_reward": args.arrival_reward,
        "seed": args.seed,
        "beam_width": 1,
        "initial_q": agent.q.tolist(),
        "step_cost": args.step_cost,
        "item_cost": args.item_cost,
        "learning": args.learn,
    }
    print("固定参数：", json.dumps(parameters, ensure_ascii=False))
    learning = run_task(env, agent, learn=args.learn)
    # 环境日志记录真正发生的动作/状态/反馈；agent_trace 另外记录区域与目标选择过程。
    env.save(args.data_dir)
    (args.data_dir / "agent_trace.json").write_text(
        json.dumps(
            {
                "agent": "Location-oriented",
                "program_order": list(agent.PROGRAMS),
                "parameters": parameters,
                "selections": agent.selections,
                "decisions": agent.decisions,
                "region_calls": agent.region_calls,
                "action_schemas": agent.action_schemas,
                "learning": learning,
                "q_after": agent.q.tolist(),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    # 轨迹由已完成的 env.history 绘制，不为画图重新运行 Agent。
    figure = plot_delivery(env, agent_label="Location")
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure_dir / "task_trajectory.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)

    # 最后分别概括“取送事件顺序”和“区域调用顺序”，两者不是同一种时间尺度。
    events = [
        f"{record.action.kind}({record.action.item})"
        for record in env.history
        if record.state["progress"] != record.next_state["progress"]
    ]
    print("\n实际取送序列：", " → ".join(str(event) for event in events))
    print("区域调用顺序：", " → ".join(call["region"] for call in agent.region_calls))
    print(f"进度：{env.progress}；完成：{env.terminated}；物理步数：{len(env.history)}")
    print(f"总成本：{env.total_cost:.3f}；真实收益：{env.total_reward:.3f}")
    print(f"区域累计收益：{learning['returns']}")
    print(f"终局学习：{'开启' if args.learn else '关闭'}；Q：{learning['q_before']} → {learning['q_after']}")
    print(f"任务与完整记录：{args.data_dir}")
    print(f"初始任务和实际轨迹：{args.figure_dir / 'task_trajectory.png'}")


if __name__ == "__main__":
    main()

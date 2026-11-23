"""步骤1：用固定任务和固定参数，展示 ObjectAgent 一局如何完成取送。

输入是地图 grid_layout.json 和任务 problem.json；此脚本可以独立运行，
不要求先完成批量分析。顶层只有 Package、Batch 两个跨任务共享的标量 Q，
开局按 softmax 抽一次程序，随后整局遵守该程序，具体物品仍按 SR 期望成本选择。

默认 Q 从零开始且不学习；--learn 只在成功终局更新所选程序的 Q 一次。
输出包括 data/object_delivery_run/ 中的环境日志和内部决策记录，以及
figures/object_agent/task_trajectory.png。它是单局示例，不代表批量认知地图。
批量分析的依赖顺序是步骤3→2→4→5→6，与本示例互相独立。
"""

import argparse
import json
from pathlib import Path
import sys

from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.delivery.agents import ObjectAgent
from cognitivemap.delivery.environment import DeliveryEnv, Problem, RoomMap
from cognitivemap.delivery.environment.visualization import plot_delivery

EXAMPLE = ROOT / "data/maps/rooms_pddl_001"


def run_task(env, agent, learn=False):
    """执行已创建环境的一整局，返回终局结算记录。

    agent.act 负责确定程序、目标和下一步动作；env.step 才真正改变物理位置、
    物品进度并返回真实 reward。这里显示候选的期望成本与环境实际成本，
    便于区分“规划时的估计”和“执行后的反馈”。learn 不影响局内的执行规则。
    """
    agent.reset(env.problem)
    while not env.terminated:
        # decisions 仅在选择新的取送目标时增长；沿途每走一格不重复输出候选。
        previous_decisions = len(agent.decisions)
        action = agent.act(env.state)
        if len(agent.decisions) != previous_decisions:
            decision = agent.decisions[-1]
            if previous_decisions == 0:
                # 顶层概率只在开局读取；后续更换物品不重新抽 Package/Batch。
                selection = agent.selection
                print(
                    f"开局Q：{selection['q']}；程序概率："
                    f"Package={selection['probabilities'][0]:.3f}，Batch={selection['probabilities'][1]:.3f}"
                )
                print(f"本局程序：{selection['selected']}（保持到整局完成）")
            selected = decision["selected"]
            candidates = "；".join(
                f"{candidate['program']}({candidate['item']})={candidate['cost']:.3f}"
                for candidate in decision["candidates"]
            )
            print(f"\n候选期望成本：{candidates}")
            print(f"选择：{selected['program']}({selected['item']})，目标c{selected['target']}，" f"阶段={agent.stage}")
        # 一次 step 对应一个真实方向键或一次交互；record 同时保留前后状态。
        _, reward, _, info = env.step(action)
        record = info["record"]
        agent.observe(record)
        position, next_position = record.state["player_pos"], record.next_state["player_pos"]
        before_room = env.map.cell_rooms[position]
        after_room = env.map.cell_rooms[next_position]
        progress = "".join(map(str, env.progress))
        completed = f"；完成{action.kind}({action.item})" if action.kind in ("PICKUP", "DELIVER") else ""
        print(
            f"t={record.index + 1:02d}  {before_room}:c{position} "
            f"--{action.kind}--> {after_room}:c{next_position}  "
            f"进度={progress}，reward={reward:+.3f}{completed}"
        )
    # 最终 step 之后显式结算，避免依赖一次不存在的后续 act 调用。
    # 开启学习时仅更新本局所选 Q：Q←Q+alpha*(整局真实收益-Q)；另一项不变。
    return agent.finish_trial(learn=learn)


def main():
    """读取示例与参数，运行一局，再把可核对的原始记录和轨迹写入独立目录。"""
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
    parser.add_argument("--learn", action="store_true", help="成功完成后更新一次所选程序Q；默认只演示、不学习")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/object_delivery_run")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/object_agent")
    args = parser.parse_args()

    # 地图给出物理拓扑，Problem 给出初态、配对与目标；Domain 是 Agent 内部的符号表征。
    room_map = RoomMap(json.loads(args.layout.read_text(encoding="utf-8")))
    env = DeliveryEnv(
        room_map,
        step_cost=args.step_cost,
        item_cost=args.item_cost,
    )
    env.reset(Problem.from_file(args.problem))
    agent = ObjectAgent(
        room_map,
        gamma=args.gamma,
        arrival_reward=args.arrival_reward,
        step_cost=args.step_cost,
        item_cost=args.item_cost,
        alpha=args.alpha,
        beta=args.beta,
        seed=args.seed,
    )
    # 把本局使用的参数与初始 Q 一起保存，后续读图时不必猜测运行设置。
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

    # env.save 保存地图、问题和逐步执行记录；内部选择与终局更新单独保存。
    # 内部记录用于理解示例，批量步骤5不会把它们当作经验图的边。
    env.save(args.data_dir)
    (args.data_dir / "agent_trace.json").write_text(
        json.dumps(
            {
                "agent": "Object-oriented",
                "program_order": list(agent.PROGRAMS),
                "parameters": parameters,
                "selection": agent.selection,
                "decisions": agent.decisions,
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
    # 图中的路线直接来自这次 env.history，不再运行一次 Agent 来绘制“示意路线”。
    figure = plot_delivery(env, agent_label=f"Object · {agent.schema}")
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure_dir / "task_trajectory.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)

    # 方向键记录用于物理步数；交互记录单独抽出后才是取送事件顺序。
    events = [record.action for record in env.history if record.action.kind in ("PICKUP", "DELIVER")]
    print("\n实际取送序列：", " → ".join(str(event) for event in events))
    print(f"进度：{env.progress}；完成：{env.terminated}；物理步数：{len(env.history)}")
    print(f"总成本：{env.total_cost:.3f}；真实收益：{env.total_reward:.3f}")
    print(f"终局学习：{'开启' if args.learn else '关闭'}；Q：{learning['q_before']} → {learning['q_after']}")
    print(f"任务与完整记录：{args.data_dir}")
    print(f"初始任务和实际轨迹：{args.figure_dir / 'task_trajectory.png'}")


if __name__ == "__main__":
    main()

"""直接演示ObjectAgent：开局选Package/Batch，按程序约束取送并用SR移动。

默认参数和种子固定，Q从零开始且演示时不学习；--learn可开启成功终局
的一次价值更新。每步实际执行、内部候选、真实收益与初始任务/轨迹分别保存。
"""

import argparse
import json
from pathlib import Path
import sys

from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.delivery import Action, DeliveryEnv, Domain, ObjectAgent, Problem, RoomMap
from cognitivemap.delivery.visualization import plot_delivery

EXAMPLE = ROOT / "data/maps/rooms_pddl_001"


def run_task(env, agent, learn=False):
    """启动一个完整程序并逐步执行；物理动作和真实反馈只由env.step完成。"""
    agent.reset()
    while not env.terminated:
        previous_decisions = len(agent.decisions)
        action = agent.act(env)
        if len(agent.decisions) != previous_decisions:
            decision = agent.decisions[-1]
            if previous_decisions == 0:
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
        _, reward, _, info = env.step(action)
        record = info["record"]
        before_room = env.map.cell_rooms[record.position]
        after_room = env.map.cell_rooms[record.next_position]
        progress = "".join(map(str, env.progress))
        completed = f"；完成{record.operation.name}" if record.operation_completed else ""
        print(
            f"t={record.index + 1:02d}  {before_room}:c{record.position} "
            f"--{action.name}--> {after_room}:c{record.next_position}  "
            f"进度={progress}，reward={reward:+.3f}{completed}"
        )
    # 最终step之后由调用方显式结算；不会依赖一次不存在的后续act调用。
    return agent.finish_trial(env, learn=learn)


def main():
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

    room_map = RoomMap(json.loads(args.layout.read_text(encoding="utf-8")))
    env = DeliveryEnv(
        room_map,
        Domain(),
        Problem.from_file(args.problem),
        step_cost=args.step_cost,
        item_cost=args.item_cost,
    )
    agent = ObjectAgent(
        room_map,
        gamma=args.gamma,
        arrival_reward=args.arrival_reward,
        alpha=args.alpha,
        beta=args.beta,
        seed=args.seed,
    )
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

    # 环境保存地图、问题及逐步逻辑/物理轨迹；内部选择与学习单独记录。
    env.save(args.data_dir)
    (args.data_dir / "agent_trace.json").write_text(
        json.dumps(
            {
                "agent": "Object-oriented",
                "program_order": list(agent.PROGRAMS),
                "parameters": parameters,
                "selection": agent.selection,
                "decisions": agent.decisions,
                "learning": learning,
                "q_after": agent.q.tolist(),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    figure = plot_delivery(env, agent_label=f"Object · {agent.schema}")
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure_dir / "task_trajectory.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)

    events = [record.operation for record in env.history if record.action == Action.INTERACT]
    print("\n实际取送序列：", " → ".join(str(event) for event in events))
    print(f"进度：{env.progress}；完成：{env.terminated}；物理步数：{len(env.history)}")
    print(f"总成本：{env.total_cost:.3f}；真实收益：{env.total_reward:.3f}")
    print(f"终局学习：{'开启' if args.learn else '关闭'}；Q：{learning['q_before']} → {learning['q_after']}")
    print(f"任务与完整记录：{args.data_dir}")
    print(f"初始任务和实际轨迹：{args.figure_dir / 'task_trajectory.png'}")


if __name__ == "__main__":
    main()

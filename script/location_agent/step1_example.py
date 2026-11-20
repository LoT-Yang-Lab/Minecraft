"""直接演示位置导向Agent：选择区域、逐房间完成当前工作，并用区域SR移动。

默认使用固定地图、任务和随机种子，三个区域Q从零开始，演示不学习。
--learn开启成功终局的区域收益更新；所有实际动作、区域调用与内部选择分别保存。
"""

import argparse
import json
from pathlib import Path
import sys

from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.delivery import Action, DeliveryEnv, Domain, LocationAgent, Problem, RoomMap
from cognitivemap.delivery.visualization import plot_delivery

EXAMPLE = ROOT / "data/maps/rooms_pddl_001"


def run_task(env, agent, learn=False):
    """区域返回只改变Agent上下文；实际移动、交互和反馈仍由env.step执行。"""
    agent.reset()
    while not env.terminated:
        previous_selections, previous_decisions = len(agent.selections), len(agent.decisions)
        action = agent.act(env)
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
        _, reward, _, info = env.step(action)
        record = info["record"]
        before_room, after_room = env.map.cell_rooms[record.position], env.map.cell_rooms[record.next_position]
        completed = f"；完成{record.operation.name}" if record.operation_completed else ""
        print(
            f"t={record.index + 1:02d}  {before_room}:c{record.position} "
            f"--{action.name}--> {after_room}:c{record.next_position}  "
            f"进度={''.join(map(str, env.progress))}，移动域={record.movement_region}，"
            f"reward={reward:+.3f}{completed}"
        )
    # 最终step后显式结算，关闭最后一次区域调用并保留其完整步骤区间。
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
    parser.add_argument("--learn", action="store_true", help="成功完成后更新本局使用过的区域Q；默认不学习")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/location_delivery_run")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/location_agent")
    args = parser.parse_args()

    room_map = RoomMap(json.loads(args.layout.read_text(encoding="utf-8")))
    env = DeliveryEnv(
        room_map,
        Domain(),
        Problem.from_file(args.problem),
        step_cost=args.step_cost,
        item_cost=args.item_cost,
    )
    agent = LocationAgent(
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
                "learning": learning,
                "q_after": agent.q.tolist(),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    figure = plot_delivery(env, agent_label="Location")
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure_dir / "task_trajectory.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)

    events = [record.operation for record in env.history if record.action == Action.INTERACT]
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

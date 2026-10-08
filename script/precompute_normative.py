"""预先计算房间任务在固定 SR 下的精确 normative 价值。"""

import argparse
from pathlib import Path

import numpy as np

from cognitivemap.agent.normative import build_navigation_steps, build_normative_values
from cognitivemap.agent.options import OPTIONS
from cognitivemap.agent.sr_controller import SRController
from cognitivemap.task import DeliveryEnv


def main():
    parser = argparse.ArgumentParser(description="计算房间任务的精确 normative 价值")
    parser.add_argument("map_path", type=Path, help="房间地图文件路径")
    parser.add_argument("--task-dir", type=Path, help="任务目录，默认是地图旁的 tasks 目录")
    parser.add_argument("--first-task", type=int, default=1)
    parser.add_argument("--last-task", type=int, default=500)
    parser.add_argument("--completion-bonus", type=float, default=100)
    parser.add_argument("--step-cost", type=float, default=2)
    parser.add_argument("--option-cost", type=float, default=1, help="每次选择 option 的固定成本")
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--goal-reward", type=float, default=1)
    parser.add_argument("--action-cost", type=float, default=0)
    parser.add_argument("--output", type=Path, help="输出 NPZ，默认保存到任务目录 normative_values.npz")
    args = parser.parse_args()

    task_dir = args.task_dir or args.map_path.parent / "tasks"
    output = args.output or task_dir / "normative_values.npz"
    task_ids = np.arange(args.first_task, args.last_task + 1)
    labels = OPTIONS[:6]
    results = {"event": [], "package": [], "batch": []}
    targets = []
    starts = []
    sr = SRController(gamma=args.gamma, action_cost=args.action_cost, goal_reward=args.goal_reward)

    for task_id in task_ids:
        env = DeliveryEnv(
            args.map_path,
            task_dir / f"task_{task_id:03d}.txt",
            completion_bonus=args.completion_bonus,
            step_cost=args.step_cost,
        )
        if not targets:
            sr.reset(env.neighbors)
            navigation_steps = build_navigation_steps(sr)
        for library, size in (("event", 6), ("package", 9), ("batch", 10)):
            results[library].append(
                build_normative_values(env, sr, OPTIONS[:size], navigation_steps, option_cost=args.option_cost)
            )
        targets.append([env.targets[label] for label in labels])
        starts.append(env.start_pos)

    edges = [(pos, target) for pos, neighbors in enumerate(sr.neighbors) for target in neighbors if pos < target]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        task_ids=task_ids,
        Q_event=np.asarray(results["event"]),
        Q_package=np.asarray(results["package"]),
        Q_batch=np.asarray(results["batch"]),
        navigation_steps=navigation_steps,
        target_labels=np.asarray(labels),
        targets=np.asarray(targets),
        start_positions=np.asarray(starts),
        edges=np.asarray(edges),
        completion_bonus=args.completion_bonus,
        step_cost=args.step_cost,
        option_cost=args.option_cost,
        gamma=args.gamma,
        goal_reward=args.goal_reward,
        navigation_policy="argmax",
        action_cost=args.action_cost,
        meta_gamma=1.0,
    )
    print(f"已保存 {len(task_ids)} 个任务的 normative 价值到 {output}")


if __name__ == "__main__":
    main()

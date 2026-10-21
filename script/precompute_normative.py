"""预先计算三种模式在固定 SR 目标选择和导航下的精确期望价值。"""

import argparse
from pathlib import Path

import numpy as np

from cognitivemap.agent.normative import build_navigation_steps, build_normative_values
from cognitivemap.agent.schemas import SCHEMAS, SCHEMA_UNITS
from cognitivemap.agent.sr_controller import SRController
from cognitivemap.task import DeliveryEnv


def main():
    parser = argparse.ArgumentParser(description="计算房间任务的精确 normative 价值")
    parser.add_argument("map_path", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data/maps/rooms_grid_001/map.txt",
                        help="房间地图文件路径")
    parser.add_argument("--task-dir", type=Path, help="任务目录，默认是地图旁的 tasks 目录")
    parser.add_argument("--first-task", type=int, default=1)
    parser.add_argument("--last-task", type=int, default=2000)
    parser.add_argument("--completion-bonus", type=float, default=100)
    parser.add_argument("--step-cost", type=float, default=1)
    parser.add_argument("--cognitive-cost", type=float, default=1, help="每个认知单元的成本；Package-all/Batch/Free 固定为 3/2/6 个单元")
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--goal-reward", type=float, default=1)
    parser.add_argument("--action-cost", type=float, default=1)
    parser.add_argument("--output", type=Path, help="输出 NPZ，默认保存到任务目录 normative_values.npz")
    args = parser.parse_args()

    task_dir = args.task_dir or args.map_path.parent / "tasks"
    output = args.output or task_dir / "normative_values.npz"
    task_ids = np.arange(args.first_task, args.last_task + 1)
    labels = ("A1", "A2", "A3", "B1", "B2", "B3")
    values = []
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
        values.append(build_normative_values(env, sr, navigation_steps, cognitive_cost=args.cognitive_cost))
        targets.append([env.targets[label] for label in labels])
        starts.append(env.start_pos)

    edges = [(pos, target) for pos, neighbors in enumerate(sr.neighbors) for target in neighbors if pos < target]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        task_ids=task_ids,
        Q_schema=np.asarray(values),
        schema_names=np.asarray(SCHEMAS),
        navigation_steps=navigation_steps,
        target_labels=np.asarray(labels),
        targets=np.asarray(targets),
        start_positions=np.asarray(starts),
        edges=np.asarray(edges),
        completion_bonus=args.completion_bonus,
        step_cost=args.step_cost,
        cognitive_cost=args.cognitive_cost,
        cognitive_units=np.asarray([SCHEMA_UNITS[schema] for schema in SCHEMAS]),
        cognitive_penalties=np.asarray([SCHEMA_UNITS[schema] for schema in SCHEMAS]) * args.cognitive_cost,
        gamma=args.gamma,
        goal_reward=args.goal_reward,
        cell_count=len(sr.neighbors),
        room_shape=np.array([3, 3]),
        distance_scale=env.distances.max(),
        feature_definition="schema_grid_cluster5_cost",
        feature_count=5,
        feature_names=np.asarray(["bias", "C_A", "C_B", "C_P", "cognitive_cost"]),
        goal_selection="sr_value",
        navigation_policy="argmax",
        action_cost=args.action_cost,
    )
    print(f"已保存 {len(task_ids)} 个任务的 normative 价值到 {output}")


if __name__ == "__main__":
    main()

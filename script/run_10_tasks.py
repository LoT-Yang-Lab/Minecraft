import argparse
from pathlib import Path

import numpy as np

from cognitivemap.agent import HRLAgent, MetaController, SRController
from cognitivemap.agent.schemas import SCHEMAS
from cognitivemap.task import DeliveryEnv, position_name


def main():
    parser = argparse.ArgumentParser(description="用三模式入口选择和 SR 目标选择执行十个任务")
    parser.add_argument("map_path", nargs="?", type=Path, default=Path(__file__).resolve().parents[1] / "data/maps/rooms_grid_001/map.txt")
    parser.add_argument("--task-dir", type=Path)
    parser.add_argument("--schema", choices=SCHEMAS, help="固定入口 schema，默认零权重随机打破并列")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cognitive-cost", type=float, default=1, help="每个认知单元的成本")
    parser.add_argument("--step-cost", type=float, default=1, help="每次移动或交互的实际成本")
    args = parser.parse_args()
    task_dir = args.task_dir or args.map_path.parent / "tasks"

    weights = np.zeros((len(SCHEMAS), 5))
    if args.schema is not None:
        weights[SCHEMAS.index(args.schema), 0] = 1
    meta = MetaController(
        weights=weights,
        selection_policy="argmax",
        rng=np.random.default_rng(args.seed),
    )
    sr = SRController(rng=np.random.default_rng(args.seed + 1))
    agent = HRLAgent(meta, sr, cognitive_cost=args.cognitive_cost)

    for task_id in range(1, 11):
        env = DeliveryEnv(args.map_path, task_dir / f"task_{task_id:03d}.txt", step_cost=args.step_cost)
        obs, _ = env.reset()
        agent.reset(env)
        actions, positions = [], [position_name(env.start_pos)]
        events = []
        env_total = 0.0
        while True:
            action = agent.get_action(obs)
            actions.append("INTERACT" if action == env.Action.INTERACT else position_name(action))
            obs, reward, terminated, _, info = env.step(action)
            env_total += reward
            positions.append(position_name(env.player_pos))
            if info["event"] is not None:
                events.append(info["event"])
            record = agent.update(reward, obs, terminated, learn=False)
            if terminated:
                break
        print(f"task_{task_id:03d} | 成功={terminated} | 步数={env.step_count} | 总收益={record['reward']:.2f}")
        print(f"环境收益={env_total:.2f} | 认知单元={record['cognitive_units']} | 单位认知成本={record['cognitive_cost']:.2f} | 总认知扣款={record['cognitive_penalty']:.2f}")
        print(f"所选 schema: {record['schema']}")
        print(f"事件序列: {events}")
        print(f"动作序列: {actions}")
        print(f"位置序列: {positions}")


if __name__ == "__main__":
    main()

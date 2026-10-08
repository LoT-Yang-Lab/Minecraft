import argparse
from pathlib import Path

import numpy as np

from cognitivemap.agent import HRLAgent, MetaController, SRController
from cognitivemap.task import DeliveryEnv


def main():
    parser = argparse.ArgumentParser(description="用未训练的房间 HRL Agent 执行十个任务")
    parser.add_argument("map_path", nargs="?", type=Path, default=Path("data/maps/rooms_001/map.txt"))
    parser.add_argument("--task-dir", type=Path)
    parser.add_argument("--library", choices=("event", "package", "batch"), default="batch")
    parser.add_argument("--encoding", choices=("allocentric", "egocentric"), default="egocentric")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    task_dir = args.task_dir or args.map_path.parent / "tasks"

    meta = MetaController(
        library=args.library,
        encoding=args.encoding,
        selection_policy="argmax",
        rng=np.random.default_rng(args.seed),
    )
    sr = SRController(rng=np.random.default_rng(args.seed + 1))
    agent = HRLAgent(meta, sr)

    for task_id in range(1, 11):
        env = DeliveryEnv(args.map_path, task_dir / f"task_{task_id:03d}.txt")
        obs, _ = env.reset()
        agent.reset(env)
        actions, positions = [], [f"L{env.start_pos + 1}"]
        options, events = [], []
        total = 0.0
        while True:
            action = agent.get_action(obs)
            actions.append("INTERACT" if action == env.Action.INTERACT else f"L{action + 1}")
            obs, reward, terminated, _, info = env.step(action)
            total += reward
            positions.append(f"L{env.player_pos + 1}")
            if info["event"] is not None:
                events.append(info["event"])
            segment = agent.update(reward, obs, terminated, learn=False)
            if segment is not None:
                options.append(segment["option"])
            if terminated:
                break
        print(f"task_{task_id:03d} | 成功={terminated} | 步数={env.step_count} | 总奖励={total:.2f}")
        print(f"option 序列: {options}")
        print(f"事件序列: {events}")
        print(f"动作序列: {actions}")
        print(f"位置序列: {positions}")


if __name__ == "__main__":
    main()

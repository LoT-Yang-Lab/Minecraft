"""在地图 1 上生成并执行十个取送任务。"""

import random
from pathlib import Path

import numpy as np

from cognitivemap.agent import HRLAgent, MetaController, SRController, build_grid_distance_features, grid_diameter
from cognitivemap.task import DeliveryEnv


def main():
    map_dir = Path(__file__).resolve().parents[1] / "data" / "maps" / "map_001"
    map_path = map_dir / "map.txt"
    task_dir = map_dir / "tasks"
    grid = map_path.read_text(encoding="utf-8").splitlines()
    free = [(row, col) for row, line in enumerate(grid) for col, cell in enumerate(line) if cell == " "]

    rng = random.Random(42)
    names = ("player", "A1", "B1", "A2", "B2")
    for number in range(2, 11):
        positions = rng.sample(free, len(names))
        task_path = task_dir / f"task_{number:03}.txt"
        if not task_path.exists():
            task_path.write_text(
                "".join(f"{name} {row} {col}\n" for name, (row, col) in zip(names, positions)),
                encoding="utf-8",
            )

    weights = np.zeros((6, 11))
    weights[2, 0] = 1  # 固定选择 C3：A1 → A2 → B1 → B2
    meta = MetaController(weights, selection_policy="argmax", rng=np.random.default_rng(0))
    sr = SRController(rng=np.random.default_rng(0))
    agent = HRLAgent(meta, sr)
    distance_scale = grid_diameter(grid)

    for number in range(1, 11):
        task_path = task_dir / f"task_{number:03}.txt"
        env = DeliveryEnv(map_path, task_path, completion_bonus=100, step_cost=2, max_steps=500)
        obs, _ = env.reset()
        features = build_grid_distance_features(env.grid, env.start_pos, env.targets, distance_scale)
        agent.reset(env, features)
        actions = []
        positions = [tuple(obs["player_pos"])]

        while True:
            action = agent.get_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            actions.append(action.name)
            positions.append(tuple(obs["player_pos"]))
            if terminated or truncated:
                break

        print(f"{task_path.name}: {'成功' if terminated else '超时'}, {info['step_count']} 步, reward={reward}")
        print(f"动作序列: {actions}")
        print(f"位置序列: {positions}")
        if truncated:
            raise RuntimeError(f"{task_path.name} 未在 {env.max_steps} 步内完成")

    print("10 个任务全部完成")


if __name__ == "__main__":
    main()

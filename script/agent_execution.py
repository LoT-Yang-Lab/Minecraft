"""多目标 SR 的逐步真实执行与外部轨迹记录。"""

import csv
from pathlib import Path


def run_episode(agent, env, task, learn=True, program=None, features=None, max_steps=None):
    """每步经过环境与Agent；中断不产生整局记录或局末参数更新。"""
    env.start_pos, env.targets = task["start_pos"], task["targets"]
    obs, _ = env.reset()
    agent.reset(env, features=features, program=program)
    actions, events = [], []
    positions = [int(obs["player_pos"])]
    progresses = [tuple(int(stage) for stage in obs["progress"])]
    while max_steps is None or len(actions) < max_steps:
        action = agent.get_action(obs)
        obs, reward, done, _, info = env.step(action)
        record = agent.update(reward, obs, done, learn=learn)
        actions.append(int(action))
        positions.append(int(obs["player_pos"]))
        progresses.append(tuple(int(stage) for stage in obs["progress"]))
        if info["event"] is not None:
            events.append(info["event"])
        if done:
            return {**record, "events": " ".join(events), "actions": actions,
                    "positions": positions, "progresses": progresses}
    raise RuntimeError(f"任务在 {max_steps} 步后仍未完成；未进行局末更新")


def load_tasks(path, env):
    cells = {tuple(cell): i for i, cell in enumerate(env.cells)}
    with Path(path).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    tasks = []
    for row in rows:
        positions = {
            name: cells[int(row[f"{name}_row"]), int(row[f"{name}_col"])]
            for name in ("player", "A1", "A2", "A3", "B1", "B2", "B3")
        }
        tasks.append({
            "row": row,
            "start_pos": positions.pop("player"),
            "targets": positions,
        })
    return tasks

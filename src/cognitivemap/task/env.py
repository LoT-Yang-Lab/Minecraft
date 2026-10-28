import json
from enum import IntEnum
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .grid import build_grid, build_grid_distances


class DeliveryEnv(gym.Env):
    """固定连续格子地图中的三包裹取件、配送环境。"""

    class Action(IntEnum):
        INTERACT = -1

    def __init__(self, layout_path, task, completion_bonus=100, step_cost=0.1):
        layout = json.loads(Path(layout_path).read_text(encoding="utf-8"))
        self.grid = build_grid(layout)
        self.cells, self.distances = build_grid_distances(self.grid)
        self.neighbors = tuple(tuple(np.flatnonzero(row == 1)) for row in self.distances)
        cell_ids = {tuple(cell): index for index, cell in enumerate(self.cells)}
        positions = {
            name: cell_ids[int(task[f"{name}_row"]), int(task[f"{name}_col"])]
            for name in ("player", "A1", "A2", "A3", "B1", "B2", "B3")
        }
        self.start_pos = positions["player"]
        self.targets = {name: positions[name] for name in ("A1", "A2", "A3", "B1", "B2", "B3")}
        self.completion_bonus = completion_bonus
        self.step_cost = step_cost

        count = len(self.cells)
        self.action_space = spaces.Discrete(count + 1, start=-1)
        self.observation_space = spaces.Dict(
            {"player_pos": spaces.Discrete(count), "progress": spaces.MultiDiscrete([3, 3, 3])}
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.player_pos = self.start_pos
        self.progress = (0, 0, 0)
        self.step_count = 0
        return self._get_obs(), {}

    def step(self, action):
        event = None
        if action == self.Action.INTERACT:
            event = self._interact()
        elif action in self.neighbors[self.player_pos]:
            self.player_pos = int(action)

        self.step_count += 1
        terminated = self.progress == (2, 2, 2)
        reward = -self.step_cost
        if terminated:
            reward += self.completion_bonus

        return self._get_obs(), reward, terminated, False, {"event": event, "step_count": self.step_count}

    def _interact(self):
        for i, stage in enumerate(self.progress):
            if stage == 2:
                continue
            event = f"{'A' if stage == 0 else 'B'}{i + 1}"
            if self.player_pos == self.targets[event]:
                progress = list(self.progress)
                progress[i] += 1
                self.progress = tuple(progress)
                return event
        return None

    def _get_obs(self):
        return {"player_pos": self.player_pos, "progress": np.asarray(self.progress, dtype=np.int64)}

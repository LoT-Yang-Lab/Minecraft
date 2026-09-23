from enum import IntEnum

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class DeliveryEnv(gym.Env):
    """两个包裹的取货、送货任务环境。"""

    class Action(IntEnum):
        UP = 0
        DOWN = 1
        LEFT = 2
        RIGHT = 3
        INTERACT = 4

    _MOVE_DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))

    def __init__(self, map_path, task_path, completion_bonus, step_cost, max_steps):
        self._load_map(map_path)
        self._load_task(task_path)

        self.completion_bonus = completion_bonus
        self.step_cost = step_cost
        self.max_steps = max_steps

        self.action_space = spaces.Discrete(len(self.Action))
        self.observation_space = spaces.Dict(
            {
                "player_pos": spaces.MultiDiscrete([self.height, self.width]),
                "progress": spaces.MultiDiscrete([3, 3]),
                "steps_remaining": spaces.Discrete(max_steps + 1),
            }
        )

    def _load_map(self, path):
        with open(path, encoding="utf-8") as f:
            self.grid = f.read().splitlines()

        self.height = len(self.grid)
        self.width = len(self.grid[0])

    def _load_task(self, path):
        positions = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                name, row, col = line.split()
                positions[name] = (int(row), int(col))

        self.start_pos = positions["player"]
        self.targets = {name: positions[name] for name in ("A1", "B1", "A2", "B2")}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.player_pos = self.start_pos
        self.progress = (0, 0)
        self.step_count = 0
        return self._get_obs(), {}

    def step(self, action):
        event = None

        if action in range(self.Action.INTERACT):
            dr, dc = self._MOVE_DELTAS[action]
            row, col = self.player_pos
            next_pos = (row + dr, col + dc)
            nr, nc = next_pos
            if self.grid[nr][nc] != "#":
                self.player_pos = next_pos
        elif action == self.Action.INTERACT:
            event = self._interact()

        self.step_count += 1
        terminated = self.progress == (2, 2)
        truncated = self.step_count >= self.max_steps and not terminated

        reward = 0.0
        if terminated:
            reward = self.completion_bonus - self.step_cost * self.step_count
        elif truncated:
            reward = -self.step_cost * self.step_count

        return self._get_obs(), reward, terminated, truncated, {"event": event, "step_count": self.step_count}

    def _interact(self):
        s1, s2 = self.progress

        if self.player_pos == self.targets["A1"] and s1 == 0:
            self.progress = (1, s2)
            return "A1"
        if self.player_pos == self.targets["B1"] and s1 == 1:
            self.progress = (2, s2)
            return "B1"
        if self.player_pos == self.targets["A2"] and s2 == 0:
            self.progress = (s1, 1)
            return "A2"
        if self.player_pos == self.targets["B2"] and s2 == 1:
            self.progress = (s1, 2)
            return "B2"

        return None

    def _get_obs(self):
        return {
            "player_pos": np.asarray(self.player_pos, dtype=np.int64),
            "progress": np.asarray(self.progress, dtype=np.int64),
            "steps_remaining": self.max_steps - self.step_count,
        }

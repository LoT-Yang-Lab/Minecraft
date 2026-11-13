"""历史单目标执行模型，仅供旧分析显式导入。"""

import numpy as np

from cognitivemap.task import DeliveryEnv

from .features import build_schema_features
from .schemas import SCHEMA_UNITS, eligible_goals


class HRLAgent:
    """入口选择 schema；meta=None 为固定 Free-only，共用目标选择与 SR 导航。"""

    def __init__(self, meta_controller, sr_controller, cognitive_cost=0.02,
                 goal_temperature=None, reward_mode="environment"):
        self.meta = meta_controller
        self.sr = sr_controller
        self.cognitive_cost = cognitive_cost
        self.goal_temperature = goal_temperature
        self.reward_mode = reward_mode

    def reset(self, env, cognitive_cost=None, schema=None, features=None):
        if cognitive_cost is not None:
            self.cognitive_cost = cognitive_cost
        self.targets = env.targets
        self.distances = env.distances
        self.sr.reset(env.neighbors)
        self.schema = "Free" if self.meta is None else schema
        self.goal = None
        self.package = None
        self.features = None if features is None else np.array(features, dtype=np.float64, copy=True)
        if self.meta is not None and self.meta.feature_set == "room3" and features is None:
            raise ValueError("room3 需要通过 reset(env, features=...) 传入初始房间距离特征")
        self.start_pos = None
        self.start_progress = None
        self.predicted = None
        self.cognitive_units = 0
        self.cognitive_penalty = 0.0
        self.reward = 0.0
        self.steps = 0
        self.movement_steps = 0
        self.last_action = None

    def get_action(self, obs):
        room = int(obs["player_pos"])
        if self.start_pos is None:
            if self.meta is not None and self.features is None:
                self.features = build_schema_features(
                    self.distances, self.targets, obs["progress"], self.cognitive_cost,
                    feature_set=self.meta.feature_set,
                )
            if self.schema is None:
                self.schema = self.meta.select_schema(self.features)
            self.cognitive_units = SCHEMA_UNITS[self.schema]
            self.cognitive_penalty = (0.0 if self.reward_mode == "movement"
                                      else self.cognitive_cost * self.cognitive_units)
            self.reward = -self.cognitive_penalty
            self.start_pos = room
            self.start_progress = tuple(int(stage) for stage in obs["progress"])
            if self.meta is not None:
                self.predicted = float(self.meta.get_values(self.features)[self.meta.schemas.index(self.schema)])

        if self.goal is None:
            goals = eligible_goals(self.schema, obs["progress"], self.package)
            probs = self.sr.get_goal_probs(room, [self.targets[goal] for goal in goals],
                                           temperature=self.goal_temperature)
            selected = (self.sr.rng.choice(np.flatnonzero(probs)) if self.goal_temperature is None
                        else self.sr.rng.choice(len(goals), p=probs))
            self.goal = goals[int(selected)]
            if self.schema == "Package-all":
                self.package = int(self.goal[1]) - 1

        target = self.targets[self.goal]
        self.last_action = (DeliveryEnv.Action.INTERACT if room == target
                            else self.sr.get_action(obs, target))
        return self.last_action

    def update(self, reward, obs, terminated, learn=True):
        moved = int(self.last_action != DeliveryEnv.Action.INTERACT)
        self.movement_steps += moved
        self.reward += -moved if self.reward_mode == "movement" else reward
        self.steps += 1
        stage = 1 if self.goal[0] == "A" else 2
        if obs["progress"][int(self.goal[1]) - 1] >= stage:
            self.goal = None
        if self.package is not None and obs["progress"][self.package] == 2:
            self.package = None
        if not terminated:
            return None

        error = (self.meta.update(self.schema, self.features, self.reward)
                 if learn and self.meta is not None else None)
        return {
            "schema": self.schema,
            "start_pos": self.start_pos,
            "start_progress": self.start_progress,
            "end_pos": int(obs["player_pos"]),
            "end_progress": tuple(int(stage) for stage in obs["progress"]),
            "reward": self.reward,
            "cognitive_units": self.cognitive_units,
            "cognitive_cost": self.cognitive_cost,
            "cognitive_penalty": self.cognitive_penalty,
            "steps": self.steps,
            "movement_steps": self.movement_steps,
            "predicted": self.predicted,
            "prediction_error": error,
        }

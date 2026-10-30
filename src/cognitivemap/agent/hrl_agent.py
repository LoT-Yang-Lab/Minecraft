import numpy as np

from cognitivemap.task import DeliveryEnv

from .features import build_schema_features
from .schemas import SCHEMA_UNITS, eligible_goals


class HRLAgent:
    """入口选择 schema，按规则与 SR 价值选目标，固定 SR 负责导航。"""

    def __init__(self, meta_controller, sr_controller, cognitive_cost=0.02):
        self.meta = meta_controller
        self.sr = sr_controller
        self.cognitive_cost = cognitive_cost

    def reset(self, env, cognitive_cost=None, schema=None):
        if cognitive_cost is not None:
            self.cognitive_cost = cognitive_cost
        self.targets = env.targets
        self.distances = env.distances
        self.sr.reset(env.neighbors)
        self.schema = schema
        self.goal = None
        self.package = None
        self.features = None
        self.start_pos = None
        self.start_progress = None
        self.predicted = None
        self.cognitive_units = 0
        self.cognitive_penalty = 0.0
        self.reward = 0.0
        self.steps = 0

    def get_action(self, obs):
        room = int(obs["player_pos"])
        if self.features is None:
            self.features = build_schema_features(
                self.distances, self.targets, obs["progress"], self.cognitive_cost,
                feature_set=self.meta.feature_set,
            )
            if self.schema is None:
                self.schema = self.meta.select_schema(self.features)
            self.cognitive_units = SCHEMA_UNITS[self.schema]
            self.cognitive_penalty = self.cognitive_cost * self.cognitive_units
            self.reward = -self.cognitive_penalty
            self.start_pos = room
            self.start_progress = tuple(int(stage) for stage in obs["progress"])
            self.predicted = float(self.meta.get_values(self.features)[self.meta.schemas.index(self.schema)])

        if self.goal is None:
            goals = eligible_goals(self.schema, obs["progress"], self.package)
            values = self.sr.get_goal_values(room, [self.targets[goal] for goal in goals])
            best = np.flatnonzero(np.isclose(values, values.max(), rtol=0, atol=1e-10))
            self.goal = goals[int(self.sr.rng.choice(best))]
            if self.schema == "Package-all":
                self.package = int(self.goal[1]) - 1

        target = self.targets[self.goal]
        return DeliveryEnv.Action.INTERACT if room == target else self.sr.get_action(obs, target)

    def update(self, reward, obs, terminated, learn=True):
        self.reward += reward
        self.steps += 1
        stage = 1 if self.goal[0] == "A" else 2
        if obs["progress"][int(self.goal[1]) - 1] >= stage:
            self.goal = None
        if self.package is not None and obs["progress"][self.package] == 2:
            self.package = None
        if not terminated:
            return None

        error = self.meta.update(self.schema, self.features, self.reward) if learn else None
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
            "predicted": self.predicted,
            "prediction_error": error,
        }

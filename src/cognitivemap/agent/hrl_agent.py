import numpy as np

from cognitivemap.task import DeliveryEnv

from .features import build_schema_features
from .schemas import SCHEMAS, eligible_goals


class HRLAgent:
    """入口选择 schema，按规则与 SR 价值选目标，固定 SR 负责导航。"""

    def __init__(self, meta_controller, sr_controller, schema_cost=0.0):
        self.meta = meta_controller
        self.sr = sr_controller
        self.schema_cost = schema_cost

    def reset(self, env):
        self.targets = env.targets
        self.distances = env.distances
        self.sr.reset(env.neighbors)
        self.schema = None
        self.goal = None
        self.package = None
        self.features = None
        self.start_pos = None
        self.start_progress = None
        self.predicted = None
        self.reward = 0.0
        self.steps = 0

    def get_action(self, obs):
        room = int(obs["player_pos"])
        if self.schema is None:
            self.features = build_schema_features(self.distances, self.targets, obs["progress"])
            self.schema = self.meta.select_schema(self.features)
            self.reward = -self.schema_cost
            self.start_pos = room
            self.start_progress = tuple(int(stage) for stage in obs["progress"])
            self.predicted = float(self.meta.weights[SCHEMAS.index(self.schema)] @ self.features)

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
            "schema_cost": self.schema_cost,
            "steps": self.steps,
            "predicted": self.predicted,
            "prediction_error": error,
        }

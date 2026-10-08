import numpy as np

from cognitivemap.task import DeliveryEnv

from .features import build_room_distance_features
from .options import eligible_goals


class HRLAgent:
    """连接 option 选择、内部目标推进、单目标导航与交互。"""

    def __init__(self, meta_controller, sr_controller, option_cost=1.0):
        self.meta = meta_controller
        self.sr = sr_controller
        self.option_cost = option_cost

    def reset(self, env):
        self.targets = env.targets
        self.distances = env.distances
        self.sr.reset(env.neighbors)
        self.option = None
        self.goal = None
        self.features = None
        self.start_pos = None
        self.start_progress = None
        self.predicted = None
        self.reward = 0.0
        self.steps = 0

    def get_action(self, obs):
        room = int(obs["player_pos"])
        if self.option is None:
            self.features = build_room_distance_features(
                self.distances, room, self.targets, obs["progress"], self.meta.encoding
            )
            self.option = self.meta.select_option(self.features, obs["progress"])
            self.reward = -self.option_cost
            self.start_pos = room
            self.start_progress = tuple(int(stage) for stage in obs["progress"])
            self.predicted = float(self.meta.weights[self.meta.options.index(self.option)] @ self.features)

        if self.goal is None:
            goals = eligible_goals(self.option, obs["progress"])
            if len(goals) == 1:
                self.goal = goals[0]
            else:
                distances = self.distances[room, [self.targets[goal] for goal in goals]]
                best = np.flatnonzero(distances == distances.min())
                self.goal = goals[int(self.sr.rng.choice(best))]

        target = self.targets[self.goal]
        return DeliveryEnv.Action.INTERACT if room == target else self.sr.get_action(obs, target)

    def update(self, reward, obs, terminated, learn=True):
        self.reward += reward
        self.steps += 1
        stage = 1 if self.goal[0] == "A" else 2
        if obs["progress"][int(self.goal[1]) - 1] >= stage:
            self.goal = None

        if eligible_goals(self.option, obs["progress"]):
            return None

        next_features = None
        if not terminated:
            next_features = build_room_distance_features(
                self.distances, int(obs["player_pos"]), self.targets, obs["progress"], self.meta.encoding
            )
        error = None
        if learn:
            error = self.meta.update(
                self.option, self.features, self.reward, next_features, obs["progress"], terminated
            )
        segment = {
            "option": self.option,
            "start_pos": self.start_pos,
            "start_progress": self.start_progress,
            "end_pos": int(obs["player_pos"]),
            "end_progress": tuple(int(item) for item in obs["progress"]),
            "reward": self.reward,
            "option_cost": self.option_cost,
            "steps": self.steps,
            "predicted": self.predicted,
            "td_error": error,
        }
        self.option = None
        self.goal = None
        self.reward = 0.0
        self.steps = 0
        return segment

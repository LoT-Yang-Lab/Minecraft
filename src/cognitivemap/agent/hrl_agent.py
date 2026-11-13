import numpy as np

from cognitivemap.task import DeliveryEnv

from .programs import frontier


class HRLAgent:
    """开局选择程序；整个可执行前沿共同控制运动，局末更新一次。"""

    def __init__(self, meta_controller, sr_controller):
        self.meta = meta_controller
        self.sr = sr_controller

    def reset(self, env, features=None, program=None):
        self.targets = env.targets
        self.sr.reset(env.neighbors)
        self.features = None if features is None else np.array(features, dtype=np.float64, copy=True)
        self.program = "Unigram" if self.meta is None else program
        self.item = None
        self.progress = tuple(int(stage) for stage in env.progress)
        self.start_pos = None
        self.start_progress = None
        self.predicted = None
        self.reward = 0.0
        self.steps = 0
        self.movement_steps = 0
        self.last_action = None

    def get_action(self, obs):
        pos = int(obs["player_pos"])
        if self.start_pos is None:
            if self.program is None:
                self.program = self.meta.select_program(self.features)
            self.start_pos = pos
            self.start_progress = tuple(int(stage) for stage in obs["progress"])
            if self.meta is not None:
                index = self.meta.programs.index(self.program)
                self.predicted = float(self.meta.get_values(self.features)[index])

        events = frontier(self.program, obs["progress"], self.item)
        targets = [self.targets[event] for event in events]
        self.last_action = (DeliveryEnv.Action.INTERACT if pos in targets
                            else self.sr.get_action(obs, targets))
        return self.last_action

    def update(self, reward, obs, terminated, learn=True):
        self.reward += reward
        self.steps += 1
        self.movement_steps += int(self.last_action != DeliveryEnv.Action.INTERACT)
        progress = tuple(int(stage) for stage in obs["progress"])
        if self.program == "Package":
            for i, (before, after) in enumerate(zip(self.progress, progress)):
                if before == 0 and after == 1:
                    self.item = i
                elif before == 1 and after == 2:
                    self.item = None
        self.progress = progress
        if not terminated:
            return None

        error = (self.meta.update(self.program, self.reward, self.features)
                 if learn and self.meta is not None else None)
        return {
            "program": self.program,
            "start_pos": self.start_pos,
            "start_progress": self.start_progress,
            "end_pos": int(obs["player_pos"]),
            "end_progress": progress,
            "reward": self.reward,
            "steps": self.steps,
            "movement_steps": self.movement_steps,
            "predicted": self.predicted,
            "prediction_error": error,
        }

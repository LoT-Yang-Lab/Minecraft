from cognitivemap.task import DeliveryEnv


class HRLAgent:
    """连接 Meta 选序、SR 导航和目标交互。"""

    def __init__(self, meta_controller, sr_controller):
        self.meta = meta_controller
        self.sr = sr_controller
        self.targets = None

    def reset(self, env, features):
        self.targets = env.targets
        self.sr.reset(env.grid)
        self.meta.select_pattern(features)

    def get_action(self, obs):
        goal = self.meta.get_goal(obs)
        if goal is None:
            return None

        target_pos = self.targets[goal]
        if tuple(obs["player_pos"]) == target_pos:
            return DeliveryEnv.Action.INTERACT
        return self.sr.get_action(obs, target_pos)

    def update(self, reward):
        self.meta.update(reward)

import numpy as np


class SRController:
    """以共享的房间 SR 和固定 softmax 策略追踪单个目标。"""

    def __init__(self, gamma=0.9, temperature=0.01, action_cost=0.0, rng=None):
        self.gamma = gamma
        self.temperature = temperature
        self.action_cost = action_cost
        self.rng = rng if rng is not None else np.random.default_rng()

    def reset(self, neighbors):
        self.neighbors = tuple(np.asarray(items, dtype=np.int64) for items in neighbors)
        count = len(self.neighbors)
        self.transition_matrix = np.zeros((count, count))
        for room, rooms in enumerate(self.neighbors):
            self.transition_matrix[room, rooms] = 1 / len(rooms)

        identity = np.eye(count)
        self.sr_matrix = np.linalg.solve(identity - self.gamma * self.transition_matrix, identity)
        self.H = self.sr_matrix / np.diag(self.sr_matrix)[None, :]

    def get_action_probs(self, player_pos, target_pos):
        scores = -self.action_cost + self.gamma * self.H[self.neighbors[player_pos], target_pos]
        logits = (scores - scores.max()) / self.temperature
        probs = np.exp(logits)
        return probs / probs.sum()

    def get_action(self, obs, target_pos):
        room = int(obs["player_pos"])
        return int(self.rng.choice(self.neighbors[room], p=self.get_action_probs(room, target_pos)))

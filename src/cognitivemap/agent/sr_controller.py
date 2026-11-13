import numpy as np


class SRController:
    """从固定 SR 读出目标集合的首达评分，按 softmax 选择移动。"""

    def __init__(self, gamma=0.9, beta=10.0, goal_reward=1.0, rng=None):
        self.gamma = gamma
        self.beta = beta
        self.goal_reward = goal_reward
        self.rng = rng if rng is not None else np.random.default_rng()
        self.key = None

    def reset(self, neighbors):
        graph = tuple(tuple(items) for items in neighbors)
        key = (graph, self.gamma)
        if key == self.key:
            return
        self.neighbors = tuple(np.asarray(items, dtype=np.int64) for items in graph)
        count = len(self.neighbors)
        self.transition_matrix = np.zeros((count, count))
        for room, rooms in enumerate(self.neighbors):
            self.transition_matrix[room, rooms] = 1 / len(rooms)

        identity = np.eye(count)
        self.sr_matrix = np.linalg.solve(identity - self.gamma * self.transition_matrix, identity)
        self.hitting_key = None
        self.hitting_values = None
        self.key = key

    def get_hitting_values(self, target_positions):
        """计算首次到达任一允许目标的折扣评分，复用当前目标集合。"""
        key = tuple(sorted(set(target_positions)))
        if key != self.hitting_key:
            targets = np.asarray(key, dtype=np.int64)
            block = self.sr_matrix[np.ix_(targets, targets)]
            weights = np.linalg.solve(block, np.ones(len(targets)))
            self.hitting_values = self.sr_matrix[:, targets] @ weights
            self.hitting_key = key
        return self.hitting_values

    def get_action_probs(self, player_pos, target_positions):
        """返回当前可走邻居的动作概率，顺序与 neighbors 一致。"""
        values = self.get_hitting_values(target_positions)
        q = self.goal_reward * self.gamma * values[self.neighbors[player_pos]]
        probs = np.exp(self.beta * (q - q.max()))
        return probs / probs.sum()

    def get_action(self, obs, target_positions):
        room = int(obs["player_pos"])
        return int(self.rng.choice(self.neighbors[room], p=self.get_action_probs(room, target_positions)))

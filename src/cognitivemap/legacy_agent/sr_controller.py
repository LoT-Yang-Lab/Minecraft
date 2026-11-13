"""历史单目标执行模型，仅供旧分析显式导入。"""

import numpy as np


class SRController:
    """根据单目标奖励读出 SR 价值，并选择 Q 最大的邻居。"""

    def __init__(self, gamma=0.9, action_cost=0.1, goal_reward=1.0, rng=None):
        self.gamma = gamma
        self.action_cost = action_cost
        self.goal_reward = goal_reward
        self.rng = rng if rng is not None else np.random.default_rng()
        self.key = None

    def reset(self, neighbors):
        graph = tuple(tuple(items) for items in neighbors)
        key = (graph, self.gamma, self.action_cost, self.goal_reward)
        if key == self.key:
            return
        self.neighbors = tuple(np.asarray(items, dtype=np.int64) for items in graph)
        count = len(self.neighbors)
        self.transition_matrix = np.zeros((count, count))
        for room, rooms in enumerate(self.neighbors):
            self.transition_matrix[room, rooms] = 1 / len(rooms)

        identity = np.eye(count)
        self.sr_matrix = np.linalg.solve(identity - self.gamma * self.transition_matrix, identity)
        self.action_probs = [[None] * count for _ in range(count)]
        for goal in range(count):
            reward = np.zeros(count)
            reward[goal] = self.goal_reward
            values = self.sr_matrix @ reward
            for room, neighbors in enumerate(self.neighbors):
                # V 包含当前状态奖励，Q 使用同一奖励时点。
                q = reward[room] - self.action_cost + self.gamma * values[neighbors]
                best = np.isclose(q, q.max(), rtol=0, atol=1e-10)
                self.action_probs[room][goal] = best / best.sum()
        self.key = key

    def get_goal_values(self, player_pos, target_positions):
        """分别读出各单目标奖励的当前状态价值，不合并候选奖励。"""
        return self.goal_reward * self.sr_matrix[player_pos, target_positions]

    def get_goal_probs(self, player_pos, target_positions, temperature=None):
        """固定事件策略；温度为 None 时沿用最大价值并列均分。"""
        values = self.get_goal_values(player_pos, target_positions)
        if temperature is None:
            best = np.isclose(values, values.max(), rtol=0, atol=1e-10)
            return best / best.sum()
        probs = np.exp((values - values.max()) / temperature)
        return probs / probs.sum()

    def get_action_probs(self, player_pos, target_pos):
        """最大 Q 的动作均匀分配概率，供执行和 normative 基准共同使用。"""
        return self.action_probs[player_pos][target_pos]

    def get_action(self, obs, target_pos):
        room = int(obs["player_pos"])
        return int(self.rng.choice(self.neighbors[room], p=self.get_action_probs(room, target_pos)))

import numpy as np

from cognitivemap.task import DeliveryEnv


class SRController:
    """用固定参考策略的后继表示选择导航动作。"""

    def __init__(self, gamma=0.9, temperature=0.01, action_cost=0.0, goal_reward=1.0, rng=None):
        self.gamma = gamma
        self.temperature = temperature
        self.action_cost = action_cost
        self.goal_reward = goal_reward
        self.rng = rng if rng is not None else np.random.default_rng()

    def reset(self, grid):
        self.states = [(row, col) for row, line in enumerate(grid) for col, cell in enumerate(line) if cell == " "]
        self.state_to_index = {pos: i for i, pos in enumerate(self.states)}

        next_indices = []
        for row, col in self.states:
            moves = []
            for dr, dc in DeliveryEnv._MOVE_DELTAS:
                next_pos = (row + dr, col + dc)
                nr, nc = next_pos
                if grid[nr][nc] == "#":
                    next_pos = (row, col)
                moves.append(self.state_to_index[next_pos])
            next_indices.append(moves)

        self.next_indices = np.asarray(next_indices, dtype=np.int64)
        count = len(self.states)
        self.transition_matrix = np.zeros((count, count), dtype=np.float64)
        for i, moves in enumerate(self.next_indices):
            for next_i in moves:
                self.transition_matrix[i, next_i] += 0.25

        identity = np.eye(count)
        self.sr_matrix = np.linalg.solve(identity - self.gamma * self.transition_matrix, identity)

    def get_action(self, obs, target_pos):
        pos = tuple(obs["player_pos"])
        target = self.state_to_index[target_pos]
        reward = np.zeros(len(self.states))
        reward[target] = self.goal_reward
        value = self.sr_matrix @ reward

        next_indices = self.next_indices[self.state_to_index[pos]]
        scores = reward[next_indices] + self.gamma * value[next_indices] - self.action_cost
        logits = scores / self.temperature
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        return DeliveryEnv.Action(int(self.rng.choice(DeliveryEnv.Action.INTERACT, p=probs)))

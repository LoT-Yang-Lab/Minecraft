import numpy as np

from .patterns import PATTERNS


class MetaController:
    """为每局选择固定事件顺序，并跟踪当前目标。"""

    def __init__(self, weights, selection_policy="softmax", temperature=1.0, epsilon=0.0, rng=None):
        self.weights = np.asarray(weights, dtype=np.float64)
        self.selection_policy = selection_policy
        self.temperature = temperature
        self.epsilon = epsilon
        self.rng = rng if rng is not None else np.random.default_rng()
        self.pattern_id = None
        self.goal_index = 0

    def select_pattern(self, features):
        values = self.weights @ features

        if self.selection_policy == "softmax":
            logits = values / self.temperature
            logits -= logits.max()
            probs = np.exp(logits)
            probs /= probs.sum()
            self.pattern_id = int(self.rng.choice(len(PATTERNS), p=probs))
        elif self.selection_policy == "epsilon_greedy" and self.rng.random() < self.epsilon:
            self.pattern_id = int(self.rng.choice(len(PATTERNS)))
        elif self.selection_policy in ("argmax", "epsilon_greedy"):
            best = np.flatnonzero(values == values.max())
            self.pattern_id = int(self.rng.choice(best))
        else:
            raise ValueError(f"Unknown selection policy: {self.selection_policy}")

        self.goal_index = 0
        return PATTERNS[self.pattern_id]

    def get_goal(self, obs):
        pattern = PATTERNS[self.pattern_id]
        if self.goal_index == len(pattern):
            return None

        goal = pattern[self.goal_index]
        package = int(goal[1]) - 1
        stage = 1 if goal[0] == "A" else 2
        if obs["progress"][package] >= stage:
            self.goal_index += 1

        return pattern[self.goal_index] if self.goal_index < len(pattern) else None

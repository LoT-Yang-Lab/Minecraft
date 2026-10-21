import numpy as np

from .schemas import SCHEMAS


class MetaController:
    """每局选择一次 schema，用实际整局收益回归其入口价值。"""

    def __init__(self, weights=None, selection_policy="ucb", epsilon=0.1, beta=100.0,
                 temperature=1.0, ridge=1e-3, rng=None):
        self.weights = np.zeros((len(SCHEMAS), 5)) if weights is None else np.asarray(weights, dtype=np.float64)
        self.selection_policy = selection_policy
        self.epsilon = epsilon
        self.beta = beta
        self.temperature = temperature
        self.ridge = ridge
        self.rng = rng if rng is not None else np.random.default_rng()
        self.counts = np.zeros(len(SCHEMAS), dtype=np.int64)
        self.samples = [[] for _ in SCHEMAS]

    def select_schema(self, features):
        values = self.weights @ features
        if self.selection_policy == "ucb":
            values += self.beta * np.sqrt(np.log1p(self.counts.sum()) / (1 + self.counts))
        if self.selection_policy == "softmax":
            logits = (values - values.max()) / self.temperature
            probs = np.exp(logits)
            selected = self.rng.choice(len(SCHEMAS), p=probs / probs.sum())
        elif self.selection_policy in ("epsilon_greedy", "ucb") and self.rng.random() < self.epsilon:
            selected = self.rng.choice(len(SCHEMAS))
        elif self.selection_policy in ("argmax", "epsilon_greedy", "ucb"):
            best = np.flatnonzero(np.isclose(values, values.max(), rtol=0, atol=1e-10))
            selected = self.rng.choice(best)
        else:
            raise ValueError(f"Unknown selection policy: {self.selection_policy}")
        return SCHEMAS[int(selected)]

    def update(self, schema, features, reward):
        index = SCHEMAS.index(schema)
        error = float(reward - self.weights[index] @ features)
        self.samples[index].append((features.copy(), reward))
        self.counts[index] += 1
        return error

    def fit(self):
        """对累计实际收益做一次 ridge 回归，返回训练样本平均绝对误差。"""
        residual, count = 0.0, 0
        for index, samples in enumerate(self.samples):
            if not samples:
                continue
            features, rewards = zip(*samples)
            x, y = np.asarray(features), np.asarray(rewards, dtype=np.float64)
            self.weights[index] = np.linalg.solve(x.T @ x + self.ridge * np.eye(5), x.T @ y)
            residual += np.abs(y - x @ self.weights[index]).sum()
            count += len(y)
        return float(residual / count)

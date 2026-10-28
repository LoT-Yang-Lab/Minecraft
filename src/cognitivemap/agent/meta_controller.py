import numpy as np

from .features import RBF_CENTERS, VALUE_FEATURE_NAMES, build_value_features
from .schemas import AGENT_SCHEMAS


class MetaController:
    """每局选择一次 schema，用实际整局收益回归其入口价值。"""

    def __init__(self, weights=None, selection_policy="ucb", epsilon=0.1, beta=100.0,
                 temperature=1.0, ridge=1e-3, rng=None, library="all", value_model="linear"):
        self.library = library
        self.schemas = AGENT_SCHEMAS[library]
        self.value_model = value_model
        size = build_value_features(np.zeros(5), value_model).shape[-1]
        self.feature_names = VALUE_FEATURE_NAMES
        if value_model == "rbf":
            self.feature_names += tuple(f"RBF_{a:g}_{b:g}_{p:g}" for a, b, p in RBF_CENTERS)
        self.weights = (np.zeros((len(self.schemas), size)) if weights is None
                        else np.array(weights, dtype=np.float64, copy=True))
        self.selection_policy = selection_policy
        self.epsilon = epsilon
        self.beta = beta
        self.temperature = temperature
        self.ridge = ridge
        self.rng = rng if rng is not None else np.random.default_rng()
        self.counts = np.zeros(len(self.schemas), dtype=np.int64)
        self.gram = np.zeros((len(self.schemas), size, size))
        self.target = np.zeros((len(self.schemas), size))
        self.reward_square = np.zeros(len(self.schemas))

    def get_values(self, features):
        """由原始五维入口特征预测各 schema 的整局收益，支持批次。"""
        return build_value_features(features, self.value_model) @ self.weights.T

    def select_schema(self, features):
        values = self.get_values(features)
        if self.selection_policy == "ucb":
            values += self.beta * np.sqrt(np.log1p(self.counts.sum()) / (1 + self.counts))
        if self.selection_policy == "softmax":
            logits = (values - values.max()) / self.temperature
            probs = np.exp(logits)
            selected = self.rng.choice(len(self.schemas), p=probs / probs.sum())
        elif self.selection_policy in ("epsilon_greedy", "ucb") and self.rng.random() < self.epsilon:
            selected = self.rng.choice(len(self.schemas))
        elif self.selection_policy in ("argmax", "epsilon_greedy", "ucb"):
            best = np.flatnonzero(np.isclose(values, values.max(), rtol=0, atol=1e-10))
            selected = self.rng.choice(best)
        else:
            raise ValueError(f"Unknown selection policy: {self.selection_policy}")
        return self.schemas[int(selected)]

    def update(self, schema, features, reward):
        index = self.schemas.index(schema)
        features = build_value_features(features, self.value_model)
        error = float(reward - self.weights[index] @ features)
        self.gram[index] += np.outer(features, features)
        self.target[index] += features * reward
        self.reward_square[index] += reward ** 2
        self.counts[index] += 1
        return error

    def fit(self):
        """用累计统计做 ridge 回归，返回全部已观察样本的均方根误差。"""
        residual = 0.0
        for index, count in enumerate(self.counts):
            if not count:
                continue
            gram, target = self.gram[index], self.target[index]
            weights = np.linalg.solve(gram + self.ridge * np.eye(len(self.feature_names)), target)
            self.weights[index] = weights
            residual += self.reward_square[index] - 2 * weights @ target + weights @ gram @ weights
        # 近乎精确拟合时，平方和相减可能产生极小的负舍入误差。
        return float(np.sqrt(max(residual, 0.0) / self.counts.sum()))

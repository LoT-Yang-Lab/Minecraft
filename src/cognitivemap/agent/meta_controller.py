import numpy as np

from .features import RELATION_FEATURE_NAMES, SPATIAL_FEATURE_NAMES, VALUE_FEATURE_NAMES
from .schemas import AGENT_SCHEMAS


class MetaController:
    """每局选择一次 schema，用实际整局收益在线学习线性入口价值。"""

    def __init__(self, weights=None, selection_policy="ucb", epsilon=0.1, beta=100.0,
                 temperature=1.0, rng=None, library="all", feature_set="aggregate3", alpha=0.01):
        self.library = library
        self.schemas = AGENT_SCHEMAS[library]
        self.alpha = alpha
        self.feature_set = feature_set
        self.feature_names = {"aggregate3": VALUE_FEATURE_NAMES, "spatial3": SPATIAL_FEATURE_NAMES,
                              "relations9": RELATION_FEATURE_NAMES}[feature_set]
        self.selection_policy = selection_policy
        self.epsilon = epsilon
        self.beta = beta
        self.temperature = temperature
        self.rng = rng if rng is not None else np.random.default_rng()
        self.counts = np.zeros(len(self.schemas), dtype=np.int64)
        self.weights = (np.zeros((len(self.schemas), len(self.feature_names))) if weights is None
                        else np.array(weights, dtype=np.float64, copy=True))

    def get_values(self, features):
        """线性预测各 schema 的整局收益，支持单任务和批次输入。"""
        return np.asarray(features, dtype=np.float64) @ self.weights.T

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
        """每局反馈后只更新实际执行的 schema 参数，返回更新前的预测误差。"""
        index = self.schemas.index(schema)
        features = np.asarray(features, dtype=np.float64)
        error = float(reward - self.get_values(features)[index])
        self.weights[index] += self.alpha * error * features
        self.counts[index] += 1
        return error

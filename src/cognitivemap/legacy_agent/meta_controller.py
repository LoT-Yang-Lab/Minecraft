"""历史单目标执行模型，仅供旧分析显式导入。"""

import numpy as np

from .features import RELATION_FEATURE_NAMES, ROOM_FEATURE_NAMES, SPATIAL_FEATURE_NAMES, VALUE_FEATURE_NAMES
from .schemas import AGENT_SCHEMAS


class MetaController:
    """每局选择一次 schema，以线性或表格价值学习实际收益。"""

    def __init__(self, weights=None, selection_policy="ucb", epsilon=0.1, beta=100.0,
                 temperature=1.0, rng=None, library="all", feature_set="aggregate3", alpha=0.01,
                 rbf_centers=None, rbf_width=1.0, value_model="linear", initial_value=0.0):
        self.library = library
        self.schemas = AGENT_SCHEMAS[library]
        self.alpha = alpha
        self.value_model = value_model
        self.initial_value = initial_value
        self.feature_set = feature_set
        self.feature_names = {"aggregate3": VALUE_FEATURE_NAMES, "spatial3": SPATIAL_FEATURE_NAMES,
                              "relations9": RELATION_FEATURE_NAMES, "room3": ROOM_FEATURE_NAMES}[feature_set]
        self.rbf_centers = (None if rbf_centers is None
                            else np.array(rbf_centers, dtype=np.float64, copy=True))
        self.rbf_width = rbf_width
        if self.rbf_centers is not None:
            self.feature_names += tuple(f"RBF_{i + 1}" for i in range(len(self.rbf_centers)))
        self.selection_policy = selection_policy
        self.epsilon = epsilon
        self.beta = beta
        self.temperature = temperature
        self.rng = rng if rng is not None else np.random.default_rng()
        self.counts = np.zeros(len(self.schemas), dtype=np.int64)
        if value_model == "linear":
            self.weights = (np.zeros((len(self.schemas), len(self.feature_names))) if weights is None
                            else np.array(weights, dtype=np.float64, copy=True))
        elif value_model == "tabular":
            self.q_table = {}
        else:
            raise ValueError(f"Unknown value model: {value_model}")

    def encode_features(self, features):
        """保留输入，按不含偏置的特征追加固定高斯基函数。"""
        features = np.asarray(features, dtype=np.float64)
        if self.rbf_centers is None:
            return features
        start = 0 if self.feature_set == "room3" else 1
        delta = features[..., None, start:] - self.rbf_centers
        rbf = np.exp(-np.sum(delta ** 2, axis=-1) / (2 * self.rbf_width ** 2))
        return np.concatenate((features, rbf), axis=-1)

    def get_values(self, features):
        """预测各 schema 的整局收益，支持单任务和批次原始输入。"""
        if self.value_model == "linear":
            return self.encode_features(features) @ self.weights.T
        features = np.asarray(features, dtype=np.float64)
        values = [self.q_table.get(tuple(np.round(row, 12)), np.full(len(self.schemas), self.initial_value))
                  for row in features.reshape(-1, features.shape[-1])]
        return np.asarray(values, dtype=np.float64).reshape(features.shape[:-1] + (len(self.schemas),))

    def get_schema_probs(self, features):
        """只读查询各 schema 的选择概率，支持单任务和批次。"""
        values = self.get_values(features)
        if self.selection_policy == "ucb":
            values += self.beta * np.sqrt(np.log1p(self.counts.sum()) / (1 + self.counts))
        if self.selection_policy == "softmax":
            logits = (values - values.max(axis=-1, keepdims=True)) / self.temperature
            probs = np.exp(logits)
            return probs / probs.sum(axis=-1, keepdims=True)
        if self.selection_policy in ("argmax", "epsilon_greedy", "ucb"):
            best = np.isclose(values, values.max(axis=-1, keepdims=True), rtol=0, atol=1e-10)
            probs = best / best.sum(axis=-1, keepdims=True)
            if self.selection_policy in ("epsilon_greedy", "ucb"):
                probs = (1 - self.epsilon) * probs + self.epsilon / len(self.schemas)
            return probs
        raise ValueError(f"Unknown selection policy: {self.selection_policy}")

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
        if self.value_model == "linear":
            features = self.encode_features(features)
            self.weights[index] += self.alpha * error * features
        else:
            # 合并 CSV 序列化与重新计算均值产生的浮点末位差异。
            key = tuple(np.round(features, 12))
            if key not in self.q_table:
                self.q_table[key] = np.full(len(self.schemas), self.initial_value, dtype=np.float64)
            self.q_table[key][index] += self.alpha * error
        self.counts[index] += 1
        return error

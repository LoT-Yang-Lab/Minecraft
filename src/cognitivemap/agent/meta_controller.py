import numpy as np

from .programs import PROGRAMS


class MetaController:
    """开局选择一个程序，局末用真实回报更新线性价值或直接Q。"""

    def __init__(self, value_model="linear", alpha=0.01, beta=1.0,
                 weights=None, q_values=None, rng=None, initial_value=0.0):
        self.programs = PROGRAMS
        self.value_model = value_model
        self.alpha = alpha
        self.beta = beta
        self.rng = rng if rng is not None else np.random.default_rng()
        self.counts = np.zeros(len(PROGRAMS), dtype=np.int64)
        if value_model == "linear":
            self.feature_names = ("bias", "d_PP", "d_DD", "d_PD")
            self.weights = (np.zeros((len(PROGRAMS), 4), dtype=np.float64)
                            if weights is None else np.array(weights, dtype=np.float64, copy=True))
            if weights is None:
                self.weights[:, 0] = initial_value
        elif value_model == "direct":
            self.q_values = (np.full(len(PROGRAMS), initial_value, dtype=np.float64)
                             if q_values is None else np.array(q_values, dtype=np.float64, copy=True))
        else:
            raise ValueError(f"Unknown value model: {value_model}")

    def get_values(self, features=None):
        """只读预测各程序收益；线性输入三项原始房间特征，内部补偏置。"""
        if self.value_model == "direct":
            shape = () if features is None else np.asarray(features).shape[:-1]
            return np.broadcast_to(self.q_values, shape + (len(PROGRAMS),)).copy()
        features = np.asarray(features, dtype=np.float64)
        bias = np.ones(features.shape[:-1] + (1,), dtype=np.float64)
        encoded = np.concatenate((bias, features), axis=-1)
        return encoded @ self.weights.T

    def get_program_probs(self, features=None):
        """稳定softmax查询，支持单任务和批次，不改变参数或随机状态。"""
        values = self.get_values(features)
        logits = self.beta * (values - values.max(axis=-1, keepdims=True))
        probs = np.exp(logits)
        return probs / probs.sum(axis=-1, keepdims=True)

    def select_program(self, features=None):
        probs = self.get_program_probs(features)
        return self.programs[int(self.rng.choice(len(PROGRAMS), p=probs))]

    def update(self, program, reward, features=None):
        """局末仅更新实际执行的程序，返回更新前的预测误差。"""
        index = self.programs.index(program)
        error = float(reward - self.get_values(features)[index])
        if self.value_model == "linear":
            encoded = np.concatenate(([1.0], np.asarray(features, dtype=np.float64)))
            self.weights[index] += self.alpha * error * encoded
        else:
            self.q_values[index] += self.alpha * error
        self.counts[index] += 1
        return error

"""历史单目标执行模型：九维输入、各模式独立的小型神经网络，逐 trial 用实际收益做 SGD。"""

import numpy as np

from .meta_controller import MetaController


class NeuralMetaController(MetaController):
    """每模式 9→hidden_size 个 tanh 单元→1，无共享参数和经验回放。"""

    def __init__(self, alpha=.01, hidden_size=4, initial_value=30., rng=None, init_rng=None,
                 library="all", selection_policy="epsilon_greedy", epsilon=.5,
                 beta=100., temperature=1., weights=None):
        super().__init__(alpha=alpha, rng=rng, library=library, feature_set="relations9",
                         selection_policy=selection_policy, epsilon=epsilon,
                         beta=beta, temperature=temperature)
        self.hidden_size = hidden_size
        self.initial_value = initial_value
        self.feature_names = (
            *(f"W1_{i + 1}_{j + 1}" for i in range(hidden_size) for j in range(9)),
            *(f"b1_{i + 1}" for i in range(hidden_size)),
            *(f"v_{i + 1}" for i in range(hidden_size)), "output_bias",
        )
        self.weights = (np.zeros((len(self.schemas), len(self.feature_names))) if weights is None
                        else np.array(weights, dtype=np.float64, copy=True))
        if weights is None:
            init_rng = init_rng if init_rng is not None else np.random.default_rng()
            bound = np.sqrt(6 / (9 + hidden_size))
            self.weights[:, :9 * hidden_size] = init_rng.uniform(
                -bound, bound, size=(len(self.schemas), 9 * hidden_size))
            self.weights[:, -1] = initial_value

    def _parameters(self):
        size = self.hidden_size
        return (self.weights[:, :9 * size].reshape(len(self.schemas), size, 9),
                self.weights[:, 9 * size:10 * size],
                self.weights[:, 10 * size:11 * size], self.weights[:, -1])

    def get_values(self, features):
        """输入保留现有偏置列，但网络只读取后九项；支持单任务和批次。"""
        x = np.asarray(features, dtype=np.float64)[..., 1:]
        w, b, v, output_bias = self._parameters()
        hidden = np.tanh(np.einsum("...j,chj->...ch", x, w) + b)
        return np.sum(hidden * v, axis=-1) + output_bias

    def update(self, schema, features, reward):
        """用更新前的全部参数求梯度，只对本次所选模式做一步普通 SGD。"""
        index = self.schemas.index(schema)
        x = np.asarray(features, dtype=np.float64)[1:]
        w, b, v, output_bias = self._parameters()
        hidden = np.tanh(w[index] @ x + b[index])
        error = float(reward - (v[index] @ hidden + output_bias[index]))
        back = v[index] * (1 - hidden ** 2)
        gradient = np.concatenate((np.outer(back, x).ravel(), back, hidden, [1.]))
        self.weights[index] += self.alpha * error * gradient
        self.counts[index] += 1
        return error

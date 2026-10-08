import numpy as np

from .options import OPTIONS, legal_options


class MetaController:
    """用线性价值选择合法 option，并在执行边界进行 TD 更新。"""

    def __init__(
        self,
        library="event",
        encoding="egocentric",
        weights=None,
        selection_policy="epsilon_greedy",
        alpha=0.01,
        epsilon=0.1,
        temperature=1.0,
        rng=None,
    ):
        self.library = library
        self.encoding = encoding
        self.options = OPTIONS[:{"event": 6, "package": 9, "batch": 10}[library]]
        size = {"allocentric": 6, "egocentric": 10}[encoding]
        self.weights = np.zeros((len(self.options), size)) if weights is None else np.asarray(weights, dtype=np.float64)
        self.selection_policy = selection_policy
        self.alpha = alpha
        self.epsilon = epsilon
        self.temperature = temperature
        self.rng = rng if rng is not None else np.random.default_rng()

    def select_option(self, features, progress):
        legal = legal_options(self.options, progress)
        indices = [self.options.index(option) for option in legal]
        values = self.weights[indices] @ features

        if self.selection_policy == "softmax":
            logits = (values - values.max()) / self.temperature
            probs = np.exp(logits)
            probs /= probs.sum()
            selected = int(self.rng.choice(len(legal), p=probs))
        elif self.selection_policy == "epsilon_greedy" and self.rng.random() < self.epsilon:
            selected = int(self.rng.choice(len(legal)))
        elif self.selection_policy in ("argmax", "epsilon_greedy"):
            best = np.flatnonzero(np.isclose(values, values.max(), rtol=0, atol=1e-10))
            selected = int(self.rng.choice(best))
        else:
            raise ValueError(f"Unknown selection policy: {self.selection_policy}")
        return legal[selected]

    def update(self, option, features, reward, next_features, next_progress, terminated):
        target = reward
        if not terminated:
            legal = legal_options(self.options, next_progress)
            indices = [self.options.index(item) for item in legal]
            target += np.max(self.weights[indices] @ next_features)

        weights = self.weights[self.options.index(option)]
        error = float(target - weights @ features)
        weights += self.alpha * error * features
        return error

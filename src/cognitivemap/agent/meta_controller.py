import numpy as np

from .options import OPTIONS, legal_options


class MetaController:
    """选择合法 option，逐段 TD 更新或用真实经验批量拟合价值。"""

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
        beta=100.0,
        update_rule="td",
        ridge=1e-3,
    ):
        self.library = library
        self.encoding = encoding
        self.options = OPTIONS[:{"event": 6, "package": 9, "batch": 10}[library]]
        size = {"allocentric": 6, "egocentric": 19}[encoding]
        self.weights = np.zeros((len(self.options), size)) if weights is None else np.asarray(weights, dtype=np.float64)
        self.selection_policy = selection_policy
        self.alpha = alpha
        self.epsilon = epsilon
        self.temperature = temperature
        self.rng = rng if rng is not None else np.random.default_rng()
        self.beta = beta
        self.counts = np.zeros(len(self.options), dtype=np.int64)
        self.update_rule = update_rule
        self.ridge = ridge
        self.samples = [[] for _ in self.options]

    def select_option(self, features, progress):
        legal = legal_options(self.options, progress)
        indices = [self.options.index(option) for option in legal]
        values = self.weights[indices] @ features
        if self.selection_policy == "ucb":
            values += self.beta * np.sqrt(np.log1p(self.counts.sum()) / (1 + self.counts[indices]))

        if self.selection_policy == "softmax":
            logits = (values - values.max()) / self.temperature
            probs = np.exp(logits)
            probs /= probs.sum()
            selected = int(self.rng.choice(len(legal), p=probs))
        elif self.selection_policy in ("epsilon_greedy", "ucb") and self.rng.random() < self.epsilon:
            selected = int(self.rng.choice(len(legal)))
        elif self.selection_policy in ("argmax", "epsilon_greedy", "ucb"):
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

        index = self.options.index(option)
        weights = self.weights[index]
        error = float(target - weights @ features)
        if self.update_rule == "td":
            weights += self.alpha * error * features
        else:
            mask = np.zeros(len(self.options), dtype=bool)
            next_state = np.zeros_like(features) if terminated else next_features.copy()
            if not terminated:
                mask[indices] = True
            self.samples[index].append((features.copy(), reward, next_state, mask, terminated))
        self.counts[index] += 1
        return error

    def fit(self, iterations=6):
        """用累计真实 option 段拟合冻结 TD 目标；返回最后一轮回归残差。"""
        data = []
        for samples in self.samples:
            if not samples:
                data.append(None)
                continue
            features, rewards, next_features, masks, terminated = zip(*samples)
            x = np.asarray(features)
            data.append((x, np.asarray(rewards, dtype=np.float64), np.asarray(next_features), np.asarray(masks),
                         ~np.asarray(terminated), x.T @ x + self.ridge * np.eye(x.shape[1])))

        for _ in range(iterations):
            previous = self.weights.copy()
            fitted = previous.copy()
            residual, count = 0.0, 0
            for index, sample in enumerate(data):
                if sample is None:
                    continue
                x, rewards, next_features, masks, continuing, gram = sample
                targets = rewards.copy()
                values = next_features[continuing] @ previous.T
                values[~masks[continuing]] = -np.inf
                targets[continuing] += values.max(axis=1)
                fitted[index] = np.linalg.solve(gram, x.T @ targets)
                residual += np.abs(targets - x @ fitted[index]).sum()
                count += len(x)
            self.weights[:] = fitted
        return float(residual / count)

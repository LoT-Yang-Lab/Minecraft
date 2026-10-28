import numpy as np


VALUE_FEATURE_NAMES = ("bias", "CA", "CB", "CP", "cognitive_cost")
RBF_CENTERS = np.asarray([(a, b, p) for a in (0.25, 0.5, 0.75)
                          for b in (0.25, 0.5, 0.75) for p in (0.25, 0.5, 0.75)])
RBF_BANDWIDTH = 0.2


def build_schema_features(distances, targets, progress, cognitive_cost):
    """入口特征：偏置、三个格子聚簇度和当前认知单位成本。"""
    scale = distances.max()
    a = [targets[f"A{i}"] for i, stage in enumerate(progress, 1) if stage == 0]
    b = [targets[f"B{i}"] for i, stage in enumerate(progress, 1) if stage < 2]
    clusters = []
    for rooms in (a, b):
        pairs = [(scale - distances[x, y]) / (scale - 1) for i, x in enumerate(rooms) for y in rooms[i + 1:]]
        clusters.append(np.mean(pairs) if pairs else 0)
    pairs = [(scale - distances[targets[f"A{i}"], targets[f"B{i}"]]) / (scale - 1)
             for i, stage in enumerate(progress, 1) if stage == 0]
    clusters.append(np.mean(pairs) if pairs else 0)
    return np.asarray([1, *clusters, cognitive_cost], dtype=np.float64)


def build_value_features(features, value_model="linear"):
    """保留原始五维输入；RBF 仅扩展三个空间特征，支持批次输入。"""
    features = np.asarray(features, dtype=np.float64)
    if value_model == "linear":
        return features
    if value_model == "rbf":
        squared = np.sum((features[..., None, 1:4] - RBF_CENTERS) ** 2, axis=-1)
        radial = np.exp(-squared / (2 * RBF_BANDWIDTH ** 2))
        return np.concatenate((features, radial), axis=-1)
    raise ValueError(f"Unknown value model: {value_model}")

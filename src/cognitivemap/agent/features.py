import numpy as np


VALUE_FEATURE_NAMES = ("bias", "CA", "CB", "CP", "cognitive_cost")
SPATIAL_FEATURE_NAMES = VALUE_FEATURE_NAMES[:4]
RELATION_PAIRS = (("A1", "B1"), ("A2", "B2"), ("A3", "B3"),
                  ("A1", "A2"), ("A1", "A3"), ("A2", "A3"),
                  ("B1", "B2"), ("B1", "B3"), ("B2", "B3"))
RELATION_FEATURE_NAMES = ("bias", *(f"{a}_{b}" for a, b in RELATION_PAIRS))


def build_schema_features(distances, targets, progress, cognitive_cost, feature_set="aggregate3"):
    """入口编码：aggregate3含聚簇度与成本；spatial3省略成本；relations9含九项距离。"""
    scale = distances.max()
    if feature_set == "relations9":
        return np.asarray([1, *((scale - distances[targets[a], targets[b]]) / (scale - 1)
                                for a, b in RELATION_PAIRS)], dtype=np.float64)
    if feature_set not in ("aggregate3", "spatial3"):
        raise ValueError(f"Unknown feature set: {feature_set}")
    a = [targets[f"A{i}"] for i, stage in enumerate(progress, 1) if stage == 0]
    b = [targets[f"B{i}"] for i, stage in enumerate(progress, 1) if stage < 2]
    clusters = []
    for rooms in (a, b):
        pairs = [(scale - distances[x, y]) / (scale - 1) for i, x in enumerate(rooms) for y in rooms[i + 1:]]
        clusters.append(np.mean(pairs) if pairs else 0)
    pairs = [(scale - distances[targets[f"A{i}"], targets[f"B{i}"]]) / (scale - 1)
             for i, stage in enumerate(progress, 1) if stage == 0]
    clusters.append(np.mean(pairs) if pairs else 0)
    if feature_set == "spatial3":
        return np.asarray([1, *clusters], dtype=np.float64)
    return np.asarray([1, *clusters, cognitive_cost], dtype=np.float64)

import numpy as np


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

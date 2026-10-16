import numpy as np


def build_schema_features(distances, targets, progress):
    """入口四维特征：偏置、剩余 A/B 聚簇度和匹配取送点接近度。"""
    a = [targets[f"A{i}"] for i, stage in enumerate(progress, 1) if stage == 0]
    b = [targets[f"B{i}"] for i, stage in enumerate(progress, 1) if stage < 2]
    clusters = []
    for rooms in (a, b):
        pairs = [(3 - distances[x, y]) / 2 for i, x in enumerate(rooms) for y in rooms[i + 1:]]
        clusters.append(np.mean(pairs) if pairs else 0)
    pairs = [(3 - distances[targets[f"A{i}"], targets[f"B{i}"]]) / 2
             for i, stage in enumerate(progress, 1) if stage == 0]
    clusters.append(np.mean(pairs) if pairs else 0)
    return np.asarray([1, *clusters], dtype=np.float64)

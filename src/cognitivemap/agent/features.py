import numpy as np


def build_room_distance_features(distances, player_pos, targets, progress, encoding="egocentric"):
    """构造房间特征；Egocentric 用进度和剩余目标接近度表示任务。"""
    stages = np.asarray(progress) / 2
    if encoding == "allocentric":
        pickups = [targets[f"A{i}"] for i in range(1, 4)]
        spatial = [
            sum(distances[pickups[i], pickups[j]] for i in range(3) for j in range(i + 1, 3)) / 3,
            sum(distances[targets[f"A{i}"], targets[f"B{i}"]] for i in range(1, 4)) / 3,
        ]
        return np.asarray([1, *spatial, *stages], dtype=np.float64)

    a = [targets[f"A{i}"] for i, s in enumerate(progress, 1) if s == 0]
    b = [targets[f"B{i}"] for i, s in enumerate(progress, 1) if s < 2]
    c = []
    for rooms in (a, b):
        pairs = [(3 - distances[x, y]) / 2 for i, x in enumerate(rooms) for y in rooms[i + 1:]]
        c.append(np.mean(pairs) if pairs else 0)
    p = [(3 - distances[targets[f"A{i}"], targets[f"B{i}"]]) / 2
         for i, s in enumerate(progress, 1) if s == 0]
    c.append(np.mean(p) if p else 0)
    return np.asarray([1, *stages, *c], dtype=np.float64)

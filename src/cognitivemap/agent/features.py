import numpy as np


def build_room_distance_features(distances, player_pos, targets, progress, encoding="egocentric"):
    """构造房间特征；Egocentric 的九个目标间距离随剩余任务更新。"""
    layout = []
    if encoding == "allocentric":
        pickups = [targets[f"A{i}"] for i in range(1, 4)]
        spatial = [
            sum(distances[pickups[i], pickups[j]] for i in range(3) for j in range(i + 1, 3)) / 3,
            sum(distances[targets[f"A{i}"], targets[f"B{i}"]] for i in range(1, 4)) / 3,
        ]
    else:
        spatial = [distances[player_pos, targets[f"{kind}{i}"]] / 3 for kind in "AB" for i in range(1, 4)]
        pairs = [(f"A{i}", f"B{i}") for i in range(1, 4)]
        pairs += [(f"{kind}{i}", f"{kind}{j}") for kind in "AB" for i, j in ((1, 2), (1, 3), (2, 3))]
        layout = [distances[targets[a], targets[b]] / 3 for a, b in pairs]
        stages = np.asarray(progress)
        pickup = stages == 0
        delivery = stages < 2
        active = list(pickup)
        active += [flags[i] and flags[j] for flags in (pickup, delivery) for i, j in ((0, 1), (0, 2), (1, 2))]
        layout = np.asarray(layout) * active

    return np.asarray([1, *spatial, *(np.asarray(progress) / 2), *layout], dtype=np.float64)

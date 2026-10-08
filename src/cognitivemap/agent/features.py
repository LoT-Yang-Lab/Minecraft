import numpy as np


def build_room_distance_features(distances, player_pos, targets, progress, encoding="egocentric"):
    """构造房间距离、偏置和共享任务进度特征，距离尺度固定为 3。"""
    if encoding == "allocentric":
        pickups = [targets[f"A{i}"] for i in range(1, 4)]
        spatial = [
            sum(distances[pickups[i], pickups[j]] for i in range(3) for j in range(i + 1, 3)) / 3,
            sum(distances[targets[f"A{i}"], targets[f"B{i}"]] for i in range(1, 4)) / 3,
        ]
    else:
        spatial = [distances[player_pos, targets[f"{kind}{i}"]] / 3 for kind in "AB" for i in range(1, 4)]

    return np.asarray([1, *spatial, *(np.asarray(progress) / 2)], dtype=np.float64)

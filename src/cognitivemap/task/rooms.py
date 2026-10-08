from collections import deque
from pathlib import Path

import numpy as np


def load_room_map(path):
    """读取无向房间边列表，返回邻接表和最短移动距离矩阵。"""
    neighbors = [set() for _ in range(9)]
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        a, b = (int(room[1:]) - 1 for room in line.split())
        neighbors[a].add(b)
        neighbors[b].add(a)
    neighbors = tuple(tuple(sorted(adjacent)) for adjacent in neighbors)

    distances = np.full((9, 9), -1, dtype=np.int64)
    for start in range(9):
        distances[start, start] = 0
        queue = deque([start])
        while queue:
            pos = queue.popleft()
            for next_pos in neighbors[pos]:
                if distances[start, next_pos] == -1:
                    distances[start, next_pos] = distances[start, pos] + 1
                    queue.append(next_pos)
    return neighbors, distances

from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np


ROOM_CENTERS = (
    (-0.5, 2.1), (0.5, 2.1), (0, 3),
    (1.3, 0.9), (0.8, 0), (1.8, 0),
    (-0.8, 0), (-1.3, 0.9), (-1.8, 0),
)


def position_name(pos):
    """将格子编号显示为房间和局部行列。"""
    room, cell = divmod(int(pos), 9)
    row, col = divmod(cell, 3)
    return f"L{room + 1}({row},{col})"


def _distances(neighbors):
    size = len(neighbors)
    distances = np.full((size, size), -1, dtype=np.int64)
    for start in range(size):
        distances[start, start] = 0
        queue = deque([start])
        while queue:
            pos = queue.popleft()
            for next_pos in neighbors[pos]:
                if distances[start, next_pos] == -1:
                    distances[start, next_pos] = distances[start, pos] + 1
                    queue.append(next_pos)
    distances.flags.writeable = False
    return distances


def load_room_map(path):
    """读取无向房间边列表，返回邻接表和最短移动距离矩阵。"""
    neighbors = [set() for _ in range(9)]
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        a, b = (int(room[1:]) - 1 for room in line.split())
        neighbors[a].add(b)
        neighbors[b].add(a)
    neighbors = tuple(tuple(sorted(adjacent)) for adjacent in neighbors)

    return neighbors, _distances(neighbors)


@lru_cache(maxsize=None)
def load_grid_map(path):
    """展开九个 3×3 房间，将相向侧边中点连接为门。"""
    rooms, _ = load_room_map(path)
    neighbors = [set() for _ in range(81)]
    for room in range(9):
        for row in range(3):
            for col in range(3):
                pos = 9 * room + 3 * row + col
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    if 0 <= row + dr < 3 and 0 <= col + dc < 3:
                        neighbors[pos].add(pos + 3 * dr + dc)

    doors = np.array(((0, 1), (2, 1), (1, 0), (1, 2)))
    offsets = np.array(((0, 1), (0, -1), (-1, 0), (1, 0)))
    centers = np.asarray(ROOM_CENTERS)
    for room, adjacent in enumerate(rooms):
        for other in adjacent:
            if room < other:
                # 四个侧边中点与对方中心的距离最小者即对应的门。
                row, col = doors[np.argmin(np.sum((centers[room] + offsets - centers[other]) ** 2, axis=1))]
                other_row, other_col = doors[np.argmin(np.sum((centers[other] + offsets - centers[room]) ** 2, axis=1))]
                a = int(9 * room + 3 * row + col)
                b = int(9 * other + 3 * other_row + other_col)
                neighbors[a].add(b)
                neighbors[b].add(a)
    neighbors = tuple(tuple(sorted(adjacent)) for adjacent in neighbors)
    return neighbors, _distances(neighbors)

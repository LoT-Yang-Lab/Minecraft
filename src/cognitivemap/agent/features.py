from collections import deque

import numpy as np


def _grid_distances(grid, start):
    found = {start: 0}
    queue = deque([start])

    while queue:
        row, col = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            next_pos = (row + dr, col + dc)
            nr, nc = next_pos
            if grid[nr][nc] == " " and next_pos not in found:
                found[next_pos] = found[(row, col)] + 1
                queue.append(next_pos)

    return found


def grid_diameter(grid):
    """返回地图中可走格之间的最大避墙最短距离。"""
    cells = [(row, col) for row, line in enumerate(grid) for col, cell in enumerate(line) if cell == " "]
    return max(max(_grid_distances(grid, start).values()) for start in cells)


def build_grid_distance_features(grid, start_pos, targets, distance_scale=None):
    """按固定顺序返回偏置和归一化的十个避墙最短步数。"""
    if distance_scale is None:
        distance_scale = grid_diameter(grid)
    if distance_scale <= 0:
        raise ValueError("distance_scale must be positive")

    positions = {"player": start_pos, **targets}
    distances = {name: _grid_distances(grid, start) for name, start in positions.items()}

    pairs = (
        ("player", "A1"),
        ("player", "A2"),
        ("player", "B1"),
        ("player", "B2"),
        ("A1", "A2"),
        ("B1", "B2"),
        ("A1", "B1"),
        ("A1", "B2"),
        ("A2", "B1"),
        ("A2", "B2"),
    )
    scaled = np.asarray([distances[a][positions[b]] for a, b in pairs], dtype=np.float64) / distance_scale
    return np.concatenate(([1.0], scaled))

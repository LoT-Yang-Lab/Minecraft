"""构建固定房间布局，并按实际四邻接格子计算距离。"""

from collections import deque

import numpy as np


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


def build_grid(layout):
    """生成整数地图：墙为 -1，走廊为 0，房间为其编号。"""
    grid = np.full(layout["size"], -1, dtype=int)
    for corridor in layout["corridors"]:
        for (r1, c1), (r2, c2) in zip(corridor["waypoints"], corridor["waypoints"][1:]):
            if r1 == r2:
                grid[r1, min(c1, c2) : max(c1, c2) + 1] = 0
            elif c1 == c2:
                grid[min(r1, r2) : max(r1, r2) + 1, c1] = 0
            else:
                raise ValueError("走廊相邻拐点必须位于同一行或同一列")
    for room, (r, c) in layout["rooms"].items():
        grid[r - 1 : r + 2, c - 1 : c + 2] = int(room[1:])
    return grid


def build_grid_distances(grid):
    """返回按行优先排列的全部可走格坐标及四邻接最短距离矩阵。"""
    cells = np.argwhere(grid >= 0)
    cell_ids = {tuple(cell): index for index, cell in enumerate(cells)}
    neighbors = []
    for r, c in cells:
        adjacent = ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
        neighbors.append(tuple(cell_ids[pos] for pos in adjacent if pos in cell_ids))
    return cells, _distances(neighbors)


def measure_grid(layout, grid):
    """返回房间中心距离、岔口距离及直接外围连接的实际优势。"""

    def distances(cells, start):
        result = {start: 0}
        pending = deque([start])
        while pending:
            r, c = pending.popleft()
            for p in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if p in cells and p not in result:
                    result[p] = result[(r, c)] + 1
                    pending.append(p)
        return result

    order = [f"L{i}" for i in range(1, 11)]
    centers = {room: tuple(layout["rooms"][room]) for room in order}
    tiles = {room: set(zip(*np.where(grid == int(room[1:])))) for room in order}
    floor = set(zip(*np.where(grid >= 0)))
    all_distances = {room: distances(floor, pos) for room, pos in centers.items()}
    outer_pairs = []
    outer_tiles = set()
    for corridor in layout["corridors"]:
        if corridor["kind"] != "outer":
            continue
        outer_pairs.append(corridor["nodes"])
        for (r1, c1), (r2, c2) in zip(corridor["waypoints"], corridor["waypoints"][1:]):
            dr, dc = (r2 > r1) - (r2 < r1), (c2 > c1) - (c2 < c1)
            for i in range(abs(r2 - r1) + abs(c2 - c1) + 1):
                p = (r1 + i * dr, c1 + i * dc)
                if grid[p] == 0:
                    outer_tiles.add(p)
    inner_floor = floor - outer_tiles
    outer_rooms = {room for pair in outer_pairs for room in pair}
    inner_distances = {p: distances(inner_floor, p) for room in outer_rooms for p in tiles[room]}
    outer_distances = [all_distances[a][centers[b]] for a, b in outer_pairs]
    via_inner = [inner_distances[centers[a]][centers[b]] for a, b in outer_pairs]
    advantages = [inside - outside for inside, outside in zip(via_inner, outer_distances)]
    cell_advantages = []
    for a, b in outer_pairs:
        for p in tiles[a]:
            full_distances = distances(floor, p)
            cell_advantages.extend(inner_distances[p][q] - full_distances[q] for q in tiles[b])
    internal_pairs = [
        [f"L{offset + a}", f"L{offset + b}"]
        for offset in (0, 3, 6)
        for a, b in ((1, 2), (1, 3), (2, 3))
    ]
    start = layout["player_room"]
    return {
        "grid_shape": list(grid.shape),
        "room_cells": int(np.count_nonzero(grid > 0)),
        "corridor_cells": int(np.count_nonzero(grid == 0)),
        "walkable_cells": len(floor),
        "room_order": order,
        "center_distances": [[all_distances[a][centers[b]] for b in order] for a in order],
        "internal": {
            "pairs": internal_pairs,
            "distances": [all_distances[a][centers[b]] for a, b in internal_pairs],
        },
        "outer": {
            "pairs": outer_pairs,
            "distances": outer_distances,
            "via_inner_distances": via_inner,
            "outside_shorter_count": sum(value > 0 for value in advantages),
            "min_advantage": min(advantages),
        },
        "outer_cells": {
            "count": len(cell_advantages),
            "outside_shorter_count": sum(value > 0 for value in cell_advantages),
            "min_advantage": min(cell_advantages),
        },
        "start": {
            "room": start,
            "to_rooms": [all_distances[start][centers[room]] for room in order],
            "to_junctions": {name: all_distances[start][tuple(pos)] for name, pos in layout["junctions"].items()},
        },
        "graph": {
            "room_count": len(order),
            "junction_count": len(layout["junctions"]),
            "node_count": len(order) + len(layout["junctions"]),
            "edge_count": len(layout["corridors"]),
        },
    }

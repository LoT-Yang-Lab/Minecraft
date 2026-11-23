"""仅供测试选择路线，生产地图只需提供合法方向与落点查询。"""

from collections import deque


def shortest_directions(room_map, start, target):
    """通过公开移动接口搜索单一起终点的最短方向序列。"""
    pending = deque([(start, ())])
    visited = {start}
    while pending:
        position, directions = pending.popleft()
        if position == target:
            return directions
        for direction in room_map.actions(position):
            landing = room_map.move(position, direction)
            if landing not in visited:
                visited.add(landing)
                pending.append((landing, directions + (direction,)))
    raise AssertionError(f"地图中不存在从 {start} 到 {target} 的路线")

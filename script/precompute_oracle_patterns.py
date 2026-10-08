"""预先计算每个任务的最优固定取送顺序。"""

import argparse
import csv
from collections import deque
from pathlib import Path


PATTERNS = (
    ("A1", "B1", "A2", "B2"),
    ("A2", "B2", "A1", "B1"),
    ("A1", "A2", "B1", "B2"),
    ("A1", "A2", "B2", "B1"),
    ("A2", "A1", "B1", "B2"),
    ("A2", "A1", "B2", "B1"),
)


def load_task(path):
    positions = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, row, col = line.split()
        positions[name] = (int(row), int(col))
    return positions


def shortest_path(grid, start, goal):
    queue = deque([(start, 0)])
    visited = {start}
    while queue:
        (row, col), steps = queue.popleft()
        if (row, col) == goal:
            return steps
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = row + dr, col + dc
            if (nr, nc) not in visited and grid[nr][nc] != "#":
                visited.add((nr, nc))
                queue.append(((nr, nc), steps + 1))


def pattern_steps(grid, positions, pattern):
    names = ("player", *pattern)
    move_steps = sum(shortest_path(grid, positions[a], positions[b]) for a, b in zip(names, names[1:]))
    return move_steps + len(pattern)


def main():
    parser = argparse.ArgumentParser(description="计算每个任务的 oracle 最优 pattern")
    parser.add_argument("map_path", type=Path, help="地图文件路径")
    parser.add_argument("--task-dir", type=Path, help="任务目录，默认是地图旁的 tasks 目录")
    parser.add_argument("--first-task", type=int, default=1)
    parser.add_argument("--last-task", type=int, required=True)
    parser.add_argument("--completion-bonus", type=float, default=100)
    parser.add_argument("--step-cost", type=float, default=2)
    parser.add_argument("--output", type=Path, help="输出 CSV，默认保存到任务目录 oracle_patterns.csv")
    args = parser.parse_args()

    grid = args.map_path.read_text(encoding="utf-8").splitlines()
    task_dir = args.task_dir or args.map_path.parent / "tasks"
    output = args.output or task_dir / "oracle_patterns.csv"

    rows = []
    for task_id in range(args.first_task, args.last_task + 1):
        positions = load_task(task_dir / f"task_{task_id:03d}.txt")
        steps = [pattern_steps(grid, positions, pattern) for pattern in PATTERNS]
        rewards = [args.completion_bonus - args.step_cost * value for value in steps]
        best_reward = max(rewards)
        best_patterns = [idx + 1 for idx, reward in enumerate(rewards) if reward == best_reward]
        row = {
            "task": task_id,
            "best_patterns": ";".join(str(pattern) for pattern in best_patterns),
            "best_pattern": best_patterns[0],
            "best_reward": best_reward,
            "best_steps": min(steps),
        }
        row.update({f"C{idx + 1}_reward": reward for idx, reward in enumerate(rewards)})
        row.update({f"C{idx + 1}_steps": value for idx, value in enumerate(steps)})
        rows.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"已保存 {len(rows)} 个任务的 oracle pattern 到 {output}")


if __name__ == "__main__":
    main()

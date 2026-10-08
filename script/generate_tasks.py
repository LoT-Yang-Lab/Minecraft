"""从指定地图的可走格随机生成取送任务。"""

import argparse
import math
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="在指定地图上随机生成取送任务")
    parser.add_argument("map_path", type=Path, help="地图文件路径")
    parser.add_argument("count", type=int, help="要生成的任务数量")
    parser.add_argument("--output-dir", type=Path, help="输出目录，默认是地图旁的 tasks 目录")
    parser.add_argument("--seed", type=int, help="随机种子")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("任务数量必须为正整数")

    grid = args.map_path.read_text(encoding="utf-8").splitlines()
    free = [(row, col) for row, line in enumerate(grid) for col, cell in enumerate(line) if cell == " "]
    names = ("player", "A1", "B1", "A2", "B2")
    task_dir = args.output_dir or args.map_path.parent / "tasks"
    task_dir.mkdir(parents=True, exist_ok=True)

    paths = list(task_dir.glob("task_*.txt"))
    used = set()
    for path in paths:
        positions = {
            name: (int(row), int(col))
            for name, row, col in (line.split() for line in path.read_text().splitlines())
        }
        used.add(tuple(positions[name] for name in names))

    if args.count > math.perm(len(free), len(names)) - len(used):
        parser.error("可用的不同任务数量不足")

    number = max((int(path.stem[5:]) for path in paths), default=0) + 1
    rng = random.Random(args.seed)
    for _ in range(args.count):
        positions = tuple(rng.sample(free, len(names)))
        while positions in used:
            positions = tuple(rng.sample(free, len(names)))
        used.add(positions)

        path = task_dir / f"task_{number:03}.txt"
        path.write_text(
            "".join(f"{name} {row} {col}\n" for name, (row, col) in zip(names, positions)),
            encoding="utf-8",
        )
        number += 1

    print(f"已生成 {args.count} 个任务，保存于 {task_dir}")


if __name__ == "__main__":
    main()

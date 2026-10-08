"""按九房间地图的三角形分组生成三包裹任务。"""

import argparse
import random
from itertools import permutations, product
from pathlib import Path

from cognitivemap.task import load_room_map


def generate_tasks(map_path, count, output_dir=None, seed=42):
    """追加不同目标布局；相同 seed 下分批生成与一次生成一致。"""
    map_path = Path(map_path)
    neighbors, _ = load_room_map(map_path)
    rooms = tuple(range(len(neighbors)))
    cliques = [tuple(permutations(rooms[i:i + 3], 2)) for i in range(0, len(rooms), 3)]
    layouts = []
    for pairs in product(*cliques):
        pickups, deliveries = zip(*pairs)
        for order in permutations(range(3)):
            layouts.append(pickups + tuple(deliveries[i] for i in order))

    task_dir = Path(output_dir) if output_dir is not None else map_path.parent / "tasks"
    task_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(task_dir.glob("task_*.txt"))
    names = ("A1", "A2", "A3", "B1", "B2", "B3")
    used = set()
    for path in paths:
        positions = {
            name: int(room[1:]) - 1
            for name, room in (line.split() for line in path.read_text(encoding="utf-8").splitlines())
        }
        used.add(tuple(positions[name] for name in names))

    rng = random.Random(seed)
    rng.shuffle(layouts)
    examples = ((0, 3, 6, 1, 4, 7), (0, 4, 6, 1, 7, 3))
    layouts = list(examples) + [layout for layout in layouts if layout not in examples]
    starts = {
        layout: 2 if layout in examples else rng.choice([room for room in rooms if room not in layout])
        for layout in layouts
    }
    available = [layout for layout in layouts if layout not in used]
    number = max((int(path.stem[5:]) for path in paths), default=0) + 1
    generated = []
    for index in range(count):
        layout = available[index]
        positions = {"player": starts[layout], **dict(zip(names, layout))}
        path = task_dir / f"task_{number:03}.txt"
        path.write_text(
            "".join(f"{name} L{positions[name] + 1}\n" for name in ("player", "A1", "B1", "A2", "B2", "A3", "B3")),
            encoding="utf-8",
        )
        generated.append(path)
        number += 1
    return generated


def main():
    parser = argparse.ArgumentParser(description="在九房间地图上追加不同目标布局的任务")
    parser.add_argument(
        "map_path", type=Path, nargs="?",
        default=Path(__file__).resolve().parents[1] / "data/maps/rooms_001/map.txt",
        help="房间边列表路径，默认使用 rooms_001",
    )
    parser.add_argument("count", type=int, nargs="?", default=10, help="新增任务数量，默认 10")
    parser.add_argument("--output-dir", type=Path, help="默认是地图旁的 tasks 目录")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，默认 42")
    args = parser.parse_args()
    paths = generate_tasks(args.map_path, args.count, args.output_dir, args.seed)
    print(f"已生成 {len(paths)} 个任务，保存于 {paths[0].parent}")


if __name__ == "__main__":
    main()

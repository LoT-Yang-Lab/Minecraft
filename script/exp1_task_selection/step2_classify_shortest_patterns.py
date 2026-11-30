"""按房间跳数为实验一的每个具体任务标记理论最短的取送类别（文档 §4.1）。

h_package、h_batch、h_mixed 是三类取送序列各自的最少房间跳数。shortest_pattern
记录所有达到最小值的类别，跨类别并列用 | 连接。同类多条最短路线仍只记一个类别。
"""

import argparse
import csv
import sys
from collections import Counter, deque
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from script.exp1_task_selection.experiment_map import load_map, room_neighbors
from script.exp1_task_selection.step1_generate_layouts import DEFAULT_OUTPUT as LAYOUT_TABLE
from script.task_screening.step1_generate_tasks import NAMES, grouped_orders


DEFAULT_OUTPUT = LAYOUT_TABLE.with_name("task_shortest_patterns.csv")
ROOM_FIELDS = ("p_a", "p_b", "p_c", "d_a", "d_b", "d_c")
RESULT_FIELDS = ("h_package", "h_batch", "h_mixed", "shortest_pattern")


def room_hop_distances(room_map):
    """将每对门视为一条双向边，从每个房间做广度优先搜索，得到房间之间的最短跳数。"""
    neighbors = room_neighbors(room_map)

    distances = {}
    for start in neighbors:
        hops = {start: 0}
        pending = deque([start])
        while pending:
            room = pending.popleft()
            for neighbor in neighbors[room]:
                if neighbor not in hops:
                    hops[neighbor] = hops[room] + 1
                    pending.append(neighbor)
        if len(hops) != len(neighbors):
            raise ValueError(f"存在从 {start} 不可达的房间")
        distances[start] = hops
    return distances


def classify_tasks(input_path: Path, output_path: Path) -> Counter:
    """逐行读取任务，穷举每类的合法序列，保存三个最短长度和对应的获胜类别。"""
    if input_path.resolve() == output_path.resolve():
        raise ValueError("请将第二步结果保存到不同于原任务表的文件")
    room_map = load_map()
    start = room_map.layout["player_room"]
    distances = room_hop_distances(room_map)
    orders_by_pattern = grouped_orders()
    counts = Counter()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as directory:
        table = Path(directory) / output_path.name
        with input_path.open(encoding="utf-8", newline="") as source, table.open("w", encoding="utf-8", newline="") as dest:
            reader = csv.DictReader(source)
            writer = csv.DictWriter(dest, fieldnames=[*reader.fieldnames, *RESULT_FIELDS])
            writer.writeheader()
            for row in reader:
                rooms = [row[field] for field in ROOM_FIELDS]
                minima = []
                for orders in orders_by_pattern:
                    lengths = []
                    for order in orders:
                        # 从 L0 到首个取件点，再依次走到其余五个点；最后一次投放即结束。
                        length = distances[start][rooms[order[0]]]
                        for i, j in pairwise(order):
                            length += distances[rooms[i]][rooms[j]]
                        lengths.append(length)
                    minima.append(min(lengths))

                shortest = min(minima)
                pattern = "|".join(name for name, hops in zip(NAMES, minima) if hops == shortest)
                row.update(zip(RESULT_FIELDS, (*minima, pattern)))
                writer.writerow(row)
                counts[pattern] += 1
        table.replace(output_path)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=LAYOUT_TABLE, help="第一步生成的任务布局 CSV")
    parser.add_argument("--output", type=Path, help="理论最短类别 CSV，默认写在输入任务表旁")
    args = parser.parse_args()
    output = args.output or args.input.with_name(DEFAULT_OUTPUT.name)
    counts = classify_tasks(args.input, output)
    print(f"{output}：共 {sum(counts.values()):,} 个任务")
    for pattern, count in sorted(counts.items()):
        print(f"{pattern:22s} {count:6,d}")

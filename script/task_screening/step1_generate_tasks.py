"""生成固定地图上的取送任务，保存每题的类别、步数优势及全量频数表。"""

import argparse
import csv
import hashlib
import json
import sys
from itertools import combinations_with_replacement, permutations
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import shortest_path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

NAMES = ("Package", "Batch", "Mixed")
MAP_PATH = ROOT / "data/maps/rooms_pddl_001/grid_layout.json"


def enumerate_room_layouts(room_map):
    """枚举三对 (取件房间, 交付房间) 的无序组合。

    当前九个外围房间给出 81 种配对房间，允许同房间不同格子；三对
    房间配置允许重复，因此共有 C(83, 3)=91,881 种。每行前半为三个
    取件房间，后半为对应的交付房间，房间以 L1→1 等整数表示。
    """
    rooms = np.array(sorted(int(room[1:]) for room in room_map.room_cells if room != "L0"), dtype=np.uint8)
    pair_types = np.array([(pickup, delivery) for pickup in rooms for delivery in rooms], dtype=np.uint8)
    combinations = np.array(list(combinations_with_replacement(range(len(pair_types)), 3)), dtype=np.int32)
    pairs = pair_types[combinations]
    return np.concatenate((pairs[:, :, 0], pairs[:, :, 1]), axis=1)


def sample_layout_tasks(room_map, layouts, samples_per_layout, seed):
    """每个房间配置采相同数量的不同具体任务，返回位置和配置编号。

    六个位置按 A1,A2,A3,B1,B2,B3 排列。先独立均匀选择每个点的房内
    格子，整行拒绝同格碰撞，得到在该房间配置下均匀的合法任务。
    再按 A 的实际格子排序，同步重排匹配 B，消除整对重命名。每个配置
    内重复的规范任务重新抽样，保持指定数量；不同配置不会共享任务。

    不将展示坐标或房间中心当作可用格子：全部位置来自 room_cells。
    按配置分块只是控制临时数组大小，不改变各配置的采样权重。
    """
    layouts = np.asarray(layouts, dtype=np.int16)
    if layouts.ndim != 2 or layouts.shape[1] != 6:
        raise ValueError("layouts 必须是六列房间编号数组")
    if type(samples_per_layout) is not int or samples_per_layout < 1:
        raise ValueError("每个房间配置的样本数必须为正整数")
    rng = np.random.default_rng(seed)
    room_numbers = sorted(int(room[1:]) for room in room_map.room_cells if room != "L0")
    cell_dtype = np.uint8 if len(room_map.cells) <= 256 else np.uint16
    cells = np.zeros((max(room_numbers) + 1, 9), dtype=cell_dtype)
    for room in room_numbers:
        cells[room] = room_map.room_cells[f"L{room}"]
    if np.any(~np.isin(layouts, room_numbers)):
        raise ValueError("配置中包含未知外围房间或中心房间")

    # 一个配置可生成的数量：各房间的无放回格子排列数，相同配对房间
    # 的整体重编号重复分别除以 2! 或 3!。超量请求应直接报错。
    falling = np.array([1, 9, 72, 504, 3024, 15120, 60480], dtype=np.int64)
    maximum = np.ones(len(layouts), dtype=np.int64)
    for room in room_numbers:
        occupancy = np.sum(layouts == room, axis=1)
        maximum *= falling[occupancy]
    pair_codes = layouts[:, :3] * (max(room_numbers) + 1) + layouts[:, 3:]
    equal_pairs = np.sum(pair_codes[:, :, None] == pair_codes[:, None, :], axis=(1, 2))
    maximum //= np.where(equal_pairs == 9, 6, np.where(equal_pairs == 5, 2, 1))
    if np.any(samples_per_layout > maximum):
        raise ValueError("样本数超过至少一个房间配置可提供的不同任务数")

    count = len(layouts) * samples_per_layout
    positions = np.empty((count, 6), dtype=cell_dtype)
    layout_ids = np.repeat(np.arange(len(layouts), dtype=np.int32), samples_per_layout)

    def draw(room_rows):
        """给一批房间绑定抽取无碰撞的位置，再一致规范三整对编号。"""
        offsets = rng.integers(0, 9, size=(len(room_rows), 6))
        current = cells[room_rows, offsets]
        while True:
            collisions = np.any(np.diff(np.sort(current, axis=1), axis=1) == 0, axis=1)
            if not np.any(collisions):
                break
            offsets = rng.integers(0, 9, size=(np.count_nonzero(collisions), 6))
            current[collisions] = cells[room_rows[collisions], offsets]
        order = np.argsort(current[:, :3], axis=1)
        pickup = np.take_along_axis(current[:, :3], order, axis=1)
        delivery = np.take_along_axis(current[:, 3:], order, axis=1)
        return np.concatenate((pickup, delivery), axis=1)

    layouts_per_batch = max(1, 65536 // samples_per_layout)
    for begin in range(0, len(layouts), layouts_per_batch):
        end = min(begin + layouts_per_batch, len(layouts))
        rooms = np.repeat(layouts[begin:end], samples_per_layout, axis=0)
        current = draw(rooms)
        while True:
            # 不同配置的任务本来不同；配置号也纳入唯一键，使函数在输入
            # 刻意重复配置时仍能分别维持每一行的独立样本数量。
            family = np.repeat(np.arange(end - begin), samples_per_layout)
            keys = np.column_stack((family, current))
            _, first = np.unique(keys, axis=0, return_index=True)
            duplicate = np.ones(len(current), dtype=bool)
            duplicate[first] = False
            if not np.any(duplicate):
                break
            current[duplicate] = draw(rooms[duplicate])
        positions[begin * samples_per_layout : end * samples_per_layout] = current
    return {"positions": positions, "layout_ids": layout_ids}


def grouped_orders():
    """事件编号 0–2 为取件，3–5 为各自的交付。整对编号在一次枚举中固定。"""
    groups = [[], [], []]
    for order in permutations(range(6)):
        if any(order.index(i) > order.index(i + 3) for i in range(3)):
            continue
        pattern = "".join("C" if event < 3 else "D" for event in order)
        label = {"CDCDCD": 0, "CCCDDD": 1}.get(pattern, 2)
        groups[label].append(order)
    assert [len(group) for group in groups] == [6, 36, 48]
    return groups


def cell_distances(room_map):
    """计算实际可走格子间的最短移动步数，每次跨门也算一步。"""
    size = len(room_map.cells)
    adjacency = np.zeros((size, size), dtype=bool)
    for cell in range(size):
        for action in room_map.actions(cell):
            adjacency[cell, room_map.move(cell, action)] = True
    paths = shortest_path(adjacency, directed=True, unweighted=True)
    if not np.isfinite(paths).all():
        raise ValueError("地图存在不可达格子，请检查配对门")
    return paths.astype(np.int32)


def minimum_actions(room_map, positions):
    """按批次求每道题三类合法事件序列各自的最少动作数。"""
    distance = cell_distances(room_map)
    start = room_map.cell_ids[tuple(room_map.layout["rooms"]["L0"])]
    orders = grouped_orders()
    minima = np.empty((len(positions), 3), dtype=np.int32)
    for begin in range(0, len(positions), 8192):
        tasks = positions[begin:begin + 8192]
        # 相同的起点和目标间距离在 90 条路线中反复使用，一批只查询一次。
        first = distance[start, tasks].T
        legs = distance[tasks.T[:, None, :], tasks.T[None, :, :]]
        for label, group in enumerate(orders):
            best = np.full(len(tasks), np.iinfo(np.int32).max, dtype=np.int32)
            for order in group:
                total = first[order[0]] + 6
                for origin, target in zip(order, order[1:]):
                    total += legs[origin, target]
                np.minimum(best, total, out=best)
            minima[begin:begin + len(tasks), label] = best
    return minima


def classify_tasks(minima):
    """逐题比较三个类别的最少动作数；跨类别并列时标签为 -1，优势为零。"""
    ranked = np.sort(minima, axis=1)
    saved = ranked[:, 1] - ranked[:, 0]
    labels = minima.argmin(axis=1).astype(np.int8)
    labels[saved == 0] = -1
    return labels, saved


def write_step_frequencies(labels, saved, path):
    """按类别和整数优势，记录题数、类内占比及全体占比。"""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["action_cost", "load_cost", "outcome", "steps_saved", "count",
                         "probability_given_outcome", "probability_of_all_tasks"])
        for i, name in enumerate(NAMES):
            values = saved[labels == i]
            if not len(values):
                continue
            support, counts = np.unique(values, return_counts=True)
            for step, count in zip(support, counts):
                writer.writerow([1, 0, name, step, count, count / len(values), count / len(labels)])
            print(f"{name} {len(values):,} 题，步数优势中位数 {np.median(values):g}")
        ties = np.count_nonzero(labels == -1)
        if ties:
            writer.writerow([1, 0, "Tie", 0, ties, 1, ties / len(labels)])
        print(f"并列 {ties:,} 题，合计 {len(labels):,} 题")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-per-layout", type=int, default=20, help="每种房间布局的格子任务数")
    parser.add_argument("--seed", type=int, default=42, help="格子采样的随机种子")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/task_screening")
    args = parser.parse_args()

    # 1. 只读取正式地图。固定房间配置，再随机放置六个互不重格的任务点。
    from cognitivemap.environment import RoomMap

    map_bytes = MAP_PATH.read_bytes()
    room_map = RoomMap(json.loads(map_bytes))
    room_layouts = enumerate_room_layouts(room_map)
    samples = sample_layout_tasks(room_map, room_layouts, args.samples_per_layout, args.seed)
    positions = samples["positions"]

    # 2. 枚举全部合法取送顺序。每题的类别与优势均由格子图上实际所需的动作数决定。
    minima = minimum_actions(room_map, positions)
    labels, saved = classify_tasks(minima)

    # 3. 一行对应一个任务，包括并列任务；后续可直接按类别和步数选择任务。
    args.data_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.data_dir / "tasks.npz", positions=positions, layout_ids=samples["layout_ids"],
        room_layouts=room_layouts, min_actions=minima, labels=labels, steps_saved=saved,
    )
    write_step_frequencies(labels, saved, args.data_dir / "steps_saved_probabilities.csv")
    counts = {name: int((labels == i).sum()) for i, name in enumerate(NAMES)}
    counts["Tie"] = int((labels == -1).sum())
    manifest = {
        "map": MAP_PATH.relative_to(ROOT).as_posix(), "map_sha256": hashlib.sha256(map_bytes).hexdigest(),
        "start_room": "L0", "start_cell": room_map.cell_ids[tuple(room_map.layout["rooms"]["L0"])],
        "initial_progress": [0, 0, 0], "action_cost": 1, "load_cost": 0,
        "seed": args.seed, "samples_per_layout": args.samples_per_layout,
        "room_layout_count": len(room_layouts), "task_count": len(labels),
        "position_columns": ["A1", "A2", "A3", "B1", "B2", "B3"],
        "class_order": list(NAMES), "tie_label": -1, "counts": counts,
        "sampling": "枚举三对取送房间的无序组合，每个布局内等量采样；六点不重格，整对一致重命名去重",
        "steps_saved": "次优类别最少动作数减去最优类别最少动作数",
        "density_bandwidth_steps": 1,
    }
    (args.data_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")


if __name__ == "__main__":
    main()

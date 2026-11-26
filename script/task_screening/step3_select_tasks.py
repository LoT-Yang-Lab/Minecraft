"""第三步：从指定优势的特征文件中，按房间距离门槛和格子距离独立选题。"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from script.task_screening.step1_generate_tasks import NAMES, ROOT
from script.task_screening.step2_task_features import squared_distances

DEFAULT_MIN_ROOM_DISTANCE = math.sqrt(1 / 3)


def selection_path(directory, n=30, min_room_distance=DEFAULT_MIN_ROOM_DISTANCE):
    """根据每类题数及房间距离门槛，在该优势目录中定位题单。"""
    stem = f"selected_{n}_per_class"
    if min_room_distance != DEFAULT_MIN_ROOM_DISTANCE:
        stem += f"_room_{float(min_room_distance)!r}"
    return Path(directory) / f"{stem}.csv"


def squared_sums(left, right):
    """恢复整数平方和，保证恰在房间门槛上的任务对也可入选。"""
    return np.rint(squared_distances(left, right) * left.shape[1]).astype(np.int32)


def farthest_pair(room, cell, min_room_sum, distinct_groups=None):
    """分块检查全部合格任务对，返回格子距离最大的起始两题。并列取最小行号对。"""
    best_score = -1
    best_pair = None
    for i in range(0, len(cell), 512):
        left = slice(i, i + 512)
        for j in range(i, len(cell), 4096):
            right = slice(j, j + 4096)
            scores = squared_sums(cell[left], cell[right])
            if j == i:
                lower = np.tril_indices(len(cell[left]), m=scores.shape[1])
                scores[lower] = -1
            if distinct_groups is not None:
                scores[distinct_groups[left, None] == distinct_groups[None, right]] = -1
            if scores.max() < best_score:
                continue
            scores[squared_sums(room[left], room[right]) < min_room_sum] = -1
            a, b = np.unravel_index(np.argmax(scores), scores.shape)
            score = scores[a, b]
            pair = (i + a, j + b)
            if score > best_score or (score == best_score and score >= 0 and pair < best_pair):
                best_score, best_pair = score, pair
    if best_pair is None:
        raise ValueError("没有满足房间距离门槛的起始任务对")
    return best_pair


def select_tasks(room, cell, n=30, min_room_distance=DEFAULT_MIN_ROOM_DISTANCE, *, equal_groups=None):
    """按题号输入，逐题最大化最近格子距离。传入分组时，各组在入选名单中占相同数量。"""
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("每类选样数 n 必须是正整数")
    if not math.isfinite(min_room_distance) or min_room_distance < 0:
        raise ValueError("最小房间距离必须为非负有限数")
    if len(room) < n:
        raise ValueError(f"只有 {len(room)} 道候选题，无法选出 {n} 题")
    # 未指定分组时，所有题共用一个配额，与原来的无配额选样相同。
    if equal_groups is None:
        equal_groups = np.zeros(len(room), dtype=int)
    if np.shape(equal_groups) != (len(room),):
        raise ValueError("每道候选题须有一个分组标签")
    _, group, sizes = np.unique(equal_groups, return_inverse=True, return_counts=True)
    quota, remainder = divmod(n, len(sizes))
    if remainder or sizes.min() < quota:
        raise ValueError("题数无法在各组均分，或某组候选少于其配额")
    if n == 1:
        return np.array([0])
    if min_room_distance > int(room.max()) - int(room.min()):
        raise ValueError("没有满足房间距离门槛的起始任务对")
    # 在可达的整数平方和上比较 RMS，避免浮点平方将恰等于门槛的题对排除。
    dimensions = room.shape[1]
    lower = math.floor(min_room_distance**2 * dimensions)
    min_room_sum = lower + (math.sqrt(lower / dimensions) < min_room_distance)
    selected = list(farthest_pair(room, cell, min_room_sum, distinct_groups=group if quota == 1 else None))
    taken = np.bincount(group[selected], minlength=len(sizes))
    nearest_room = squared_sums(room, room[selected]).min(axis=1)
    nearest_cell = squared_sums(cell, cell[selected]).min(axis=1)
    # 已选行设为 -1，使门槛为零时也只会挑选新的任务编号。
    nearest_room[selected] = -1
    while len(selected) < n:
        candidates = np.flatnonzero((nearest_room >= min_room_sum) & (taken[group] < quota))
        if not len(candidates):
            raise ValueError(f"当前贪心序列在 {len(selected)} 题时用尽合格候选，目标为 {n} 题")
        chosen = candidates[np.argmax(nearest_cell[candidates])]
        selected.append(chosen)
        taken[group[chosen]] += 1
        nearest_room = np.minimum(nearest_room, squared_sums(room, room[[chosen]])[:, 0])
        nearest_room[chosen] = -1
        nearest_cell = np.minimum(nearest_cell, squared_sums(cell, cell[[chosen]])[:, 0])
    return np.array(selected)


def nearest_selected(vectors):
    """每题到同类最近另一题的 RMS 距离。单题类别没有可比较的另一题。"""
    if len(vectors) == 1:
        return [None]
    distances = np.sqrt(squared_sums(vectors, vectors) / vectors.shape[1])
    np.fill_diagonal(distances, np.inf)
    return distances.min(axis=1)


def select_from_features(data_dir, advantage, n=30, min_room_distance=DEFAULT_MIN_ROOM_DISTANCE):
    """读取一个优势目录的三类特征，三类均选满后再输出题单及选样参数。"""
    if not isinstance(advantage, (int, np.integer)) or advantage < 1:
        raise ValueError("优势步数必须是正整数")
    directory = Path(data_dir) / f"advantage_{advantage}"
    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        for label, name in enumerate(NAMES):
            path = directory / f"{name.lower()}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"缺少 {name} 特征文件 {path}，请先完成该优势的第二步")
            with np.load(path) as tasks:
                ids = tasks["task_ids"]
                order = np.argsort(ids)
                task_ids = ids[order]
                layout_ids = tasks["layout_ids"][order]
                positions = tasks["positions"][order]
                minima = tasks["min_actions"][order]
                room = tasks["room_hops"][order]
                cell = tasks["cell_steps"][order]
            if np.any(task_ids[1:] == task_ids[:-1]):
                raise ValueError(f"{name} 特征文件中存在重复任务编号")
            if minima.shape != (len(ids), len(NAMES)):
                raise ValueError(f"{name} 特征文件的路线动作数与任务行数或类别数不一致")
            gaps = np.diff(np.sort(minima, axis=1)[:, :2], axis=1)
            if np.any(minima.argmin(axis=1) != label) or np.any(gaps != advantage):
                raise ValueError(f"{name} 特征文件包含类别错误或优势不等于 {advantage} 步的候选题")
            try:
                selected = select_tasks(room, cell, n, min_room_distance)
            except ValueError as error:
                raise ValueError(f"{name}（优势 {advantage} 步）：{error}") from error
            room_distance = nearest_selected(room[selected])
            cell_distance = nearest_selected(cell[selected])
            for rank, (i, room_min, cell_min) in enumerate(zip(selected, room_distance, cell_distance), 1):
                rows.append([name, rank, task_ids[i], layout_ids[i], advantage, *positions[i], *minima[i],
                             room_min, cell_min])
            summary = f"{name}：已选 {len(selected)} 题"
            if n > 1:
                summary += f"，最小房间距离 {room_distance.min():.4f}，最小格子距离 {cell_distance.min():.4f}"
            print(summary, flush=True)

    output = selection_path(directory, n, min_room_distance)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["category", "selection_order", "task_id", "layout_id", "advantage_steps",
                         "A1", "A2", "A3", "B1", "B2", "B3",
                         "Package_min_actions", "Batch_min_actions", "Mixed_min_actions",
                         "nearest_room_distance", "nearest_cell_distance"])
        writer.writerows(rows)
    parameters = {"advantage": int(advantage), "n": int(n), "min_room_distance": float(min_room_distance)}
    output.with_suffix(".json").write_text(json.dumps(parameters, indent=2) + "\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/task_screening", help="任务库根目录")
    parser.add_argument("--advantage", required=True, type=int, help="精确的优势步数")
    parser.add_argument("--n", type=int, default=30, help="每类题数（默认 30）")
    parser.add_argument("--min-room-distance", type=float, default=DEFAULT_MIN_ROOM_DISTANCE,
                        help="类内最小房间 RMS 距离（默认 sqrt(1/3)）")
    args = parser.parse_args()
    try:
        output = select_from_features(args.data_dir, args.advantage, args.n, args.min_room_distance)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f"{error}\n")
    print(f"题单已保存至 {output}")


if __name__ == "__main__":
    main()

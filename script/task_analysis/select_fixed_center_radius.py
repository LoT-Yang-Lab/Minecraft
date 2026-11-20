"""按真实地图距离作半径覆盖，并为每组选择受半径约束的中心任务。"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from numba import get_num_threads, njit, prange, set_num_threads

try:
    from script.task_analysis.analyze_fixed_center_mds import KINDS, ROOT, SOURCE_DIR, _task_distance
except ModuleNotFoundError:
    from analyze_fixed_center_mds import KINDS, ROOT, SOURCE_DIR, _task_distance

MDS_DIR = ROOT / "data/fixed_center_mds_delta18"
OUTPUT_DIR = ROOT / "data/fixed_center_radius_delta18"
TOLERANCE = 1e-10


@njit(parallel=True)
def _cover_radii(positions, distances, radii, first):
    """半径从大到小共享最远点前缀；只存每个半径的一次分组快照。"""
    count = len(positions)
    centers = np.empty(count, dtype=np.int64)
    center_count = 0
    nearest = np.full(count, np.inf)
    labels = np.zeros(count, dtype=np.int32)
    snapshots = np.empty((len(radii), count), dtype=np.int32)
    counts = np.empty(len(radii), dtype=np.int64)
    next_index = first
    maximum = np.inf
    for radius_index in range(len(radii)):
        while maximum > radii[radius_index] + TOLERANCE:
            centers[center_count] = next_index
            for index in prange(count):
                value = _task_distance(positions[index], positions[next_index], distances)
                if value < nearest[index]:
                    nearest[index] = value
                    labels[index] = center_count
            center_count += 1
            next_index = np.argmax(nearest)
            maximum = nearest[next_index]
        snapshots[radius_index] = labels
        counts[radius_index] = center_count
    return centers[:center_count], snapshots, counts


@njit(parallel=True)
def _constrained_medoids(positions, distances, order, offsets, radius):
    """固定组内枚举全部中心候选：先满足半径，再最小化组内总距离。"""
    cluster_count = len(offsets) - 1
    centers = np.empty(cluster_count, dtype=np.int64)
    cluster_radius = np.empty(cluster_count, dtype=np.float64)
    cluster_mean = np.empty(cluster_count, dtype=np.float64)
    distance_to_center = np.empty(len(positions), dtype=np.float64)
    for group in prange(cluster_count):
        members = order[offsets[group]:offsets[group + 1]]
        size = len(members)
        sums = np.zeros(size)
        maxima = np.zeros(size)
        for left in range(size):
            for right in range(left + 1, size):
                value = _task_distance(positions[members[left]], positions[members[right]], distances)
                sums[left] += value
                sums[right] += value
                maxima[left] = max(maxima[left], value)
                maxima[right] = max(maxima[right], value)
        best, minimum = 0, np.inf
        for candidate in range(size):
            if maxima[candidate] <= radius + TOLERANCE and sums[candidate] < minimum - TOLERANCE:
                best, minimum = candidate, sums[candidate]
        center = members[best]
        centers[group] = center
        cluster_radius[group] = maxima[best]
        cluster_mean[group] = sums[best] / size
        for index in members:
            distance_to_center[index] = _task_distance(positions[index], positions[center], distances)
    return centers, distance_to_center, cluster_radius, cluster_mean


def radius_groups(positions, distances, radii=(1., 2., 3., 4.), seed=0):
    """全部任务参与分组；每组中心是一道真实任务，组内距离中心均不超过r。"""
    positions = np.asarray(positions, dtype=np.int16)
    radii = np.asarray(sorted(set(radii), reverse=True), dtype=float)
    first = int(np.random.default_rng(seed).integers(len(positions)))
    seeds, snapshots, counts = _cover_radii(positions, distances, radii, first)
    results = {}
    for radius, labels, count in zip(radii, snapshots, counts):
        started = perf_counter()
        sizes = np.bincount(labels, minlength=count)
        order = np.argsort(labels, kind="stable")
        offsets = np.r_[0, np.cumsum(sizes)]
        centers, nearest, actual_radius, mean = _constrained_medoids(
            positions, distances, order, offsets, radius)
        results[float(radius)] = {"labels": labels, "center_indices": centers,
                                "seed_center_indices": seeds[:count].copy(),
                                "distance_to_center": nearest, "cluster_sizes": sizes,
                                "cluster_radius": actual_radius, "cluster_mean_distance": mean}
        print(f"r={radius:g}: {count:,}个中心，最大覆盖距离{actual_radius.max():.3f}，"
              f"组内中心计算{perf_counter() - started:.1f}秒", flush=True)
    return results


def select_tasks(mds_dir=MDS_DIR, source_dir=SOURCE_DIR, output_dir=OUTPUT_DIR,
                 radii=(1., 2., 3., 4.), seed=0):
    """使用已有地图MDS任务行号，保存全部任务的分组与中心，不改变源任务。"""
    mds_dir, source_dir, output_dir = Path(mds_dir), Path(source_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    distances = np.load(source_dir / "distances.npy").astype(np.int16)
    reports, center_rows = [], []
    previous_threads = get_num_threads()
    set_num_threads(min(previous_threads, 32))
    try:
        for kind in KINDS:
            started = perf_counter()
            with np.load(mds_dir / f"{kind}.npz") as archive:
                tasks = {key: archive[key] for key in
                         ("positions", "task_id", "room_trial_id", "layout_id")}
            print(f"{kind}: 对全部{len(tasks['positions']):,}个任务作半径覆盖", flush=True)
            groups = radius_groups(tasks["positions"], distances, radii=radii, seed=seed)
            elapsed = perf_counter() - started
            for radius in sorted(groups):
                result = groups[radius]
                folder = output_dir / f"r_{radius:g}"
                folder.mkdir(parents=True, exist_ok=True)
                centers = result["center_indices"]
                np.savez_compressed(folder / f"{kind}.npz", task_id=tasks["task_id"], **result,
                                    center_task_ids=tasks["task_id"][centers])
                reports.append({"radius": radius, "kind": kind, "task_count": len(tasks["positions"]),
                                "center_count": len(centers), "max_radius": float(result["cluster_radius"].max()),
                                "mean_distance": float(result["distance_to_center"].mean()),
                                "min_cluster_size": int(result["cluster_sizes"].min()),
                                "max_cluster_size": int(result["cluster_sizes"].max()),
                                "selected_room_layout_count": len(np.unique(tasks["room_trial_id"][centers])),
                                "selected_occupancy_count": len(np.unique(tasks["layout_id"][centers])),
                                "seconds": elapsed})
                for group, center in enumerate(centers):
                    center_rows.append({"radius": radius, "kind": kind, "cluster": group,
                                        "center_index": int(center), "task_id": int(tasks["task_id"][center]),
                                        "room_trial_id": int(tasks["room_trial_id"][center]),
                                        "layout_id": int(tasks["layout_id"][center]),
                                        "cluster_size": int(result["cluster_sizes"][group]),
                                        "cluster_radius": float(result["cluster_radius"][group]),
                                        "cluster_mean_distance": float(result["cluster_mean_distance"][group])})
    finally:
        set_num_threads(previous_threads)
    pd.DataFrame(reports).to_csv(output_dir / "class_summary.csv", index=False)
    pd.DataFrame(center_rows).to_csv(output_dir / "centers.csv", index=False)
    sources = [mds_dir / "summary.json", *(mds_dir / f"{kind}.npz" for kind in KINDS),
               source_dir / "distances.npy", Path(__file__), Path(__file__).with_name("analyze_fixed_center_mds.py")]
    summary = {"mds_dir": str(mds_dir.resolve()), "source_dir": str(source_dir.resolve()),
               "seed": seed, "radii": sorted(set(map(float, radii))),
               "distance_rule": "D(t,u)=min_π sum_i[d(A_i^t,A_π(i)^u)+d(B_i^t,B_π(i)^u)]/6；"
                                "d为真实四邻接格子最短距离，六种整对重编号消除包裹编号影响；单位为六目标平均移动步数。",
               "grouping_rule": "固定种子先选一道真实任务，以最远点优先不断增加种子中心，"
                                "每次将全部任务分给最近种子，直到最大最近中心距离≤r。"
                                "半径从大到小共享最远点前缀；距离并列时保留较早加入的种子中心。",
               "center_rule": "固定每个半径的分组，组内枚举所有真实任务，要求到每个组员距离≤r，"
                              "在可行候选中选择总距离最小者；并列选源任务行号最小者。"
                              "受半径约束medoid替换后不重新分组，因此所有任务仍在其中心r内。",
               "separation_rule": "最远点种子中心两两距离>r；最终medoid中心两两距离不保证>r。",
               "scope": "各类别全部优势18任务参与，保留全部分组和真实中心，不在二维MDS图上分组，"
                        "不抽样省略、不作全任务两两矩阵；组数表示给定r下覆盖数量，不表示发现了自然类别数。",
               "timing_rule": "seconds为该类别全部半径的联合运行时间，不能按半径相加。",
               "class_summary": reports,
               "source_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in sources}}
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mds-dir", type=Path, default=MDS_DIR)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--radii", type=float, nargs="+", default=[1., 2., 3., 4.])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    select_tasks(args.mds_dir, args.source_dir, args.output_dir, args.radii, args.seed)


if __name__ == "__main__":
    main()

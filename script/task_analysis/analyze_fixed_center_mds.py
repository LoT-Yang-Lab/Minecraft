"""固定优势任务的地图编码、配对不变距离和全任务地标经典MDS。"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from numba import get_num_threads, njit, prange, set_num_threads
from scipy.stats import pearsonr, spearmanr
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.task.grid import build_grid

KINDS = ("package", "batch", "mixed")
EVENTS = ("A1", "A2", "A3", "B1", "B2", "B3")
FEATURE_DIR = ROOT / "data/fixed_center_features_delta18"
SOURCE_DIR = ROOT / "data/maps/rooms_fixed_center_candidates_001"
OUTPUT_DIR = ROOT / "data/fixed_center_mds_delta18"


def canonical_positions(positions, node_rooms):
    """按取件房间号排序，配送点随所属包裹一起重编号。"""
    order = np.argsort(node_rooms[positions[:, :3]], axis=1)
    return np.column_stack((np.take_along_axis(positions[:, :3], order, axis=1),
                            np.take_along_axis(positions[:, 3:], order, axis=1)))


def build_map_features(positions, node_rooms, target_cells):
    """六个物品通道乘可放目标格子；固定起点、墙和走廊不重复编码。"""
    positions = canonical_positions(np.asarray(positions), node_rooms)
    lookup = np.full(len(node_rooms), -1, dtype=int)
    lookup[target_cells] = np.arange(len(target_cells))
    features = np.zeros((len(positions), len(EVENTS), len(target_cells)), dtype=np.uint8)
    features[np.arange(len(positions))[:, None], np.arange(6), lookup[positions]] = 1
    return features.reshape(len(positions), -1)


@njit(inline="always")
def _task_distance(left, right, distances):
    """三对物品的3×3分配代价，枚举六种联合重编号。"""
    c00 = distances[left[0], right[0]] + distances[left[3], right[3]]
    c01 = distances[left[0], right[1]] + distances[left[3], right[4]]
    c02 = distances[left[0], right[2]] + distances[left[3], right[5]]
    c10 = distances[left[1], right[0]] + distances[left[4], right[3]]
    c11 = distances[left[1], right[1]] + distances[left[4], right[4]]
    c12 = distances[left[1], right[2]] + distances[left[4], right[5]]
    c20 = distances[left[2], right[0]] + distances[left[5], right[3]]
    c21 = distances[left[2], right[1]] + distances[left[5], right[4]]
    c22 = distances[left[2], right[2]] + distances[left[5], right[5]]
    return min(c00 + c11 + c22, c00 + c12 + c21,
               c01 + c10 + c22, c01 + c12 + c20,
               c02 + c10 + c21, c02 + c11 + c20) / 6.0


@njit(parallel=True)
def task_distances(left, right, distances):
    """以真实格子距离比较全部left×right任务，不建立one-hot欧氏距离。"""
    result = np.empty((len(left), len(right)), dtype=np.float64)
    for i in prange(len(left)):
        for j in range(len(right)):
            result[i, j] = _task_distance(left[i], right[j], distances)
    return result


@njit(parallel=True)
def pair_task_distances(positions, first, second, distances):
    """固定任务对的原始距离，用于独立抽样评估。"""
    result = np.empty(len(first), dtype=np.float64)
    for i in prange(len(first)):
        result[i] = _task_distance(positions[first[i]], positions[second[i]], distances)
    return result


def select_landmarks(room_trial_ids, count, seed=0):
    """各房间配对布局轮流取题；足额时先覆盖每个布局，再补充变体。"""
    rng = np.random.default_rng(seed)
    order = np.argsort(room_trial_ids, kind="stable")
    boundaries = np.flatnonzero(np.diff(room_trial_ids[order])) + 1
    groups = np.split(order, boundaries)
    for group in groups:
        rng.shuffle(group)
    selected, level = [], 0
    count = min(count, len(room_trial_ids))
    while len(selected) < count:
        for group_index in rng.permutation(len(groups)):
            group = groups[group_index]
            if level < len(group):
                selected.append(group[level])
                if len(selected) == count:
                    break
        level += 1
    return np.asarray(selected, dtype=np.int64)


def fit_landmark_mds(distances, n_components=3):
    """经典MDS双中心化，只保留最大的正特征值；不足的坐标补零。"""
    squared = np.asarray(distances, dtype=float) ** 2
    means = squared.mean(axis=0)
    grand_mean = squared.mean()
    gram = -.5 * (squared - means[:, None] - means[None, :] + grand_mean)
    take = min(n_components, len(gram))
    values, vectors = np.linalg.eigh(gram)
    values, vectors = values[-take:][::-1], vectors[:, -take:][:, ::-1]
    positive = values > np.finfo(float).eps * len(gram) * max(1, values[0])
    eigenvalues = np.zeros(n_components)
    eigenvectors = np.zeros((len(gram), n_components))
    rank = int(positive.sum())
    eigenvalues[:rank] = values[positive]
    eigenvectors[:, :rank] = vectors[:, positive]
    return {"coordinates": eigenvectors * np.sqrt(eigenvalues),
            "eigenvalues": eigenvalues, "eigenvectors": eigenvectors,
            "squared_distance_mean": means, "grand_mean": grand_mean}


def project_landmark_mds(distances, fit):
    """Gower外推：使用地标特征方向给每个任务计算同一坐标系中的位置。"""
    centered = np.asarray(distances, dtype=float) ** 2
    row_means = centered.mean(axis=1)
    centered -= row_means[:, None]
    centered -= fit["squared_distance_mean"][None, :]
    centered += fit["grand_mean"]
    centered *= -.5
    scales = np.sqrt(fit["eigenvalues"])
    directions = np.divide(fit["eigenvectors"], scales,
                           out=np.zeros_like(fit["eigenvectors"]), where=scales > 0)
    return centered @ directions


def _evaluate(positions, coordinates, distances, count, seed):
    rng = np.random.default_rng(seed)
    first = rng.integers(len(positions), size=count)
    second = rng.integers(len(positions) - 1, size=count)
    second += second >= first
    true = pair_task_distances(positions, first, second, distances)
    pairs = {"first": first, "second": second, "true_distance": true}
    metrics = {}
    for dimensions in (2, 3):
        embedded = np.linalg.norm(coordinates[first, :dimensions] - coordinates[second, :dimensions], axis=1)
        residual = np.sum((true - embedded) ** 2)
        metrics.update({f"stress_{dimensions}d": float(np.sqrt(residual / np.sum(embedded ** 2))),
                        f"relative_error_{dimensions}d": float(np.sqrt(residual / np.sum(true ** 2))),
                        f"pearson_{dimensions}d": float(pearsonr(true, embedded).statistic),
                        f"spearman_{dimensions}d": float(spearmanr(true, embedded).statistic)})
        pairs[f"embedded_distance_{dimensions}d"] = embedded
    return metrics, pairs


def analyze_tasks(feature_dir=FEATURE_DIR, source_dir=SOURCE_DIR, output_dir=OUTPUT_DIR,
                  landmarks=2048, seed=0, evaluation_pairs=50000):
    """逐类别拟合地标、分块投影全部达标任务；误差仅用固定抽样任务对估计。"""
    feature_dir, source_dir, output_dir = Path(feature_dir), Path(source_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    layout = json.loads((source_dir / "grid_layout.json").read_text(encoding="utf-8"))
    cells = np.load(source_dir / "grid_cells.npy")
    distances = np.load(source_dir / "distances.npy").astype(np.int16)
    node_rooms = build_grid(layout)[cells[:, 0], cells[:, 1]]
    target_cells = np.flatnonzero((node_rooms > 0) & (node_rooms < 10))
    np.save(output_dir / "target_allowed_cells.npy", target_cells)
    definitions = pd.DataFrame({"feature_index": np.arange(6 * len(target_cells)),
                                "channel": np.repeat(EVENTS, len(target_cells)),
                                "grid_index": np.tile(target_cells, 6),
                                "row": np.tile(cells[target_cells, 0], 6),
                                "col": np.tile(cells[target_cells, 1], 6),
                                "room": np.tile(node_rooms[target_cells], 6)})
    definitions.to_csv(output_dir / "feature_definitions.csv", index=False)
    reports = []
    previous_threads = get_num_threads()
    set_num_threads(min(previous_threads, 32))
    try:
        with threadpool_limits(limits=8):
            for kind_index, kind in enumerate(KINDS):
                started = perf_counter()
                with np.load(feature_dir / f"{kind}.npz") as archive:
                    tasks = {name: archive[name] for name in
                             ("task_id", "room_trial_id", "layout_id", "positions", "advantage")}
                positions = tasks["positions"].astype(np.int16)
                indices = select_landmarks(tasks["room_trial_id"], landmarks, seed)
                anchors = positions[indices]
                landmark_distances = task_distances(anchors, anchors, distances)
                fit = fit_landmark_mds(landmark_distances)
                coordinates = np.empty((len(positions), 3), dtype=float)
                for start in range(0, len(positions), 2048):
                    stop = min(start + 2048, len(positions))
                    cross_distances = task_distances(positions[start:stop], anchors, distances)
                    coordinates[start:stop] = project_landmark_mds(cross_distances, fit)
                metrics, pairs = _evaluate(positions, coordinates, distances, evaluation_pairs,
                                           np.random.SeedSequence([seed, kind_index]))
                map_features = build_map_features(positions, node_rooms, target_cells)
                np.savez_compressed(output_dir / f"{kind}.npz", **tasks,
                                    map_features=map_features,
                                    canonical_positions=canonical_positions(positions, node_rooms),
                                    coordinates_2d=coordinates[:, :2], coordinates_3d=coordinates,
                                    landmark_indices=indices,
                                    landmark_coordinates=fit["coordinates"],
                                    landmark_eigenvalues=fit["eigenvalues"],
                                    landmark_eigenvectors=fit["eigenvectors"],
                                    landmark_squared_distance_mean=fit["squared_distance_mean"],
                                    landmark_grand_mean=fit["grand_mean"])
                np.savez_compressed(output_dir / f"{kind}_evaluation_pairs.npz", **pairs)
                report = {"kind": kind, "task_count": len(positions),
                          "feature_count": map_features.shape[1], "landmark_count": len(indices),
                          "room_layout_count": len(np.unique(tasks["room_trial_id"])),
                          "landmark_room_layout_count": len(np.unique(tasks["room_trial_id"][indices])),
                          "evaluation_pairs": evaluation_pairs, **metrics,
                          "seconds": perf_counter() - started}
                reports.append(report)
                print(f"{kind}: {len(positions):,}个任务全部投影，{len(indices):,}个地标，"
                      f"用时{report['seconds']:.1f}秒", flush=True)
    finally:
        set_num_threads(previous_threads)
    pd.DataFrame(reports).to_csv(output_dir / "class_summary.csv", index=False)
    sources = [source_dir / name for name in ("summary.json", "grid_layout.json", "grid_cells.npy", "distances.npy")]
    sources += [feature_dir / name for name in ("summary.json", *(f"{kind}.npz" for kind in KINDS))]
    summary = {"feature_dir": str(feature_dir.resolve()), "source_dir": str(source_dir.resolve()),
               "seed": seed, "requested_landmarks": landmarks, "evaluation_pairs": evaluation_pairs,
               "event_order": list(EVENTS), "feature_count": 6 * len(target_cells),
               "encoding_rule": "按A所在房间号排序，同步重编号B；六通道×81个外围房间格子，通道优先的486维uint8独热地图。固定S、墙、通路不作为变量。positions保留输入编号，canonical_positions对应地图通道的规范编号。",
               "distance_rule": "D(t,u)=min_π sum_i[d(A_i^t,A_π(i)^u)+d(B_i^t,B_π(i)^u)]/6；d为真实四邻接格子最短距离，π为六种整对重编号。不是独热向量的欧氏距离。",
               "landmark_rule": "各类别独立按具体房间布局轮流均衡抽取地标，随机种子固定；数量足够时先覆盖全部布局。",
               "mds_rule": "仅地标距离矩阵作经典MDS双中心化，保留最大三个正特征值；全部任务使用Gower/Nystrom公式分块外推，二维取前三维坐标的前两列。是地标近似，不是全量SMACOF。",
               "centering_rule": "B_LL=-0.5*(D_LL²-rowmean-colmean+grandmean)；b_xL=-0.5*(d_xL²-mean(d_xL²)-colmean(D_LL²)+grandmean)，X=b_xL V Λ^(-1/2)。",
               "evaluation_rule": "每类别固定随机抽样任务对，允许有放回但不取同一任务自身；只估计抽样对失真，不冒充全量误差。不报告PCA解释方差。",
               "stress_rule": "Stress1=sqrt(sum((D-dhat)^2)/sum(dhat^2))；relative_error=sqrt(sum((D-dhat)^2)/sum(D^2))；均不额外拟合距离缩放。",
               "scope": "保留每类全部输入任务、地图编码与二维/三维坐标；不聚类、不挑选训练题、不修改源任务池。",
               "class_summary": reports,
               "source_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in sources},
               "analysis_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=FEATURE_DIR)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--landmarks", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--evaluation-pairs", type=int, default=50000)
    result = analyze_tasks(**vars(parser.parse_args()))
    print(pd.DataFrame(result["class_summary"]).to_string(index=False))

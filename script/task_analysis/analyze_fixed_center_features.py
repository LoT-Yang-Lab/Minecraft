"""固定优势任务的21维格子距离特征、重复统计和逐类别PCA。"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.task.grid import build_grid
from cognitivemap.task.optimal import EVENTS

KINDS = ("package", "batch", "mixed")
POINTS = ("S", *EVENTS)
PAIR_INDICES = np.array(np.triu_indices(len(POINTS), 1)).T
FEATURE_NAMES = tuple(f"{POINTS[a]}_{POINTS[b]}" for a, b in PAIR_INDICES)
SOURCE_DIR = ROOT / "data/maps/rooms_fixed_center_candidates_001"
OUTPUT_DIR = ROOT / "data/fixed_center_features_delta18"


def build_distance_features(distances, start, positions, node_rooms):
    """按A所在房间排序并同步重排B，返回七点两两最短距离。"""
    positions = np.asarray(positions)
    order = np.argsort(node_rooms[positions[:, :3]], axis=1)
    a = np.take_along_axis(positions[:, :3], order, axis=1)
    b = np.take_along_axis(positions[:, 3:], order, axis=1)
    points = np.column_stack((np.full(len(positions), start), a, b))
    return distances[points[:, PAIR_INDICES[:, 0]], points[:, PAIR_INDICES[:, 1]]]


def analyze_tasks(source_dir=SOURCE_DIR, output_dir=OUTPUT_DIR, advantage=18):
    """保留全部达标任务，逐类标准化并拟合PCA；去重只用于计数和展示。"""
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_summary = json.loads((source_dir / "summary.json").read_text(encoding="utf-8"))
    layout = json.loads((source_dir / "grid_layout.json").read_text(encoding="utf-8"))
    grid = build_grid(layout)
    cells = np.load(source_dir / "grid_cells.npy")
    distances = np.load(source_dir / "distances.npy")
    node_rooms = grid[cells[:, 0], cells[:, 1]]
    occupancies = pd.read_csv(source_dir / "room_layouts.csv").set_index("room_trial_id").layout_id
    reports, variances, loadings, scales = [], [], [], []
    for kind in KINDS:
        with np.load(source_dir / f"{kind}.npz") as archive:
            selected = archive["advantage"] == advantage
            tasks = {name: archive[name][selected] for name in
                     ("task_id", "room_trial_id", "positions", "position_code", "costs", "advantage")}
        features = build_distance_features(distances, source_summary["player_index"],
                                           tasks["positions"], node_rooms)
        unique, representatives, inverse, counts = np.unique(
            features, axis=0, return_index=True, return_inverse=True, return_counts=True)
        scaler = StandardScaler()
        standardized = scaler.fit_transform(features)
        pca = PCA(svd_solver="full").fit(standardized)
        scores = pca.transform(standardized)
        cumulative = pca.explained_variance_ratio_.cumsum()
        layout_ids = occupancies.loc[tasks["room_trial_id"]].to_numpy(dtype=np.int32)
        np.savez_compressed(output_dir / f"{kind}.npz", **tasks, layout_id=layout_ids,
                            features=features, unique_features=unique,
                            representative_indices=representatives, feature_id=inverse,
                            feature_counts=counts, scores=scores,
                            components=pca.components_, mean=scaler.mean_, scale=scaler.scale_,
                            explained_variance=pca.explained_variance_,
                            explained_variance_ratio=pca.explained_variance_ratio_)
        reports.append({"kind": kind, "advantage": advantage, "task_count": len(features),
                        "room_layout_count": len(np.unique(tasks["room_trial_id"])),
                        "occupancy_count": len(np.unique(layout_ids)),
                        "unique_feature_count": len(unique),
                        "duplicate_feature_tasks": len(features) - len(unique),
                        "largest_duplicate_group": int(counts.max()),
                        "pc2_variance": float(cumulative[1]), "pc3_variance": float(cumulative[2]),
                        **{f"components_{percent}": int(np.searchsorted(cumulative, percent / 100) + 1)
                           for percent in (80, 90, 95)}})
        variances.extend({"kind": kind, "component": i + 1,
                          "explained_variance_ratio": float(value),
                          "cumulative_variance_ratio": float(cumulative[i])}
                         for i, value in enumerate(pca.explained_variance_ratio_))
        loadings.extend({"kind": kind, "component": i + 1, "feature": name, "loading": float(value)}
                        for i, row in enumerate(pca.components_)
                        for name, value in zip(FEATURE_NAMES, row))
        scales.extend({"kind": kind, "feature": name, "mean": float(mean), "scale": float(scale)}
                      for name, mean, scale in zip(FEATURE_NAMES, scaler.mean_, scaler.scale_))

    pd.DataFrame(reports).to_csv(output_dir / "class_summary.csv", index=False)
    pd.DataFrame(variances).to_csv(output_dir / "pca_variance.csv", index=False)
    pd.DataFrame(loadings).to_csv(output_dir / "pca_loadings.csv", index=False)
    pd.DataFrame(scales).to_csv(output_dir / "feature_scaling.csv", index=False)
    pd.DataFrame({"feature_index": np.arange(21), "feature": FEATURE_NAMES,
                  "from": [POINTS[a] for a, _ in PAIR_INDICES],
                  "to": [POINTS[b] for _, b in PAIR_INDICES]}).to_csv(
                      output_dir / "feature_definitions.csv", index=False)
    sources = [source_dir / name for name in ("summary.json", "grid_layout.json", "grid_cells.npy",
               "distances.npy", "room_layouts.csv", *(f"{kind}.npz" for kind in KINDS))]
    summary = {"advantage": advantage, "source_dir": str(source_dir.resolve()),
               "samples_per_room_layout": source_summary["samples_per_layout"],
               "feature_names": list(FEATURE_NAMES), "feature_count": 21,
               "feature_rule": "固定S为L10中心，按取件房间号排序并同步重排配送身份；七点上三角21条真实格子最短距离。",
               "scaling_rule": "各类别全部达标任务分别作零均值、单位标准差变换；不白化。",
               "pca_rule": "各类别独立拟合全部21个主成分，拟合使用全部任务及其原始频率。",
               "unique_rule": "规范编号后，21维整数距离完全相同才合并为同一特征向量；不等于同一物理布局或同一簇。",
               "scope": "只构造特征、统计重复和PCA；不聚类、不抽选训练题、不改变基础任务池。",
               "class_summary": reports,
               "source_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in sources},
               "analysis_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--advantage", type=int, default=18)
    result = analyze_tasks(**vars(parser.parse_args()))
    print(pd.DataFrame(result["class_summary"]).to_string(index=False))

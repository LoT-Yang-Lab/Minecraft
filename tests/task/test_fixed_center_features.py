"""核对21维的配对身份、特征去重与全量PCA的信息保留。"""

import json

import numpy as np
import pandas as pd

from script.task_analysis.analyze_fixed_center_features import FEATURE_NAMES, analyze_tasks, build_distance_features
from script.task_analysis.build_fixed_center_tasks import KINDS, SOURCE_MAP
from cognitivemap.task.grid import build_grid, build_grid_distances


def test_distances_keep_all_pairs_and_ignore_only_joint_package_relabeling():
    positions = np.array([[1, 2, 3, 5, 7, 9]])
    nodes = np.arange(11)
    distances = np.abs(nodes[:, None] - nodes)
    expected = np.array([[1, 2, 3, 5, 7, 9, 1, 2, 4, 6, 8,
                          1, 3, 5, 7, 2, 4, 6, 2, 4, 2]])
    features = build_distance_features(distances, 0, positions, nodes)
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == 21
    np.testing.assert_array_equal(features, expected)
    permutation = [2, 0, 1, 5, 3, 4]
    np.testing.assert_array_equal(build_distance_features(distances, 0, positions[:, permutation], nodes),
                                  features)
    changed_pairs = positions[:, [0, 1, 2, 4, 3, 5]]
    assert not np.array_equal(build_distance_features(distances, 0, changed_pairs, nodes), features)


def test_analysis_preserves_frequency_tracks_duplicates_and_reconstructs_distances(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    layout = json.loads(SOURCE_MAP.read_text())
    grid = build_grid(layout)
    cells, distances = build_grid_distances(grid)
    start = np.flatnonzero((cells == layout["rooms"]["L10"]).all(axis=1))[0]
    node_rooms = grid[cells[:, 0], cells[:, 1]]
    tiles = [np.flatnonzero(node_rooms == room) for room in range(1, 7)]
    positions = np.array([[tiles[i][(j * (i + 2)) % 9] for i in range(6)] for j in range(9)])
    positions = np.vstack((positions, positions[[0, 0, 1, 3]]))
    (source / "summary.json").write_text(json.dumps({"player_index": int(start), "samples_per_layout": 600}))
    (source / "grid_layout.json").write_text(json.dumps(layout))
    np.save(source / "grid_cells.npy", cells)
    np.save(source / "distances.npy", distances)
    pd.DataFrame({"room_trial_id": [1], "layout_id": [7]}).to_csv(source / "room_layouts.csv", index=False)
    for kind in KINDS:
        np.savez_compressed(source / f"{kind}.npz", positions=positions,
                            task_id=np.arange(len(positions)), room_trial_id=np.ones(len(positions), dtype=int),
                            position_code=np.arange(len(positions)), costs=np.zeros((len(positions), 3)),
                            advantage=np.array([18] * (len(positions) - 1) + [17]))
    summary = analyze_tasks(source, output)
    for row in summary["class_summary"]:
        with np.load(output / f"{row['kind']}.npz") as z:
            assert row["task_count"] == len(positions) - 1
            assert (z["advantage"] == 18).all()
            assert row["room_layout_count"] == row["occupancy_count"] == 1
            np.testing.assert_array_equal(z["unique_features"][z["feature_id"]], z["features"])
            np.testing.assert_array_equal(z["features"][z["representative_indices"]], z["unique_features"])
            assert z["feature_counts"].sum() == row["task_count"]
            assert row["duplicate_feature_tasks"] == row["task_count"] - row["unique_feature_count"]
            # 拟合保留重复任务的原始频率，并且完整主成分能还原每条原始距离。
            np.testing.assert_allclose(z["mean"], z["features"].mean(axis=0))
            standardized = (z["features"] - z["mean"]) / z["scale"]
            np.testing.assert_allclose(z["scores"] @ z["components"], standardized, atol=1e-10)
            np.testing.assert_allclose(z["scores"].var(axis=0, ddof=1), z["explained_variance"], atol=1e-10)
            cumulative = z["explained_variance_ratio"].cumsum()
            np.testing.assert_allclose(cumulative[-1], 1)
            assert row["components_90"] == np.searchsorted(cumulative, .9) + 1
    definitions = pd.read_csv(output / "feature_definitions.csv")
    assert len(definitions) == 21
    assert (definitions["from"] == "S").sum() == 6

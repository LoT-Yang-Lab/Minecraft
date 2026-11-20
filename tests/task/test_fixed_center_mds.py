"""核对地图配对身份、任务距离和地标MDS的全任务外推。"""

from itertools import permutations
import json

import numpy as np
from scipy.spatial.distance import cdist

from cognitivemap.task.grid import build_grid, build_grid_distances
from script.task_analysis.analyze_fixed_center_mds import (
    KINDS, SOURCE_DIR, analyze_tasks, build_map_features, fit_landmark_mds,
    pair_task_distances, project_landmark_mds, select_landmarks, task_distances,
)


def test_map_features_are_six_one_hot_channels_and_ignore_joint_relabeling():
    layout = json.loads((SOURCE_DIR / "grid_layout.json").read_text())
    grid = build_grid(layout)
    cells, _ = build_grid_distances(grid)
    rooms = grid[cells[:, 0], cells[:, 1]]
    allowed = np.flatnonzero((rooms > 0) & (rooms < 10))
    positions = np.array([[np.flatnonzero(rooms == room)[4] for room in (3, 1, 2, 6, 4, 5)]])
    features = build_map_features(positions, rooms, allowed)
    assert features.shape == (1, 486)
    assert features.dtype == np.uint8
    np.testing.assert_array_equal(features.reshape(1, 6, 81).sum(axis=2), np.ones((1, 6)))
    expected = positions[:, [1, 2, 0, 4, 5, 3]]
    np.testing.assert_array_equal(allowed[features.reshape(1, 6, 81).argmax(axis=2)], expected)
    np.testing.assert_array_equal(build_map_features(positions[:, [2, 0, 1, 5, 3, 4]], rooms, allowed), features)
    assert not np.array_equal(build_map_features(positions[:, [0, 1, 2, 4, 3, 5]], rooms, allowed), features)


def test_task_metric_matches_six_permutations_and_keeps_pair_identity():
    nodes = np.arange(20)
    distances = np.abs(nodes[:, None] - nodes).astype(np.int16)
    left = np.array([[1, 6, 9, 12, 15, 19], [2, 5, 8, 13, 16, 18]], dtype=np.int16)
    right = left[:, [2, 0, 1, 5, 3, 4]]
    actual = task_distances(left, right, distances)
    expected = np.array([[min(sum(distances[a[i], b[p[i]]] + distances[a[i + 3], b[p[i] + 3]]
                                  for i in range(3)) / 6 for p in permutations(range(3)))
                          for b in right] for a in left])
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(task_distances(right, left, distances), actual.T)
    np.testing.assert_allclose(np.diag(actual), 0)
    assert (actual >= 0).all()
    changed_pairs = left[:, [0, 1, 2, 4, 3, 5]]
    assert task_distances(left[:1], changed_pairs[:1], distances)[0, 0] > 0
    first, second = np.array([0, 1]), np.array([1, 0])
    np.testing.assert_allclose(pair_task_distances(left, first, second, distances),
                               task_distances(left, left, distances)[first, second])


def test_classical_landmark_mds_restores_landmarks_and_unseen_euclidean_points():
    rng = np.random.default_rng(4)
    points = rng.normal(size=(20, 3))
    anchors = points[:9]
    fit = fit_landmark_mds(cdist(anchors, anchors))
    projected = project_landmark_mds(cdist(points, anchors), fit)
    np.testing.assert_allclose(projected[:9], fit["coordinates"], atol=1e-12)
    np.testing.assert_allclose(cdist(projected, projected), cdist(points, points), atol=1e-12)
    line = np.array([[0.], [1.], [3.], [6.]])
    line_fit = fit_landmark_mds(cdist(line, line))
    assert np.count_nonzero(line_fit["eigenvalues"]) == 1
    np.testing.assert_allclose(cdist(line_fit["coordinates"], line_fit["coordinates"]), cdist(line, line), atol=1e-12)


def test_balanced_landmarks_cover_layouts_before_adding_variants():
    ids = np.repeat([8, 3, 12, 1], [7, 3, 6, 4])
    selected = select_landmarks(ids, 9, seed=7)
    np.testing.assert_array_equal(np.sort(ids[selected[:4]]), np.unique(ids))
    np.testing.assert_array_equal(np.sort(ids[selected[4:8]]), np.unique(ids))
    assert len(np.unique(selected)) == 9
    np.testing.assert_array_equal(select_landmarks(ids, 9, seed=7), selected)


def test_analysis_projects_all_tasks_and_stores_reproducible_quality_pairs(tmp_path):
    feature_dir, output = tmp_path / "features", tmp_path / "output"
    feature_dir.mkdir()
    (feature_dir / "summary.json").write_text("{}")
    cells = np.load(SOURCE_DIR / "grid_cells.npy")
    layout = json.loads((SOURCE_DIR / "grid_layout.json").read_text())
    rooms = build_grid(layout)[cells[:, 0], cells[:, 1]]
    rng = np.random.default_rng(9)
    positions = np.array([[rng.choice(np.flatnonzero(rooms == room)) for room in range(1, 7)]
                          for _ in range(24)], dtype=np.int16)
    for kind in KINDS:
        np.savez_compressed(feature_dir / f"{kind}.npz", positions=positions,
                            task_id=np.arange(24), room_trial_id=np.repeat([1, 2, 3], 8),
                            layout_id=np.ones(24, dtype=int), advantage=np.full(24, 18))
    result = analyze_tasks(feature_dir, SOURCE_DIR, output, landmarks=12, evaluation_pairs=100)
    for report in result["class_summary"]:
        kind = report["kind"]
        assert report["task_count"] == 24
        assert report["landmark_count"] == 12
        assert report["landmark_room_layout_count"] == report["room_layout_count"] == 3
        with np.load(output / f"{kind}.npz") as archive:
            assert archive["map_features"].shape == (24, 486)
            np.testing.assert_array_equal(archive["positions"], positions)
            allowed = np.load(output / "target_allowed_cells.npy")
            encoded_positions = allowed[archive["map_features"].reshape(24, 6, 81).argmax(axis=2)]
            np.testing.assert_array_equal(encoded_positions, archive["canonical_positions"])
            np.testing.assert_array_equal(archive["coordinates_2d"], archive["coordinates_3d"][:, :2])
            np.testing.assert_allclose(archive["coordinates_3d"][archive["landmark_indices"]],
                                       archive["landmark_coordinates"], atol=1e-10)
            with np.load(output / f"{kind}_evaluation_pairs.npz") as pairs:
                assert (pairs["first"] != pairs["second"]).all()
                raw = np.load(SOURCE_DIR / "distances.npy").astype(np.int16)
                np.testing.assert_allclose(pairs["true_distance"],
                                           pair_task_distances(positions, pairs["first"], pairs["second"], raw))
                for dimension in (2, 3):
                    observed = pairs[f"embedded_distance_{dimension}d"]
                    true = pairs["true_distance"]
                    error = np.sum((observed - true) ** 2)
                    np.testing.assert_allclose(report[f"stress_{dimension}d"], np.sqrt(error / np.sum(observed ** 2)))
                    np.testing.assert_allclose(report[f"relative_error_{dimension}d"], np.sqrt(error / np.sum(true ** 2)))

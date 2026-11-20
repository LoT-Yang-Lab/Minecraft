"""核对全部任务的半径覆盖、真实中心和精确受约束medoid。"""

from itertools import permutations

import numpy as np
import pandas as pd

from script.task_analysis.select_fixed_center_radius import KINDS, radius_groups, select_tasks


def sample_tasks():
    nodes = np.arange(40)
    distances = np.abs(nodes[:, None] - nodes).astype(np.int16)
    positions = np.array([[shift + offset for offset in (0, 2, 4, 6, 8, 10)]
                          for shift in (0, 1, 2, 3, 5, 6, 10, 11, 12, 20)], dtype=np.int16)
    return positions, distances


def python_distance(left, right, distances):
    return min(sum(int(distances[left[i], right[p[i]]])
                   + int(distances[left[i + 3], right[p[i] + 3]])
                   for i in range(3)) for p in permutations(range(3))) / 6


def test_all_tasks_are_assigned_to_real_member_centers_within_radius():
    positions, distances = sample_tasks()
    results = radius_groups(positions, distances, radii=[1., 2., 4.])
    for radius, result in results.items():
        labels, centers = result["labels"], result["center_indices"]
        assert labels.shape == (len(positions),)
        np.testing.assert_array_equal(labels[centers], np.arange(len(centers)))
        np.testing.assert_array_equal(result["cluster_sizes"], np.bincount(labels))
        actual = np.array([python_distance(task, positions[centers[label]], distances)
                           for task, label in zip(positions, labels)])
        np.testing.assert_allclose(result["distance_to_center"], actual)
        assert actual.max() <= radius + 1e-10
        for group in range(len(centers)):
            np.testing.assert_allclose(result["cluster_radius"][group], actual[labels == group].max())
            np.testing.assert_allclose(result["cluster_mean_distance"][group], actual[labels == group].mean())


def test_larger_radii_share_prefix_and_never_have_more_centers():
    positions, distances = sample_tasks()
    results = radius_groups(positions, distances, radii=[4., 1., 2., 1.], seed=3)
    counts = [len(results[r]["center_indices"]) for r in (1., 2., 4.)]
    assert counts == sorted(counts, reverse=True)
    for radius in (2., 4.):
        seeds = results[radius]["seed_center_indices"]
        np.testing.assert_array_equal(results[1.]["seed_center_indices"][:len(seeds)], seeds)
        pairwise = [python_distance(positions[a], positions[b], distances)
                    for index, a in enumerate(seeds) for b in seeds[index + 1:]]
        assert not pairwise or min(pairwise) > radius
    repeat = radius_groups(positions, distances, radii=[1., 2., 4.], seed=3)
    for radius in results:
        for key in results[radius]:
            np.testing.assert_array_equal(results[radius][key], repeat[radius][key])


def test_centers_match_independent_bruteforce_constrained_medoids():
    positions, distances = sample_tasks()
    results = radius_groups(positions, distances, radii=[1., 2., 4.], seed=4)
    for radius, result in results.items():
        for group, center in enumerate(result["center_indices"]):
            members = np.flatnonzero(result["labels"] == group)
            costs = np.array([[python_distance(positions[a], positions[b], distances)
                               for b in members] for a in members])
            feasible = costs.max(axis=1) <= radius + 1e-10
            expected = members[np.argmin(np.where(feasible, costs.sum(axis=1), np.inf))]
            assert center == expected


def test_saving_keeps_duplicates_singleton_groups_and_all_task_ids(tmp_path):
    positions, distances = sample_tasks()
    positions = positions[[0, 0, 1, 9]]
    mds, source, output = tmp_path / "mds", tmp_path / "source", tmp_path / "output"
    mds.mkdir()
    source.mkdir()
    (mds / "summary.json").write_text("{}")
    np.save(source / "distances.npy", distances)
    ids = np.array([100, 101, 102, 103])
    for kind in KINDS:
        np.savez_compressed(mds / f"{kind}.npz", positions=positions, task_id=ids,
                            room_trial_id=np.array([1, 1, 2, 3]), layout_id=np.array([1, 1, 1, 2]))
    result = select_tasks(mds, source, output, radii=[0., 1.], seed=0)
    assert len(result["source_sha256"]) == 7
    assert len(result["class_summary"]) == 6
    table = pd.read_csv(output / "class_summary.csv")
    assert (table.task_count == 4).all()
    for kind in KINDS:
        with np.load(output / "r_0" / f"{kind}.npz") as archive:
            np.testing.assert_array_equal(archive["task_id"], ids)
            assert archive["labels"][0] == archive["labels"][1]
            assert len(archive["center_indices"]) == 3
            assert 0 in archive["center_indices"] and 1 not in archive["center_indices"]
            np.testing.assert_array_equal(archive["distance_to_center"], 0)
            np.testing.assert_array_equal(archive["center_task_ids"], ids[archive["center_indices"]])
    assert (output / "summary.json").exists()
    assert len(pd.read_csv(output / "centers.csv")) == sum(table.center_count)

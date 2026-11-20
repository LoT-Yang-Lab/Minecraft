"""固定中央起点任务池：独立核对格子几何、互斥类别及类内优势分布。"""

import json

import numpy as np
import pandas as pd
import pytest

from cognitivemap.task.grid import build_grid
from cognitivemap.task.optimal import EVENTS, SEQUENCE_TYPES, sequence_moves
from script.task_analysis.build_fixed_center_tasks import KINDS, POSITION_CODES, SOURCE_MAP, build_datasets, classify_costs


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    path = tmp_path_factory.mktemp("fixed_center")
    summary = build_datasets(path, samples_per_layout=3)
    pools = {kind: dict(np.load(path / f"{kind}.npz")) for kind in KINDS}
    return path, summary, pools


def test_classification_discards_only_cross_class_ties():
    costs = np.array([[10, 10, 20], [5, 9, 7], [7, 9, 2], [9, 3, 6], [4, 4, 4]])
    winner, advantage, tied = classify_costs(costs)
    np.testing.assert_array_equal(winner, [0, 0, 2, 1, 0])
    np.testing.assert_array_equal(advantage, [0, 2, 5, 3, 0])
    np.testing.assert_array_equal(tied, [True, False, False, False, True])


def test_all_room_layouts_and_fixed_player_are_preserved(dataset):
    path, summary, pools = dataset
    assert (path / "grid_layout.json").read_bytes() == SOURCE_MAP.read_bytes()
    layout = json.loads((path / "grid_layout.json").read_text())
    cells = np.load(path / "grid_cells.npy")
    assert summary["layout_count"] == 1680
    assert summary["concrete_layout_count"] == 10080
    assert summary["total_tasks"] == 10080 * 3
    assert summary["player_room"] == "L10"
    assert summary["player_position"] == layout["rooms"]["L10"]
    np.testing.assert_array_equal(cells[summary["player_index"]], layout["rooms"]["L10"])
    rooms = pd.read_csv(path / "room_layouts.csv")
    assert rooms.room_trial_id.is_unique
    assert rooms.groupby("layout_id").size().eq(6).all()
    assert rooms.player.eq(9).all()
    assert rooms[list(EVENTS)].apply(lambda row: len(set(row)), axis=1).eq(6).all()
    sequences = pd.read_csv(path / "sequences.csv")
    assert sequences.groupby("kind").size().to_dict() == {"package": 6, "batch": 36, "mixed": 48}
    audit = pd.read_csv(path / "layout_sampling.csv")
    assert audit.sampled.eq(3).all()
    assert audit[list(KINDS) + ["tied"]].sum(axis=1).eq(3).all()
    assert audit.tied.sum() == summary["tied_tasks"]
    assert summary["retained_tasks"] + summary["tied_tasks"] == summary["total_tasks"]
    assert summary["class_counts"] == {kind: len(pool["task_id"]) for kind, pool in pools.items()}


def test_unique_tasks_decode_to_correct_room_cells_and_sampling_codes(dataset):
    path, _, pools = dataset
    layout = json.loads((path / "grid_layout.json").read_text())
    grid = build_grid(layout)
    cells = np.load(path / "grid_cells.npy")
    rooms = pd.read_csv(path / "room_layouts.csv").set_index("room_trial_id")
    tiles = np.array([np.flatnonzero(grid[tuple(cells.T)] == room) for room in range(1, 10)])
    all_ids = []
    for pool in pools.values():
        all_ids.append(pool["task_id"])
        assert pool["task_id"].dtype == np.uint64
        assert pool["positions"].dtype == pool["costs"].dtype == pool["advantage"].dtype == np.int16
        np.testing.assert_array_equal(pool["task_id"],
                                      (pool["room_trial_id"].astype(np.uint64) - 1) * POSITION_CODES
                                      + pool["position_code"].astype(np.uint64) + 1)
        target_rooms = rooms.loc[pool["room_trial_id"], list(EVENTS)].to_numpy()
        digits = pool["position_code"][:, None] // (9 ** np.arange(6)) % 9
        np.testing.assert_array_equal(pool["positions"], tiles[target_rooms, digits])
        actual_rooms = grid[tuple(cells[pool["positions"]].transpose(2, 0, 1))] - 1
        np.testing.assert_array_equal(actual_rooms, target_rooms)
        for room_id in (1, 650, 10080):
            codes = pool["position_code"][pool["room_trial_id"] == room_id]
            expected = np.random.default_rng([0, room_id]).choice(POSITION_CODES, 3, replace=False)
            assert set(codes) <= set(expected)
            assert len(codes) == len(set(codes))
    ids = np.concatenate(all_ids)
    assert len(ids) == len(np.unique(ids))


def test_costs_margins_and_internal_sequence_ties_match_independent_routes(dataset):
    path, summary, pools = dataset
    distances = np.load(path / "distances.npy")
    internal_tie_retained = False
    for i, kind in enumerate(KINDS):
        pool = pools[kind]
        for index in np.linspace(0, len(pool["task_id"]) - 1, 80, dtype=int):
            targets = dict(zip(EVENTS, pool["positions"][index]))
            moves = sequence_moves(distances, summary["player_index"], targets)
            expected = np.array([moves[np.array(SEQUENCE_TYPES) == name].min()
                                 for name in ("package", "batch", "free")])
            np.testing.assert_array_equal(pool["costs"][index], expected)
            assert expected.argmin() == i
            assert np.count_nonzero(expected == expected.min()) == 1
            assert pool["advantage"][index] == np.sort(expected)[1] - np.sort(expected)[0] > 0
            internal_tie_retained |= np.count_nonzero(moves == moves.min()) > 1
    assert internal_tie_retained


def test_distribution_has_each_class_denominator_and_matches_saved_pools(dataset):
    path, summary, pools = dataset
    distribution = pd.read_csv(path / "distribution.csv")
    report = pd.read_csv(path / "class_summary.csv").set_index("kind")
    for kind, pool in pools.items():
        rows = distribution.loc[distribution.kind == kind]
        assert rows.proportion.sum() == pytest.approx(1)
        assert rows["count"].sum() == len(pool["task_id"])
        np.testing.assert_allclose(rows.proportion, rows["count"] / len(pool["task_id"]))
        assert rows.loc[rows.advantage == 0, "count"].iloc[0] == 0
        assert report.loc[kind, "median_advantage"] == np.median(pool["advantage"])
        assert report.loc[kind, "share_of_sampled"] == pytest.approx(len(pool["task_id"]) / summary["total_tasks"])


def test_cache_is_deterministic_and_detects_config_or_output_changes(dataset):
    path, summary, _ = dataset
    stamp = (path / "package.npz").stat().st_mtime_ns
    assert build_datasets(path, samples_per_layout=3) == summary
    assert (path / "package.npz").stat().st_mtime_ns == stamp
    with pytest.raises(ValueError, match="生成参数"):
        build_datasets(path, samples_per_layout=3, seed=1)
    original = (path / "distribution.csv").read_bytes()
    (path / "distribution.csv").write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="数据文件被修改"):
        build_datasets(path, samples_per_layout=3)
    (path / "distribution.csv").write_bytes(original)

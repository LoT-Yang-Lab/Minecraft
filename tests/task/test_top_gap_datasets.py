import json

import numpy as np
import pandas as pd
import pytest

from cognitivemap.task.grid import build_grid, build_grid_distances
from cognitivemap.task.optimal import EVENTS, EVENT_SEQUENCES, TYPE_MASKS, sequence_moves
from script.build_top_gap_datasets import (
    BASE, FEATURES, KINDS, SOURCES, build_datasets, build_room_layouts, select_balanced, sequence_costs,
)


def test_all_ninety_sequences_have_disjoint_structure_classes_and_exact_batch_costs():
    layout = json.loads((BASE / "grid_layout.json").read_text())
    cells, distances = build_grid_distances(build_grid(layout))
    start = np.flatnonzero(np.all(cells == layout["rooms"]["L10"], axis=1))[0]
    rng = np.random.default_rng(4)
    positions = np.array([rng.choice(len(cells), size=6, replace=False) for _ in range(12)])
    costs, deltas = sequence_costs(distances, start, positions)
    assert len(EVENT_SEQUENCES) == 90
    assert [TYPE_MASKS[name].sum() for name in ("package", "batch", "free")] == [6, 36, 48]
    assert np.array(list(TYPE_MASKS.values())).sum(axis=0).tolist() == [1] * 90
    for i, points in enumerate(positions):
        moves = sequence_moves(distances, start, dict(zip(EVENTS, points)))
        expected = np.array([moves[TYPE_MASKS[name]].min() for name in ("package", "batch", "free")])
        np.testing.assert_array_equal(costs[i], expected)
        np.testing.assert_array_equal(deltas[i], [np.delete(expected, j).min() - expected[j] for j in range(3)])


def test_room_conditions_and_global_occupancy_splits():
    layouts, split = build_room_layouts(seed=0)
    assert len(layouts) == 10080 and len(split) == 1680
    assert split.groupby("split").size().to_dict() == {"calibration": 336, "test": 672, "train": 672}
    assert layouts.groupby("layout_id").split.nunique().eq(1).all()
    counts = layouts.groupby("condition").size()
    assert {kind: counts[name] for kind, name in SOURCES.items()} == {"package": 216, "batch": 456, "mixed": 138}
    assert layouts.loc[layouts.condition.str.startswith("near")].d_PP.le(5 / 3).all()
    assert layouts.loc[layouts.condition.str.startswith("far")].d_PP.ge(7 / 3).all()
    assert set(layouts.player) == {9}


def test_balanced_selection_takes_each_layouts_highest_rank_before_next_rank():
    candidates = [{"indices": np.arange(n)} for n in (7, 7, 7)]
    result = select_balanced(candidates, 8, np.random.default_rng(0))
    assert sorted(rank for _, rank in result[:3]) == [0, 0, 0]
    assert sorted(rank for _, rank in result[3:6]) == [1, 1, 1]
    assert sorted(pd.Series(index for index, _ in result).value_counts().tolist()) == [2, 3, 3]
    for index in range(3):
        ranks = [rank for candidate, rank in result if candidate == index]
        assert ranks == list(range(len(ranks)))
    with pytest.raises(ValueError, match="无法抽取"):
        select_balanced([{"indices": np.arange(1)}], 2, np.random.default_rng(0))
    assert select_balanced([], 0, np.random.default_rng(0)) == []


@pytest.fixture(scope="module")
def tiny_datasets(tmp_path_factory):
    directory = tmp_path_factory.mktemp("top_gap")
    summary = build_datasets(directory, samples_per_layout=2, tasks_per_class=5)
    return directory, summary


def test_saved_tasks_have_positive_structural_gaps_and_isolated_layouts(tiny_datasets):
    directory, summary = tiny_datasets
    assert summary["sampled_tasks"] == 1620
    assert summary["total_tasks"] == 15
    frames = {name: pd.read_csv(directory / f"{name}.csv") for name in ("train", "calibration", "test")}
    together = pd.concat(frames.values())
    assert together.task_id.is_unique
    for name, frame in frames.items():
        assert frame.groupby("source_class").size().to_dict() == dict.fromkeys(KINDS, summary["split_tasks_per_class"][name])
        for kind, tasks in frame.groupby("source_class"):
            assert (tasks[f"delta_{kind}"] >= 2).all()
            assert (tasks.source_class == tasks.advantage_class).all()
            costs = tasks[[f"J_{value}" for value in KINDS]].to_numpy()
            assert (costs.argmin(axis=1) == KINDS.index(kind)).all()
    sets = [set(frame.layout_id) for frame in frames.values()]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    conditions = pd.read_csv(directory / "conditions.csv")
    assert conditions.groupby("condition").size().to_list() == [50] * 8
    assert not (set(conditions.layout_id) & (sets[0] | sets[1]))
    assert not (set(together.task_id) & set(conditions.task_id))
    assert not pd.concat([together, conditions]).duplicated(["room_trial_id", "position_code"]).any()
    hist = pd.read_csv(directory / "candidate_gaps.csv")
    assert hist["count"].sum() == 1620
    assert hist.delta.lt(2).any()
    audit = pd.read_csv(directory / "layout_sampling.csv")
    assert audit.selected_count.sum() == 15
    assert (audit.selected_count <= audit.eligible_count).all()
    assert tuple(pd.read_csv(directory / "all_features.csv").columns) == FEATURES


def test_cache_preserves_results_and_rejects_changed_config_or_outputs(tiny_datasets):
    directory, summary = tiny_datasets
    before = (directory / "train.csv").stat().st_mtime_ns
    assert build_datasets(directory, samples_per_layout=2, tasks_per_class=5) == summary
    assert (directory / "train.csv").stat().st_mtime_ns == before
    with pytest.raises(ValueError, match="生成参数"):
        build_datasets(directory, samples_per_layout=3, tasks_per_class=5)
    original = (directory / "train.csv").read_bytes()
    (directory / "train.csv").write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="数据文件被修改"):
        build_datasets(directory, samples_per_layout=2, tasks_per_class=5)
    (directory / "train.csv").write_bytes(original)

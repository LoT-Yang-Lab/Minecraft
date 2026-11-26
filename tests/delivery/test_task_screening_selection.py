"""检验第三步的距离门槛、选样顺序、参数隔离及输入约束。"""

import csv
import json
import math

import numpy as np
import pytest

from script.task_screening.step3_select_tasks import (
    DEFAULT_MIN_ROOM_DISTANCE,
    select_from_features,
    select_tasks,
    selection_path,
)


def test_select_tasks_keeps_boundary_and_takes_farthest_eligible_task():
    # 第 0、1 题格子距离最大，但房间结构相同。第 2 题距它们恰好 sqrt(7/21)。
    room = np.zeros((5, 21), dtype=int)
    room[2, :7] = 1
    room[3] = 3
    room[4] = 4
    cell = np.repeat(np.array([0, 20, 10, 9, 11])[:, None], 21, axis=1)

    # 最远合格对 (0,4) 和 (1,3) 并列；选前者。第 3 题较第 2 题离已选集合更远。
    np.testing.assert_array_equal(select_tasks(room, cell, n=4), [0, 4, 3, 2])


def test_room_threshold_includes_exact_rms_and_excludes_next_larger_float():
    room = np.zeros((2, 21), dtype=int)
    room[1, :3] = 1
    boundary = math.sqrt(3 / 21)
    np.testing.assert_array_equal(select_tasks(room, room, 2, boundary), [0, 1])
    with pytest.raises(ValueError, match="门槛"):
        select_tasks(room, room, 2, math.nextafter(boundary, math.inf))


def test_zero_room_threshold_allows_distinct_tasks_with_identical_features():
    features = np.ones((4, 21), dtype=int)
    np.testing.assert_array_equal(select_tasks(features, features, 4, 0), [0, 1, 2, 3])


def test_equal_template_quota_applies_to_initial_pair_and_later_choices():
    features = np.repeat(np.array([0, 1, 2, 8, 10])[:, None], 21, axis=1)
    templates = ["Double", "Matched", "Matched", "Double", "Double"]
    np.testing.assert_array_equal(select_tasks(features, features, 2, 0, equal_groups=templates), [1, 4])
    np.testing.assert_array_equal(select_tasks(features, features, 4, 0, equal_groups=templates), [0, 4, 2, 1])


@pytest.mark.parametrize("n,r", [(0, 0), (3, 0), (1, -0.1), (1, math.nan), (1, math.inf)])
def test_invalid_parameters(n, r):
    features = np.ones((2, 21), dtype=int)
    with pytest.raises(ValueError):
        select_tasks(features, features, n, r)


def write_class(directory, label, ids=(8, 1, 4), bad_label=False, gap=3):
    name = ("package", "batch", "mixed")[label]
    task_ids = np.array(ids, dtype=int)
    n = len(task_ids)
    minima = np.full((n, 3), 10 + gap)
    minima[:, (label + int(bad_label)) % 3] = 10
    features = np.repeat(task_ids[:, None], 21, axis=1)
    np.savez(
        directory / f"{name}.npz",
        task_ids=task_ids + label * 10, layout_ids=task_ids,
        positions=np.zeros((n, 6), dtype=int), min_actions=minima,
        room_hops=features, cell_steps=features,
    )


def test_independent_selection_writes_separate_results_and_original_task_ids(tmp_path):
    directory = tmp_path / "advantage_3"
    directory.mkdir()
    for label in range(3):
        write_class(directory, label)
    single = select_from_features(tmp_path, 3, n=1)
    with single.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["task_id"]) for row in rows] == [1, 11, 21]
    assert all(row["nearest_room_distance"] == row["nearest_cell_distance"] == "" for row in rows)
    assert single.name == "selected_1_per_class.csv"
    assert selection_path(directory).name == "selected_30_per_class.csv"

    pair = select_from_features(tmp_path, 3, n=2)
    changed = select_from_features(tmp_path, 3, n=2, min_room_distance=0)
    assert changed == selection_path(directory, 2, 0)
    assert single.exists() and changed != pair and pair.exists()
    settings = json.loads(changed.with_suffix(".json").read_text(encoding="utf-8"))
    assert settings == {"advantage": 3, "n": 2, "min_room_distance": 0}
    assert json.loads(pair.with_suffix(".json").read_text())["min_room_distance"] == DEFAULT_MIN_ROOM_DISTANCE
    with pair.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["task_id"]) for row in rows] == [1, 8, 11, 18, 21, 28]
    assert all(row["advantage_steps"] == "3" for row in rows)
    assert all(float(row["nearest_room_distance"]) == float(row["nearest_cell_distance"]) == 7 for row in rows)


@pytest.mark.parametrize(
    "last_class,reason",
    [({"ids": ()}, "0 道候选题"), ({"bad_label": True}, "类别"), ({"gap": 2}, "优势")],
)
def test_unavailable_or_misclassified_candidates_never_produce_partial_selection(tmp_path, last_class, reason):
    directory = tmp_path / "advantage_3"
    directory.mkdir()
    write_class(directory, 0)
    write_class(directory, 1)
    write_class(directory, 2, **last_class)
    with pytest.raises(ValueError, match=f"Mixed.*{reason}"):
        select_from_features(tmp_path, 3, n=2)
    assert not list(directory.glob("selected*"))


def test_exhausted_greedy_selection_reports_count_and_preserves_previous_output(tmp_path):
    directory = tmp_path / "advantage_3"
    directory.mkdir()
    for label in range(3):
        write_class(directory, label, ids=(1, 6, 11))
    output = select_from_features(tmp_path, 3, n=3, min_room_distance=5)
    original = output.read_bytes()
    write_class(directory, 2, ids=(1, 4, 8))
    with pytest.raises(ValueError, match="Mixed.*2 题时用尽合格候选"):
        select_from_features(tmp_path, 3, n=3, min_room_distance=5)
    assert output.read_bytes() == original

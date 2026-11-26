"""核对房间配置枚举、格子任务合法性和按种子重现。"""

import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from cognitivemap.environment import RoomMap
from script.task_screening.step1_generate_tasks import enumerate_room_layouts, sample_layout_tasks


ROOT = Path(__file__).resolve().parents[2]
MAP = RoomMap(json.loads((ROOT / "data/maps/rooms_pddl_001/grid_layout.json").read_text()))


def room_key(positions):
    """独立按三对房间排序，得到与物品名称无关的房间配置。"""
    return tuple(
        sorted((int(MAP.cell_rooms[int(positions[index])][1:]), int(MAP.cell_rooms[int(positions[index + 3])][1:]))
               for index in range(3))
    )


def test_room_layout_enumeration_covers_pair_multisets_and_old_distinct_room_subset():
    layouts = enumerate_room_layouts(MAP)
    assert layouts.shape == (91881, 6)
    assert set(layouts.ravel()) == set(range(1, 10))
    keys = np.sort(layouts[:, :3] * 9 + layouts[:, 3:], axis=1)
    assert len(np.unique(keys, axis=0)) == len(layouts)
    six_distinct = np.all(np.diff(np.sort(layouts, axis=1), axis=1) > 0, axis=1)
    assert np.count_nonzero(six_distinct) == 10080


def test_sampled_tasks_are_legal_canonical_unique_and_keep_room_family():
    layouts = np.array([[1, 1, 1, 1, 1, 1], [1, 1, 1, 2, 2, 2], [1, 3, 5, 2, 4, 6]])
    data = sample_layout_tasks(MAP, layouts, samples_per_layout=120, seed=9)
    positions, layout_ids = data["positions"], data["layout_ids"]
    assert positions.shape == (360, 6)
    np.testing.assert_array_equal(layout_ids, np.repeat([0, 1, 2], 120))
    assert np.all(np.diff(np.sort(positions, axis=1), axis=1) > 0)
    assert np.all(np.diff(positions[:, :3], axis=1) > 0)
    assert all(MAP.cell_rooms[int(cell)] != "L0" for cell in positions.ravel())
    for family in range(3):
        subset = positions[layout_ids == family]
        assert len(np.unique(subset, axis=0)) == 120
        expected = tuple(sorted(zip(layouts[family, :3], layouts[family, 3:])))
        assert all(room_key(row) == expected for row in subset)
    assert all(len({MAP.cell_rooms[int(cell)] for cell in row}) == 1 for row in positions[:120])


def test_pair_renaming_preserves_canonical_cell_task():
    positions = sample_layout_tasks(MAP, np.array([[1, 1, 2, 3, 4, 4]]), 20, seed=8)["positions"]
    for permutation in permutations(range(3)):
        columns = list(permutation) + [index + 3 for index in permutation]
        renamed = positions[:, columns]
        order = np.argsort(renamed[:, :3], axis=1)
        canonical = np.concatenate(
            (np.take_along_axis(renamed[:, :3], order, axis=1),
             np.take_along_axis(renamed[:, 3:], order, axis=1)), axis=1
        )
        np.testing.assert_array_equal(canonical, positions)


def test_sampling_is_reproducible_with_the_same_seed():
    layouts = enumerate_room_layouts(MAP)[::1000]
    first = sample_layout_tasks(MAP, layouts, 10, seed=12)
    second = sample_layout_tasks(MAP, layouts, 10, seed=12)
    np.testing.assert_array_equal(first["positions"], second["positions"])
    np.testing.assert_array_equal(first["layout_ids"], second["layout_ids"])


def test_duplicate_room_layout_rows_are_sampled_as_independent_families():
    layouts = np.array([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
    data = sample_layout_tasks(MAP, layouts, 100, seed=3)
    assert np.unique(data["positions"][:100], axis=0).shape[0] == 100
    assert np.unique(data["positions"][100:], axis=0).shape[0] == 100


def test_sampling_refuses_more_unique_tasks_than_room_family_supports():
    # 六点全在一房间：9P6 / 3! = 10,080 个整对重编号不重复的任务。
    with pytest.raises(ValueError, match="超过"):
        sample_layout_tasks(MAP, np.array([[1, 1, 1, 1, 1, 1]]), 10081, seed=1)
    with pytest.raises(ValueError, match="未知"):
        sample_layout_tasks(MAP, np.array([[0, 1, 1, 1, 1, 1]]), 2, seed=1)


def test_empty_room_configuration_array_returns_empty_tasks():
    data = sample_layout_tasks(MAP, np.empty((0, 6), dtype=np.uint8), 20, seed=1)
    assert data["positions"].shape == (0, 6)
    assert data["layout_ids"].shape == (0,)

"""核对合法序列分区和真实格子任务的类别间步数优势。"""

import json
from pathlib import Path

import numpy as np

from cognitivemap.environment import RoomMap
from script.task_screening.step1_generate_tasks import classify_tasks, grouped_orders, minimum_actions


def test_legal_orders_form_three_disjoint_groups():
    package, batch, mixed = grouped_orders()
    all_orders = [*package, *batch, *mixed]
    assert [len(package), len(batch), len(mixed)] == [6, 36, 48]
    assert len(set(all_orders)) == 90
    for order in all_orders:
        assert sorted(order) == list(range(6))
        assert all(order.index(i) < order.index(i + 3) for i in range(3))
        assert (order in package) == all(order[i + 1] == order[i] + 3 for i in (0, 2, 4))
        assert (order in batch) == (set(order[:3]) == {0, 1, 2})


def test_optimum_and_runner_up_are_different_classes_on_room_map():
    root = Path(__file__).resolve().parents[2]
    room_map = RoomMap(json.loads((root / "data/maps/rooms_pddl_001/grid_layout.json").read_text()))
    # 独立用广度优先搜索计算格子间步数，再按物品进度逐步枚举，得到下列参考值。
    # 第一题有两个不同 Package 顺序均为 29 步；第二类别 Mixed 为 30 步。
    # 最后一题中 Batch 和 Mixed 可同时用 32 步完成，按规则记为并列。
    tasks = np.array([
        [41, 62, 63, 83, 61, 22],
        [64, 57, 5, 75, 81, 78],
        [53, 82, 20, 77, 8, 22],
        [11, 20, 53, 62, 80, 81],
    ])
    minima = minimum_actions(room_map, tasks)
    np.testing.assert_array_equal(minima, [[29, 31, 30], [38, 29, 32], [35, 40, 34], [46, 32, 32]])
    labels, steps_saved = classify_tasks(minima)
    np.testing.assert_array_equal(labels, [0, 1, 2, -1])
    np.testing.assert_array_equal(steps_saved, [1, 3, 1, 0])

"""核对区域可交换的两类模板、首次离区条件和全局最优的并列处理。"""

import json
from itertools import permutations, product
from pathlib import Path

import numpy as np
import pandas as pd

from cognitivemap.environment import RoomMap
from script.spatial_experiment import step1_screen_tasks
from script.spatial_experiment.step2_task_features import extract_features
from script.spatial_experiment.step1_screen_tasks import (
    classify_minima,
    first_visit_class,
    minimum_actions_by_first_visit,
    template_for_regions,
)
from script.task_screening.step1_generate_tasks import cell_distances, grouped_orders


def test_templates_match_exactly_under_region_and_pair_permutations():
    # 从文档两行直接置换，而非按取件点数反推模板。所有 3^6 种状态均与此对照。
    expected = {}
    templates = {"Matched": (1, 2, 3, 1, 3, 2), "Double": (1, 1, 2, 2, 3, 3)}
    for template, layout in templates.items():
        for physical in permutations((1, 2, 3)):
            for pairs in permutations((0, 1, 2)):
                event_ids = (*pairs, *(i + 3 for i in pairs))
                regions = tuple(physical[layout[i] - 1] for i in event_ids)
                expected[regions] = (template, f"R{physical[0]}")
    assert len(expected) == 54
    for regions in product((1, 2, 3), repeat=6):
        assert template_for_regions(regions) == expected.get(regions)


def test_first_visit_checks_work_available_at_departure_and_allows_return():
    # R1 里取 1、送 2。初次取 1 后还未取 2，可以离开，后来再回 R1 送 2。
    order = (0, 1, 2, 3, 4, 5)
    assert first_visit_class(order, (1, 2, 3, 2, 1, 3)) == "R1"
    # 同样的次序若 R1 是匹配取送，取 1 已解锁送 1，此时离开算 Other。
    matched = (1, 2, 3, 1, 3, 2)
    assert first_visit_class(order, matched) == "Other"
    assert first_visit_class((0, 3, 1, 2, 4, 5), matched) == "R1"
    # 双取件区内遗留一个未取的物品，同样算提前离区。
    double = (1, 1, 2, 2, 3, 3)
    assert first_visit_class((0, 2, 1, 3, 4, 5), double) == "Other"
    assert first_visit_class(order, double) == "R1"


def test_real_map_group_minima_and_ties():
    # 独立用格子 BFS 和前置条件穷举得到四组参考步数。四题模板目标均为 R2。
    # 依次覆盖实际赢家 R1、R1 与 Other 并列、两个区域并列、只有 Other 最优。
    positions = np.array([
        [19, 64, 66, 68, 56, 26],
        [19, 63, 78, 66, 82, 5],
        [24, 65, 66, 67, 64, 18],
        [20, 65, 86, 62, 83, 19],
    ])
    layout_path = Path(__file__).resolve().parents[2] / "data/maps/rooms_pddl_001/grid_layout.json"
    world = RoomMap(json.loads(layout_path.read_text()))
    distance = cell_distances(world)
    start = world.cell_ids[tuple(world.layout["rooms"]["L0"])]
    orders = [order for group in grouped_orders() for order in group]
    actual, counts = minimum_actions_by_first_visit(positions, (1, 2, 3, 3, 2, 1), distance, start, orders)
    np.testing.assert_array_equal(actual, [[35, 37, 37, 41], [37, 41, 45, 37],
                                           [34, 34, 37, 40], [39, 37, 40, 36]])
    # 第一题只有 R1 这一最优类别，但其类内仍有两条等长顺序。
    np.testing.assert_array_equal(counts, [2, 2, 2, 1])
    labels, advantages = classify_minima(actual)
    np.testing.assert_array_equal(labels, ["R1", "R1", "Region_tie", "Other_only"])
    np.testing.assert_equal(advantages, [2, 0, np.nan, np.nan])


def test_only_unique_optima_enter_frequency_and_feature_pools(tmp_path, monkeypatch):
    # 两题同为 R1 有利 6 步，但第一题有两条等长 R1 顺序，只有第二题能入选。
    positions = np.array([[22, 30, 65, 56, 39, 24], [0, 2, 73, 81, 74, 87]])
    np.savez(tmp_path / "tasks.npz", positions=positions, layout_ids=[11360, 56171],
             min_actions=[[32], [27]])
    monkeypatch.setattr(step1_screen_tasks, "SCREENING_DIR", tmp_path)
    step1_screen_tasks.write_screening(tmp_path)
    trials = pd.read_csv(tmp_path / "region_trials.csv.gz")
    assert trials.optimal_sequence_count.tolist() == [2, 1]
    assert trials.advantage_steps.tolist() == [6, 6]

    frequency = pd.read_csv(tmp_path / "advantage_frequencies.csv").set_index(["outcome", "advantage_steps"])
    assert frequency.loc[("R1", 6), "tasks"] == 1
    assert frequency.loc[("R1", 6), "class_fraction"] == 1
    directory = extract_features(tmp_path, advantage=6)
    with np.load(directory / "r1.npz") as features:
        assert features["task_ids"].tolist() == [1]
        assert features["optimal_sequence_count"].tolist() == [1]

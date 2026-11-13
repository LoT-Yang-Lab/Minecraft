"""历史单目标模型回归测试（legacy_agent）。"""

"""用独立小地图和可控目标分数验证执行收益与全部分支筛选。"""

from types import SimpleNamespace

import numpy as np
import pytest

from cognitivemap.legacy_agent.task_filter import classify_execution, greedy_sequences
from cognitivemap.task.optimal import EVENT_SEQUENCES, classify_cost_interval, sequence_type


LABELS = ("A1", "B1", "A2", "B2", "A3", "B3")


def make_line(layout, start=0, order=None):
    """导航距离直接由直线坐标给出，目标分数可独立指定。"""
    count = max(start, *layout) + 1
    distances = np.abs(np.arange(count)[:, None] - np.arange(count))
    targets = dict(zip(LABELS, layout))
    scores = -distances.astype(float)
    if order is not None:
        scores[:, [targets[event] for event in order]] = -np.arange(len(order))
    env = SimpleNamespace(
        start_pos=start, targets=targets, distances=distances,
        completion_bonus=100, step_cost=0.1,
    )
    sr = SimpleNamespace(scores=scores, get_goal_values=lambda pos, goals: scores[pos, goals])
    return env, sr, distances


def test_package_keeps_delivery_commitment_when_another_pickup_has_higher_value():
    env, sr, _ = make_line((1, 8, 2, 3, 5, 6))
    assert sr.scores[env.targets["A1"], env.targets["A2"]] > sr.scores[env.targets["A1"], env.targets["B1"]]
    assert greedy_sequences(sr, 0, env.targets, "Package-all") == (
        ("A1", "B1", "A3", "B3", "A2", "B2"),
    )


@pytest.mark.parametrize("schema, count, types", [
    ("Package-all", 6, {"package"}),
    ("Batch", 36, {"batch"}),
    ("Free", 90, {"package", "batch", "free"}),
])
def test_all_target_ties_expand_every_legal_branch_with_absolute_tolerance(schema, count, types):
    env, sr, _ = make_line((1, 2, 3, 4, 5, 6))
    sr.scores[:] = 0
    sr.scores[:, env.targets["A1"]] = 5e-11
    sequences = greedy_sequences(sr, 0, env.targets, schema)
    assert len(sequences) == len(set(sequences)) == count
    assert {sequence_type(sequence) for sequence in sequences} == types
    assert set(sequences) == {sequence for sequence in EVENT_SEQUENCES if sequence_type(sequence) in types}


def test_large_scores_do_not_introduce_relative_ties():
    env, sr, _ = make_line((1, 2, 3, 4, 5, 6))
    sr.scores[:] = 1e6
    sr.scores[:, env.targets["A1"]] += 1e-5
    sequences = greedy_sequences(sr, 0, env.targets, "Free")
    assert len(sequences) == 30
    assert all(sequence[0] == "A1" for sequence in sequences)


def test_execution_reward_reversal_rejects_global_class_and_retains_winner_audit():
    env, sr, navigation = make_line((4, 10, 0, 9, 8, 12), start=6)
    orders = {
        6: ("A2", "B2", "A1", "A3", "B3", "B1"),
        4: ("A2", "B2", "B1", "B3", "A3", "A1"),
        0: ("B3", "A2", "B1", "A1", "A3", "B2"),
        8: ("A3", "A2", "B1", "A1", "B2", "B3"),
        10: ("B3", "B1", "A1", "B2", "A2", "A3"),
        9: ("A3", "A1", "B1", "A2", "B3", "B2"),
        12: ("A1", "A3", "B1", "B2", "B3", "A2"),
    }
    for pos, order in orders.items():
        sr.scores[pos, [env.targets[event] for event in order]] = -np.arange(6)
    optimal = classify_cost_interval(env.distances, env.start_pos, env.targets)
    assert optimal["class"] == "batch"
    result = classify_execution(env, sr, navigation, optimal["class"])
    # 独立路线移动数为 34、21、20，各增加六次交互。
    assert [result[f"greedy_steps_{mode}"] for mode in ("package", "batch", "free")] == [40, 27, 26]
    assert [result[f"greedy_reward_{mode}"] for mode in ("package", "batch", "free")] == pytest.approx(
        [95.94, 97.26, 97.28]
    )
    assert result["greedy_best_mode"] == "free"
    assert result["greedy_types"] == ("free",)
    assert result["greedy_sequence_ids"] == (40,)
    assert result["greedy_sequence_count"] == 1
    assert result["greedy_margin"] == pytest.approx(0.02)
    assert result["accepted"] == 0 and result["class"] == "excluded"
    assert result["exclusion_reason"] == "greedy_mode_mismatch"


@pytest.mark.parametrize("extra_steps", [0.2, 0.2 + 5e-10])
def test_best_expected_rewards_tied_within_tolerance_are_excluded(extra_steps):
    env, sr, _ = make_line((1, 2, 3, 4, 5, 6), order=LABELS)
    navigation = np.ones((7, 7)) - np.eye(7)
    navigation[env.targets["A1"], env.targets["A2"]] += extra_steps
    result = classify_execution(env, sr, navigation, "package")
    # Package 和 Free 均为 12 步；Batch 多 0.2 步，恰好抵消少一个认知单元。
    assert result["greedy_reward_package"] == pytest.approx(98.74)
    assert result["greedy_reward_batch"] == pytest.approx(98.74)
    assert result["greedy_reward_free"] == pytest.approx(98.68)
    assert result["greedy_best_mode"] == "mixed"
    assert result["greedy_sequence_ids"] == result["greedy_types"] == ()
    assert result["greedy_sequence_count"] == 0
    assert result["accepted"] == 0 and result["class"] == "excluded"
    assert result["exclusion_reason"] == "greedy_tie"


def test_free_winner_is_rejected_when_any_target_tie_branch_has_package_structure():
    env, sr, navigation = make_line((2, 6, 4, 8, 10, 12), order=LABELS)
    sr.scores[env.targets["A1"], env.targets["A2"]] = sr.scores[env.targets["A1"], env.targets["B1"]]
    optimal = classify_cost_interval(env.distances, env.start_pos, env.targets)
    assert optimal["class"] == "free"
    result = classify_execution(env, sr, navigation, optimal["class"])
    # Free 有 18、22 步两条等概率分支；其期望仍严格优于 Package 的 22 步。
    assert [result[f"greedy_steps_{mode}"] for mode in ("package", "batch", "free")] == [22, 26, 20]
    assert result["greedy_best_mode"] == "free"
    assert result["greedy_types"] == ("package", "free")
    assert result["greedy_sequence_count"] == 2
    assert tuple(sorted(result["greedy_sequence_ids"])) == result["greedy_sequence_ids"]
    assert result["greedy_margin"] == pytest.approx(0.14)
    assert result["accepted"] == 0 and result["class"] == "excluded"
    assert result["exclusion_reason"] == "greedy_structure_mismatch"


def test_unique_expected_winner_is_accepted_even_when_one_branch_loses_to_another_mode():
    order = ("A1", "A2", "B1", "B2", "A3", "B3")
    env, sr, navigation = make_line((2, 6, 4, 8, 10, 12), order=order)
    sr.scores[env.targets["A2"], env.targets["B2"]] = sr.scores[env.targets["A2"], env.targets["B1"]]
    result = classify_execution(env, sr, navigation, "free")
    assert result["greedy_steps_free"] == 20
    assert result["greedy_reward_free"] == pytest.approx((98.08 + 97.68) / 2)
    assert 97.68 < result["greedy_reward_package"] < result["greedy_reward_free"]
    assert result["greedy_best_mode"] == "free"
    assert result["greedy_types"] == ("free",)
    assert result["greedy_sequence_count"] == 2
    assert result["accepted"] == 1 and result["class"] == "free"
    assert result["exclusion_reason"] == ""


def test_matching_structure_can_be_accepted_even_when_execution_is_longer_than_global_optimum():
    order = ("A2", "B2", "A1", "B1", "A3", "B3")
    env, sr, navigation = make_line((1, 2, 5, 6, 9, 10), order=order)
    optimal = classify_cost_interval(env.distances, env.start_pos, env.targets)
    assert optimal["class"] == "package"
    assert optimal["min_package"] + 6 == 16
    result = classify_execution(env, sr, navigation, optimal["class"])
    assert result["greedy_steps_package"] == result["greedy_steps_free"] == 26
    assert result["greedy_steps_batch"] == 38
    assert result["greedy_reward_package"] == pytest.approx(97.34)
    assert result["greedy_best_mode"] == "package"
    assert result["greedy_types"] == ("package",)
    assert result["greedy_sequence_count"] == 1
    assert result["accepted"] == 1 and result["class"] == "package"
    assert result["exclusion_reason"] == ""

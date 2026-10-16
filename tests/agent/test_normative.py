"""校验固定 SR、入口 schema 和内部最近贪心的精确价值。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cognitivemap.agent.normative import build_navigation_steps, build_normative_values
from cognitivemap.agent.schemas import SCHEMAS
from cognitivemap.agent.sr_controller import SRController
from cognitivemap.task.rooms import load_room_map


MAP_PATH = Path(__file__).resolve().parents[2] / "data/maps/rooms_001/map.txt"
LABELS = ("A1", "B1", "A2", "B2", "A3", "B3")


def make_reference(layout=(0, 1, 3, 4, 6, 7)):
    neighbors, distances = load_room_map(MAP_PATH)
    env = SimpleNamespace(
        targets=dict(zip(LABELS, layout)),
        distances=distances,
        completion_bonus=100,
        step_cost=2,
    )
    sr = SRController()
    sr.reset(neighbors)
    return env, sr, build_navigation_steps(sr)


def make_line(layout):
    """直线上导航步数等于房间编号之差，便于手算完整路径。"""
    distances = np.abs(np.arange(9)[:, None] - np.arange(9))
    env = SimpleNamespace(
        targets=dict(zip(LABELS, layout)),
        distances=distances,
        completion_bonus=100,
        step_cost=2,
    )
    sr = SimpleNamespace(neighbors=tuple(() for _ in range(9)))
    return env, sr, distances


def test_navigation_steps_match_random_walk_and_policy_equations():
    neighbors = ((1,), (0, 2), (1,))
    walk = SimpleNamespace(
        neighbors=neighbors,
        get_action_probs=lambda pos, goal: np.ones(len(neighbors[pos])) / len(neighbors[pos]),
    )
    np.testing.assert_allclose(build_navigation_steps(walk), [[0, 1, 4], [3, 0, 3], [4, 1, 0]])

    _, sr, steps = make_reference()
    _, distances = load_room_map(MAP_PATH)
    np.testing.assert_allclose(steps, distances)
    np.testing.assert_array_equal(np.diag(steps), np.zeros(9))
    for goal in range(9):
        for pos, targets in enumerate(sr.neighbors):
            if pos != goal:
                continuation = sr.get_action_probs(pos, goal) @ steps[list(targets), goal]
                assert steps[pos, goal] == pytest.approx(1 + continuation)


def test_final_event_counts_interaction_and_terminal_values_are_zero():
    env, sr, steps = make_reference()
    values = build_normative_values(env, sr, steps)
    index = 9 + 6 + 2  # (1, 2, 2)
    target = env.targets["B1"]
    expected = env.completion_bonus - env.step_cost * (steps[:, target] + 1)
    for schema in range(len(SCHEMAS)):
        np.testing.assert_allclose(values[:, index, schema], expected)
    assert values[target, index, 0] == env.completion_bonus - env.step_cost
    np.testing.assert_array_equal(values[:, 26], np.zeros((9, 2)))


def test_schema_returns_use_navigation_expectations_instead_of_shortest_steps():
    env, _, _ = make_line((0, 8, 1, 2, 3, 4))
    neighbors = ((1,),) + tuple((i - 1, i + 1) for i in range(1, 8)) + ((7,),)
    walk = SimpleNamespace(
        neighbors=neighbors,
        get_action_probs=lambda pos, goal: np.ones(len(neighbors[pos])) / len(neighbors[pos]),
    )
    steps = build_navigation_steps(walk)
    assert steps[0, 8] == pytest.approx(64)
    assert env.distances[0, 8] == 8
    values = build_normative_values(env, walk, steps)
    np.testing.assert_allclose(values[0, 17], [100 - 2 * 65, 100 - 2 * 65])


def test_package_all_finishes_selected_package_before_another_pickup():
    env, sr, steps = make_line((1, 8, 2, 3, 5, 6))
    values = build_normative_values(env, sr, steps)
    # (0, 0, 2)，从 0 出发：Package-all 走 0→1→8→2→3。
    # 取 A1 后，A2 虽然更近，也必须先交付 B1。
    assert values[0, 2, 0] == 100 - 2 * (1 + 7 + 6 + 1 + 4)
    # Batch 走 0→1→2→3→8。
    assert values[0, 2, 1] == 100 - 2 * (1 + 1 + 1 + 5 + 4)


def test_package_all_chooses_nearest_next_event_with_partly_picked_packages():
    env, sr, steps = make_line((0, 8, 1, 2, 5, 6))
    values = build_normative_values(env, sr, steps)
    # (1, 0, 2)：A2 比 B1 更近，先完整取送包裹 2，再交付包裹 1。
    assert values[0, 11, 0] == 100 - 2 * (1 + 1 + 6 + 3)


def test_nearest_ties_average_complete_branch_returns():
    env, sr, steps = make_line((3, 0, 5, 6, 1, 8))
    values = build_normative_values(env, sr, steps)
    # (0, 0, 2)，从 4 出发，到 A1、A2 均为 1 步。
    # Package-all 两条分支移动 10、8 步，均有 4 次交互。
    package_returns = [100 - 2 * 14, 100 - 2 * 12]
    assert values[4, 2, 0] == pytest.approx(np.mean(package_returns))
    assert package_returns[0] < values[4, 2, 0] < package_returns[1]
    # Batch 两条分支移动 10、12 步，不能取最佳分支代替均匀平局。
    batch_returns = [100 - 2 * 14, 100 - 2 * 16]
    assert values[4, 2, 1] == pytest.approx(np.mean(batch_returns))


def test_schemas_choose_nearest_room_even_when_h_prefers_farther_room():
    env, sr, steps = make_reference((0, 8, 3, 4, 6, 1))
    assert env.distances[0, 8] == 2
    assert env.distances[0, 4] == 3
    h = sr.sr_matrix / np.diag(sr.sr_matrix)[None, :]
    assert h[0, 8] < h[0, 4]
    values = build_normative_values(env, sr, steps)
    expected = env.completion_bonus - env.step_cost * (steps[0, 8] + steps[8, 4] + 2)
    # (1, 1, 2)：只剩 B1、B2，两个 schema 均先去最近的 B1。
    np.testing.assert_allclose(values[0, 14], [expected, expected])


def test_schema_cost_is_charged_once_for_every_nonterminal_start():
    env, sr, steps = make_reference()
    cost = 3.0
    values = build_normative_values(env, sr, steps, schema_cost=cost)
    free = build_normative_values(env, sr, steps)
    np.testing.assert_allclose(values[:, :26], free[:, :26] - cost)
    np.testing.assert_array_equal(values[:, 26], np.zeros((9, 2)))


def test_success_bonus_is_counted_once_for_every_nonterminal_start():
    env, sr, steps = make_reference()
    values = build_normative_values(env, sr, steps)
    env.completion_bonus = 0
    no_bonus = build_normative_values(env, sr, steps)
    np.testing.assert_allclose(values[:, :26] - no_bonus[:, :26], 100)
    np.testing.assert_array_equal(values[:, 26] - no_bonus[:, 26], np.zeros((9, 2)))


@pytest.mark.parametrize("layout", [(0, 1, 3, 4, 6, 7), (0, 1, 4, 7, 6, 3)])
def test_all_schema_state_values_are_finite(layout):
    env, sr, steps = make_reference(layout)
    values = build_normative_values(env, sr, steps)
    assert SCHEMAS == ("Package-all", "Batch")
    assert values.shape == (9, 27, 2)
    assert np.isfinite(values).all()

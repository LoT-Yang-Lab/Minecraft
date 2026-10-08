"""校验规范价值使用实际导航概率和 option 的承诺边界。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cognitivemap.agent.normative import build_navigation_steps, build_normative_values
from cognitivemap.agent.options import OPTIONS
from cognitivemap.agent.sr_controller import SRController
from cognitivemap.task.rooms import load_room_map


MAP_PATH = Path(__file__).resolve().parents[2] / "data/maps/rooms_001/map.txt"


def make_reference(layout=(0, 1, 3, 4, 6, 7)):
    neighbors, distances = load_room_map(MAP_PATH)
    env = SimpleNamespace(
        targets=dict(zip(("A1", "B1", "A2", "B2", "A3", "B3"), layout)),
        distances=distances,
        completion_bonus=100,
        step_cost=2,
    )
    sr = SRController()
    sr.reset(neighbors)
    return env, sr, build_navigation_steps(sr)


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


def test_final_event_counts_interaction_and_one_success_bonus():
    env, sr, steps = make_reference()
    values = build_normative_values(env, sr, OPTIONS, steps, option_cost=0)
    progress_index = 9 + 6 + 2  # (1, 2, 2)
    target = env.targets["B1"]
    expected = env.completion_bonus - env.step_cost * (steps[:, target] + 1)
    np.testing.assert_allclose(values[:, progress_index, 3], expected)
    np.testing.assert_allclose(values[:, progress_index, 9], expected)
    assert values[target, progress_index, 3] == env.completion_bonus - env.step_cost
    assert np.isneginf(values[:, 26, :]).all()
    assert np.isneginf(values[:, progress_index, :3]).all()
    assert np.isneginf(values[:, progress_index, 6:9]).all()


def test_package_and_midway_batch_preserve_internal_order():
    env, sr, steps = make_reference()
    values = build_normative_values(env, sr, OPTIONS, steps, option_cost=0)
    pickup, delivery = env.targets["A1"], env.targets["B1"]
    expected = env.completion_bonus - env.step_cost * (steps[:, pickup] + steps[pickup, delivery] + 2)
    # (0, 2, 2)：Package 在取件后不能因启动条件失效而终止。
    np.testing.assert_allclose(values[:, 8, 6], expected)
    np.testing.assert_allclose(values[:, 8, 9], expected)

    # (1, 0, 2)：Batch 必须先取 A2，然后按最近距离选择配送顺序。
    pickup = env.targets["A2"]
    deliveries = [env.targets["B1"], env.targets["B2"]]
    distances = env.distances[pickup, deliveries]
    ties = np.flatnonzero(distances == distances.min())
    tails = [steps[pickup, deliveries[i]] + steps[deliveries[i], deliveries[1 - i]] for i in ties]
    expected = env.completion_bonus - env.step_cost * (steps[:, pickup] + np.mean(tails) + 3)
    np.testing.assert_allclose(values[:, 11, 9], expected)


def test_batch_chooses_nearest_room_even_when_h_prefers_farther_room():
    env, sr, steps = make_reference((0, 8, 3, 4, 6, 1))
    # L1 到 L9 两步、到 L5 三步，但参考随机游走的 H 对 L5 更高。
    assert env.distances[0, 8] == 2
    assert env.distances[0, 4] == 3
    h = sr.sr_matrix / np.diag(sr.sr_matrix)[None, :]
    assert h[0, 8] < h[0, 4]
    values = build_normative_values(env, sr, OPTIONS, steps, option_cost=0)
    expected = env.completion_bonus - env.step_cost * (steps[0, 8] + steps[8, 4] + 2)
    # (1, 1, 2)：只剩 B1、B2，必须先配送到更近的 L9。
    assert values[0, 14, 9] == pytest.approx(expected)


@pytest.mark.parametrize("layout", [(0, 1, 3, 4, 6, 7), (0, 1, 4, 7, 6, 3)])
def test_nested_libraries_have_the_same_optimal_state_values(layout):
    env, sr, steps = make_reference(layout)
    values = [build_normative_values(env, sr, OPTIONS[:size], steps, option_cost=0) for size in (6, 9, 10)]
    for richer in values[1:]:
        np.testing.assert_allclose(values[0][:, :26].max(axis=2), richer[:, :26].max(axis=2), atol=1e-10)
    assert values[0].shape == (9, 27, 6)
    assert values[1].shape == (9, 27, 9)
    assert values[2].shape == (9, 27, 10)


def test_option_cost_is_charged_once_for_event_package_and_batch():
    env, sr, steps = make_reference()
    cost = 3.0
    values = build_normative_values(env, sr, OPTIONS, steps, option_cost=cost)
    free = build_normative_values(env, sr, OPTIONS, steps, option_cost=0)
    # Batch 从任意未终止进度启动都只收费一次，内部六个事件不会重复收费。
    np.testing.assert_allclose(values[:, :26, 9], free[:, :26, 9] - cost)
    # (0, 2, 2)：一个 P1 比单独 A1、B1 少启动一次，路径和物理奖励相同。
    np.testing.assert_allclose(values[:, 8, 6], free[:, 8, 6] - cost)
    np.testing.assert_allclose(values[:, 8, 6] - values[:, 8, 0], cost)
    # (1, 2, 2)：最后一个 Event 收费一次，终止后没有额外费用。
    np.testing.assert_allclose(values[:, 17, 3], free[:, 17, 3] - cost)
    assert np.isneginf(values[:, 26, :]).all()


def test_event_library_pays_for_each_remaining_event():
    env, sr, steps = make_reference()
    cost = 1.5
    values = build_normative_values(env, sr, OPTIONS[:6], steps, option_cost=cost)
    free = build_normative_values(env, sr, OPTIONS[:6], steps, option_cost=0)
    for progress in np.ndindex(3, 3, 3):
        if progress == (2, 2, 2):
            continue
        index = 9 * progress[0] + 3 * progress[1] + progress[2]
        remaining = 6 - sum(progress)
        np.testing.assert_allclose(
            values[:, index].max(axis=1), free[:, index].max(axis=1) - cost * remaining
        )


@pytest.mark.parametrize("layout", [(0, 1, 3, 4, 6, 7), (0, 1, 4, 7, 6, 3)])
def test_positive_option_cost_gives_nested_library_value_order(layout):
    env, sr, steps = make_reference(layout)
    values = [build_normative_values(env, sr, OPTIONS[:size], steps) for size in (6, 9, 10)]
    best = [value[:, :26].max(axis=2) for value in values]
    assert np.all(best[0] <= best[1] + 1e-10)
    assert np.all(best[1] <= best[2] + 1e-10)
    # 仅一个包裹未取送时，Package 必然省下一次 Meta 成本。
    np.testing.assert_allclose(best[1][:, 8] - best[0][:, 8], 1.0)

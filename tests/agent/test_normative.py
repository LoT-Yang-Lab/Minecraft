"""校验规范价值使用实际导航概率和 option 的承诺边界。"""

from types import SimpleNamespace

import numpy as np
import pytest

from cognitivemap.agent.normative import build_navigation_steps, build_normative_values
from cognitivemap.agent.options import OPTIONS
from cognitivemap.agent.sr_controller import SRController


NEIGHBORS = ((1, 2, 7), (0, 2, 3), (0, 1), (1, 4, 5), (3, 5, 6), (3, 4), (4, 7, 8), (0, 6, 8), (6, 7))


def make_reference(layout=(0, 1, 3, 4, 6, 7)):
    env = SimpleNamespace(
        targets=dict(zip(("A1", "B1", "A2", "B2", "A3", "B3"), layout)),
        completion_bonus=100,
        step_cost=2,
    )
    sr = SRController()
    sr.reset(NEIGHBORS)
    return env, sr, build_navigation_steps(sr)


def test_navigation_steps_match_random_walk_and_policy_equations():
    neighbors = ((1,), (0, 2), (1,))
    walk = SimpleNamespace(
        neighbors=neighbors,
        get_action_probs=lambda pos, goal: np.ones(len(neighbors[pos])) / len(neighbors[pos]),
    )
    np.testing.assert_allclose(build_navigation_steps(walk), [[0, 1, 4], [3, 0, 3], [4, 1, 0]])

    _, sr, steps = make_reference()
    np.testing.assert_array_equal(np.diag(steps), np.zeros(9))
    for goal in range(9):
        for pos, targets in enumerate(sr.neighbors):
            if pos != goal:
                continuation = sr.get_action_probs(pos, goal) @ steps[list(targets), goal]
                assert steps[pos, goal] == pytest.approx(1 + continuation)


def test_final_event_counts_interaction_and_one_success_bonus():
    env, sr, steps = make_reference()
    values = build_normative_values(env, sr, OPTIONS, steps)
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
    values = build_normative_values(env, sr, OPTIONS, steps)
    pickup, delivery = env.targets["A1"], env.targets["B1"]
    expected = env.completion_bonus - env.step_cost * (steps[:, pickup] + steps[pickup, delivery] + 2)
    # (0, 2, 2)：Package 在取件后不能因启动条件失效而终止。
    np.testing.assert_allclose(values[:, 8, 6], expected)
    np.testing.assert_allclose(values[:, 8, 9], expected)

    # (1, 0, 2)：Batch 必须先取 A2，然后按 H 选择配送顺序。
    pickup = env.targets["A2"]
    deliveries = [env.targets["B1"], env.targets["B2"]]
    scores = sr.H[pickup, deliveries]
    ties = np.flatnonzero(np.isclose(scores, scores.max(), rtol=0, atol=1e-10))
    tails = [steps[pickup, deliveries[i]] + steps[deliveries[i], deliveries[1 - i]] for i in ties]
    expected = env.completion_bonus - env.step_cost * (steps[:, pickup] + np.mean(tails) + 3)
    np.testing.assert_allclose(values[:, 11, 9], expected)


@pytest.mark.parametrize("layout", [(0, 1, 3, 4, 6, 7), (0, 1, 4, 7, 6, 3)])
def test_nested_libraries_have_the_same_optimal_state_values(layout):
    env, sr, steps = make_reference(layout)
    values = [build_normative_values(env, sr, OPTIONS[:size], steps) for size in (6, 9, 10)]
    for richer in values[1:]:
        np.testing.assert_allclose(values[0][:, :26].max(axis=2), richer[:, :26].max(axis=2), atol=1e-10)
    assert values[0].shape == (9, 27, 6)
    assert values[1].shape == (9, 27, 9)
    assert values[2].shape == (9, 27, 10)

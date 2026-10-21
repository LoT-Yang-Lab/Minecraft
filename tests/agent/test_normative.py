"""校验入口三模式、SR 目标选择及固定执行规则的精确价值。"""

from functools import lru_cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cognitivemap.agent.normative import build_navigation_steps, build_normative_values
from cognitivemap.agent.schemas import SCHEMAS, SCHEMA_UNITS
from cognitivemap.agent.sr_controller import SRController
from cognitivemap.task import DeliveryEnv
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
    sr = SimpleNamespace(
        neighbors=tuple(() for _ in range(9)),
        get_goal_values=lambda pos, targets: -distances[pos, targets].astype(float),
    )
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
    values = build_normative_values(env, sr, steps, cognitive_cost=0)
    index = 9 + 6 + 2  # (1, 2, 2)
    target = env.targets["B1"]
    expected = env.completion_bonus - env.step_cost * (steps[:, target] + 1)
    for schema in range(len(SCHEMAS)):
        np.testing.assert_allclose(values[:, index, schema], expected)
    assert values[target, index, 0] == env.completion_bonus - env.step_cost
    np.testing.assert_array_equal(values[:, 26], np.zeros((9, 3)))


def test_schema_returns_use_navigation_expectations_instead_of_shortest_steps():
    env, _, _ = make_line((0, 8, 1, 2, 3, 4))
    neighbors = ((1,),) + tuple((i - 1, i + 1) for i in range(1, 8)) + ((7,),)
    walk = SimpleNamespace(
        neighbors=neighbors,
        get_action_probs=lambda pos, goal: np.ones(len(neighbors[pos])) / len(neighbors[pos]),
        get_goal_values=lambda pos, targets: -env.distances[pos, targets].astype(float),
    )
    steps = build_navigation_steps(walk)
    assert steps[0, 8] == pytest.approx(64)
    assert env.distances[0, 8] == 8
    values = build_normative_values(env, walk, steps, cognitive_cost=0)
    np.testing.assert_allclose(values[0, 17], np.full(3, 100 - 2 * 65))


def test_package_all_finishes_selected_package_before_another_pickup():
    env, sr, steps = make_line((1, 8, 2, 3, 5, 6))
    values = build_normative_values(env, sr, steps, cognitive_cost=0)
    # (0, 0, 2)，从 0 出发：Package-all 走 0→1→8→2→3。
    # 取 A1 后，A2 虽然更近，也必须先交付 B1。
    assert values[0, 2, 0] == 100 - 2 * (1 + 7 + 6 + 1 + 4)
    # Batch 走 0→1→2→3→8。
    assert values[0, 2, 1] == 100 - 2 * (1 + 1 + 1 + 5 + 4)


def test_package_all_chooses_highest_value_next_event_with_partly_picked_packages():
    env, sr, steps = make_line((0, 8, 1, 2, 5, 6))
    values = build_normative_values(env, sr, steps, cognitive_cost=0)
    # (1, 0, 2)：A2 比 B1 更近，先完整取送包裹 2，再交付包裹 1。
    assert values[0, 11, 0] == 100 - 2 * (1 + 1 + 6 + 3)


def test_sr_value_ties_average_complete_branch_returns():
    env, sr, steps = make_line((3, 0, 5, 6, 1, 8))
    sr.get_goal_values = lambda pos, targets: (
        -env.distances[pos, targets].astype(float) + (np.asarray(targets) == 3) * 5e-11
    )
    values = build_normative_values(env, sr, steps, cognitive_cost=0)
    # (0, 0, 2)，到 A1、A2 的价值只差 5e-11，仍按 1e-10 容差均匀选择。
    # Package-all 两条分支移动 10、8 步，均有 4 次交互。
    package_returns = [100 - 2 * 14, 100 - 2 * 12]
    assert values[4, 2, 0] == pytest.approx(np.mean(package_returns))
    assert package_returns[0] < values[4, 2, 0] < package_returns[1]
    # Batch 两条分支移动 10、12 步，不能取最佳分支代替均匀平局。
    batch_returns = [100 - 2 * 14, 100 - 2 * 16]
    assert values[4, 2, 1] == pytest.approx(np.mean(batch_returns))


def test_schemas_use_raw_sr_values_even_when_the_selected_room_is_farther():
    env, sr, steps = make_reference((0, 8, 3, 4, 6, 1))
    assert env.distances[0, 8] == 2
    assert env.distances[0, 4] == 3
    assert sr.get_goal_values(0, [8, 4])[0] < sr.get_goal_values(0, [8, 4])[1]
    values = build_normative_values(env, sr, steps, cognitive_cost=0)
    expected = env.completion_bonus - env.step_cost * (steps[0, 4] + steps[4, 8] + 2)
    # (1, 1, 2)：只剩 B1、B2，三种模式均先去 SR 价值更大的 B2。
    np.testing.assert_allclose(values[0, 14], np.full(3, expected))


def test_fixed_cognitive_units_are_charged_once_for_every_nonterminal_start():
    env, sr, steps = make_reference()
    cost = 3.0
    values = build_normative_values(env, sr, steps, cognitive_cost=cost)
    free = build_normative_values(env, sr, steps, cognitive_cost=0)
    penalties = np.asarray([SCHEMA_UNITS[schema] for schema in SCHEMAS]) * cost
    np.testing.assert_array_equal(penalties, [9, 6, 18])
    np.testing.assert_allclose(values[:, :26], free[:, :26] - penalties)
    np.testing.assert_array_equal(values[:, 26], np.zeros((9, 3)))


def test_success_bonus_is_counted_once_for_every_nonterminal_start():
    env, sr, steps = make_reference()
    values = build_normative_values(env, sr, steps, cognitive_cost=0)
    env.completion_bonus = 0
    no_bonus = build_normative_values(env, sr, steps, cognitive_cost=0)
    np.testing.assert_allclose(values[:, :26] - no_bonus[:, :26], 100)
    np.testing.assert_array_equal(values[:, 26] - no_bonus[:, 26], np.zeros((9, 3)))


@pytest.mark.parametrize("layout", [(0, 1, 3, 4, 6, 7), (0, 1, 4, 7, 6, 3)])
def test_all_schema_state_values_are_finite(layout):
    env, sr, steps = make_reference(layout)
    values = build_normative_values(env, sr, steps, cognitive_cost=0)
    assert SCHEMAS == ("Package-all", "Batch", "Free")
    assert values.shape == (9, 27, 3)
    assert np.isfinite(values).all()


def test_free_can_deliver_before_all_pickups_and_can_postpone_a_selected_packages_delivery():
    env, sr, steps = make_line((1, 3, 2, 8, 5, 6))
    values = build_normative_values(env, sr, steps, cognitive_cost=0)
    # (0, 0, 2)：Free 走 A1→A2→B1→B2，共 8 次移动、4 次交互。
    # Package-all 走 A1→B1→A2→B2，共 10 次移动、4 次交互。
    assert values[0, 2, 2] == 100 - 2 * (8 + 4)
    assert values[0, 2, 0] == 100 - 2 * (10 + 4)


@pytest.mark.parametrize("layout", [(0, 1, 3, 4, 6, 7), (0, 8, 3, 4, 6, 1), "grid"])
def test_dynamic_program_matches_independent_event_recursion_for_every_state(layout):
    if layout == "grid":
        data = MAP_PATH.parent.parent / "rooms_grid_001"
        env = DeliveryEnv(data / "map.txt", data / "tasks/task_001.txt")
        sr = SRController()
        sr.reset(env.neighbors)
        steps = build_navigation_steps(sr)
        assert np.max(steps - env.distances) == pytest.approx(1)
        for goal in range(81):
            for pos, neighbors in enumerate(sr.neighbors):
                if pos != goal:
                    assert steps[pos, goal] == pytest.approx(1 + sr.get_action_probs(pos, goal) @ steps[neighbors, goal])
    else:
        env, sr, steps = make_reference(layout)

    @lru_cache(None)
    def expected(pos, progress, schema, package=None):
        if progress == (2, 2, 2):
            return 0.0
        if schema == "Package-all" and package is not None:
            candidates = (package,)
        elif schema == "Batch" and 0 in progress:
            candidates = tuple(i for i, stage in enumerate(progress) if stage == 0)
        else:
            candidates = tuple(i for i, stage in enumerate(progress) if stage < 2)
        goals = tuple(env.targets[f"{'A' if progress[i] == 0 else 'B'}{i + 1}"] for i in candidates)
        scores = sr.sr_matrix[pos, list(goals)] * sr.goal_reward
        choices = np.flatnonzero(np.isclose(scores, scores.max(), rtol=0, atol=1e-10))
        returns = []
        for choice in choices:
            item, target = candidates[choice], goals[choice]
            following = list(progress)
            following[item] += 1
            following = tuple(following)
            reward = -env.step_cost * (steps[pos, target] + 1)
            if following == (2, 2, 2):
                reward += env.completion_bonus
            committed = item if schema == "Package-all" and following[item] == 1 else None
            returns.append(reward + expected(target, following, schema, committed))
        return np.mean(returns)

    values = build_normative_values(env, sr, steps, cognitive_cost=0)
    for pos, progress, schema_index in product(range(len(sr.neighbors)), product(range(3), repeat=3), range(3)):
        index = 9 * progress[0] + 3 * progress[1] + progress[2]
        assert values[pos, index, schema_index] == pytest.approx(expected(pos, progress, SCHEMAS[schema_index]))


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("cost", [0, 0.2, 0.5, 0.7, 1])
def test_partial_episode_actual_return_matches_normative_fixed_cognitive_penalty(schema, cost):
    from cognitivemap.agent import HRLAgent, MetaController

    data = MAP_PATH.parent.parent / "rooms_grid_001"
    env = DeliveryEnv(data / "map.txt", data / "tasks/task_001.txt", step_cost=1)
    env.reset()
    env.progress = (1, 2, 2)
    env.player_pos = env.targets["B1"]
    obs = env._get_obs()
    weights = np.zeros((3, 5))
    weights[SCHEMAS.index(schema), 0] = 1
    meta = MetaController(weights=weights, selection_policy="argmax")
    sr = SRController()
    agent = HRLAgent(meta, sr)
    agent.reset(env, cognitive_cost=cost)
    values = build_normative_values(env, sr, build_navigation_steps(sr), cognitive_cost=cost)

    action = agent.get_action(obs)
    assert action == env.Action.INTERACT
    obs, reward, terminated, _, _ = env.step(action)
    record = agent.update(reward, obs, terminated, learn=False)
    penalty = SCHEMA_UNITS[schema] * cost
    assert record["cognitive_units"] == SCHEMA_UNITS[schema]
    assert record["cognitive_cost"] == cost
    assert agent.features[-1] == cost
    assert record["cognitive_penalty"] == pytest.approx(penalty)
    assert record["reward"] == pytest.approx(100 - 1 - penalty)
    assert record["reward"] == pytest.approx(values[env.player_pos, 17, SCHEMAS.index(schema)])

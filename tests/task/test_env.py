import json
from pathlib import Path

import numpy as np
import pytest

from cognitivemap.task import DeliveryEnv, plot_task

LAYOUT_PATH = Path(__file__).resolve().parents[2] / "data/maps/rooms_center_001/grid_layout.json"
Action = DeliveryEnv.Action


def make_env():
    layout = json.loads(LAYOUT_PATH.read_text(encoding="utf-8"))
    rooms = dict(zip(("player", "A1", "B1", "A2", "B2", "A3", "B3"), ("L10", "L1", "L2", "L4", "L5", "L7", "L8")))
    task = {
        f"{name}_{axis}": str(layout["rooms"][room][i])
        for name, room in rooms.items()
        for i, axis in enumerate(("row", "col"))
    }
    return DeliveryEnv(LAYOUT_PATH, task)


def walk_to(env, target):
    total = 0
    while env.player_pos != target:
        action = min(env.neighbors[env.player_pos], key=lambda pos: env.distances[pos, target])
        obs, reward, terminated, truncated, info = env.step(action)
        assert reward == -env.step_cost
        assert not terminated and not truncated and info["event"] is None
        assert env.observation_space.contains(obs)
        total += reward
    return total


def test_fixed_map_cells_and_neighbors_match_actual_cardinal_steps():
    env = make_env()
    assert env.grid.shape == (29, 35)
    assert env.step_cost == 0.1
    assert len(env.cells) == 208
    np.testing.assert_array_equal(env.cells, np.argwhere(env.grid >= 0))
    assert env.distances.min() == 0
    assert not env.distances.flags.writeable
    np.testing.assert_array_equal(env.distances, env.distances.T)
    np.testing.assert_array_equal(env.distances.diagonal(), np.zeros(208))
    np.testing.assert_array_equal(env.cells[env.start_pos], [20, 17])
    assert env.grid[tuple(env.cells[env.start_pos])] == 10
    for pos, neighbors in enumerate(env.neighbors):
        np.testing.assert_array_equal(neighbors, np.flatnonzero(env.distances[pos] == 1))
        for other in neighbors:
            assert pos in env.neighbors[other]
            assert np.abs(env.cells[pos] - env.cells[other]).sum() == 1
    assert all(env.action_space.contains(pos) for pos in range(208))
    assert env.action_space.contains(Action.INTERACT)
    assert not env.action_space.contains(208)
    assert env.action_space.n == 209
    assert Action.INTERACT == -1


def test_pair_sequence_succeeds_with_step_rewards_and_reset_restores_progress():
    env = make_env()
    obs, info = env.reset()
    assert info == {}
    assert env.observation_space.contains(obs)
    events = []
    total_reward = 0
    for event in ("A1", "B1", "A2", "B2", "A3", "B3"):
        before = env.progress
        total_reward += walk_to(env, env.targets[event])
        assert env.progress == before
        obs, reward, terminated, truncated, info = env.step(Action.INTERACT)
        assert env.observation_space.contains(obs)
        assert info["step_count"] == env.step_count
        assert not truncated
        assert reward == ((env.completion_bonus if event == "B3" else 0) - env.step_cost)
        events.append(info["event"])
        total_reward += reward
    assert events == ["A1", "B1", "A2", "B2", "A3", "B3"]
    assert terminated
    np.testing.assert_array_equal(obs["progress"], [2, 2, 2])
    assert total_reward == pytest.approx(100 - env.step_cost * env.step_count)
    obs, _ = env.reset()
    np.testing.assert_array_equal(obs["progress"], [0, 0, 0])
    assert obs["player_pos"] == env.start_pos
    assert env.step_count == 0


def test_nonadjacent_movement_and_invalid_interaction_consume_cost_without_deadline():
    env = make_env()
    env.reset()
    other = next(pos for pos in range(len(env.cells)) if pos != env.start_pos and pos not in env.neighbors[env.start_pos])
    obs, reward, terminated, truncated, info = env.step(other)
    assert obs["player_pos"] == env.start_pos
    assert (reward, terminated, truncated, info["event"]) == (-0.1, False, False, None)
    walk_to(env, env.targets["B1"])
    before = env.step_count
    for _ in range(200):
        obs, reward, terminated, truncated, info = env.step(Action.INTERACT)
    np.testing.assert_array_equal(obs["progress"], [0, 0, 0])
    assert (reward, terminated, truncated) == (-0.1, False, False)
    assert info["step_count"] == before + 200


def test_arrival_does_not_complete_event_and_three_pickups_can_be_carried():
    env = make_env()
    env.reset()
    for i, event in enumerate(("A1", "A2", "A3")):
        walk_to(env, env.targets[event])
        assert sum(env.progress) == i
        env.step(Action.INTERACT)
    assert env.progress == (1, 1, 1)


def test_plot_task_uses_actual_grid_and_target_coordinates():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env = make_env()
    ax = plot_task(env, title="task")
    assert ax.images[0].get_array().shape == env.grid.shape
    offsets = np.concatenate([points.get_offsets() for points in ax.collections])
    positions = [*env.targets.values(), env.start_pos]
    np.testing.assert_array_equal(offsets, env.cells[positions, ::-1])
    assert ax.get_title() == "task"
    plt.close(ax.figure)

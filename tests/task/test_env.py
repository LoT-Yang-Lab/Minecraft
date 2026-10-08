from pathlib import Path

import numpy as np

from cognitivemap.task import DeliveryEnv, load_room_map
from script.generate_tasks import generate_tasks

TASK_DIR = Path(__file__).resolve().parents[2] / "data" / "maps" / "rooms_001"
Action = DeliveryEnv.Action


def make_env():
    return DeliveryEnv(TASK_DIR / "map.txt", TASK_DIR / "tasks" / "task_001.txt")


def test_room_map_has_nine_rooms_twelve_edges_and_diameter_three():
    neighbors, distances = load_room_map(TASK_DIR / "map.txt")
    assert len(neighbors) == 9
    assert sum(map(len, neighbors)) == 24
    assert neighbors[0] == (1, 2, 7)
    assert neighbors[2] == (0, 1)
    assert distances.max() == 3
    np.testing.assert_array_equal(distances, distances.T)
    np.testing.assert_array_equal(distances.diagonal(), np.zeros(9))


def test_pair_sequence_succeeds_with_step_rewards_and_reset_restores_progress():
    env = make_env()
    obs, info = env.reset()
    assert info == {}
    assert env.observation_space.contains(obs)
    assert obs["player_pos"] == 2

    actions = [0, Action.INTERACT, 1, Action.INTERACT, 3, Action.INTERACT,
               4, Action.INTERACT, 6, Action.INTERACT, 7, Action.INTERACT]
    events = []
    total_reward = 0
    for i, action in enumerate(actions, start=1):
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        assert env.observation_space.contains(obs)
        assert info["step_count"] == i
        assert not truncated
        if info["event"]:
            events.append(info["event"])
        if i < len(actions):
            assert reward == -2
            assert not terminated
    assert events == ["A1", "B1", "A2", "B2", "A3", "B3"]
    assert reward == 98
    assert terminated
    assert total_reward == 100 - 2 * len(actions)
    np.testing.assert_array_equal(obs["progress"], [2, 2, 2])

    obs, _ = env.reset()
    np.testing.assert_array_equal(obs["progress"], [0, 0, 0])
    assert obs["player_pos"] == 2
    assert env.step_count == 0


def test_nonadjacent_movement_and_invalid_interaction_consume_cost_without_deadline():
    env = make_env()
    env.reset()
    obs, reward, terminated, truncated, info = env.step(8)
    assert obs["player_pos"] == 2
    assert (reward, terminated, truncated, info["event"]) == (-2, False, False, None)

    env.step(1)
    obs, reward, terminated, truncated, info = env.step(Action.INTERACT)
    assert obs["player_pos"] == env.targets["B1"]
    np.testing.assert_array_equal(obs["progress"], [0, 0, 0])
    assert (reward, terminated, truncated, info["event"]) == (-2, False, False, None)

    for _ in range(200):
        obs, reward, terminated, truncated, info = env.step(Action.INTERACT)
    assert (reward, terminated, truncated) == (-2, False, False)
    assert info["step_count"] == 203


def test_arrival_does_not_complete_event_and_three_pickups_can_be_carried():
    env = make_env()
    env.reset()
    obs, _, _, _, _ = env.step(0)
    np.testing.assert_array_equal(obs["progress"], [0, 0, 0])
    env.step(Action.INTERACT)
    for action in [1, 3, Action.INTERACT, 4, 6, Action.INTERACT]:
        obs, _, _, _, _ = env.step(action)
    np.testing.assert_array_equal(obs["progress"], [1, 1, 1])


def test_generated_tasks_append_unique_layouts_and_preserve_triangle_constraints(tmp_path):
    generate_tasks(TASK_DIR / "map.txt", 25, tmp_path, seed=42)
    generated = generate_tasks(TASK_DIR / "map.txt", 15, tmp_path, seed=42)
    assert generated[0].name == "task_026.txt"
    assert generated[-1].name == "task_040.txt"
    layouts = set()
    for path in sorted(tmp_path.glob("task_*.txt")):
        env = DeliveryEnv(TASK_DIR / "map.txt", path)
        layout = tuple(env.targets.values())
        assert layout not in layouts
        layouts.add(layout)
        assert len(set(layout)) == 6
        assert env.start_pos not in layout
        assert [env.targets[f"A{i + 1}"] // 3 for i in range(3)] == [0, 1, 2]
        assert sorted(env.targets[f"B{i + 1}"] // 3 for i in range(3)) == [0, 1, 2]
    assert len(layouts) == 40


def test_task_generation_is_identical_when_appended_in_batches(tmp_path):
    once = tmp_path / "once"
    batches = tmp_path / "batches"
    generate_tasks(TASK_DIR / "map.txt", 20, once, seed=42)
    generate_tasks(TASK_DIR / "map.txt", 10, batches, seed=42)
    generate_tasks(TASK_DIR / "map.txt", 10, batches, seed=42)
    for path in sorted(once.glob("task_*.txt")):
        assert path.read_text(encoding="utf-8") == (batches / path.name).read_text(encoding="utf-8")

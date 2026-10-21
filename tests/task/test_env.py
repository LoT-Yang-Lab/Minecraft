import json
from pathlib import Path

import numpy as np

from cognitivemap.task import DeliveryEnv, load_grid_map, load_room_map, position_name
from script.generate_tasks import generate_tasks

TASK_DIR = Path(__file__).resolve().parents[2] / "data/maps/rooms_grid_001"
Action = DeliveryEnv.Action


def make_env():
    return DeliveryEnv(TASK_DIR / "map.txt", TASK_DIR / "tasks/task_001.txt")


def walk_to(env, target):
    total = 0
    while env.player_pos != target:
        action = min(env.neighbors[env.player_pos], key=lambda pos: env.distances[pos, target])
        obs, reward, terminated, truncated, info = env.step(action)
        assert reward == -1
        assert not terminated and not truncated and info["event"] is None
        assert env.observation_space.contains(obs)
        total += reward
    return total


def test_room_and_grid_maps_have_expected_edges_and_distances():
    rooms, distances = load_room_map(TASK_DIR / "map.txt")
    assert len(rooms) == 9
    assert sum(map(len, rooms)) == 24
    assert distances.max() == 3

    neighbors, distances = load_grid_map(TASK_DIR / "map.txt")
    assert len(neighbors) == 81
    assert sum(map(len, neighbors)) == 240
    assert distances.max() == 13
    assert distances.min() == 0
    assert not distances.flags.writeable
    np.testing.assert_array_equal(distances, distances.T)
    np.testing.assert_array_equal(distances.diagonal(), np.zeros(81))
    doors = {(1, 25), (5, 12), (7, 64), (10, 25), (16, 28), (34, 37),
             (34, 46), (39, 59), (41, 48), (55, 70), (57, 77), (70, 73)}
    actual_doors = set()
    for pos, adjacent in enumerate(neighbors):
        room, cell = divmod(pos, 9)
        row, col = divmod(cell, 3)
        for other in adjacent:
            assert pos in neighbors[other]
            assert distances[pos, other] == 1
            if other // 9 == room:
                other_row, other_col = divmod(other % 9, 3)
                assert abs(row - other_row) + abs(col - other_col) == 1
            elif pos < other:
                actual_doors.add((pos, other))
    assert actual_doors == doors
    assert load_grid_map(TASK_DIR / "map.txt")[1] is distances
    assert position_name(0) == "L1(0,0)"
    assert position_name(80) == "L9(2,2)"


def test_pair_sequence_succeeds_with_step_rewards_and_reset_restores_progress():
    env = make_env()
    obs, info = env.reset()
    assert info == {}
    assert env.observation_space.contains(obs)
    assert env.action_space.n == 82
    assert Action.INTERACT == 81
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
        assert reward == (99 if event == "B3" else -1)
        events.append(info["event"])
        total_reward += reward
    assert events == ["A1", "B1", "A2", "B2", "A3", "B3"]
    assert terminated
    np.testing.assert_array_equal(obs["progress"], [2, 2, 2])
    assert total_reward == 100 - env.step_count
    obs, _ = env.reset()
    np.testing.assert_array_equal(obs["progress"], [0, 0, 0])
    assert obs["player_pos"] == env.start_pos
    assert env.step_count == 0


def test_nonadjacent_movement_and_invalid_interaction_consume_cost_without_deadline():
    env = make_env()
    env.reset()
    other = next(pos for pos in range(81) if pos != env.start_pos and pos not in env.neighbors[env.start_pos])
    obs, reward, terminated, truncated, info = env.step(other)
    assert obs["player_pos"] == env.start_pos
    assert (reward, terminated, truncated, info["event"]) == (-1, False, False, None)
    walk_to(env, env.targets["B1"])
    before = env.step_count
    for _ in range(200):
        obs, reward, terminated, truncated, info = env.step(Action.INTERACT)
    np.testing.assert_array_equal(obs["progress"], [0, 0, 0])
    assert (reward, terminated, truncated) == (-1, False, False)
    assert info["step_count"] == before + 200


def test_arrival_does_not_complete_event_and_three_pickups_can_be_carried():
    env = make_env()
    env.reset()
    for i, event in enumerate(("A1", "A2", "A3")):
        walk_to(env, env.targets[event])
        assert sum(env.progress) == i
        env.step(Action.INTERACT)
    assert env.progress == (1, 1, 1)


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
        assert len({pos // 9 for pos in layout}) == 6
        assert env.start_pos // 9 not in {pos // 9 for pos in layout}
        assert [env.targets[f"A{i + 1}"] // 27 for i in range(3)] == [0, 1, 2]
        assert sorted(env.targets[f"B{i + 1}"] // 27 for i in range(3)) == [0, 1, 2]
    assert len(layouts) == 40


def test_task_generation_is_identical_when_appended_in_batches(tmp_path):
    once = tmp_path / "once"
    batches = tmp_path / "batches"
    generate_tasks(TASK_DIR / "map.txt", 20, once, seed=42)
    generate_tasks(TASK_DIR / "map.txt", 10, batches, seed=42)
    generate_tasks(TASK_DIR / "map.txt", 10, batches, seed=42)
    for path in sorted(once.glob("task_*.txt")):
        assert path.read_text(encoding="utf-8") == (batches / path.name).read_text(encoding="utf-8")


def test_two_thousand_tasks_have_unique_reachable_layouts_and_disjoint_split(tmp_path):
    paths = generate_tasks(TASK_DIR / "map.txt", 2000, tmp_path, seed=42)
    assert len(paths) == 2000
    layouts = set()
    cells = set()
    for path in paths:
        env = DeliveryEnv(TASK_DIR / "map.txt", path)
        layout = tuple(env.targets.values())
        assert layout not in layouts
        layouts.add(layout)
        assert len({pos // 9 for pos in layout}) == 6
        assert env.start_pos // 9 not in {pos // 9 for pos in layout}
        assert np.all(env.distances[env.start_pos, list(layout)] >= 0)
        cells.update(pos % 9 for pos in layout)
    assert cells == set(range(9))
    split = json.loads((TASK_DIR / "task_split.json").read_text(encoding="utf-8"))
    assert len(split["train_ids"]) == 1800
    assert len(split["test_ids"]) == 200
    assert set(split["train_ids"]).isdisjoint(split["test_ids"])
    assert set(split["train_ids"] + split["test_ids"]) == set(range(1, 2001))

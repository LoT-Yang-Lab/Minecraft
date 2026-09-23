from pathlib import Path

import numpy as np

from cognitivemap.task import DeliveryEnv

TASK_DIR = Path(__file__).resolve().parents[2] / "data" / "maps" / "map_001"
Action = DeliveryEnv.Action


def make_env(max_steps=21):
    return DeliveryEnv(TASK_DIR / "map.txt", TASK_DIR / "tasks" / "task_001.txt", 100, 2, max_steps)


def test_batch_sequence_succeeds_on_last_step_and_reset_restores_progress():
    env = make_env()
    obs, info = env.reset()
    assert info == {}
    assert env.observation_space.contains(obs)
    assert obs["steps_remaining"] == 21

    actions = (
        [Action.UP]
        + [Action.LEFT] * 2
        + [Action.INTERACT]
        + [Action.DOWN] * 3
        + [Action.INTERACT]
        + [Action.UP] * 2
        + [Action.RIGHT] * 5
        + [Action.UP, Action.INTERACT]
        + [Action.DOWN] * 3
        + [Action.INTERACT]
    )
    events = []
    for i, action in enumerate(actions, start=1):
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs)
        assert info["step_count"] == i
        if info["event"]:
            events.append(info["event"])
        if i < len(actions):
            assert (reward, terminated, truncated) == (0.0, False, False)

    assert events == ["A1", "A2", "B1", "B2"]
    assert len(actions) == 21
    assert (reward, terminated, truncated) == (58, True, False)
    np.testing.assert_array_equal(obs["progress"], [2, 2])
    assert obs["steps_remaining"] == 0

    obs, _ = env.reset()
    np.testing.assert_array_equal(obs["progress"], [0, 0])
    np.testing.assert_array_equal(obs["player_pos"], [2, 5])
    assert obs["steps_remaining"] == 21


def test_wall_and_invalid_interaction_consume_steps_before_timeout():
    env = make_env(max_steps=3)
    env.reset()

    obs, reward, terminated, truncated, info = env.step(Action.INTERACT)
    np.testing.assert_array_equal(obs["player_pos"], [2, 5])
    assert (reward, terminated, truncated, info["event"]) == (0.0, False, False, None)

    obs, reward, terminated, truncated, info = env.step(Action.UP)
    np.testing.assert_array_equal(obs["player_pos"], [1, 5])
    assert (reward, terminated, truncated) == (0.0, False, False)

    obs, reward, terminated, truncated, info = env.step(Action.RIGHT)
    np.testing.assert_array_equal(obs["player_pos"], [1, 5])
    np.testing.assert_array_equal(obs["progress"], [0, 0])
    assert (reward, terminated, truncated, info["event"]) == (-6, False, True, None)
    assert obs["steps_remaining"] == 0

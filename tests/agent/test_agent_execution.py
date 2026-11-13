"""历史单目标模型回归测试（legacy_agent）。"""

import copy
import csv
from pathlib import Path

import numpy as np
import pytest

from cognitivemap.legacy_agent import HRLAgent, MetaController, SCHEMAS, SRController
from cognitivemap.task import DeliveryEnv
from script import legacy_agent_execution as training


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/maps/rooms_center_001"


@pytest.fixture(scope="module")
def setup_training():
    rows = []
    for kind in ("package", "batch", "free"):
        with (BASE / f"grid_tasks/{kind}.csv").open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            rows.extend(next(reader) for _ in range(2))
    env = DeliveryEnv(BASE / "grid_layout.json", rows[0], step_cost=0.1)
    sr = SRController(action_cost=0.1)
    sr.reset(env.neighbors)
    routes = training.build_navigation_routes(sr)
    cells = {tuple(cell): i for i, cell in enumerate(env.cells)}
    tasks = [{
        "row": row,
        "start_pos": cells[int(row["player_row"]), int(row["player_col"])],
        "targets": {name: cells[int(row[f"{name}_row"]), int(row[f"{name}_col"])]
                    for name in ("A1", "A2", "A3", "B1", "B2", "B3")},
    } for row in rows]
    return env, sr, routes, tasks


def test_compressed_navigation_matches_steps_and_random_state(setup_training):
    env, sr, routes, _ = setup_training
    pairs = np.random.default_rng(19).integers(len(env.cells), size=(300, 2))
    for seed, (start, goal) in enumerate(pairs):
        first, second = copy.copy(sr), copy.copy(sr)
        first.rng, second.rng = np.random.default_rng(seed), np.random.default_rng(seed)
        x, steps = int(start), 0
        while x != goal:
            x = first.get_action({"player_pos": x}, int(goal))
            steps += 1
        assert training.sample_navigation(second, routes, int(start), int(goal)) == steps
        assert first.rng.bit_generator.state == second.rng.bit_generator.state


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("seed", [0, 19, 41])
def test_compressed_episode_preserves_actual_agent_execution(schema, seed, setup_training):
    env, sr, routes, tasks = setup_training
    weights = np.zeros((3, 5))
    weights[SCHEMAS.index(schema), 0] = 1
    agents = []
    for _ in range(2):
        navigator = copy.copy(sr)
        navigator.rng = np.random.default_rng(seed)
        meta = MetaController(weights=weights, selection_policy="argmax", rng=np.random.default_rng(seed))
        agents.append(HRLAgent(meta, navigator, cognitive_cost=0.02))
    for task in tasks:
        env.start_pos, env.targets = task["start_pos"], task["targets"]
        obs, _ = env.reset()
        agents[0].reset(env)
        events = []
        while True:
            action = agents[0].get_action(obs)
            obs, reward, done, _, info = env.step(action)
            expected = agents[0].update(reward, obs, done)
            if info["event"]:
                events.append(info["event"])
            if done:
                break
        actual = training.run_episode(agents[1], env, task, routes)
        assert actual["steps"] == expected["steps"] == env.step_count
        assert actual["events"] == " ".join(events)
        assert actual["schema"] == schema
        assert actual["reward"] == pytest.approx(expected["reward"])
        assert actual["reward"] == pytest.approx(100 - 0.1 * actual["steps"] - actual["cognitive_penalty"])
        np.testing.assert_array_equal(agents[0].features, agents[1].features)
        np.testing.assert_array_equal(agents[0].meta.counts, agents[1].meta.counts)
        assert agents[0].sr.rng.bit_generator.state == agents[1].sr.rng.bit_generator.state
        assert agents[0].meta.rng.bit_generator.state == agents[1].meta.rng.bit_generator.state


def test_evaluation_is_repeatable_and_isolates_training_state(setup_training):
    env, sr, routes, tasks = setup_training
    weights = np.arange(15, dtype=float).reshape(3, 5)
    before = weights.copy()
    state = copy.deepcopy(sr.rng.bit_generator.state)
    first = training.evaluate(weights, env, tasks, routes, sr, 2, 0)
    second = training.evaluate(weights, env, tasks, routes, sr, 2, 0)
    assert first == second
    assert len(first) == 12
    assert {row["source_class"] for row in first} == {"package", "batch", "free"}
    assert state == sr.rng.bit_generator.state
    np.testing.assert_array_equal(weights, before)

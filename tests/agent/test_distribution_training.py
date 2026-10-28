import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from cognitivemap.agent import HRLAgent, MetaController, SCHEMAS, SRController
from cognitivemap.task import DeliveryEnv


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/maps/rooms_center_001"
spec = importlib.util.spec_from_file_location("train_distribution_agents", ROOT / "script/train_distribution_agents.py")
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)


@pytest.fixture(scope="module")
def setup_training():
    rows = []
    for kind in ("package", "batch", "free"):
        with (BASE / f"structure_tasks/{kind}.csv").open(encoding="utf-8", newline="") as file:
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


def test_training_saves_actual_samples_and_shared_cost_protocol(tmp_path, setup_training):
    _, _, _, tasks = setup_training
    data_dir = tmp_path / "training_datasets"
    data_dir.mkdir()
    (tmp_path / "grid_layout.json").write_bytes((BASE / "grid_layout.json").read_bytes())
    for name in (*training.DATASETS, "common_test"):
        with (data_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=tasks[0]["row"].keys())
            writer.writeheader()
            writer.writerows(task["row"] for task in tasks)
    output = tmp_path / "models"
    result = training.run_training(data_dir, output, epochs=2, eval_repeats=2)
    assert result["step_cost"] == 0.1 and result["cognitive_cost"] == 0.02
    assert result["library"] == "all" and result["seed"] == 0
    for name in training.DATASETS:
        folder = output / name
        with (folder / "training_samples.csv").open(encoding="utf-8", newline="") as file:
            samples = list(csv.DictReader(file))
        assert len(samples) == 12
        metadata = json.loads((folder / "metadata.json").read_text())
        assert metadata["schema_counts"] == {schema: sum(row["schema"] == schema for row in samples) for schema in SCHEMAS}
        assert all(float(row["cognitive_cost"]) == 0.02 for row in samples)
        for row in samples:
            assert float(row["reward"]) == pytest.approx(100 - 0.1 * int(row["steps"]) - float(row["cognitive_penalty"]))
        history = np.load(folder / "weights_history.npz")
        np.testing.assert_array_equal(history["epochs"], [0, 1, 2])
        assert history["weights"].shape == (3, 3, 5)
        np.testing.assert_array_equal(history["weights"][0], np.zeros((3, 5)))
        with (folder / "test_episodes.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        assert {int(row["epoch"]) for row in rows} == {0, 2}
        assert len(rows) == 24


def test_training_uses_custom_cost_and_validation_tasks(tmp_path, setup_training):
    _, _, _, tasks = setup_training
    data_dir = tmp_path / "training_datasets"
    data_dir.mkdir()
    (tmp_path / "grid_layout.json").write_bytes((BASE / "grid_layout.json").read_bytes())
    for name in training.DATASETS:
        training._write_csv(data_dir / f"{name}.csv", [task["row"] for task in tasks])
    validation_path = data_dir / "mixed_validation.csv"
    training._write_csv(validation_path, [task["row"] for task in tasks[:2]])
    output = tmp_path / "models"
    result = training.run_training(data_dir, output, epochs=1, eval_repeats=1,
                                   cognitive_cost=0.15, eval_path=validation_path.name)
    assert result["cognitive_cost"] == 0.15 and result["step_cost"] == 0.1
    assert result["evaluation_path"] == str(validation_path.resolve())
    assert result["test_tasks"] == 2
    assert set(result["input_files_sha256"]) == {*(f"{name}.csv" for name in training.DATASETS), validation_path.name}
    assert result["input_files_sha256"][validation_path.name] == hashlib.sha256(validation_path.read_bytes()).hexdigest()
    readme = (output / "README.md").read_text(encoding="utf-8")
    assert "认知单位成本 `0.15`" in readme
    assert "`0.45/0.3/0.9`" in readme
    assert "effective_intercept=w_bias+0.15*w_cognitive_cost" in readme
    for name in training.DATASETS:
        folder = output / name
        metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        assert metadata["cognitive_cost"] == 0.15
        assert metadata["evaluation_path"] == str(validation_path.resolve())
        with (folder / "training_samples.csv").open(encoding="utf-8", newline="") as file:
            samples = list(csv.DictReader(file))
        assert len(samples) == len(tasks)
        assert all(float(row["cognitive_cost"]) == 0.15 for row in samples)
        with (folder / "test_episodes.csv").open(encoding="utf-8", newline="") as file:
            evaluations = list(csv.DictReader(file))
        assert len(evaluations) == 4
        assert {row["task_id"] for row in evaluations} == {task["row"]["task_id"] for task in tasks[:2]}
        for row in samples + evaluations:
            penalty = 0.15 * training.SCHEMA_UNITS[row["schema"]]
            assert float(row["cognitive_penalty"]) == pytest.approx(penalty)
            assert float(row["reward"]) == pytest.approx(100 - 0.1 * int(row["steps"]) - penalty)
        with (folder / "weights.csv").open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                assert float(row["effective_intercept"]) == pytest.approx(float(row["bias"]) + 0.15 * float(row["cognitive_cost"]))

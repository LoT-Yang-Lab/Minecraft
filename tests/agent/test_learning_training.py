import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from cognitivemap.agent import SRController, build_value_features
from cognitivemap.agent.normative import build_initial_steps, build_navigation_steps
from cognitivemap.task import DeliveryEnv

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("learning_training", ROOT / "script/train_distribution_agents.py")
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)
BASE = ROOT / "data/maps/rooms_center_001"


def test_exact_policy_metrics_distinguish_ability_from_preference():
    features = np.eye(3, 5)
    labels = np.arange(3)
    returns = 3 * np.eye(3)
    steps = 10 - returns
    rows = training.evaluate_policy(np.zeros((3, 5)), features, returns, steps, labels)
    assert all(np.isclose(row["correct"], 1 / 3) for row in rows)
    assert all(np.isclose(row["misuse"], 1 / 3) for row in rows[1:])
    assert all(np.isclose(row["regret"], 2) for row in rows)
    weights = np.zeros((3, 5))
    weights[0, :3] = 1
    rows = training.evaluate_policy(weights, features, returns, steps, labels)
    assert rows[1]["correct"] == rows[1]["misuse"] == 1
    assert rows[2]["correct"] == rows[3]["correct"] == 0
    rows = training.evaluate_policy(features, features, returns, steps, labels)
    assert all(row["correct"] == 1 and row["regret"] == 0 for row in rows)
    assert all(row["misuse"] == 0 for row in rows[1:])


def test_probabilities_use_meta_tie_tolerance_and_do_not_mutate_inputs():
    weights = np.zeros((3, 5))
    weights[:, 0] = [1, 1 + 5e-11, 1 - 2e-10]
    features = np.ones((2, 5))
    before = weights.copy(), features.copy()
    np.testing.assert_array_equal(training.choice_probs(weights, features), [[0.5, 0.5, 0], [0.5, 0.5, 0]])
    np.testing.assert_array_equal(weights, before[0])
    np.testing.assert_array_equal(features, before[1])


def test_confirmation_keeps_locked_protocol(tmp_path, monkeypatch):
    data_dir, output = tmp_path / "data", tmp_path / "models"
    data_dir.mkdir()
    output.mkdir()
    data = data_dir / "summary.json"
    data.write_text(json.dumps({"cognitive_cost": 0.16, "step_cost": 0.1}))
    protocol = {"seeds": [8], "epochs": 7, "fit_every": 13, "eval_repeats": 4,
                "data_summary_sha256": hashlib.sha256(data.read_bytes()).hexdigest()}
    (output / "summary.json").write_text(json.dumps(protocol))
    calls = []

    class Pool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, function, *args):
            calls.append(args)
            return self

        def result(self):
            return {"status": "confirmed"}

    monkeypatch.setattr(training, "ProcessPoolExecutor", Pool)
    result = training.run_experiment(data_dir, output, phase="confirm")
    assert result["seeds"] == [8] and result["epochs"] == 7
    assert result["fit_every"] == 13 and result["eval_repeats"] == 4
    assert calls == [(data_dir, output / "seed_8", 8, 4)]
    data.write_text(json.dumps({"cognitive_cost": 0.17, "step_cost": 0.1}))
    with pytest.raises(ValueError):
        training.run_experiment(data_dir, output, phase="confirm")


@pytest.mark.parametrize("value_model,coverage_every", [("linear", 0), ("rbf", 3)])
def test_learning_checkpoints_and_weights_only_confirmation(tmp_path, value_model, coverage_every):
    rows = []
    for kind in ("package", "batch", "free"):
        with (BASE / "execution_tasks" / f"{kind}.csv").open() as file:
            rows.extend(list(csv.DictReader(file))[:2])
    env = DeliveryEnv(BASE / "grid_layout.json", rows[0], step_cost=0.1)
    sr = SRController(action_cost=0.1)
    sr.reset(env.neighbors)
    navigation = build_navigation_steps(sr)
    cells = {tuple(cell): i for i, cell in enumerate(env.cells)}
    for row in rows:
        env.start_pos = cells[int(row["player_row"]), int(row["player_col"])]
        env.targets = {goal: cells[int(row[f"{goal}_row"]), int(row[f"{goal}_col"])] for goal in ("A1", "A2", "A3", "B1", "B2", "B3")}
        row.update(dict(zip(("package_steps", "batch_steps", "free_steps"), build_initial_steps(env, sr, navigation))))
    data_dir = tmp_path / "learning_datasets"
    data_dir.mkdir()
    (data_dir / "grid_layout.json").write_bytes((BASE / "grid_layout.json").read_bytes())
    (data_dir / "summary.json").write_text(json.dumps({"cognitive_cost": 0.02, "step_cost": 0.1, "total_per_dataset": 6}))
    for name in (*training.DATASETS, "validation", "test"):
        training._write_csv(data_dir / f"{name}.csv", rows)
    output = tmp_path / "models"
    epochs = 3 if coverage_every else 2
    result = training.run_learning(data_dir, output, epochs=epochs, seed=7, fit_every=4,
                                   value_model=value_model, coverage_every=coverage_every)
    assert result["status"] == "trained"
    for name in training.DATASETS:
        folder = output / name
        saved = np.load(folder / "weights_history.npz")
        checkpoints = [0, 4, 6, 8, 12, 16, 18] if coverage_every else [0, 4, 6, 8, 12]
        np.testing.assert_array_equal(saved["trials"], checkpoints)
        size = 32 if value_model == "rbf" else 5
        assert saved["weights"].shape == (len(checkpoints), 3, size)
        np.testing.assert_array_equal(saved["schema_counts"].sum(axis=1), saved["trials"])
        np.testing.assert_array_equal(saved["seen_counts"].sum(axis=1), saved["trials"])
        assert not (folder / "test_metrics.csv").exists()
        with (folder / "training_samples.csv").open() as file:
            samples = list(csv.DictReader(file))
        assert len(samples) == 6 * epochs
        for row in samples:
            assert np.isclose(float(row["reward"]), 100 - 0.1 * int(row["steps"]) - float(row["cognitive_penalty"]))
        # 重建真实经历的设计矩阵，确认未执行模式没有反事实训练标签。
        for i, schema in enumerate(training.SCHEMAS):
            chosen = [row for row in samples if row["schema"] == schema]
            if chosen:
                x = np.asarray([[float(row[field]) for field in training.FEATURES] for row in chosen])
                x = build_value_features(x, value_model)
                y = np.asarray([float(row["reward"]) for row in chosen])
                expected = np.linalg.solve(x.T @ x + 0.001 * np.eye(size), x.T @ y)
                np.testing.assert_allclose(saved["weights"][-1, i], expected, rtol=1e-7, atol=1e-7)
        counts = np.load(folder / "task_schema_counts.npy")
        np.testing.assert_array_equal(counts.sum(axis=1), epochs)
        if coverage_every:
            np.testing.assert_array_equal(counts, np.ones((6, 3), dtype=int))
            assert all(row["coverage"] == "True" for row in samples)
    before = {name: (output / name / "weights.npy").read_bytes() for name in training.DATASETS}
    result = training.confirm_learning(data_dir, output, seed=7, repeats=2)
    assert result["status"] == "confirmed"
    for name in training.DATASETS:
        assert before[name] == (output / name / "weights.npy").read_bytes()
        check = json.loads((output / name / "reload_check.json").read_text())
        assert all(check[key] for key in ("weights_only", "q_equal", "probs_equal", "episode_equal"))
        with (output / name / "test_metrics.csv").open() as file:
            metrics = list(csv.DictReader(file))
        assert {int(row["trial"]) for row in metrics} == set(checkpoints)
    with (data_dir / "test.csv").open("a") as file:
        file.write("\n")
    with pytest.raises(ValueError, match="test.csv"):
        training.confirm_learning(data_dir, output, seed=7, repeats=2)

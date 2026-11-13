"""单来源训练保持真实奖励、逐局更新和独立固定测试。"""

import gzip
import json

import numpy as np
import pandas as pd
import pytest

from cognitivemap.agent import PROGRAMS
from script.evaluate_normative_test import evaluate_fixed_test
from script.run_normative_experiment import KINDS, PROGRAM_KEYS, run_experiment
from script.run_single_source_learning import run_single_source_learning


@pytest.fixture
def reference(tmp_path):
    source = tmp_path / "tasks"
    source.mkdir()
    (source / "grid_layout.json").write_text(json.dumps({
        "size": [5, 5], "rooms": {"L1": [2, 2]}, "corridors": []}))
    positions = {"player": (1, 1), "A1": (1, 2), "A2": (1, 3), "A3": (2, 1),
                 "B1": (2, 2), "B2": (2, 3), "B3": (3, 1)}
    for part_index, part in enumerate(("calibration", "train", "test")):
        rows = []
        for kind_index, kind in enumerate(KINDS):
            for index in range(2):
                row = {"task_id": part_index * 100 + kind_index * 10 + index,
                       "layout_id": part_index * 10 + kind_index, "source_class": kind,
                       "d_PP": kind_index + 1., "d_DD": 2., "d_PD": 3. - .5 * kind_index}
                for event, (r, c) in positions.items():
                    row[f"{event}_row"], row[f"{event}_col"] = r, c
                rows.append(row)
        pd.DataFrame(rows).to_csv(source / f"{part}.csv", index=False)
    pd.DataFrame([{**row, "condition": "near_near_near"}]).to_csv(source / "conditions.csv", index=False)
    parameters = {"alpha_direct": .1, "alpha_linear": .005, "beta_meta": .3,
                  "gamma_object": .9, "beta_object": 10., "goal_reward": 1., "step_cost": .1}
    directory = tmp_path / "reference"
    run_experiment(source, directory, parameters, repeats=2,
                   schedules={"reference": [{"kind": kind, "count": 1} for kind in KINDS]},
                   test_per_class=1, evaluation_repeats=2, prediction_repeats=0)
    return directory


@pytest.fixture
def analysis(reference, tmp_path):
    directory = tmp_path / "single"
    summary = run_single_source_learning(reference, directory, trials=5, repeats=2, workers=1)
    return directory, summary


def test_single_source_real_updates_and_shared_shuffled_task_order(analysis):
    directory, summary = analysis
    training = pd.read_csv(directory / "training.csv")
    tasks = pd.read_csv(directory / "train_tasks.csv").set_index("task_id")
    assert summary["training_episodes"] == 3 * 2 * 2 * 5
    assert summary["unique_training_tasks"] == 6
    assert summary["unique_training_tasks_by_source"] == dict.fromkeys(KINDS, 2)
    np.testing.assert_allclose(training.reward, -.1 * training.steps)
    np.testing.assert_array_equal(training.steps, training.movement_steps + 6)
    with np.load(directory / "model_states.npz") as states:
        for (schedule, repeat, name), rows in training.groupby(["schedule", "repeat", "agent"]):
            rows = rows.sort_values("trial")
            kind = rows.source_class.iloc[0]
            assert rows.source_class.eq(kind).all()
            assert rows.phase.eq(kind).all()
            assert rows.stage_index.eq(0).all()
            assert rows.task_id.iloc[:2].nunique() == rows.task_id.iloc[2:4].nunique() == 2
            assert set(rows.task_id.iloc[:2]) == set(tasks.loc[tasks.source_class == kind].index)
            counts = states[f"{schedule}_{name}_counts"][repeat]
            np.testing.assert_array_equal(counts.sum(axis=1), np.arange(6))
            label = "weights" if name == "linear" else "q_values"
            values = states[f"{schedule}_{name}_{label}"][repeat]
            np.testing.assert_array_equal(values[0], 0.)
            for row in rows.itertuples():
                selected = PROGRAMS.index(row.program)
                before = values[row.trial - 1].copy()
                if name == "linear":
                    feature = np.r_[1., tasks.loc[row.task_id, ["d_PP", "d_DD", "d_PD"]].to_numpy(dtype=float)]
                    predicted = before[selected] @ feature
                    before[selected] += summary["parameters"]["alpha_linear"] * (row.reward - predicted) * feature
                else:
                    predicted = before[selected]
                    before[selected] += summary["parameters"]["alpha_direct"] * (row.reward - predicted)
                assert row.predicted == pytest.approx(predicted)
                assert row.error == pytest.approx(row.reward - predicted)
                np.testing.assert_allclose(values[row.trial], before)
                expected_count = counts[row.trial - 1].copy()
                expected_count[selected] += 1
                np.testing.assert_array_equal(counts[row.trial], expected_count)
                np.testing.assert_allclose(sum(getattr(row, f"pre_{key}") for key in PROGRAM_KEYS), 1.)
                np.testing.assert_allclose(sum(getattr(row, f"post_{key}") for key in PROGRAM_KEYS), 1.)
    for (_, _), rows in training.groupby(["schedule", "repeat"]):
        first = rows.loc[rows.agent == "abstract"].task_id.to_numpy()
        second = rows.loc[rows.agent == "linear"].task_id.to_numpy()
        np.testing.assert_array_equal(first, second)


def test_frozen_reference_test_reuse_and_external_trajectory_links(analysis, reference):
    directory, summary = analysis
    assert (directory / "test_tasks.csv").read_bytes() == (reference / "test_tasks.csv").read_bytes()
    pd.testing.assert_frame_equal(pd.read_csv(directory / "heldout_rollouts.csv"),
                                  pd.read_csv(reference / "heldout_rollouts.csv"))
    assert summary["new_heldout_episodes"] == 0
    with gzip.open(reference / "trajectories.jsonl.gz", "rt", encoding="utf-8") as file:
        reference_records = [json.loads(line) for line in file]
    expected = {row["rollout_id"]: row for row in reference_records if row["purpose"] == "heldout"}
    with gzip.open(directory / "trajectories.jsonl.gz", "rt", encoding="utf-8") as file:
        records = [json.loads(line) for line in file]
    assert len(records) == summary["training_episodes"] + len(expected)
    assert len({row["rollout_id"] for row in records}) == len(records)
    for row in records:
        assert "program" not in row
        assert len(row["actions"]) == row["steps"]
        assert len(row["positions"]) == len(row["progresses"]) == row["steps"] + 1
        assert row["progresses"][-1] == [2, 2, 2]
        if row["purpose"] == "heldout":
            assert row == expected[row["rollout_id"]]
    settings = json.loads((directory / "settings.json").read_text())
    reference_settings = json.loads((reference / "settings.json").read_text())
    assert settings["parameters"] == reference_settings["parameters"]
    assert str((reference / "heldout_rollouts.csv").resolve()) in settings["source_hashes"]
    states_before = (directory / "model_states.npz").read_bytes()
    result = evaluate_fixed_test(directory)
    assert (directory / "model_states.npz").read_bytes() == states_before
    assert len(result) == 3 * 2 * 2 * 6 * 4
    assert result.trial.max() == 5
    assert result.evaluation_count.eq(result.task_count * 2).all()
    np.testing.assert_allclose(result[[f"behavior_{kind}" for kind in KINDS]].sum(axis=1), 1.)
    initial = result.loc[result.trial == 0].drop(columns=["schedule", "agent"])
    for repeat in range(2):
        for group in ("all", *KINDS):
            current = initial.loc[(initial.repeat == repeat) & (initial.group == group)]
            assert current.drop_duplicates().shape[0] == 1


def test_configuration_cache_and_changed_trial_count(analysis, reference):
    directory, summary = analysis
    cached = run_single_source_learning(reference, directory, trials=5, repeats=2, workers=3)
    assert cached == summary
    with pytest.raises(ValueError, match="配置或来源已变化"):
        run_single_source_learning(reference, directory, trials=6, repeats=2, workers=1)
    with pytest.raises(ValueError, match="独立重复数"):
        run_single_source_learning(reference, directory, trials=5, repeats=3, workers=1)


def test_parallel_sources_and_subset_of_reference_repeats(reference, tmp_path):
    directory = tmp_path / "parallel"
    summary = run_single_source_learning(reference, directory, trials=1, repeats=1, workers=2)
    assert summary["training_episodes"] == 6
    assert summary["reused_heldout_episodes"] == 18
    heldout = pd.read_csv(directory / "heldout_rollouts.csv")
    assert heldout.repeat.eq(0).all()
    result = evaluate_fixed_test(directory)
    assert len(result) == 3 * 2 * 2 * 4
    with np.load(directory / "model_states.npz") as states:
        assert states["P1_abstract_q_values"].shape == (1, 2, 3)
        assert states["M1_linear_weights"].shape == (1, 2, 3, 4)

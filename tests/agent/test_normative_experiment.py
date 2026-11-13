"""核对真实逐trial反馈、共享诊断kernel与互不干扰的随机数。"""

import gzip
import json
from itertools import product

import numpy as np
import pandas as pd
import pytest

from cognitivemap.agent import PROGRAMS
from cognitivemap.task.optimal import sequence_type
from script.run_normative_experiment import KINDS, PROGRAM_KEYS, calibrate, run_experiment


@pytest.fixture
def source(tmp_path):
    """小型真实格子环境；不依赖正式数据生成，特征由测试显式给定。"""
    directory = tmp_path / "source"
    directory.mkdir()
    (directory / "grid_layout.json").write_text(json.dumps({
        "size": [5, 5], "rooms": {"L1": [2, 2]}, "corridors": []}))
    positions = {"player": (1, 1), "A1": (1, 2), "A2": (1, 3), "A3": (2, 1),
                 "B1": (2, 2), "B2": (2, 3), "B3": (3, 1)}
    rows = []
    for part_index, part in enumerate(("calibration", "train", "test")):
        current = []
        for kind_index, kind in enumerate(KINDS):
            for index in range(2):
                row = {"task_id": 100 * part_index + 10 * kind_index + index,
                       "layout_id": 10 * part_index + kind_index, "source_class": kind,
                       "d_PP": 1 + kind_index, "d_DD": 2, "d_PD": 3 - .5 * kind_index}
                for event, (r, c) in positions.items():
                    row[f"{event}_row"], row[f"{event}_col"] = r, c
                current.append(row)
        pd.DataFrame(current).to_csv(directory / f"{part}.csv", index=False)
        rows.extend(current)
    conditions = []
    for index, condition in enumerate(product(("near", "far"), repeat=3)):
        conditions.append({**rows[0], "task_id": 400 + index, "condition": "_".join(condition)})
    pd.DataFrame(conditions).to_csv(directory / "conditions.csv", index=False)
    return directory


@pytest.fixture
def parameters():
    return {"alpha_direct": .1, "alpha_linear": .005, "beta_meta": .3,
            "gamma_object": .9, "beta_object": 10., "goal_reward": 1., "step_cost": .1}


@pytest.fixture
def analysis(source, parameters, tmp_path):
    directory = tmp_path / "results"
    schedules = {"short": [{"kind": "package", "count": 1}, {"kind": "batch", "count": 1}],
                 "long": [{"kind": "package", "count": 1}, {"kind": "batch", "count": 1},
                          {"kind": "mixed", "count": 1}]}
    summary = run_experiment(source, directory, parameters, repeats=2, schedules=schedules,
                             test_per_class=1, evaluation_repeats=2, prediction_repeats=1)
    return directory, schedules, summary


def test_calibration_chooses_actual_steps_and_sets_meta_scale_without_using_test(source, tmp_path):
    # 测试集完全不参与校准，移除后仍可完成。
    (source / "test.csv").unlink()
    directory = tmp_path / "calibration"
    parameters, records = calibrate(source, directory, gamma_candidates=(.8, .9),
                                    beta_candidates=(2., 10.), per_class=1, repeats=1)
    assert len(records) == 2 * 2 * 3 * 3
    summary = pd.read_csv(directory / "calibration_summary.csv")
    best = summary.loc[summary.selected].iloc[0]
    assert best.mean_steps == summary.mean_steps.min()
    chosen = records.loc[(records.gamma_object == parameters["gamma_object"]) &
                         (records.beta_object == parameters["beta_object"])]
    assert parameters["beta_meta"] == pytest.approx(10 / (-chosen.reward).median())
    assert parameters["alpha_linear"] * parameters["feature_squared_norm_mean"] == pytest.approx(.1)
    np.testing.assert_allclose(records.reward, -.1 * records.steps)
    assert records.groupby(["gamma_object", "beta_object"]).program.nunique().eq(3).all()


def test_actual_trials_update_only_selected_parameters_and_keep_shared_prefix(analysis, source):
    directory, schedules, summary = analysis
    training = pd.read_csv(directory / "training.csv")
    states = np.load(directory / "model_states.npz")
    tasks = pd.read_csv(source / "train.csv").set_index("task_id")
    assert summary["training_episodes"] == 2 * 3 * (2 + 3)
    np.testing.assert_allclose(training.reward, -.1 * training.steps)
    np.testing.assert_array_equal(training.steps, training.movement_steps + 6)
    for (schedule, repeat, agent), rows in training.groupby(["schedule", "repeat", "agent"]):
        rows = rows.sort_values("trial")
        if agent == "grounded":
            assert rows.program.eq("Unigram").all()
            assert rows.error.isna().all()
            assert rows[[f"pre_Q_{kind}" for kind in PROGRAM_KEYS]].isna().all().all()
            continue
        counts = states[f"{schedule}_{agent}_counts"][repeat]
        np.testing.assert_array_equal(counts.sum(axis=1), np.arange(len(rows) + 1))
        for row in rows.itertuples():
            index = PROGRAMS.index(row.program)
            if agent == "abstract":
                values = states[f"{schedule}_{agent}_q_values"][repeat]
                before = values[row.trial - 1].copy()
                assert row.predicted == pytest.approx(before[index])
                before[index] += summary["parameters"]["alpha_direct"] * (row.reward - before[index])
                np.testing.assert_allclose(values[row.trial], before)
                np.testing.assert_allclose(values[row.trial], [getattr(row, f"post_Q_{kind}") for kind in PROGRAM_KEYS])
            else:
                weights = states[f"{schedule}_{agent}_weights"][repeat]
                assert weights.shape[-2:] == (3, 4)
                features = np.r_[1., tasks.loc[row.task_id, ["d_PP", "d_DD", "d_PD"]].to_numpy(dtype=float)]
                before = weights[row.trial - 1].copy()
                error = row.reward - before[index] @ features
                assert row.error == pytest.approx(error)
                before[index] += summary["parameters"]["alpha_linear"] * error * features
                np.testing.assert_allclose(weights[row.trial], before)
    for repeat in (0, 1):
        for agent in ("abstract", "grounded", "linear"):
            first = training.loc[(training.schedule == "short") & (training.repeat == repeat) & (training.agent == agent)]
            second = training.loc[(training.schedule == "long") & (training.repeat == repeat) & (training.agent == agent)].iloc[:2]
            pd.testing.assert_frame_equal(first.drop(columns=["schedule", "rollout_id"]).reset_index(drop=True),
                                          second.drop(columns=["schedule", "rollout_id"]).reset_index(drop=True))


def test_diagnostic_predictions_mix_pre_policy_and_fixed_testing_uses_independent_kernel(analysis):
    directory, _, summary = analysis
    training = pd.read_csv(directory / "training.csv")
    predictions = pd.read_csv(directory / "prediction.csv")
    rollouts = pd.read_csv(directory / "prediction_rollouts.csv")
    assert summary["prediction_episodes"] == 2 * 3 * 3
    for row in training.itertuples():
        selected = rollouts.loc[(rollouts.repeat == row.repeat) & (rollouts.task_id == row.task_id)]
        kernel = np.zeros((3, 3))
        for index, program in enumerate(PROGRAMS):
            values = selected.loc[selected.program == program].pattern.value_counts(normalize=True)
            kernel[index] = [values.get(kind, 0.) for kind in KINDS]
        probability = np.array([getattr(row, f"pre_{key}") for key in PROGRAM_KEYS])
        expected = probability @ kernel
        result = predictions.loc[(predictions.schedule == row.schedule) &
                                 (predictions.repeat == row.repeat) & (predictions.agent == row.agent) &
                                 (predictions.trial == row.trial)].iloc[0]
        np.testing.assert_allclose(result[[f"predict_{kind}" for kind in KINDS]].to_numpy(dtype=float), expected)
    heldout = pd.read_csv(directory / "heldout_rollouts.csv")
    assert summary["heldout_episodes"] == len(heldout) == 2 * 3 * 3 * 2
    for row in heldout.itertuples():
        kind = sequence_type(row.events.split())
        assert row.pattern == ("mixed" if kind == "free" else kind)
    evaluations = pd.read_csv(directory / "fixed_evaluation.csv")
    for prefix, names in (("behavior", KINDS), ("program", PROGRAM_KEYS)):
        np.testing.assert_allclose(evaluations[[f"{prefix}_{key}" for key in names]].sum(axis=1), 1)
    checkpoints = pd.read_csv(directory / "checkpoints.csv")
    assert set(checkpoints.loc[checkpoints.schedule == "short", "trial"]) == {0, 1, 2}
    conditions = pd.read_csv(directory / "condition_probabilities.csv")
    assert set(conditions.agent) == {"linear"}
    assert conditions.groupby(["schedule", "repeat", "trial"]).condition.nunique().eq(8).all()


def test_external_trajectories_are_complete_unique_and_do_not_reveal_program(analysis):
    directory, _, summary = analysis
    with gzip.open(directory / "trajectories.jsonl.gz", "rt", encoding="utf-8") as file:
        records = [json.loads(line) for line in file]
    expected = sum(summary[key] for key in ("training_episodes", "heldout_episodes", "prediction_episodes"))
    assert len(records) == expected
    assert len({record["rollout_id"] for record in records}) == expected
    for record in records:
        assert "program" not in record
        assert len(record["actions"]) == record["steps"]
        assert len(record["positions"]) == len(record["progresses"]) == record["steps"] + 1
        assert record["progresses"][0] == [0, 0, 0]
        assert record["progresses"][-1] == [2, 2, 2]
        assert len(record["events"].split()) == 6


def test_prediction_diagnostics_do_not_change_learning_and_optional_tables_keep_headers(source, parameters, tmp_path):
    schedule = {"demo": [{"kind": "package", "count": 1}, {"kind": "batch", "count": 1}]}
    outputs = []
    for repeats in (0, 1):
        output = tmp_path / f"prediction_{repeats}"
        run_experiment(source, output, parameters, repeats=1, schedules=schedule, test_per_class=1,
                       evaluation_repeats=1, prediction_repeats=repeats, include_linear=False)
        outputs.append(output)
    pd.testing.assert_frame_equal(pd.read_csv(outputs[0] / "training.csv"), pd.read_csv(outputs[1] / "training.csv"))
    for directory in outputs:
        assert pd.read_csv(directory / "condition_probabilities.csv").empty
    assert pd.read_csv(outputs[0] / "prediction.csv").empty
    assert pd.read_csv(outputs[0] / "prediction_rollouts.csv").empty


def test_cached_results_reject_changed_configuration(analysis, source):
    directory, schedules, summary = analysis
    result = run_experiment(source, directory, summary["parameters"], repeats=2, schedules=schedules,
                            test_per_class=1, evaluation_repeats=2, prediction_repeats=1)
    assert result == summary
    with pytest.raises(ValueError, match="配置或来源已变化"):
        run_experiment(source, directory, summary["parameters"], repeats=3, schedules=schedules,
                       test_per_class=1, evaluation_repeats=2)

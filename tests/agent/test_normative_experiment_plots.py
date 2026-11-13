"""窗口分母、阶段截断、重复配对与新版主图。"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from script.plot_normative_experiment import (
    BEHAVIOR, PROGRAMS, paired_windows, plot_behavior_learning, plot_calibration,
    CONDITIONS, plot_checkpoints, plot_execution_steps, plot_fixed_evaluation, plot_linear_conditions, plot_paired_differences,
    plot_prediction_check, plot_training_policy, plot_trial_example,
    summarize, training_windows,
)


def _training(patterns, agent="abstract", repeat=0):
    rows = []
    for i, pattern in enumerate(patterns):
        row = {"schedule": "P2_B2", "repeat": repeat, "agent": agent,
               "trial": i + 1, "phase": "package" if i < 2 else "batch",
               "phase_trial": i % 2 + 1, "pattern": pattern, "steps": 20 + i,
               "movement_steps": 14 + i, "reward": -.1 * (20 + i)}
        for p in PROGRAMS:
            row[f"pre_{p}"] = 1 / 3 if agent != "grounded" else float(p == "unigram")
            row[f"post_{p}"] = row[f"pre_{p}"]
            row[f"pre_Q_{p}"] = -float(i)
            row[f"post_Q_{p}"] = -float(i + 1)
        rows.append(row)
    return pd.DataFrame(rows)


def _results():
    training = pd.concat([_training(["package", "mixed", "batch", "mixed"], agent, repeat)
                          for repeat in range(2) for agent in ("abstract", "grounded", "linear")], ignore_index=True)
    prediction = training[["schedule", "repeat", "agent", "trial"]].copy()
    for p in ("package", "batch", "mixed"):
        prediction[f"predict_{p}"] = .2 if p != "mixed" else .6
    checkpoints, fixed = [], []
    for repeat in range(2):
        for agent in ("abstract", "grounded", "linear"):
            for trial in (0, 2, 4):
                base = {"schedule": "P2_B2", "repeat": repeat, "agent": agent, "trial": trial}
                checkpoint = base.copy()
                for p in PROGRAMS:
                    checkpoint[p] = 1 / 3
                    checkpoint[f"Q_{p}"] = -trial
                checkpoints.append(checkpoint)
                fixed.append({**base, "group": "all", "behavior_package": .2, "behavior_batch": .3,
                              "behavior_mixed": .5, "reward": -3.0})
    conditions = pd.DataFrame([{"schedule": "P2_B2", "trial": trial, "repeat": repeat,
                                "condition": condition, **{f"program_{p}": 1 / 3 for p in PROGRAMS}}
                               for trial in (0, 2, 4) for repeat in range(2) for condition in CONDITIONS])
    return {"settings": {"window": 10, "schedules": {"P2_B2": [{"kind": "package", "count": 2}, {"kind": "batch", "count": 2}]}},
            "training": training, "prediction": prediction, "checkpoints": pd.DataFrame(checkpoints),
            "fixed_evaluation": pd.DataFrame(fixed), "condition_probabilities": conditions,
            "heldout_rollouts": pd.DataFrame([{"source_class": kind, "task_id": task,
                                                 "program": p.capitalize(), "steps": 100 + task}
                                                for kind in ("package", "batch", "mixed")
                                                for task in range(3) for p in PROGRAMS]),
            "calibration_summary": pd.DataFrame({"gamma_object": [.9, .95], "beta_object": [10, 10],
                                                  "mean_steps": [100, 90], "selected": [False, True]})}


def test_window_restarts_at_phase_boundary_and_shares_sum_to_one():
    frame = _training(["package", "mixed", "batch", "batch"])
    result = training_windows(frame, window=10)
    np.testing.assert_array_equal(result.window_count, [1, 2, 1, 2])
    np.testing.assert_allclose(result.behavior_package, [1, .5, 0, 0])
    np.testing.assert_allclose(result.behavior_batch, [0, 0, 1, 1])
    np.testing.assert_allclose(result[BEHAVIOR].sum(axis=1), 1)


def test_failed_trials_are_outside_behavior_denominator_and_empty_is_nan():
    frame = _training(["failure", "package", "failure", "failure"])
    result = training_windows(frame, window=2)
    np.testing.assert_array_equal(result.valid_count, [0, 1, 0, 0])
    np.testing.assert_allclose(result.failure_rate, [1, .5, 1, 1])
    assert result.loc[0, BEHAVIOR].isna().all()
    assert result.loc[2, BEHAVIOR].isna().all()
    assert result.loc[1, "behavior_package"] == 1


def test_prediction_uses_completion_mass_before_normalizing():
    frame = _training(["package", "mixed", "batch", "mixed"])
    prediction = frame[["schedule", "repeat", "agent", "trial"]].copy()
    prediction["predict_package"] = [.5, 0, 0, 0]
    prediction["predict_batch"] = 0.0
    prediction["predict_mixed"] = [0, 1, 1, 1]
    result = training_windows(frame, 10, prediction)
    assert result.loc[1, "prediction_package"] == pytest.approx(1 / 3)
    assert result.loc[1, "prediction_mixed"] == pytest.approx(2 / 3)


def test_pairing_preserves_repeat_before_summary_and_does_not_clip_differences():
    full = _training(["package"] * 4)
    baseline = _training(["batch"] * 4, "grounded")
    baseline["steps"] += 3
    windows = training_windows(pd.concat([full, baseline]), 2)
    delta = paired_windows(windows)
    np.testing.assert_allclose(delta.behavior_package, 1)
    np.testing.assert_allclose(delta.behavior_batch, -1)
    np.testing.assert_allclose(delta.window_steps, -3)
    with pytest.raises(ValueError, match="相同排程"):
        paired_windows(windows.drop(windows.loc[windows.agent == "grounded"].index[0]))


def test_confidence_interval_unit_is_repeat():
    frame = pd.DataFrame({"trial": [1, 1], "value": [.2, .8]})
    result = summarize(frame, ["value"], ("trial",)).iloc[0]
    assert result.value_mean == pytest.approx(.5)
    assert result.value_n == 2
    assert result.value_low < 0
    assert result.value_high > 1


def test_all_main_figures_render(tmp_path):
    results = _results()
    functions = (plot_training_policy, plot_trial_example, plot_behavior_learning,
                 plot_paired_differences, plot_prediction_check, plot_checkpoints, plot_fixed_evaluation,
                 plot_linear_conditions)
    for function in functions:
        fig = function(results, schedule="P2_B2", figure_dir=tmp_path)
        fig.canvas.draw()
        assert fig.axes
        plt.close(fig)
    fig = plot_calibration(results, figure_dir=tmp_path)
    fig.canvas.draw()
    plt.close(fig)
    fig = plot_execution_steps(results, figure_dir=tmp_path)
    fig.canvas.draw()
    plt.close(fig)
    assert len(list(tmp_path.glob("*.png"))) == 10

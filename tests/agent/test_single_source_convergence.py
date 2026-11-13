"""单来源学习的精确程序概率、真实行为与经验稳定判据分别核对。"""

import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from cognitivemap.agent import MetaController
from script.analyze_single_source_learning import (
    BEHAVIORS, PROGRAMS, estimate_stability, exact_program_probabilities,
    plot_single_source, summarize_single_source,
)


def test_constant_curve_excludes_initial_point_and_keeps_future_observation():
    values = np.tile([.1, .2, .7], (501, 1))
    values[0] = [1., 0., 0.]
    result = estimate_stability(np.arange(501), values)
    assert result["stable_trial"] == 100
    np.testing.assert_allclose(result["tail_mean"], [.1, .2, .7])
    np.testing.assert_allclose(result["tail_drift"], 0, atol=1e-14)
    assert result["status"] == "达到预设窗口稳定标准"
    assert result["future_max_deviation"] < 1e-14


def test_slow_drift_and_too_short_observation_do_not_force_convergence():
    package = np.linspace(.1, .5, 1001)
    values = np.column_stack((package, np.full(1001, .2), .8 - package))
    result = estimate_stability(np.arange(1001), values)
    assert np.isnan(result["stable_trial"])
    assert result["status"] == "未在观察期内稳定"
    assert result["tail_drift_max_abs"] > .03
    short = estimate_stability(np.arange(251), np.tile([.2, .3, .5], (251, 1)), tail=100)
    assert np.isnan(short["stable_trial"])
    assert short["observed_trials"] == 250


def test_later_excursion_invalidates_an_earlier_flat_segment():
    values = np.tile([.3, .4, .3], (601, 1))
    values[300:321] = [.7, .1, .2]
    result = estimate_stability(np.arange(601), values, window=50, tail=100, min_remaining=100)
    assert 350 < result["stable_trial"] < 400
    assert result["future_max_deviation"] <= .03


def test_repeated_tail_excursions_are_not_hidden_by_the_tail_average():
    values = np.tile([.3, .4, .3], (601, 1))
    for start in (300, 400, 500):
        values[start:start + 20] = [.7, .1, .2]
    result = estimate_stability(np.arange(601), values, window=30, tail=200, min_remaining=100)
    assert np.isnan(result["stable_trial"])
    assert result["status"] == "未在观察期内稳定"


def test_all_three_probabilities_must_stabilize_together():
    values = np.tile([.2, .2, .6], (501, 1))
    values[250:] = [.2, .7, .1]
    result = estimate_stability(np.arange(501), values, tail=100, min_remaining=100)
    assert 340 <= result["stable_trial"] < 400
    assert result["tail_mean"][0] == pytest.approx(.2)
    assert result["tail_mean"][1] == pytest.approx(.7)


@pytest.mark.parametrize("model", ("direct", "linear"))
def test_batched_exact_probabilities_match_current_meta_and_start_at_one_third(model):
    features = np.asarray([[.5, 1., 2.], [2., .5, 1.], [3., 2., .3]])
    rng = np.random.default_rng(2)
    shape = (4, 3, 4) if model == "linear" else (4, 3)
    states = rng.normal(size=shape)
    states[0] = 0
    actual = exact_program_probabilities(states, features, .46, model)
    np.testing.assert_allclose(actual[0], 1 / 3)
    np.testing.assert_allclose(actual.sum(axis=-1), 1)
    for trial in range(4):
        kwargs = {"weights" if model == "linear" else "q_values": states[trial]}
        meta = MetaController(value_model=model, beta=.46, **kwargs)
        np.testing.assert_allclose(actual[trial], meta.get_program_probs(features), atol=1e-15)


@pytest.fixture
def single_source_results(tmp_path):
    directory = tmp_path / "single_source"
    directory.mkdir()
    schedules = {f"{kind[0].upper()}4": [{"kind": kind, "count": 4}] for kind in BEHAVIORS}
    settings = {"repeats": 2, "evaluation_repeats": 3,
                "parameters": {"beta_meta": .7}, "agents": ["abstract", "linear"],
                "schedules": schedules}
    (directory / "settings.json").write_text(json.dumps(settings))
    pd.DataFrame({"task_id": [10, 20, 30], "source_class": BEHAVIORS,
                  "d_PP": [.5, 2., 3.], "d_DD": [0., 0., 0.],
                  "d_PD": [0., 0., 0.]}).to_csv(directory / "test_tasks.csv", index=False)
    states, rows = {}, []
    for index, schedule in enumerate(schedules):
        q = np.zeros((2, 5, 3))
        q[:, 1:, index] = 1.
        q[1, 1:, index] = 2.
        weights = np.zeros((2, 5, 3, 4))
        weights[:, :, :, 0] = q
        weights[:, 1:, 0, 1] = .3
        states[f"{schedule}_abstract_q_values"] = q
        states[f"{schedule}_linear_weights"] = weights
        for agent in settings["agents"]:
            for repeat in range(2):
                for trial in range(5):
                    for group in ("all", *BEHAVIORS):
                        counts = (6 + repeat, 2 - repeat, 2)
                        rows.append({"schedule": schedule, "repeat": repeat, "agent": agent,
                                     "trial": trial, "group": group, "evaluation_count": 10,
                                     **{f"behavior_{kind}_count": counts[i]
                                        for i, kind in enumerate(BEHAVIORS)},
                                     **{f"behavior_{kind}": 0. for kind in BEHAVIORS}})
    np.savez_compressed(directory / "model_states.npz", **states)
    pd.DataFrame(rows).to_csv(directory / "fixed_test_by_trial.csv", index=False)
    return directory


def test_saved_summaries_keep_programs_and_actual_behavior_distinct(single_source_results):
    result = summarize_single_source(single_source_results, window=1, tail=2, min_remaining=1)
    programs, curves, convergence = [result[key] for key in ("programs", "curves", "convergence")]
    assert len(programs) == 3 * 2 * 2 * 5 * 4
    assert len(curves) == 3 * 2 * 5 * 4 * 2 * 3
    assert len(convergence) == 3 * 2 * 2 * 2
    assert set(programs.group) == {"all", *BEHAVIORS}
    np.testing.assert_allclose(programs.loc[programs.trial == 0, [f"program_{key}" for key in PROGRAMS]], 1 / 3)
    np.testing.assert_allclose(programs[[f"program_{key}" for key in PROGRAMS]].sum(axis=1), 1)
    actual = curves.loc[(curves.measure == "behavior") & (curves.category == "package")]
    np.testing.assert_allclose(actual["mean"], .65)  # 从真实count重算，忽略旧比例列。
    initial = curves.loc[(curves.measure == "program") & (curves.trial == 0)]
    np.testing.assert_allclose(initial["mean"], 1 / 3)
    assert convergence.groupby(["schedule", "agent", "measure"]).group.nunique().eq(2).all()
    assert set(convergence.third_category) == {"unigram", "mixed"}
    for name in ("program_probabilities_by_trial.csv", "single_source_curve_summary.csv",
                 "convergence_summary.csv", "single_source_analysis.json"):
        assert (single_source_results / name).exists()
    assert not list(single_source_results.glob("*.png"))


@pytest.mark.parametrize("agent", ("abstract", "linear"))
def test_each_model_figure_has_three_sources_and_distinct_probability_columns(single_source_results, tmp_path, agent):
    result = summarize_single_source(single_source_results, window=1, tail=2, min_remaining=1)
    figure_dir = tmp_path / "figures"
    fig = plot_single_source(single_source_results, agent, figure_dir)
    assert len(fig.axes) == 6
    assert len(fig.legends) == 2
    assert [label.get_text() for label in fig.legends[0].get_texts()] == ["Package", "Batch", "Unigram"]
    assert [label.get_text() for label in fig.legends[1].get_texts()] == ["Package", "Batch", "Mixed"]
    for index, ax in enumerate(fig.axes):
        assert len(ax.lines) == 3
        assert ax.get_xlim() == (0, 4)
        assert ax.get_ylim() == (0, 1)
        for line in ax.lines:
            np.testing.assert_array_equal(line.get_xdata(), np.arange(5))
        np.testing.assert_allclose(sum(line.get_ydata() for line in ax.lines), 1)
        if index % 2 == 0:
            np.testing.assert_allclose([line.get_ydata()[0] for line in ax.lines], 1 / 3)
        else:
            np.testing.assert_allclose([line.get_ydata()[0] for line in ax.lines], [.65, .15, .2])
    assert (figure_dir / f"single_source_{agent}.png").exists()
    plt.close(fig)

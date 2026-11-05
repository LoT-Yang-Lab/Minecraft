"""检验 repeat 统计单位、配对区间及训练/固定测试绘图区分。"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from script import plot_agent_learning as plotting


@pytest.fixture
def results(tmp_path):
    settings = {"schedules": {"demo": [{"kind": "package", "count": 2}, {"kind": "batch", "count": 2}]},
                "repeats": 3, "window": 2, "test_per_class": 2}
    history, training, checkpoints = [], [], []
    for repeat in (2, 5, 9):
        for agent in plotting.AGENTS:
            for trial in range(5):
                for group in ("all", *plotting.PATTERNS):
                    common = .01 * repeat
                    behavior = [.2 + common, .3, .5 - common]
                    if agent != "free_only":
                        behavior = [behavior[0] + .1, behavior[1] - .05, behavior[2] - .05]
                    programs = [0., 0., 1.] if agent == "free_only" else [.25, .25, .5]
                    history.append({"schedule": "demo", "repeat": repeat, "agent": agent, "trial": trial, "group": group,
                                    **dict(zip(plotting.BEHAVIOR_METRICS, behavior)),
                                    **dict(zip(plotting.PROGRAM_METRICS, programs)),
                                    "movement_steps": 20 + repeat + (0 if agent == "free_only" else -3),
                                    "task_count": 6 if group == "all" else 2, "seen_tuple_fraction": .2})
                if trial in (0, 2, 4) and agent != "free_only":
                    for condition in (f"{a}_{b}_{c}" for a in ("near", "far")
                                      for b in ("near", "far") for c in ("near", "far")):
                        checkpoints.append({"schedule": "demo", "repeat": repeat, "agent": agent,
                                            "trial": trial, "condition": condition,
                                            **dict(zip(plotting.PROGRAM_METRICS, programs)),
                                            "task_count": 1, "seen_tuple_fraction": .2})
                if trial:
                    training.append({"schedule": "demo", "repeat": repeat, "agent": agent, "trial": trial,
                                     "phase": 0 if trial <= 2 else 1, "phase_trial": (trial - 1) % 2 + 1,
                                     "task_id": trial, "layout_id": "room", "source_class": "package",
                                     "schema": "basic", "events": "A1 B1", "pattern": plotting.PATTERNS[(trial - 1) % 3],
                                     "reward": -10, "movement_steps": 10, "error": 0, "predicted": 0,
                                     **dict(zip((f"pre_{kind}" for kind in plotting.PROGRAMS), programs)), "completed": 1})
    (tmp_path / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    for name, rows in (("history", history), ("training", training), ("checkpoints", checkpoints)):
        pd.DataFrame(rows).sample(frac=1, random_state=12).to_csv(tmp_path / f"{name}.csv", index=False)
    return plotting.load_results(tmp_path)


def test_load_preserves_repeat_ids_probabilities_and_table_grain(results):
    assert all(isinstance(results[name], pd.DataFrame) for name in ("history", "training", "checkpoints"))
    assert sorted(results["history"].repeat.unique()) == [2, 5, 9]
    assert results["history"].trial.min() == 0
    assert results["training"].trial.min() == 1
    free = results["history"].query("agent == 'free_only'")
    np.testing.assert_allclose(free[list(plotting.PROGRAM_METRICS)], np.tile([0, 0, 1], (len(free), 1)))


def test_t_ci_uses_repeat_means_instead_of_observation_count():
    frame = pd.DataFrame({"agent": ["tabular"] * 5, "trial": [0] * 5,
                          "repeat": [0, 0, 0, 1, 2], "value": [0., 0., 0., 1., 2.]})
    summary = plotting.summarize(frame, "value").iloc[0]
    error = t.ppf(.975, 2) / np.sqrt(3)
    assert summary["n"] == 3
    assert summary["value_mean"] == 1
    assert summary["value_ci_low"] == pytest.approx(1 - error)
    assert summary["value_ci_high"] == pytest.approx(1 + error)
    single = plotting.summarize(frame[frame.repeat == 0], "value").iloc[0]
    assert np.isnan(single["value_ci_low"])


def test_paired_differences_remove_shared_repeat_variation(results):
    history = results["history"].query("group == 'all'")
    summary = plotting.summarize(plotting.paired_differences(history, "tabular"),
                                 [*plotting.BEHAVIOR_METRICS, "movement_steps"])
    np.testing.assert_allclose(summary.behavior_package_mean, .1)
    np.testing.assert_allclose(summary.behavior_package_ci_low, .1)
    np.testing.assert_allclose(summary.behavior_package_ci_high, .1)
    np.testing.assert_allclose(summary.movement_steps_mean, -3)
    incomplete = history.drop(history.query("agent == 'free_only'").index[0])
    with pytest.raises(ValueError, match="相同 repeat"):
        plotting.paired_differences(incomplete, "tabular")


def test_training_window_is_computed_within_repeat_and_phase_before_averaging(results):
    summary = plotting.summarize_training(results, "demo")
    one = summary[summary.agent == "free_only"].sort_values("trial")
    np.testing.assert_allclose(one.pattern_package_mean, [1, .5, 0, .5])
    np.testing.assert_allclose(one.pattern_batch_mean, [0, .5, 0, 0])
    np.testing.assert_allclose(one.pattern_mixed_mean, [0, 0, 1, .5])
    np.testing.assert_allclose(one.pre_free_mean, 1)


def test_figures_have_expected_axes_and_probability_sums(results, tmp_path):
    figures = [plotting.plot_learning(results, "demo"), plotting.plot_learning(results, "demo", "program"),
               plotting.plot_by_source(results, "demo"), plotting.plot_differences(results, "demo"),
               plotting.plot_training_patterns(results, "demo"), plotting.plot_training_behavior(results, "demo"),
               plotting.plot_checkpoints(results, "demo", tmp_path)]
    try:
        assert [len(fig.axes) for fig in figures] == [3, 2, 9, 8, 3, 6, 7]
        for figure in (figures[0], figures[1], figures[2], figures[5]):
            for ax in figure.axes:
                assert ax.get_ylim() == (0, 1)
                curves = [line for line in ax.lines if line.get_label() in plotting.NAMES.values()]
                assert len(curves) == 3
                assert [line.get_linestyle() for line in curves] == ["--", "-.", "-"]
                np.testing.assert_allclose(np.sum([line.get_ydata() for line in curves], axis=0), 1)
        assert all("更新后" in ax.get_xlabel() for ax in figures[0].axes)
        assert all("选择前" in ax.get_xlabel() for ax in figures[5].axes[-2:])
        for ax in figures[3].axes:
            assert ax.get_ylim()[0] < 0
        for ax in figures[4].axes:
            assert ax.images[0].get_array().shape == (3, 4)
        for ax in figures[-1].axes[:-1]:
            np.testing.assert_allclose(ax.images[0].get_array().sum(axis=1), 1)
            assert len(ax.texts) == 24
            assert "已见 tuple 覆盖 20%" in ax.get_title()
        assert figures[-1].axes[0].get_yticklabels()[0].get_text() == "near / near / near"
        assert figures[-1].axes[0].get_yticklabels()[-1].get_text() == "far / far / far"
        assert "3 个独立 repeat" in figures[0].texts[-1].get_text()
        assert "来源各 2 题" in figures[0].texts[-1].get_text()
        assert "完整取送动作序列" in figures[0].texts[-1].get_text()
        assert "八类条件各 1 题（共 8 题）" in figures[-1].texts[-1].get_text()
        assert "来源各" not in figures[-1].texts[-1].get_text()
        assert (tmp_path / "checkpoints_demo.png").stat().st_size > 0
        assert (tmp_path / "checkpoints_demo.svg").stat().st_size > 0
    finally:
        for figure in figures:
            plt.close(figure)

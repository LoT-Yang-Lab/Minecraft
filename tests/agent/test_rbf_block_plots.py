"""固定 RBF 与九维线性结果图的曲线、区间和导出检查。"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.container import ErrorbarContainer
import numpy as np
import pytest

from script import plot_rbf_blocks as plotting


@pytest.fixture
def results():
    schedules = {
        "p_b": [{"kind": "package", "count": 2}, {"kind": "batch", "count": 2}],
        "p_bb": [{"kind": "package", "count": 2}, {"kind": "batch", "count": 4}],
        "p_b_f": [{"kind": "package", "count": 2}, {"kind": "batch", "count": 2},
                  {"kind": "free", "count": 2}],
        "p_bb_fff": [{"kind": "package", "count": 2}, {"kind": "batch", "count": 4},
                     {"kind": "free", "count": 6}],
    }
    results = {model: {} for model in plotting.MODELS}
    for model_index, model in enumerate(plotting.MODELS):
        for alpha in (.01, .03, .05, .1, .2):
            summary, trials = [], {}
            for schedule, stages in schedules.items():
                total = sum(stage["count"] for stage in stages)
                trials[schedule] = np.arange(total + 1)
                for trial in trials[schedule]:
                    progress = trial / total
                    means = {"package_pi": .3 + .1 * progress,
                             "batch_pi": .3 + .05 * progress,
                             "free_pi": .4 - .15 * progress,
                             "accuracy": .4 + (.2 + model_index * .1) * progress,
                             "regret": .5 - (.1 + model_index * .1) * progress}
                    row = {"schedule": schedule, "trial": trial, "blocks": 20}
                    for metric, mean in means.items():
                        row.update({f"{metric}_mean": mean, f"{metric}_ci_low": mean - .05,
                                    f"{metric}_ci_high": mean + .05})
                    summary.append(row)
            results[model][alpha] = {"summary": summary, "trials": trials,
                                    "settings": {"schedules": schedules, "n_blocks": 20,
                                                 "validation_count": 600}}
    return results


def assert_saved(tmp_path, stem):
    for suffix in ("png", "svg"):
        assert (tmp_path / f"{stem}.{suffix}").stat().st_size > 1000


def test_policy_comparison_has_both_model_curves_and_stage_errorbars(results, tmp_path):
    figure = plotting.plot_policy_comparison(results, alpha=.03, figure_dir=tmp_path)
    assert len(figure.axes) == 12
    first = figure.axes[0]
    curves = [line for line in first.lines if line.get_label() in plotting.MODEL_NAMES.values()]
    assert len(curves) == 2
    assert [line.get_linestyle() for line in curves] == ["--", "-"]
    assert all(line.get_color() == plotting.COLORS["package"] for line in curves)
    np.testing.assert_array_equal(curves[0].get_xdata(), np.arange(5))
    np.testing.assert_allclose(curves[0].get_ydata(), [.3, .325, .35, .375, .4])
    assert len([container for container in first.containers if isinstance(container, ErrorbarContainer)]) == 2
    assert first.get_ylim() == (0., 1.)
    assert_saved(tmp_path, "policy_alpha_0.03")
    plt.close(figure)


def test_performance_comparison_uses_accuracy_and_actual_regret(results, tmp_path):
    figure = plotting.plot_performance_comparison(results, figure_dir=tmp_path)
    assert len(figure.axes) == 8
    accuracy, regret = figure.axes[:2]
    a_lines = [line for line in accuracy.lines if line.get_label() in plotting.MODEL_NAMES.values()]
    r_lines = [line for line in regret.lines if line.get_label() in plotting.MODEL_NAMES.values()]
    assert len(a_lines) == len(r_lines) == 2
    assert a_lines[1].get_ydata()[-1] == pytest.approx(.7)
    assert r_lines[1].get_ydata()[-1] == pytest.approx(.3)
    assert accuracy.get_ylim() == (0., 1.)
    assert regret.get_ylim()[1] < 1
    assert_saved(tmp_path, "performance_alpha_0.01")
    plt.close(figure)


def test_final_comparison_uses_equal_learning_rate_categories(results, tmp_path):
    figure = plotting.plot_final_comparison(results, figure_dir=tmp_path)
    assert len(figure.axes) == 8
    first = figure.axes[0]
    containers = [container for container in first.containers if isinstance(container, ErrorbarContainer)]
    assert len(containers) == 2
    np.testing.assert_array_equal(first.get_xticks(), np.arange(5))
    assert [tick.get_text() for tick in first.get_xticklabels()] == ["0.01", "0.03", "0.05", "0.1", "0.2"]
    np.testing.assert_allclose(containers[0].lines[0].get_ydata(), .6)
    np.testing.assert_allclose(containers[1].lines[0].get_ydata(), .7)
    assert_saved(tmp_path, "final_comparison")
    plt.close(figure)


def test_neural_model_names_and_training_note_are_used_without_rbf_alias(results):
    neural_results = {"linear9": results["linear9"], "neural9": results["rbf9"]}
    names = {"linear9": "九维线性（30参数）", "neural9": "小型神经网络（135参数）"}
    note = "9→4 Tanh→1，隐层和输出参数每trial按真实收益更新；不使用固定RBF"
    for plot in (plotting.plot_policy_comparison, plotting.plot_performance_comparison,
                 plotting.plot_final_comparison):
        figure = plot(neural_results, model_names=names, model_note=note)
        assert "九维线性 vs 小型神经网络" in figure._suptitle.get_text()
        assert [text.get_text() for text in figure.legends[0].get_texts()] == list(names.values())
        assert note in "\n".join(text.get_text() for text in figure.texts)
        assert "固定RBF（54参数）" not in "\n".join(text.get_text() for text in figure.texts)
        first = figure.axes[0]
        if plot is plotting.plot_final_comparison:
            curves = [container.lines[0] for container in first.containers
                      if isinstance(container, ErrorbarContainer)]
        else:
            curves = [line for line in first.lines if line.get_label() in names.values()]
        assert len(curves) == 2
        assert [line.get_linestyle() for line in curves] == ["--", "-"]
        plt.close(figure)

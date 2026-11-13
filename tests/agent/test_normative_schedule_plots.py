"""不同任务结构的固定测试图保持独立分母、原始时点与重复间区间。"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from script.plot_normative_experiment import plot_fixed_test_by_trial


def _inputs():
    schedules = {
        "P2_B2": [{"kind": "package", "count": 2}, {"kind": "batch", "count": 2}],
        "P1_M5": [{"kind": "package", "count": 1}, {"kind": "mixed", "count": 5}],
    }
    records = []
    for index, (name, stages) in enumerate(schedules.items()):
        for trial in range(sum(stage["count"] for stage in stages) + 1):
            for repeat in range(2):
                counts = [10 + 30 * index + 2 * trial + 2 * repeat, 20 - 2 * repeat]
                counts.append(100 - sum(counts))
                row = {"schedule": name, "trial": trial, "repeat": repeat, "agent": "abstract",
                       "group": "all", "task_count": 20, "evaluation_count": 100}
                for kind, count in zip(("package", "batch", "mixed"), counts):
                    row[f"behavior_{kind}_count"] = count
                    row[f"behavior_{kind}"] = 0.0  # 图应从实际计数计算，不能依赖旧比例列。
                records.extend([row, {**row, "group": "package", "behavior_package_count": 100},
                                {**row, "agent": "linear", "behavior_package_count": 100}])
    return {"settings": {"schedules": schedules}}, pd.DataFrame(records)


def test_schedules_keep_original_trial_means_and_repeat_intervals(tmp_path):
    results, evaluations = _inputs()
    fig = plot_fixed_test_by_trial(results, evaluations, "abstract", figure_dir=tmp_path)
    assert len(fig.axes) == 2
    assert len(fig.legends) == 1
    assert [label.get_text() for label in fig.legends[0].get_texts()] == ["Package", "Batch", "Mixed"]
    for index, (ax, total) in enumerate(zip(fig.axes, (4, 6))):
        assert len(ax.lines) == 4  # 三条行为线和一个实际阶段边界。
        assert ax.get_xlim() == (0, total)
        x = np.arange(total + 1)
        package = (11 + 30 * index + 2 * x) / 100
        expected = [package, np.full(len(x), .19), 1 - package - .19]
        for line, values in zip(ax.lines[:3], expected):
            np.testing.assert_array_equal(line.get_xdata(), x)
            np.testing.assert_allclose(line.get_ydata(), values)
        np.testing.assert_allclose(sum(line.get_ydata() for line in ax.lines[:3]), 1)
        np.testing.assert_array_equal(ax.lines[3].get_xdata(), [2 if index == 0 else 1] * 2)
        vertices = ax.collections[0].get_paths()[0].vertices
        at_zero = vertices[vertices[:, 0] == 0, 1]
        error = t.ppf(.975, 1) * .01
        assert at_zero.min() == pytest.approx(max(0, package[0] - error))
        assert at_zero.max() == pytest.approx(min(1, package[0] + error))
    assert (tmp_path / "test_behavior_schedules_abstract.png").exists()
    plt.close(fig)


def test_explicit_schedule_keeps_single_panel_and_original_filename(tmp_path):
    results, evaluations = _inputs()
    fig = plot_fixed_test_by_trial(results, evaluations, "abstract", "P1_M5", tmp_path)
    assert len(fig.axes) == 1
    assert fig.axes[0].get_xlim() == (0, 6)
    assert "1P → 5M" in fig.axes[0].get_title()
    assert fig.axes[0].lines[0].get_ydata()[-1] == pytest.approx(.53)
    assert (tmp_path / "test_behavior_by_trial_abstract_P1_M5.png").exists()
    plt.close(fig)


def test_six_structures_form_three_rows_in_settings_order():
    results, evaluations = _inputs()
    stages = results["settings"]["schedules"]["P2_B2"]
    results["settings"]["schedules"] = {f"setting_{i}": stages for i in range(6)}
    source = evaluations.loc[evaluations.schedule == "P2_B2"]
    frame = pd.concat([source.assign(schedule=name) for name in results["settings"]["schedules"]])
    fig = plot_fixed_test_by_trial(results, frame, "abstract")
    assert len(fig.axes) == 6
    assert fig.axes[0].get_subplotspec().get_gridspec().get_geometry() == (3, 2)
    fig.canvas.draw()
    plt.close(fig)

"""验证理论结构优势与实际程序执行分别使用正确的成本及统计单位。"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from script.plot_top_gap_datasets import (
    PROGRAMS, execution_report, plot_execution_steps, plot_structure_advantages,
)


@pytest.fixture
def comparison_data(tmp_path):
    tasks = pd.DataFrame({"task_id": [1, 2, 3, 4],
                          "source_class": ["package", "package", "batch", "mixed"],
                          "J_package": [10, 20, 30, 20], "J_batch": [25, 35, 12, 24],
                          "J_mixed": [18, 28, 18, 8]})
    rows = []
    for task in tasks.itertuples():
        optimal = (task.J_package, task.J_batch, min(task.J_package, task.J_batch, task.J_mixed))
        for program, baseline, extra in zip(PROGRAMS, optimal, (4, 6, 2)):
            # 两个Package题的重复数不同，报告仍应给予每题相同权重。
            for repeat in range(3 if task.task_id == 1 else 1):
                rows.append({"task_id": task.task_id, "program": program,
                             "repeat": repeat, "movement_steps": baseline + extra + 2 * repeat})
    tasks.to_csv(tmp_path / "test_tasks.csv", index=False)
    pd.DataFrame(rows).to_csv(tmp_path / "test_rollouts.csv", index=False)
    source = tmp_path / "source"
    source.mkdir()
    tasks.to_csv(source / "train.csv", index=False)
    for name in ("calibration", "test"):
        tasks.iloc[:0].to_csv(source / f"{name}.csv", index=False)
    return tmp_path


def test_execution_report_weights_tasks_equally(comparison_data):
    report = execution_report(comparison_data)
    assert report.loc["Package", "Package"] == 20
    assert report.loc["Package", "Unigram"] == 18
    assert list(report.columns) == ["Package", "Batch", "Unigram"]


def test_separate_plots_keep_mixed_structure_distinct_from_unigram_program(comparison_data):
    figure_dir = comparison_data / "figures"
    theory = plot_structure_advantages(comparison_data / "source", figure_dir)
    actual = plot_execution_steps(comparison_data, figure_dir)
    try:
        assert len(theory.axes) == len(actual.axes) == 3
        points = [line.get_ydata()[0] for line in theory.axes[0].lines if line.get_marker() == "o"]
        # J_Mixed - J_Package = 8，不能替换成允许Package顺序的Unigram最优值（差为0）。
        np.testing.assert_array_equal(points, [15, 8])
        assert [label.get_text() for label in theory.axes[0].get_xticklabels()] == ["相比 Batch", "相比 Mixed"]
        for ax in actual.axes:
            points = [line for line in ax.lines if line.get_marker() == "o"]
            assert len(points) == 3
            assert [label.get_text() for label in ax.get_xticklabels()] == ["Package", "Batch", "Unigram"]
            assert ax.get_ylim()[0] == 0
        assert "48条" in theory.texts[-1].get_text()
        assert "Unigram允许全部合法顺序" in actual.texts[-1].get_text()
        assert (figure_dir / "dataset_structure_advantages.png").exists()
        assert (figure_dir / "dataset_sr_execution_steps.png").exists()
    finally:
        plt.close(theory)
        plt.close(actual)

"""检查 PCA 图中类别、代表点和原始任务编号的对应关系。"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from script.task_analysis import plot_fixed_center_features as plots


@pytest.fixture
def feature_dir(tmp_path):
    records = []
    ratios = [(.4, .25, .15), (.5, .2, .1), (.3, .2, .1)]
    feature_id = np.array([1, 1, 0, 0, 2, 2])
    for i, (kind, first) in enumerate(zip(plots.KINDS, ratios)):
        ratio = np.r_[first, np.repeat((1 - sum(first)) / 18, 18)]
        scores = (np.arange(63).reshape(3, 21) + i * 100)[feature_id]
        np.savez(tmp_path / f"{kind}.npz", scores=scores,
                 task_id=np.arange(101 + i * 100, 107 + i * 100, dtype=np.uint64),
                 room_trial_id=np.arange(11, 17), feature_id=feature_id,
                 representative_indices=np.array([2, 0, 4]),
                 feature_counts=np.array([2, 2, 2]), explained_variance_ratio=ratio)
        for component, (value, cumulative) in enumerate(zip(ratio, ratio.cumsum()), 1):
            records.append((kind, component, value, cumulative))
    pd.DataFrame(records[::-1], columns=["kind", "component", "explained_variance_ratio",
                                        "cumulative_variance_ratio"]).to_csv(
        tmp_path / "pca_variance.csv", index=False)
    return tmp_path


def test_variance_lines_keep_class_values_and_component_order(feature_dir):
    fig = plots.plot_pca_variance(feature_dir, feature_dir / "figures")
    assert len(fig.axes[0].lines) == 4
    for line, kind in zip(fig.axes[0].lines, plots.KINDS):
        with np.load(feature_dir / f"{kind}.npz") as data:
            np.testing.assert_allclose(line.get_ydata(), data["explained_variance_ratio"].cumsum())
        np.testing.assert_array_equal(line.get_xdata(), np.arange(1, 22))
        assert line.get_label() == plots.NAMES[kind]
    assert (feature_dir / "figures/pca_variance.png").is_file()
    plt.close(fig)


def test_2d_draws_unique_representatives_with_class_specific_axes(feature_dir):
    fig = plots.plot_pca_2d(feature_dir, feature_dir / "figures")
    for ax, kind in zip(fig.axes, plots.KINDS):
        with np.load(feature_dir / f"{kind}.npz") as data:
            expected = data["scores"][[2, 0, 4], :2]
            np.testing.assert_array_equal(ax.collections[0].get_offsets(), expected)
            ratio = data["explained_variance_ratio"]
        assert f"{ratio[0]:.1%}" in ax.get_xlabel()
        assert f"{ratio[1]:.1%}" in ax.get_ylabel()
        assert "n=3" in ax.get_title()
    assert (feature_dir / "figures/pca_2d.png").is_file()
    plt.close(fig)


def test_3d_sample_preserves_original_task_hover_and_component_values(feature_dir):
    fig = plots.plot_pca_3d(feature_dir, max_points=2)
    repeated = plots.plot_pca_3d(feature_dir, max_points=2)
    for column, (trace, kind) in enumerate(zip(fig.data, plots.KINDS), 1):
        assert len(trace.x) == 2
        np.testing.assert_array_equal(trace.customdata, repeated.data[column - 1].customdata)
        with np.load(feature_dir / f"{kind}.npz") as data:
            for row, (task_id, room_id, count) in enumerate(trace.customdata):
                index = np.flatnonzero(data["task_id"] == task_id)[0]
                assert index in data["representative_indices"]
                assert room_id == data["room_trial_id"][index]
                assert count == 2
                np.testing.assert_array_equal(
                    [trace.x[row], trace.y[row], trace.z[row]], data["scores"][index, :3])
            scene_name = "scene" if column == 1 else f"scene{column}"
            scene = fig.layout[scene_name]
            for axis, ratio in zip("xyz", data["explained_variance_ratio"]):
                assert f"{ratio:.1%}" in scene[f"{axis}axis"].title.text
        assert "显示 2/3" in fig.layout.annotations[column - 1].text
        assert "task_id" in trace.hovertemplate and "room_trial_id" in trace.hovertemplate

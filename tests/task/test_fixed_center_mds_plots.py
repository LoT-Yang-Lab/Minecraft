"""检查全量 MDS 绘图的任务数、原顺序与悬停身份映射。"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from script.task_analysis import plot_fixed_center_mds as plots


@pytest.fixture
def mds_dir(tmp_path):
    for index, kind in enumerate(plots.KINDS):
        n = 6 + index
        coordinates_2d = np.arange(2 * n, dtype=float).reshape(n, 2)[::-1] + index * 100
        coordinates_3d = np.arange(3 * n, dtype=float).reshape(n, 3)[::-1] + index * 100
        coordinates_2d[-1] = coordinates_2d[0]
        coordinates_3d[-1] = coordinates_3d[0]
        np.savez(tmp_path / f"{kind}.npz", coordinates_2d=coordinates_2d,
                 coordinates_3d=coordinates_3d,
                 task_id=np.arange(101, 101 + n, dtype=np.uint64) + index * 100,
                 room_trial_id=np.arange(11, 11 + n), landmark_indices=np.array([0, 2]))
    return tmp_path


def test_2d_keeps_every_task_in_input_order_including_duplicate_coordinates(mds_dir):
    fig = plots.plot_mds_2d(mds_dir, mds_dir / "figures")
    for ax, kind in zip(fig.axes, plots.KINDS):
        with np.load(mds_dir / f"{kind}.npz") as data:
            expected = data["coordinates_2d"]
        np.testing.assert_array_equal(ax.collections[0].get_offsets(), expected)
        assert f"n={len(expected)}" in ax.get_title()
        assert ax.get_xlabel() == "MDS1" and ax.get_ylabel() == "MDS2"
        assert ax.collections[0].get_rasterized()
    assert (mds_dir / "figures/mds_2d.png").is_file()
    plt.close(fig)


def test_3d_keeps_every_task_and_hover_identity_without_landmark_filtering(mds_dir):
    fig = plots.plot_mds_3d(mds_dir)
    assert len(fig.data) == 3
    for column, (trace, kind) in enumerate(zip(fig.data, plots.KINDS), 1):
        with np.load(mds_dir / f"{kind}.npz") as data:
            np.testing.assert_array_equal(np.column_stack((trace.x, trace.y, trace.z)),
                                          data["coordinates_3d"])
            np.testing.assert_array_equal(np.asarray(trace.customdata)[:, 0], data["task_id"])
            np.testing.assert_array_equal(np.asarray(trace.customdata)[:, 1], data["room_trial_id"])
            assert len(trace.x) == len(data["task_id"])
        scene = fig.layout["scene" if column == 1 else f"scene{column}"]
        for axis, number in zip("xyz", (1, 2, 3)):
            assert scene[f"{axis}axis"].title.text == f"MDS{number}"
        assert "task_id" in trace.hovertemplate and "room_trial_id" in trace.hovertemplate
        assert "PC" not in trace.hovertemplate

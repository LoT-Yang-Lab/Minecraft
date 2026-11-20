"""检查半径图中的全量点、真实代表任务与成员投影包络。"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from script.task_analysis import plot_fixed_center_radius as plots


@pytest.fixture
def radius_data(tmp_path):
    mds_dir = tmp_path / "mds"
    selection_dir = tmp_path / "selection"
    mds_dir.mkdir()
    (selection_dir / "r_2").mkdir(parents=True)
    coordinates = np.array([[0, 0], [2, 0], [2, 2], [0, 2],
                            [5, 5], [6, 6], [7, 7], [10, 3], [10, 3], [12, 4]], dtype=float)
    for number, kind in enumerate(plots.KINDS):
        np.savez(mds_dir / f"{kind}.npz", coordinates_2d=coordinates + number * 20)
        np.savez(selection_dir / "r_2" / f"{kind}.npz",
                 labels=np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 3]),
                 center_indices=np.array([1, 4, 7, 9]))
    return mds_dir, selection_dir, coordinates


def test_radius_plot_keeps_all_points_and_uses_actual_center_indices(radius_data, tmp_path):
    mds_dir, selection_dir, coordinates = radius_data
    fig = plots.plot_radius_centers(mds_dir, selection_dir, 2, tmp_path / "figures")
    for number, ax in enumerate(fig.axes):
        points = coordinates + number * 20
        np.testing.assert_array_equal(ax.collections[0].get_offsets(), points)
        np.testing.assert_array_equal(ax.collections[2].get_offsets(), points[[1, 4, 7, 9]])
        assert "中心数 4" in ax.get_title()
        np.testing.assert_allclose(ax.get_xlim(), [points[:, 0].min() - .6,
                                                 points[:, 0].max() + .6])
    assert (tmp_path / "figures/radius_2.png").is_file()
    plt.close(fig)


def test_radius_envelopes_follow_members_and_handle_line_and_repeated_points(radius_data):
    mds_dir, selection_dir, coordinates = radius_data
    fig = plots.plot_radius_centers(mds_dir, selection_dir, 2)
    for number, ax in enumerate(fig.axes):
        envelopes = ax.collections[1].get_segments()
        assert len(envelopes) == 2
        polygon, line = [points - number * 20 for points in envelopes]
        assert len(polygon) == 5
        np.testing.assert_array_equal(polygon[0], polygon[-1])
        assert {tuple(point) for point in polygon} == {tuple(point) for point in coordinates[:4]}
        np.testing.assert_array_equal(line, coordinates[[4, 6]])
    plt.close(fig)

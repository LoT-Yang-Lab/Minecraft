"""核对三维半径图的全任务、真实中心、滑条与退化组包络。"""

import numpy as np
import pytest

from script.task_analysis import plot_fixed_center_radius as plots


@pytest.fixture
def radius_3d_data(tmp_path):
    mds, selected = tmp_path / "mds", tmp_path / "selected"
    mds.mkdir()
    coordinates = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [4, 0, 0], [5, 0, 0], [5, 1, 0], [4, 1, 0],
        [8, 0, 0], [9, 0, 0], [10, 0, 0], [12, 0, 0],
        [14, 0, 0], [14, 0, 0],
    ], dtype=float)
    definitions = {
        1: (np.array([0] * 4 + [1] * 4 + [2] * 3 + [3] + [4] * 2),
            np.array([1, 4, 8, 11, 12])),
        4: (np.array([0] * 4 + [1] * 4 + [2] * 6), np.array([1, 4, 8])),
    }
    for index, kind in enumerate(plots.KINDS):
        np.savez(mds / f"{kind}.npz", coordinates_3d=coordinates + index * 20,
                 task_id=np.arange(101, 115) + index * 100,
                 room_trial_id=np.arange(14) + index * 10)
        for radius, (labels, centers) in definitions.items():
            folder = selected / f"r_{radius}"
            folder.mkdir(exist_ok=True, parents=True)
            np.savez(folder / f"{kind}.npz", labels=labels, center_indices=centers,
                     cluster_sizes=np.bincount(labels),
                     cluster_radius=np.full(len(centers), radius / 2))
    return mds, selected, coordinates, definitions


def test_3d_keeps_all_tasks_and_original_identity_and_center_mapping(radius_3d_data):
    mds, selected, coordinates, definitions = radius_3d_data
    fig = plots.plot_radius_centers_3d(mds, selected, radii=(1., 4.), initial_radius=4.)
    assert len(fig.data) == 3 + 2 * 3 * 2
    for index, kind in enumerate(plots.KINDS):
        background = fig.data[index]
        expected = coordinates + index * 20
        np.testing.assert_allclose(np.column_stack((background.x, background.y, background.z)), expected)
        np.testing.assert_array_equal(np.asarray(background.customdata)[:, 0],
                                      np.arange(101, 115) + index * 100)
        for radius, (labels, centers) in definitions.items():
            center = next(trace for trace in fig.data
                          if trace.meta["role"] == "centers" and trace.meta["kind"] == kind
                          and trace.meta["radius"] == radius)
            np.testing.assert_allclose(np.column_stack((center.x, center.y, center.z)), expected[centers])
            values = np.asarray(center.customdata)
            np.testing.assert_array_equal(values[:, 0], np.arange(101, 115)[centers] + index * 100)
            np.testing.assert_array_equal(values[:, 1], labels[centers])
            np.testing.assert_array_equal(values[:, 2], np.bincount(labels)[labels[centers]])
            np.testing.assert_allclose(values[:, 3], radius / 2)
            assert "task_id" in center.hovertemplate
            assert "r" in center.hovertemplate or "半径" in center.hovertemplate


def test_slider_changes_only_radius_layers_and_preserves_background_and_camera(radius_3d_data):
    mds, selected, _, _ = radius_3d_data
    fig = plots.plot_radius_centers_3d(mds, selected, radii=(1., 4.), initial_radius=4.)
    slider = fig.layout.sliders[0]
    assert slider.active == 1
    assert [float(step.label) for step in slider.steps] == [1, 4]
    for radius, step in zip((1, 4), slider.steps):
        visible = step.args[0]["visible"]
        assert len(visible) == len(fig.data)
        assert all(visible[:3])
        for shown, trace in zip(visible[3:], fig.data[3:]):
            assert bool(shown) == (trace.meta["radius"] == radius)
    assert fig.layout.uirevision
    for index in range(1, 4):
        scene = fig.layout["scene" if index == 1 else f"scene{index}"]
        assert scene.uirevision
        for axis, title in zip("xyz", ("MDS1", "MDS2", "MDS3")):
            assert scene[f"{axis}axis"].title.text == title
            assert len(scene[f"{axis}axis"].range) == 2


def test_3d_envelopes_use_members_and_never_link_different_groups(radius_3d_data):
    _, _, coordinates, definitions = radius_3d_data
    labels, _ = definitions[1]
    lines = plots._envelopes_3d(coordinates, labels)
    assert lines.ndim == 2 and lines.shape[1] == 3
    finite = np.isfinite(lines).all(axis=1)
    assert finite.any() and (~finite).any()
    assert all(any(np.allclose(point, member) for member in coordinates) for point in lines[finite])
    for left, right in zip(lines[:-1], lines[1:]):
        if np.isfinite(left).all() and np.isfinite(right).all():
            left_groups = set(labels[np.all(np.isclose(coordinates, left), axis=1)])
            right_groups = set(labels[np.all(np.isclose(coordinates, right), axis=1)])
            assert left_groups & right_groups
    for point in coordinates[[0, 1, 2, 3, 4, 5, 6, 7, 8, 10]]:
        assert any(np.allclose(point, vertex) for vertex in lines[finite])
    assert not any(np.allclose(coordinates[11], vertex) for vertex in lines[finite])


def test_singleton_and_coincident_groups_have_no_artificial_radius_or_edges():
    coordinates = np.array([[0., 0., 0.], [2., 2., 2.], [2., 2., 2.]])
    lines = plots._envelopes_3d(coordinates, np.array([0, 1, 1]))
    assert lines.shape == (0, 3)

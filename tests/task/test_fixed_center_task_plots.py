"""检查候选池密度归一化、类内权重与真实起点坐标。"""

import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from cognitivemap.task.grid import build_grid


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "plot_fixed_center_tasks", ROOT / "script/task_analysis/plot_fixed_center_tasks.py")
plots = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plots)


@pytest.fixture
def distribution_dir(tmp_path):
    pd.DataFrame([
        ("package", 2, 3, .75), ("package", 4, 1, .25),
        ("batch", 1, 10, .5), ("batch", 3, 10, .5),
        ("mixed", 3, 2, 1.),
    ], columns=["kind", "advantage", "count", "proportion"]).to_csv(
        tmp_path / "distribution.csv", index=False)
    return tmp_path


def test_density_has_nonnegative_support_and_unit_area_for_each_class(distribution_dir):
    fig = plots.plot_advantage_distribution(distribution_dir)
    ax = fig.axes[0]
    assert len(ax.lines) == 3
    for line in ax.lines:
        x, density = line.get_data()
        assert len(x) == 800 and x[0] == 0
        assert (density >= 0).all()
        assert np.trapz(density, x) == pytest.approx(1, abs=1e-6)
        np.testing.assert_array_equal(x, ax.lines[0].get_xdata())
    labels = [line.get_label() for line in ax.lines]
    assert labels == ["Package", "Batch", "Mixed"]
    assert len({line.get_linestyle() for line in ax.lines}) == 3
    plt.close(fig)


def test_density_uses_class_weights_and_minimal_presentation(distribution_dir):
    output = distribution_dir / "figures"
    fig = plots.plot_advantage_distribution(distribution_dir, output)
    ax = fig.axes[0]
    assert ax.get_ylim()[0] == 0
    assert ax.get_ylabel() == "概率密度"
    assert not ax.get_title() and not fig.texts and not ax.texts
    assert not any(line.get_visible() for line in ax.get_xgridlines() + ax.get_ygridlines())
    for line in ax.lines:
        assert line.get_drawstyle() == "default" and line.get_marker() == "None"
    assert (output / "advantage_distribution.png").stat().st_size > 0
    frame = pd.read_csv(distribution_dir / "distribution.csv")
    frame.loc[frame.kind.eq("package"), "count"] *= 100
    frame.to_csv(distribution_dir / "distribution.csv", index=False)
    scaled = plots.plot_advantage_distribution(distribution_dir)
    for original, updated in zip(ax.lines, scaled.axes[0].lines):
        np.testing.assert_allclose(original.get_ydata(), updated.get_ydata())
    plt.close(scaled)
    plt.close(fig)


def test_map_uses_layout_room_center_instead_of_image_center(tmp_path):
    layout = json.loads((ROOT / "data/maps/rooms_center_001/grid_layout.json").read_text())
    (tmp_path / "grid_layout.json").write_text(json.dumps(layout), encoding="utf-8")
    fig = plots.plot_fixed_center_map(tmp_path, tmp_path / "figures")
    ax = fig.axes[0]
    r, c = layout["rooms"][layout["player_room"]]
    assert [r, c] != [(layout["size"][0] - 1) / 2, (layout["size"][1] - 1) / 2]
    np.testing.assert_allclose(ax.collections[0].get_offsets(), [[c, r]])
    labels = {text.get_text() for text in ax.texts}
    assert labels == {*layout["rooms"], "P"}
    grid = build_grid(layout)
    expected = np.where(grid < 0, 0, np.where(grid == 0, 1, 2))
    np.testing.assert_array_equal(ax.images[0].get_array(), expected)
    assert (tmp_path / "figures/fixed_center_map.png").stat().st_size > 0
    plt.close(fig)

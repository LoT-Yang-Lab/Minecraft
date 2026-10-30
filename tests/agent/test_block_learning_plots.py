"""独立block轨迹的完整性、区间显示与图形导出。"""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from script import plot_block_learning as plotting


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def result_dir(tmp_path):
    schedules = {
        "p30_b30": [{"kind": "package", "count": 30}, {"kind": "batch", "count": 30}],
        "p30_b60": [{"kind": "package", "count": 30}, {"kind": "batch", "count": 60}],
        "p30_b30_f30": [{"kind": "package", "count": 30}, {"kind": "batch", "count": 30},
                         {"kind": "free", "count": 30}],
        "p30_b60_f90": [{"kind": "package", "count": 30}, {"kind": "batch", "count": 60},
                         {"kind": "free", "count": 90}],
    }
    settings = {"schedules": schedules, "n_blocks": 2, "validation_count": 600,
                "alpha": .1, "epsilon": .1, "initial_value": 0, "normalization_count": 300}
    history, summary = [], []
    for schedule, stages in schedules.items():
        total = sum(stage["count"] for stage in stages)
        for trial in range(total + 1):
            samples = []
            for block, sign in ((2, -1), (5, 1)):
                progress = trial / total
                probabilities = np.array([.25 + .1 * progress + sign * .08 * progress,
                                          .25 + .15 * progress - sign * .04 * progress,
                                          .5 - .25 * progress - sign * .04 * progress])
                samples.append(probabilities)
                history.append({"schedule": schedule, "block": block, "trial": trial,
                                **{f"{kind}_pi": value for kind, value in zip(plotting.KINDS, probabilities)}})
            means = np.mean(samples, axis=0)
            deviations = np.std(samples, axis=0, ddof=1)
            errors = deviations / np.sqrt(2)
            row = {"schedule": schedule, "trial": trial, "blocks": 2}
            # df=1时t_0.975；故意产生越过0/1的区间，检查只裁剪图形。
            for kind, mean, sd, se in zip(plotting.KINDS, means, deviations, errors):
                row.update({f"{kind}_pi_mean": mean, f"{kind}_pi_sd": sd, f"{kind}_pi_se": se,
                            f"{kind}_pi_ci_low": mean - 12.706204736432095 * se,
                            f"{kind}_pi_ci_high": mean + 12.706204736432095 * se})
            summary.append(row)
    (tmp_path / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    write_csv(tmp_path / "history.csv", history[::-1])
    write_csv(tmp_path / "summary.csv", summary[::-1])
    return tmp_path


def test_loading_preserves_raw_ci_and_actual_block_ids(result_dir):
    results = plotting.load_results(result_dir)
    assert results["blocks"] == (2, 5)
    assert results["trials"]["p30_b60_f90"].tolist() == list(range(181))
    assert any(row["package_pi_ci_low"] < 0 for row in results["summary"])
    assert any(row["package_pi_ci_high"] > 1 for row in results["summary"])
    means = [[row[f"{kind}_pi_mean"] for kind in plotting.KINDS] for row in results["summary"]]
    np.testing.assert_allclose(np.sum(means, axis=1), 1)


@pytest.mark.parametrize("problem, message", [
    ("duplicate", "完整覆盖"), ("missing", "完整覆盖"), ("probabilities", "和为1"),
    ("summary_mean", "均值与逐block记录不一致"), ("summary_count", "全部独立block"),
])
def test_loading_rejects_incomplete_or_inconsistent_results(result_dir, problem, message):
    path = result_dir / ("summary.csv" if problem.startswith("summary") else "history.csv")
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if problem == "duplicate":
        rows.append(dict(rows[0]))
    elif problem == "missing":
        rows.pop()
    elif problem == "probabilities":
        rows[0]["package_pi"] = "0.9"
    elif problem == "summary_mean":
        rows[0]["package_pi_mean"] = "0.9"
    else:
        rows[0]["blocks"] = "1"
    write_csv(path, rows)
    with pytest.raises(ValueError, match=message):
        plotting.load_results(result_dir)


def test_figures_use_true_trial_ranges_and_clip_only_display(result_dir):
    results = plotting.load_results(result_dir)
    raw_bounds = [(row["package_pi_ci_low"], row["package_pi_ci_high"]) for row in results["summary"]]
    main = plotting.plot_policy_progress(results)
    individual = plotting.plot_block_progress(results, "p30_b60_f90")
    try:
        assert len(main.axes) == 4 and len(individual.axes) == 3
        for ax, schedule in zip(main.axes, results["settings"]["schedules"]):
            assert ax.get_xlim() == (0, results["trials"][schedule][-1])
            assert ax.get_ylim() == (0, 1)
            curves = [line for line in ax.lines if line.get_label() in plotting.NAMES.values()]
            assert len(curves) == 3
            np.testing.assert_allclose(np.sum([line.get_ydata() for line in curves], axis=0), 1)
            assert len(ax.containers) == 3  # 三模式在阶段末各有一组误差线。
            for band in ax.collections:
                if hasattr(band, "get_paths") and band.__class__.__name__ == "FillBetweenPolyCollection":
                    vertices = np.concatenate([path.vertices for path in band.get_paths()])
                    assert vertices[:, 1].min() >= 0 and vertices[:, 1].max() <= 1
        for ax in individual.axes:
            trajectories = [line for line in ax.lines if len(line.get_xdata()) == 181]
            assert len(trajectories) == 3  # 两个block和均值。
        assert [(row["package_pi_ci_low"], row["package_pi_ci_high"])
                for row in results["summary"]] == raw_bounds
        assert any("以block为独立单位" in text.get_text() for text in main.texts)
    finally:
        plt.close(main)
        plt.close(individual)


def test_make_figures_exports_main_and_all_conditions(result_dir):
    destination = result_dir / "figures"
    figures = plotting.make_figures(result_dir, destination)
    try:
        assert set(figures) == {"policy_progress", *(f"block_{name}" for name in
                                                    json.loads((result_dir / "settings.json").read_text())["schedules"])}
        for stem in figures:
            for suffix in ("png", "svg"):
                assert (destination / f"{stem}.{suffix}").stat().st_size > 0
    finally:
        for figure in figures.values():
            plt.close(figure)


def test_learning_rate_comparison_shows_curves_intervals_and_exports(result_dir):
    results = plotting.load_results(result_dir)
    destination = result_dir / "rate_figures"
    by_alpha = {.01: results, .1: results}
    figures = plotting.plot_learning_rate_comparison(by_alpha, destination)
    try:
        assert list(figures) == list(results["settings"]["schedules"])
        for schedule, figure in figures.items():
            assert len(figure.axes) == 3
            assert [label.get_text() for label in figure.legends[0].get_texts()] == ["α=0.01", "α=0.1"]
            for ax, kind in zip(figure.axes, plotting.KINDS):
                curves = [line for line in ax.lines if line.get_label().startswith("α=")]
                assert len(curves) == len(by_alpha)
                assert len(ax.containers) == len(by_alpha)
                bands = [band for band in ax.collections
                         if band.__class__.__name__ == "FillBetweenPolyCollection"]
                assert len(bands) == len(by_alpha)
                for curve in curves:
                    np.testing.assert_array_equal(curve.get_xdata(), results["trials"][schedule])
                    np.testing.assert_allclose(curve.get_ydata(), plotting._summary_values(results, schedule, kind)[0])
                assert ax.get_xlim() == (0, results["trials"][schedule][-1])
                assert ax.get_ylim() == (0, 1)
            assert any("以block为独立单位" in text.get_text() for text in figure.texts)
            for suffix in ("png", "svg"):
                assert (destination / f"rates_{schedule}.{suffix}").stat().st_size > 0
    finally:
        for figure in figures.values():
            plt.close(figure)

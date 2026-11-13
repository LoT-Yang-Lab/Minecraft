"""历史单目标模型回归测试（legacy_agent）。"""

"""核验九维公平对照、固定训练基函数和逐反馈实际更新。"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from test_block_learning import small_source
from cognitivemap.legacy_agent import SCHEMAS
from cognitivemap.legacy_agent.features import RELATION_FEATURE_NAMES
from script import train_block_learning as training
from script import train_rbf_blocks as comparison


def test_basis_is_reproducible_and_width_uses_nearest_centers():
    features = np.random.default_rng(4).normal(size=(90, 9))
    centers, width = comparison.fit_basis(features)
    repeated, repeated_width = comparison.fit_basis(features)
    np.testing.assert_array_equal(centers, repeated)
    assert width == repeated_width
    distances = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
    np.fill_diagonal(distances, np.inf)
    assert width == pytest.approx(np.median(distances.min(axis=1)))


def test_comparison_uses_common_nine_features_and_real_single_updates(small_source, tmp_path, monkeypatch):
    runs = comparison.run_comparison(rates=(.01,), data_dir=small_source, output_dir=tmp_path)
    common = np.load(tmp_path / "common_inputs.npz")
    raw = common["normalization_features"]
    normalized = (raw - common["mean"]) / common["std"]
    assert normalized.shape == (24, 10)
    np.testing.assert_allclose(common["mean"][1:], raw[:, 1:].mean(axis=0))
    np.testing.assert_allclose(common["std"][1:], raw[:, 1:].std(axis=0))
    centers, width = comparison.fit_basis(normalized[:, 1:])
    np.testing.assert_array_equal(common["rbf_centers"], centers)
    assert common["rbf_width"] == width
    assert set(common["normalization_task_ids"]).isdisjoint(common["validation_task_ids"])
    summaries = {}
    for model, paths in runs.items():
        path = paths[.01]
        weights = np.load(path / "weights.npz")
        samples = pd.read_csv(path / "samples.csv")
        history = pd.read_csv(path / "history.csv")
        summary = pd.read_csv(path / "summary.csv")
        settings = json.loads((path / "settings.json").read_text())
        models = joblib.load(path / "models.joblib")
        assert settings["normalization_count"] == 24
        assert settings["feature_set"] == "relations9"
        assert len(samples) == 138 and len(history) == 146
        assert len(weights["feature_names"]) == (10 if model == "linear9" else 18)
        summaries[model] = samples
        for (schedule, block), part in samples.groupby(["schedule", "block"]):
            meta = models[schedule][block]["meta"]
            trace = weights[schedule][list(weights["block_ids"]).index(block)]
            start = np.zeros_like(trace[0])
            start[:, 0] = 30
            np.testing.assert_array_equal(trace[0], start)
            for row in part.to_dict("records"):
                trial = row["trial"]
                feature = np.asarray([row[name] for name in RELATION_FEATURE_NAMES])
                expanded = meta.encode_features(feature)
                expected = trace[trial - 1].copy()
                index = SCHEMAS.index(row["schema"])
                error = row["reward"] - expected[index] @ expanded
                expected[index] += .01 * error * expanded
                np.testing.assert_allclose(trace[trial], expected, atol=1e-12)
                assert row["error"] == pytest.approx(error)
                assert row["reward"] == pytest.approx(100 - .5 * row["steps"] - row["cognitive_penalty"])
            for trial in range(len(trace)):
                meta.weights[:] = trace[trial]
                meta.counts[:] = 0
                if trial:
                    for schema in part.iloc[:trial].schema:
                        meta.counts[SCHEMAS.index(schema)] += 1
                actual = training.evaluate(meta, common["validation_standardized_features"],
                                           {"labels": common["validation_labels"],
                                            "returns": common["validation_returns"]},
                                           schedule, block, 0, trial)
                recorded = history[(history.schedule == schedule) & (history.block == block)
                                   & (history.trial == trial)].iloc[0]
                for metric in training.METRICS:
                    assert recorded[metric] == pytest.approx(actual[metric], abs=1e-12)
        expected_summary = training.summarize_history(history)
        pd.testing.assert_frame_equal(summary, expected_summary, check_exact=False, atol=1e-12)
    first = summaries["linear9"].query("trial <= 6")
    second = summaries["rbf9"].query("trial <= 6")
    pd.testing.assert_frame_equal(first[["schema", "reward", "events", "task_id"]],
                                  second[["schema", "reward", "events", "task_id"]])
    # 完整运行可以复用；缓存匹配时不能再触发训练。
    monkeypatch.setattr(training, "run_training", lambda *args, **kwargs: pytest.fail("重复训练"))
    assert comparison.run_comparison(rates=(.01,), data_dir=small_source, output_dir=tmp_path) == runs
    settings = json.loads((runs["rbf9"][.01] / "settings.json").read_text())
    assert not comparison.cached_run(runs["rbf9"][.01], small_source, .02, .5, 30., 0,
                                     centers, width, settings["input_sha256"])

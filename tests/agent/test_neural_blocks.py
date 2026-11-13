"""历史单目标模型回归测试（legacy_agent）。"""

"""核验分析4九维输入、真实SGD反馈、初始化随机流与完整保存。"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from test_block_learning import small_source
from cognitivemap.legacy_agent import SCHEMAS
from cognitivemap.legacy_agent.features import RELATION_FEATURE_NAMES
from script import train_block_learning as training
from script import train_neural_blocks as comparison


def manual_network(weights, features):
    hidden = np.tanh(np.einsum("...j,chj->...ch", features[..., 1:],
                               weights[:, :36].reshape(3, 4, 9)) + weights[:, 36:40])
    return (hidden * weights[:, 40:44]).sum(axis=-1) + weights[:, 44]


def test_neural_initialization_does_not_consume_policy_rng_and_is_reproducible():
    meta = comparison.make_meta(seed=4, block=2)
    linear = training.make_meta(seed=4, block=2, feature_set="relations9")
    assert meta.rng.bit_generator.state == linear.rng.bit_generator.state
    np.testing.assert_array_equal(meta.weights, comparison.make_meta(seed=4, block=2).weights)
    assert not np.array_equal(meta.weights, comparison.make_meta(seed=4, block=3).weights)
    x = np.column_stack([np.ones(5), np.random.default_rng(5).normal(size=(5, 9))])
    np.testing.assert_array_equal(meta.get_values(x), np.full((5, 3), 30.))


def test_neural_comparison_saves_reconstructable_updates_and_common_experience(small_source, tmp_path, monkeypatch):
    runs = comparison.run_comparison(rates=(.01,), data_dir=small_source, output_dir=tmp_path)
    common = np.load(tmp_path / "common_inputs.npz")
    assert "rbf_centers" not in common
    assert common["normalization_features"].shape == (24, 10)
    normalized = (common["normalization_features"] - common["mean"]) / common["std"]
    np.testing.assert_array_equal(common["normalization_standardized_features"], normalized)
    assert set(common["normalization_task_ids"]).isdisjoint(common["validation_task_ids"])
    path = runs["neural9"][.01]
    weights = np.load(path / "weights.npz")
    samples = pd.read_csv(path / "samples.csv")
    history = pd.read_csv(path / "history.csv")
    summary = pd.read_csv(path / "summary.csv")
    settings = json.loads((path / "settings.json").read_text())
    models = joblib.load(path / "models.joblib")
    assert len(samples) == 138 and len(history) == 146
    assert settings["value_model"] == "neural" and settings["hidden_size"] == 4
    assert settings["parameter_count"] == 135 and len(settings["features"]) == 10
    assert settings["normalization_count"] == 24
    assert list(weights["feature_names"]) == list(RELATION_FEATURE_NAMES)
    assert len(weights["parameter_names"]) == 45
    for (schedule, block), part in samples.groupby(["schedule", "block"]):
        meta = models[schedule][block]["meta"]
        trace = weights[schedule][list(weights["block_ids"]).index(block)]
        np.testing.assert_array_equal(trace[0], comparison.make_meta(block=block).weights)
        np.testing.assert_array_equal(meta.weights, trace[-1])
        np.testing.assert_allclose(meta.get_values(common["validation_standardized_features"]),
                                   manual_network(trace[-1], common["validation_standardized_features"]))
        for row in part.to_dict("records"):
            trial = row["trial"]
            x = np.asarray([row[name] for name in RELATION_FEATURE_NAMES])
            expected = trace[trial - 1].copy()
            i = SCHEMAS.index(row["schema"])
            hidden = np.tanh(expected[i, :36].reshape(4, 9) @ x[1:] + expected[i, 36:40])
            error = row["reward"] - (expected[i, 40:44] @ hidden + expected[i, 44])
            back = expected[i, 40:44] * (1 - hidden ** 2)
            gradient = np.r_[np.outer(back, x[1:]).ravel(), back, hidden, 1.]
            expected[i] += .01 * error * gradient
            np.testing.assert_allclose(trace[trial], expected, atol=1e-12)
            np.testing.assert_array_equal(np.delete(trace[trial], i, axis=0),
                                          np.delete(trace[trial - 1], i, axis=0))
            assert row["error"] == pytest.approx(error)
            assert row["reward"] == pytest.approx(100 - .5 * row["steps"] - row["cognitive_penalty"])
        for trial in range(len(trace)):
            vals = manual_network(trace[trial], common["validation_standardized_features"])
            best = np.isclose(vals, vals.max(axis=1, keepdims=True), rtol=0, atol=1e-10)
            probs = best / best.sum(axis=1, keepdims=True)
            recorded = history[(history.schedule == schedule) & (history.block == block)
                               & (history.trial == trial)].iloc[0]
            assert recorded.update_count == trial
            for i, kind in enumerate(training.KINDS):
                assert recorded[f"{kind}_pi"] == pytest.approx(probs[:, i].mean(), abs=1e-12)
        assert not np.array_equal(trace[-1, :, :40], trace[0, :, :40])
    pd.testing.assert_frame_equal(summary, training.summarize_history(history),
                                  check_exact=False, atol=1e-12)
    # 网络初始化不改变每block最初6局的强制策略与导航实际反馈。
    linear = pd.read_csv(runs["linear9"][.01] / "samples.csv")
    pd.testing.assert_frame_equal(linear.query("trial <= 6")[["schema", "reward", "events", "task_id"]],
                                  samples.query("trial <= 6")[["schema", "reward", "events", "task_id"]])
    info = json.loads((path / "summary.json").read_text())
    assert info["prefix_weights_identical"]
    for check in info["prefix_checks"]:
        for block, count in enumerate(check["common_trials_per_block"]):
            np.testing.assert_array_equal(weights[check["first"]][block, :count + 1],
                                          weights[check["second"]][block, :count + 1])
    monkeypatch.setattr(comparison, "train_neural", lambda *args, **kwargs: pytest.fail("重复训练NN"))
    monkeypatch.setattr(training, "run_training", lambda *args, **kwargs: pytest.fail("重复训练线性"))
    assert comparison.run_comparison(rates=(.01,), data_dir=small_source, output_dir=tmp_path) == runs
    assert not comparison.cached_run(path, small_source, .02, .5, 30., 0, "neural9", settings["input_sha256"])

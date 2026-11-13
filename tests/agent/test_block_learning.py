"""历史单目标模型回归测试（legacy_agent）。"""

"""核验block真实反馈、独立初始化、只读验证和跨block置信区间。"""

import copy
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from cognitivemap.legacy_agent import HRLAgent, SCHEMAS
from script import train_block_learning as training

ROOT = Path(__file__).resolve().parents[2]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture(scope="module")
def small_source(tmp_path_factory):
    """缩短真实冻结任务前缀，保留两个block和三类坐标及真实SR导航。"""
    source = training.DEFAULT_DATA
    work = tmp_path_factory.mktemp("block_learning")
    rows = training._read_csv(source / "master.csv")
    first = [row for row in rows if int(row["block"]) == 1 and int(row["kind_index"]) <=
             {"package": 6, "batch": 9, "free": 9}[row["class"]]]
    master = [{**row, "block": block} for block in (1, 2) for row in first]
    validation = training._read_csv(source / "validation.csv")
    validation = [row for kind in training.KINDS for row in
                  [row for row in validation if row["class"] == kind][:2]]
    schedules = {
        "p30_b30": {"package": 6, "batch": 6},
        "p30_b60": {"package": 6, "batch": 9},
        "p30_b30_f30": {"package": 6, "batch": 6, "free": 6},
        "p30_b60_f90": {"package": 6, "batch": 9, "free": 9},
    }
    blocks = []
    for block in (1, 2):
        for name, phases in schedules.items():
            trial = 0
            for kind, count in phases.items():
                tasks = [row for row in master if row["block"] == block and row["class"] == kind][:count]
                for phase_trial, row in enumerate(tasks, 1):
                    trial += 1
                    blocks.append({"block": block, "schedule": name, "trial": trial, "phase": kind,
                                   "phase_trial": phase_trial, **{key: row[key] for key in
                                   ("task_id", "layout_id", "class", "relative_gain")}})
    write_csv(work / "master.csv", master)
    write_csv(work / "blocks.csv", blocks)
    write_csv(work / "validation.csv", validation)
    (work / "grid_layout.json").write_bytes((source / "grid_layout.json").read_bytes())
    metadata = json.loads((source / "summary.json").read_text())
    metadata.pop("output_sha256")
    metadata.update({"n_blocks": 2, "schedule_row_count": len(blocks), "validation_task_count": len(validation),
                     "schedules": {name: {"phase_counts": phases} for name, phases in schedules.items()}})
    (work / "summary.json").write_text(json.dumps(metadata), encoding="utf-8")
    return work


@pytest.fixture(scope="module")
def inputs(small_source):
    return training.build_inputs(small_source)


def test_initial_ties_and_evaluation_leave_rng_and_weights_unchanged():
    meta = training.make_meta(seed=7, block=3)
    features = np.asarray([[1, -1, 0, 1], [1, 0, 1, -1], [1, 2, 3, 4]])
    validation = {"labels": np.arange(3), "returns": 6 * np.eye(3)}
    state, weights, counts = copy.deepcopy(meta.rng.bit_generator.state), meta.weights.copy(), meta.counts.copy()
    row = training.evaluate(meta, features, validation, "s", 3, 7, 0)
    assert row["accuracy"] == pytest.approx(1 / 3)
    assert row["regret"] == pytest.approx(4)
    assert row["update_count"] == 0
    assert all(row[f"{kind}_pi"] == pytest.approx(1 / 3) for kind in training.KINDS)
    assert all(row[f"{kind}_hit"] == pytest.approx(1 / 3) for kind in training.KINDS)
    assert meta.rng.bit_generator.state == state
    np.testing.assert_array_equal(meta.weights, weights)
    np.testing.assert_array_equal(meta.counts, counts)
    meta.weights[:, 0] = [30, 30 + 5e-11, 30 - 2e-10]
    tied = training.evaluate(meta, features, validation, "s", 3, 7, 0)
    assert [tied[f"{kind}_pi"] for kind in training.KINDS] == [.5, .5, 0]


def test_t_intervals_use_independent_blocks_sample_sd_and_are_not_clipped():
    frame = pd.DataFrame({"schedule": ["s"] * 3, "trial": [0] * 3, "block": [4, 7, 9],
                          "package_pi": [0., 0., 1.]})
    row = training.summarize_history(frame).iloc[0]
    se = np.std([0, 0, 1], ddof=1) / np.sqrt(3)
    margin = t.ppf(.975, 2) * se
    assert row["blocks"] == 3
    assert row["package_pi_mean"] == pytest.approx(1 / 3)
    assert row["package_pi_sd"] == pytest.approx(np.sqrt(1 / 3))
    assert row["package_pi_se"] == pytest.approx(se)
    assert row["package_pi_ci_low"] == pytest.approx(1 / 3 - margin)
    assert row["package_pi_ci_high"] == pytest.approx(1 / 3 + margin)
    assert row["package_pi_ci_low"] < 0 < 1 < row["package_pi_ci_high"]
    with pytest.raises(ValueError, match="重复"):
        training.summarize_history(pd.concat([frame, frame.iloc[:1]]))


def test_normalization_uses_deduplicated_master_coordinates(inputs):
    _, _, _, _, _, _, arrays, _, _ = inputs
    ids = arrays["master_task_ids"]
    _, first_indices = np.unique(ids, return_index=True)
    unique = arrays["master_features"][np.sort(first_indices)]
    assert len(arrays["normalization_task_ids"]) == len(unique) == 24
    assert len(ids) == 48
    np.testing.assert_allclose(arrays["mean"][1:], unique[:, 1:].mean(axis=0))
    np.testing.assert_allclose(arrays["std"][1:], unique[:, 1:].std(axis=0))
    assert arrays["mean"][0] == 0 and arrays["std"][0] == 1
    np.testing.assert_array_equal(arrays["validation_standardized_features"][:, 0], 1)


def test_single_real_episode_updates_only_actual_schema_and_matches_uncompressed_navigation(inputs):
    env, sr, datasets, validation, _, _, arrays, source, _ = inputs
    original = datasets[1, "p30_b30"]
    task = copy.deepcopy(original["tasks"][0])
    # 篡改离线收益列不应影响实际反馈；训练不得把这些列当真实经历。
    task["row"].update({f"greedy_reward_{kind}": "-99999" for kind in training.KINDS})
    features = original["features"][:1]
    dataset = {"tasks": [task], "features": features}
    _, samples, weights, meta = training.train_condition(
        env, sr, training.build_navigation_routes(sr), dataset, validation,
        arrays["validation_standardized_features"], "single", 1, 19, cognitive_cost=source["cognitive_cost"])
    sample = samples[0]
    chosen = SCHEMAS.index(sample["schema"])
    expected = weights[0].copy()
    expected[chosen] += .01 * (sample["reward"] - 30) * features[0]
    np.testing.assert_allclose(weights[1], expected)
    np.testing.assert_array_equal(meta.counts, np.eye(3, dtype=int)[chosen])
    assert sample["schema"] == SCHEMAS[int(np.random.default_rng([19, 1, 8]).permutation(3)[0])]
    assert sample["reward"] != -99999
    assert sample["error"] == pytest.approx(sample["reward"] - 30)
    assert sample["reward"] == pytest.approx(100 - env.step_cost * sample["steps"] - sample["cognitive_penalty"])
    # 逐动作执行同一SR随机流，核对快速路径没有用期望步数替代实际移动。
    navigator = copy.copy(sr)
    navigator.rng = np.random.default_rng([19, 1, 2])
    agent = HRLAgent(training.make_meta(seed=19), navigator, cognitive_cost=source["cognitive_cost"])
    env.start_pos, env.targets = task["start_pos"], task["targets"]
    obs, _ = env.reset()
    agent.reset(env, schema=sample["schema"])
    events = []
    while True:
        action = agent.get_action(obs)
        obs, reward, done, _, info = env.step(action)
        record = agent.update(reward, obs, done, learn=False)
        if info.get("event"):
            events.append(info["event"])
        if done:
            break
    assert record["steps"] == sample["steps"]
    assert record["reward"] == pytest.approx(sample["reward"], abs=1e-10)
    assert " ".join(events) == sample["events"]


def test_small_training_resets_conditions_preserves_prefixes_and_saves_all_trials(small_source, tmp_path):
    result = training.run_training(small_source, tmp_path, seed=3)
    weights = np.load(tmp_path / "weights.npz")
    history = pd.read_csv(tmp_path / "history.csv")
    samples = pd.read_csv(tmp_path / "samples.csv")
    summary = pd.read_csv(tmp_path / "summary.csv")
    settings = json.loads((tmp_path / "settings.json").read_text())
    assert result["sample_rows"] == len(samples) == 138
    assert result["history_rows"] == len(history) == 146
    assert result["prefix_weights_identical"]
    assert settings["normalization_count"] == 24
    assert summary.blocks.eq(2).all()
    for name, total in result["schedule_trials"].items():
        assert weights[name].shape == (2, total + 1, 3, 4)
        expected = np.zeros((2, 3, 4))
        expected[:, :, 0] = 30
        np.testing.assert_array_equal(weights[name][:, 0], expected)
        for _, part in history[history.schedule == name].groupby("block"):
            np.testing.assert_array_equal(part.trial, np.arange(total + 1))
            np.testing.assert_array_equal(part.update_count, part.trial)
            np.testing.assert_array_equal(part[[f"{kind}_count" for kind in training.KINDS]].sum(axis=1), part.trial)
        assert set(summary[summary.schedule == name].trial) == set(range(total + 1))
    np.testing.assert_array_equal(weights["p30_b30"], weights["p30_b60"][:, :13])
    np.testing.assert_array_equal(weights["p30_b30"], weights["p30_b30_f30"][:, :13])
    np.testing.assert_array_equal(weights["p30_b60"], weights["p30_b60_f90"][:, :16])
    assert not np.array_equal(weights["p30_b30"][0, -1], weights["p30_b30"][1, -1])
    np.testing.assert_allclose(history[[f"{kind}_pi" for kind in training.KINDS]].sum(axis=1), 1)
    for (_, _, _), phase in samples.groupby(["schedule", "block", "phase"]):
        guide = phase[phase.phase_trial <= 6]
        assert guide.forced.all()
        assert guide.schema.value_counts().to_dict() == dict.fromkeys(SCHEMAS, 2)
        assert not phase[phase.phase_trial > 6].forced.any()
    # 每条权重变化必须能从已保存的真实单反馈重建，未选模式不能更新。
    for (schedule, block), part in samples.groupby(["schedule", "block"]):
        trace = weights[schedule][list(weights["block_ids"]).index(block)]
        for row in part.to_dict("records"):
            trial = row["trial"]
            expected = trace[trial - 1].copy()
            feature = np.asarray([row[name] for name in training.FEATURES])
            index = SCHEMAS.index(row["schema"])
            expected[index] += .01 * (row["reward"] - trace[trial - 1, index] @ feature) * feature
            np.testing.assert_allclose(trace[trial], expected, atol=1e-12)

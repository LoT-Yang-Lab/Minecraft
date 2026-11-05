import copy
import json

import numpy as np
import pandas as pd
import pytest

from cognitivemap.agent import HRLAgent, MetaController, SRController
from cognitivemap.task.optimal import sequence_type
from script.compare_agent_learning import AGENTS, FEATURES, KINDS, evaluate, run_analysis, split_tasks


def test_splits_isolate_shared_layouts_and_hold_out_all_eight_conditions():
    data = split_tasks()
    sets = {name: set(data[name].layout_id) for name in ("train", "calibration", "test")}
    assert not (sets["train"] & sets["calibration"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["calibration"] & sets["test"])
    assert data["test"].groupby("source_class").size().to_dict() == dict.fromkeys(KINDS, 200)
    assert data["conditions"].groupby("condition").size().to_list() == [50] * 8
    assert not (set(data["conditions"].layout_id) & (sets["train"] | sets["calibration"]))
    assert data["test"].task_id.is_unique
    assert data["layout_split"].layout_id.is_unique
    for kind, frame in data["pools"].groupby("source_class"):
        assert len(frame) == 1200
        assert (frame[f"delta_{kind}"] >= 2).all()


def test_training_seed_does_not_change_frozen_dataset_assignments():
    first = split_tasks(seed=0, test_per_class=3, condition_per_group=2)
    second = split_tasks(seed=1, test_per_class=3, condition_per_group=2)
    for name in ("layout_split", "train", "calibration", "pools"):
        pd.testing.assert_frame_equal(first[name], second[name])
    assert set(first["test"].layout_id).isdisjoint(first["train"].layout_id)
    assert set(second["test"].layout_id).isdisjoint(second["train"].layout_id)


def test_fixed_evaluation_classifies_real_sequences_instead_of_using_program_names():
    meta = MetaController(value_model="tabular", feature_set="room3", selection_policy="softmax")
    agent = HRLAgent(meta, SRController())
    x = np.array([[1., 1., 1.], [2., 2., 2.], [3., 3., 3.]])
    moves = np.arange(9).reshape(3, 3) + 100
    # Free实际产生Package-like，Batch实际产生Batch-like。
    patterns = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]])
    for row in x:
        meta.q_table[tuple(row)] = np.array([-1000., -1000., 1000.])
    state = copy.deepcopy(meta.rng.bit_generator.state)
    table = copy.deepcopy(meta.q_table)
    rows = evaluate(agent, x, moves, patterns, np.array([.1, .5, .9]), np.array(KINDS), {(1., 1., 1.)})
    assert rows[0]["program_free"] == 1
    assert rows[0]["behavior_package"] == 1
    assert rows[0]["behavior_mixed"] == 0
    assert rows[0]["movement_steps"] == moves[:, 2].mean()
    assert rows[0]["seen_tuple_fraction"] == 1 / 3
    assert meta.rng.bit_generator.state == state
    assert not meta.counts.any()
    for key in table:
        np.testing.assert_array_equal(meta.q_table[key], table[key])


@pytest.fixture(scope="module")
def tiny_analysis(tmp_path_factory):
    directory = tmp_path_factory.mktemp("agent_learning")
    schedules = {"short": [{"kind": "package", "count": 2}, {"kind": "batch", "count": 2}],
                 "long": [{"kind": "package", "count": 2}, {"kind": "batch", "count": 2},
                          {"kind": "mixed", "count": 2}]}
    summary = run_analysis(directory, repeats=2, test_per_class=3, condition_per_group=2, schedules=schedules)
    return directory, schedules, summary


def test_actual_trials_update_once_and_shared_prefix_is_identical(tiny_analysis):
    directory, schedules, summary = tiny_analysis
    log = pd.read_csv(directory / "training.csv")
    data = np.load(directory / "model_states.npz")
    tasks = pd.read_csv(directory / "train_tasks.csv").set_index("task_id")
    assert summary["training_episodes"] == 2 * 3 * (4 + 6)
    for (schedule, repeat, agent), frame in log.groupby(["schedule", "repeat", "agent"]):
        frame = frame.sort_values("trial")
        assert len(frame) == sum(stage["count"] for stage in schedules[schedule])
        assert (frame.reward == -frame.movement_steps).all()
        assert (frame.steps == frame.movement_steps + 6).all()
        for row in frame.itertuples():
            kind = sequence_type(row.events.split())
            assert row.pattern == ("mixed" if kind == "free" else kind)
        if agent == "free_only":
            assert set(frame.schema) == {"Free"} and frame.error.isna().all()
            continue
        counts = data[f"{schedule}_{agent}_counts"][repeat]
        np.testing.assert_array_equal(counts.sum(axis=1), np.arange(len(frame) + 1))
        q = data[f"{schedule}_{agent}_values"][repeat]
        np.testing.assert_array_equal(q[0], 0)
        assert np.isfinite(q).all()
        for row in frame.itertuples():
            index = ("Package-all", "Batch", "Free").index(row.schema)
            x = tasks.loc[row.task_id, list(FEATURES)].to_numpy(dtype=float)
            if agent == "linear":
                w = data[f"{schedule}_{agent}_weights"][repeat]
                before = w[row.trial - 1].copy()
                error = row.reward - before[index] @ x
                before[index] += summary["parameters"]["alpha_linear"] * error * x
                np.testing.assert_allclose(w[row.trial], before, atol=1e-12)
            else:
                before = q[row.trial - 1].copy()
                where = np.flatnonzero(np.all(data["feature_tuples"] == np.round(x, 12), axis=1))[0]
                error = row.reward - before[where, index]
                before[where, index] += summary["parameters"]["alpha_tabular"] * error
                np.testing.assert_allclose(q[row.trial], before, atol=1e-12)
    for repeat in (0, 1):
        for agent in AGENTS:
            short = log.loc[(log.schedule == "short") & (log.repeat == repeat) & (log.agent == agent)]
            long = log.loc[(log.schedule == "long") & (log.repeat == repeat) & (log.agent == agent)].iloc[:4]
            pd.testing.assert_frame_equal(short.drop(columns="schedule").reset_index(drop=True),
                                          long.drop(columns="schedule").reset_index(drop=True))


def test_test_history_probabilities_and_free_baseline_are_fixed(tiny_analysis):
    directory, _, summary = tiny_analysis
    history = pd.read_csv(directory / "history.csv")
    for prefix, names in (("program", ("package", "batch", "free")),
                          ("behavior", KINDS)):
        p = history[[f"{prefix}_{name}" for name in names]].to_numpy()
        np.testing.assert_allclose(p.sum(axis=1), 1)
        assert (p >= 0).all() and (p <= 1 + 1e-12).all()
    free = history.loc[history.agent == "free_only"]
    assert (free.program_free == 1).all()
    for _, frame in free.groupby(["schedule", "repeat", "group"]):
        assert frame[["behavior_package", "behavior_batch", "behavior_mixed", "movement_steps"]].nunique().max() == 1
    cache = pd.read_csv(directory / "test_rollouts.csv")
    assert len(cache) == summary["test_cached_episodes"] == 2 * 9 * 3
    assert not cache.duplicated(["repeat", "task_id", "schema"]).any()
    assert (cache.reward == -cache.movement_steps).all()
    for row in cache.itertuples():
        kind = sequence_type(row.events.split())
        assert row.pattern == ("mixed" if kind == "free" else kind)


def test_cached_results_reuse_only_matching_configuration(tiny_analysis):
    directory, schedules, summary = tiny_analysis
    result = run_analysis(directory, repeats=2, test_per_class=3, condition_per_group=2, schedules=schedules)
    assert result == summary
    settings = json.loads((directory / "settings.json").read_text())
    assert settings["parameters"]["alpha_linear"] * settings["feature_squared_norm_mean"] == pytest.approx(.1)
    with pytest.raises(ValueError, match="配置或输入已变化"):
        run_analysis(directory, repeats=3, test_per_class=3, condition_per_group=2, schedules=schedules)

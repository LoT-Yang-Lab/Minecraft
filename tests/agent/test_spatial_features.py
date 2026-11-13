"""历史单目标模型回归测试（legacy_agent）。"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cognitivemap.legacy_agent import (
    HRLAgent, MetaController, SCHEMAS, SCHEMA_UNITS, SRController,
    build_schema_features,
)


@pytest.mark.parametrize("progress,expected", [
    ((0, 0, 0), [1, 4 / 9, 2 / 3, 8 / 9]),
    ((1, 0, 0), [1, 0, 2 / 3, 5 / 6]),
    ((2, 0, 0), [1, 0, 1, 5 / 6]),
    ((1, 0, 2), [1, 0, 2 / 3, 1]),
    ((2, 2, 2), [1, 0, 0, 0]),
])
def test_spatial_features_use_grid_distances_without_cost(small_env, progress, expected):
    env = small_env
    features = build_schema_features(env.distances, env.targets, progress, 0.02,
                                     feature_set="spatial3")
    legacy = build_schema_features(env.distances, env.targets, progress, 0.02)
    assert features.dtype == np.float64 and features.shape == (4,)
    np.testing.assert_allclose(features, expected)
    np.testing.assert_array_equal(features, legacy[:4])
    np.testing.assert_array_equal(
        features, build_schema_features(env.distances, env.targets, progress, 1,
                                         feature_set="spatial3"),
    )
    assert legacy.shape == (5,) and legacy[-1] == 0.02


def test_spatial_meta_updates_from_each_actual_return():
    meta = MetaController(feature_set="spatial3", alpha=0.2)
    assert meta.feature_names == ("bias", "CA", "CB", "CP")
    assert meta.weights.shape == (3, 4)
    x = np.array([[1, .2, .8, .6], [1, .7, .4, .1], [1, .3, .4, .5],
                  [1, .5, .3, .7], [1, .8, .6, .2], [1, .4, .1, .9]])
    y = np.array([86., 93., 90., 87., 94., 91.])
    rows = np.array([0, 1, 0, 2, 1, 0])
    expected = np.zeros((3, 4))
    for end, (row, features, reward) in enumerate(zip(rows, x, y), 1):
        error = reward - expected[row] @ features
        expected[row] += meta.alpha * error * features
        assert meta.update(SCHEMAS[row], features, reward) == pytest.approx(error)
        np.testing.assert_allclose(meta.weights, expected)
        np.testing.assert_array_equal(meta.counts, np.bincount(rows[:end], minlength=3))


@pytest.mark.parametrize("schema", SCHEMAS)
def test_spatial_agent_executes_and_learns_real_episode(small_env, schema):
    env = small_env
    meta = MetaController(feature_set="spatial3", selection_policy="argmax",
                          rng=np.random.default_rng(0))
    index = meta.schemas.index(schema)
    meta.weights[index, 0] = 10
    agent = HRLAgent(meta, SRController(rng=np.random.default_rng(1)), cognitive_cost=0.02)
    obs, _ = env.reset()
    agent.reset(env)
    for _ in range(100):
        action = agent.get_action(obs)
        obs, reward, done, _, _ = env.step(action)
        record = agent.update(reward, obs, done)
        if done:
            break
    assert done and tuple(obs["progress"]) == (2, 2, 2)
    assert record["schema"] == schema and agent.features.shape == (4,)
    expected_reward = env.completion_bonus - env.step_cost * env.step_count - 0.02 * SCHEMA_UNITS[schema]
    assert record["reward"] == pytest.approx(expected_reward)
    assert meta.counts[index] == meta.counts.sum() == 1
    features = agent.features.copy()
    expected = np.array([10., 0, 0, 0])
    expected += meta.alpha * (expected_reward - expected @ features) * features
    np.testing.assert_allclose(meta.weights[index], expected, atol=1e-9)
    assert meta.get_values(features).shape == (3,)
    assert meta.get_values(np.vstack((features, features))).shape == (2, 3)


ROOT = Path(__file__).resolve().parents[2]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "script" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_relations9_matches_classification_order_and_omits_fixed_cost():
    comparison = load_script("compare_task_classifiers")
    cells = np.column_stack((np.zeros(11, dtype=int), np.arange(11)))
    distances = np.abs(np.arange(11)[:, None] - np.arange(11)[None, :])
    env = SimpleNamespace(cells=cells, distances=distances)
    positions = {"player": 0, "A1": 1, "A2": 4, "A3": 8, "B1": 2, "B2": 5, "B3": 10}
    row = {f"{name}_{axis}": value for name, pos in positions.items()
           for axis, value in zip(("row", "col"), cells[pos])}
    targets = {name: pos for name, pos in positions.items() if name != "player"}
    classifier_features, columns = comparison.build_features([row], env)
    features = build_schema_features(distances, targets, (0, 0, 0), 0.02,
                                     feature_set="relations9")
    expected_names = ["A1_B1", "A2_B2", "A3_B3", "A1_A2", "A1_A3", "A2_A3",
                      "B1_B2", "B1_B3", "B2_B3"]
    assert columns["relations9"] == expected_names
    assert features.shape == (10,) and features[0] == 1
    np.testing.assert_allclose(features[1:], np.array([9, 9, 8, 7, 3, 6, 7, 2, 5]) / 9)
    np.testing.assert_array_equal(features[1:], classifier_features["relations9"][0])
    np.testing.assert_array_equal(
        features, build_schema_features(distances, targets, (0, 0, 0), 0.8, feature_set="relations9"),
    )
    legacy = build_schema_features(distances, targets, (0, 0, 0), 0.02)
    np.testing.assert_allclose(legacy, [1, features[4:7].mean(), features[7:10].mean(),
                                        features[1:4].mean(), 0.02])

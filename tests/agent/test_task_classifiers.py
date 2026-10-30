import csv
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def comparison():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "script"))
    return importlib.import_module("compare_task_classifiers")


@pytest.fixture
def feature_inputs():
    # 不对称位置使配对身份、起点距离和两两距离不能互换。
    cells = np.column_stack((np.zeros(11, dtype=int), np.arange(11)))
    distances = np.abs(np.arange(11)[:, None] - np.arange(11)[None, :])
    env = SimpleNamespace(cells=cells, distances=distances)
    frame = []
    for positions in (
        {"player": 0, "A1": 1, "A2": 4, "A3": 8, "B1": 2, "B2": 5, "B3": 10},
        {"player": 9, "A1": 1, "A2": 4, "A3": 8, "B1": 5, "B2": 2, "B3": 10},
    ):
        row = {}
        for name, pos in positions.items():
            row[f"{name}_row"], row[f"{name}_col"] = 0, pos
        frame.append(row)
    return frame, env


def test_feature_groups_preserve_individual_relations_and_aggregate_means(comparison, feature_inputs):
    frame, env = feature_inputs
    features, names = comparison.build_features(frame, env)
    sizes = {
        "aggregate3": 3,
        "relations9": 9,
        "aggregate3_player6": 9,
        "relations9_player6": 15,
        "full21": 21,
    }
    assert set(features) == set(names) == set(sizes)
    for key, size in sizes.items():
        assert features[key].shape == (2, size)
        assert len(names[key]) == len(set(names[key])) == size
    assert names["aggregate3"] == ["CA", "CB", "CP"]
    assert names["relations9"] == [
        "A1_B1", "A2_B2", "A3_B3", "A1_A2", "A1_A3", "A2_A3", "B1_B2", "B1_B3", "B2_B3",
    ]
    # L=10，c=(10-d)/9；第二行只交换配送身份，不能重新匹配最近的B。
    expected = np.array([[9, 9, 8, 7, 3, 6, 7, 2, 5], [6, 8, 8, 7, 3, 6, 7, 5, 2]]) / 9
    np.testing.assert_allclose(features["relations9"], expected)
    restored = np.column_stack((expected[:, 3:6].mean(1), expected[:, 6:9].mean(1), expected[:, :3].mean(1)))
    np.testing.assert_allclose(features["aggregate3"], restored)
    np.testing.assert_allclose(features["aggregate3"][:, :2], [[16 / 27, 14 / 27]] * 2)
    np.testing.assert_allclose(features["aggregate3"][:, 2], [26 / 27, 22 / 27])


def test_player_and_full_features_keep_all_relations_with_correct_labels(comparison, feature_inputs):
    frame, env = feature_inputs
    features, names = comparison.build_features(frame, env)
    player_names = [f"player_{name}" for name in ("A1", "A2", "A3", "B1", "B2", "B3")]
    assert names["aggregate3_player6"] == names["aggregate3"] + player_names
    assert names["relations9_player6"] == names["relations9"] + player_names
    assert names["full21"][:15] == names["relations9_player6"]
    assert set(names["full21"][15:]) == {"A1_B2", "A1_B3", "A2_B1", "A2_B3", "A3_B1", "A3_B2"}
    np.testing.assert_allclose(features["aggregate3_player6"][:, :3], features["aggregate3"])
    np.testing.assert_allclose(features["relations9_player6"][:, :9], features["relations9"])
    np.testing.assert_allclose(features["full21"][:, :15], features["relations9_player6"])
    np.testing.assert_allclose(features["aggregate3_player6"][0, 3:], np.array([9, 6, 2, 8, 5, 0]) / 9)
    for index, row in enumerate(frame):
        for name, value in zip(names["full21"], features["full21"][index]):
            first, second = name.split("_")
            distance = abs(row[f"{first}_col"] - row[f"{second}_col"])
            assert value == pytest.approx((10 - distance) / 9)
    assert not np.array_equal(features["aggregate3_player6"][0, 3:], features["aggregate3_player6"][1, 3:])



def test_full21_recovers_three_interval_stable_structures_without_sr(comparison):
    # 同一七格直线上，沿线经过的事件分别构成Package、Batch及Free。
    orders = (("A1", "B1", "A2", "B2", "A3", "B3"),
              ("A1", "A2", "A3", "B1", "B2", "B3"),
              ("A1", "A2", "B1", "A3", "B2", "B3"))
    positions = 4 * np.arange(7)
    cells = np.column_stack([np.zeros(7, dtype=int), positions])
    env = SimpleNamespace(cells=cells, distances=np.abs(positions[:, None] - positions))
    rows = []
    for order in orders:
        row = {"player_row": 0, "player_col": 0}
        for i, event in enumerate(order, 1):
            row[f"{event}_row"], row[f"{event}_col"] = 0, 4 * i
        rows.append(row)
    features, columns = comparison.build_features(rows, env)
    labels = np.arange(3)
    result = comparison.check_distance_features(features["full21"], columns["full21"], labels, 24)
    assert result == {"tasks": 3, "mismatches": 0, "interval_stable_classes": 3,
                      "step_cost": 0.1, "cost_range": [0, 0.1]}
    # 标签若换成另一分类目标，距离核验必须揭示不一致。
    with pytest.raises(AssertionError):
        comparison.check_distance_features(features["full21"], columns["full21"], labels[::-1], 24)


@pytest.mark.parametrize("upper", [1 / 15, 0.1])
def test_full21_check_rejects_upper_endpoint_tie_or_switch(comparison, upper):
    # 此Free物理最短顺序只比Package少2步；c=1/15时两类并列，之后Package更优。
    order = ("A1", "A2", "B1", "A3", "B2", "B3")
    cells = np.column_stack([np.zeros(7, dtype=int), np.arange(7)])
    env = SimpleNamespace(cells=cells, distances=np.abs(np.arange(7)[:, None] - np.arange(7)))
    row = {"player_row": 0, "player_col": 0}
    for col, event in enumerate(order, 1):
        row[f"{event}_row"], row[f"{event}_col"] = 0, col
    features, columns = comparison.build_features([row], env)
    labels = np.array([2])
    comparison.check_distance_features(features["full21"], columns["full21"], labels, 6,
                                       cost_range=(0, 0))
    with pytest.raises(AssertionError):
        comparison.check_distance_features(features["full21"], columns["full21"], labels, 6,
                                           cost_range=(0, upper))


def test_class_scores_preserve_labels_and_split_ties(comparison):
    scores = np.array([[2., 2., 0.], [0., 2., 0.], [0., 0., 2.]])
    metrics, confusion = comparison.score_predictions(scores, np.arange(3))
    assert metrics["accuracy"] == pytest.approx(5 / 6)
    assert metrics["package_accuracy"] == pytest.approx(0.5)
    assert metrics["batch_accuracy"] == metrics["free_accuracy"] == 1
    np.testing.assert_allclose(confusion, [[0.5, 0.5, 0], [0, 1, 0], [0, 0, 1]])


def test_mlp_uses_validation_checkpoint_and_ignores_test(comparison, monkeypatch):
    class Model:
        def __init__(self, **kwargs):
            self.epoch = 0

        def partial_fit(self, x, labels, classes):
            np.testing.assert_array_equal(x, [[1], [2], [3]])
            np.testing.assert_array_equal(classes, np.arange(3))
            self.epoch += 1
            self.loss_ = 1 / self.epoch

        def predict_proba(self, x):
            np.testing.assert_array_equal(x, [[4], [5], [6]])
            # epoch2准确率先升；epoch3交叉熵改善；之后退步，应返回epoch3。
            if self.epoch == 1:
                return np.full((3, 3), 1 / 3)
            confidence = 0.8 if self.epoch == 3 else 0.6
            if self.epoch > 3:
                confidence = 0.2
            return np.eye(3) * confidence + (1 - np.eye(3)) * (1 - confidence) / 2

    monkeypatch.setattr(comparison, "MLPClassifier", Model)
    x = {"train": np.array([[1], [2], [3]]), "validation": np.array([[4], [5], [6]]),
         "test": object()}
    labels = {"train": np.arange(3), "validation": np.arange(3), "test": object()}
    model, checkpoint, history = comparison.fit_mlp(x, labels, 0, max_epochs=20, patience=2)
    assert model.epoch == checkpoint["best_epoch"] == 3
    assert checkpoint["epochs_run"] == len(history) == 5
    assert history[2]["training_loss"] == pytest.approx(1 / 3)


@pytest.fixture
def balanced_rows():
    return [{"task_id": part_index * 3 + kind_index, "layout_id": part_index * 3 + kind_index,
             "class": kind, "split": part}
            for part_index, part in enumerate(("train", "validation", "test"))
            for kind_index, kind in enumerate(("package", "batch", "free"))]


@pytest.fixture
def balanced_split(balanced_rows):
    return {f"{part}_layout_ids": [row["layout_id"] for row in balanced_rows if row["split"] == part]
            for part in ("train", "validation", "test")}


@pytest.mark.parametrize("invalid, message", [
    ("duplicate", "task_id重复"), ("overlap", "占位布局不能跨split"),
    ("wrong_side", "归属不一致"), ("unbalanced", "等量"), ("unknown_split", "未知split"),
])
def test_comparison_rejects_duplicate_tasks_and_invalid_splits(comparison, balanced_rows, balanced_split,
                                                            invalid, message):
    if invalid == "duplicate":
        balanced_rows.append(dict(balanced_rows[0]))
    elif invalid == "overlap":
        balanced_split["validation_layout_ids"].append(balanced_split["train_layout_ids"][0])
    elif invalid == "wrong_side":
        balanced_rows[3]["layout_id"] = balanced_rows[0]["layout_id"]
    elif invalid == "unbalanced":
        balanced_rows.pop()
    else:
        balanced_rows[0]["split"] = "block_1"
    with pytest.raises(ValueError, match=message):
        comparison.validate_dataset(balanced_rows, balanced_split)


@pytest.mark.parametrize("source_metadata, expected_filter", [
    ({"execution_filter": True, "execution_rule": "固定SR执行一致"}, True),
    ({"execution_rule": "固定SR执行一致"}, True),
    ({}, False),
])
def test_comparison_records_base_source_and_loads_legacy_metadata(
        comparison, feature_inputs, balanced_rows, balanced_split, tmp_path, monkeypatch,
        source_metadata, expected_filter):
    frame, env = feature_inputs
    rows = [{**frame[0], **row} for row in balanced_rows]
    for name, selected in (("dataset", rows), *(
            (part, [row for row in rows if row["split"] == part])
            for part in ("train", "validation", "test"))):
        with (tmp_path / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(selected)
    (tmp_path / "summary.json").write_text(json.dumps({
        "step_cost": 0.1, "cost_range": [0, 0.1], **source_metadata,
    }), encoding="utf-8")
    (tmp_path / "split.json").write_text(json.dumps(balanced_split), encoding="utf-8")
    (tmp_path / "grid_layout.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(comparison, "DeliveryEnv", lambda *args: env)
    monkeypatch.setattr(comparison, "check_distance_features", lambda *args: {"tasks": len(args[0])})

    class ProtocolSaved(Exception):
        pass

    def stop_before_fitting(**kwargs):
        raise ProtocolSaved

    monkeypatch.setattr(comparison, "LogisticRegression", stop_before_fitting)
    output = tmp_path / "models"
    with pytest.raises(ProtocolSaved):
        comparison.run_comparison(tmp_path, output, tmp_path / "figures")
    protocol = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert protocol["source_dataset_kind"] == "base"
    assert protocol["execution_filter"] is expected_filter
    assert "未按20%优势筛选" in protocol["scope"]
    assert "不核验SR执行一致性" in protocol["full21_label_check_scope"]
    assert ("固定SR执行一致" in protocol["target"]) is expected_filter

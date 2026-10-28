"""共同认知成本搜索的策略比例、评分与独立评估数据。"""

import csv
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from cognitivemap.agent import SCHEMAS


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/maps/rooms_center_001/training_datasets"
spec = importlib.util.spec_from_file_location("search_cognitive_cost", ROOT / "script/search_cognitive_cost.py")
search = importlib.util.module_from_spec(spec)
spec.loader.exec_module(search)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_policy_fractions_averages_uniform_argmax_ties():
    # 五项任务依次为唯一最大、两者并列、三者并列、阈值内并列、阈值外唯一最大。
    values = np.array([
        [3, 2, 1],
        [3, 3, 1],
        [2, 2, 2],
        [1, 1 + 5e-11, 0],
        [0, 5e-9, 0],
    ])
    fractions = search.policy_fractions(values.T, np.eye(5))
    np.testing.assert_allclose(fractions, [7 / 15, 7 / 15, 1 / 15], rtol=0, atol=1e-14)
    np.testing.assert_allclose(search.policy_fractions(np.zeros((3, 5)), np.eye(5)), np.full(3, 1 / 3))


def test_measure_scores_all_six_constraints_by_worst_tv_before_mean(tmp_path):
    features = {name: np.array([[1, 0, 0, 0, 0]]) for name in (*search.DATASETS, "validation")}
    for name in search.DATASETS:
        folder = tmp_path / name
        folder.mkdir()
        weights = np.zeros((3, 5))
        weights[SCHEMAS.index("Package-all"), 0] = 1
        np.save(folder / "weights.npy", weights)
    rows = search.measure(tmp_path, cost=0.15, stage="pilot", epochs=5, features=features)
    assert {(row["dataset"], row["split"]) for row in rows} == {
        (name, part) for name in search.DATASETS for part in ("train", "validation")
    }
    assert len(rows) == 6
    expected = {"free_package": 0.5, "free_batch": 1.0, "all": 2 / 3}
    for row in rows:
        assert row["tv"] == pytest.approx(expected[row["dataset"]])
        assert row["Package-all_fraction"] == 1
        assert row["Batch_fraction"] == row["Free_fraction"] == 0
    assert search.cost_score(rows) == pytest.approx((1.0, 13 / 18))
    balanced = [{**row, "tv": 0.8} for row in rows]
    assert search.cost_score(balanced) < search.cost_score(rows)
    same_worst_lower_mean = [{**row, "tv": float(i == 0)} for i, row in enumerate(rows)]
    assert search.cost_score(same_worst_lower_mean) < search.cost_score(rows)
    assert all(x[0, 4] == 0 for x in features.values())


def test_real_evaluation_split_is_balanced_disjoint_repeatable_and_preserves_sources(tmp_path):
    fixed_split = json.loads((DATA / "split.json").read_text(encoding="utf-8"))
    source = Path(json.loads((DATA / "summary.json").read_text(encoding="utf-8"))["source_dir"])
    input_paths = [*DATA.glob("*.csv"), DATA / "split.json", DATA / "summary.json", *source.glob("*.csv")]
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in input_paths}
    first, second, changed = (tmp_path / name for name in ("first", "second", "changed"))
    result = search.prepare_evaluation_sets(DATA, first, seed=0)
    repeated = search.prepare_evaluation_sets(DATA, second, seed=0)
    search.prepare_evaluation_sets(DATA, changed, seed=1)
    assert result == repeated
    for filename in ("validation.csv", "test.csv", "evaluation_split.json"):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()
    assert (first / "evaluation_split.json").read_bytes() != (changed / "evaluation_split.json").read_bytes()
    assert (first / "validation.csv").read_bytes() != (changed / "validation.csv").read_bytes()
    assert json.loads((first / "evaluation_split.json").read_text(encoding="utf-8")) == result
    train = set(result["train_layout_ids"])
    validation, test = (set(result[f"{part}_layout_ids"]) for part in ("validation", "test"))
    assert train == set(fixed_split["train_layout_ids"])
    assert validation | test == set(fixed_split["test_layout_ids"])
    assert len(validation) == len(test) == len(fixed_split["test_layout_ids"]) // 2
    assert train.isdisjoint(validation | test)
    assert validation.isdisjoint(test)
    selected = {}
    for part, layouts in (("validation", validation), ("test", test)):
        rows = read_rows(first / f"{part}.csv")
        assert Counter(row["class"] for row in rows) == {"free": 100, "package": 100, "batch": 100}
        assert len({row["task_id"] for row in rows}) == len(rows)
        assert {int(row["layout_id"]) for row in rows} <= layouts
        assert set(selected).isdisjoint(row["task_id"] for row in rows)
        selected.update({row["task_id"]: row for row in rows})
    matched = set()
    for kind in ("free", "package", "batch"):
        available = Counter()
        with (source / f"{kind}.csv").open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                layout = int(row["layout_id"])
                if layout in validation:
                    available["validation"] += 1
                elif layout in test:
                    available["test"] += 1
                if row["task_id"] in selected:
                    assert row == selected[row["task_id"]]
                    matched.add(row["task_id"])
        for part in ("validation", "test"):
            assert result["available"][part][kind] == available[part]
    assert matched == set(selected)
    assert {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in input_paths} == before

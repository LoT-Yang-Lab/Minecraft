from concurrent.futures import Future
import hashlib
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "script"))
    module = importlib.import_module("run_learning_comparison")
    monkeypatch.setattr(module, "BASE", tmp_path)
    for name in ("learning_datasets", "learning_datasets_balanced"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "summary.json").write_text(json.dumps({"total_per_dataset": 3000}))
        (folder / "validation.csv").write_bytes(b"common validation")
        # 只允许哈希／字节一致性检查；把测试文件当成绩 CSV 解析会失败。
        (folder / "test.csv").write_bytes(b"\xff\x00opaque test input")
    return module


def test_pilot_uses_only_common_validation_and_equal_training_budgets(comparison, tmp_path, monkeypatch):
    calls = []
    regrets = {
        "baseline": (0, 9, 9), "data": (3, 3, 3), "coverage": (2, 2, 2),
        "value": (1, 1, 1), "combined": (1.5, 1.5, 1.5),
    }

    def fake_learning(data, output, epochs, seed, fit_every, value_model, coverage_every):
        variant = output.parent.name
        calls.append((variant, seed, epochs, fit_every))
        return {"datasets": {
            cohort: {
                "unseen_task_modes": 0, "min_task_mode_count": 1,
                "final_validation": [
                    {"source_class": "all", "regret": regret, "correct": 0.1 if variant == "value" else 1.0},
                    {"source_class": "free", "regret": -100 if variant == "baseline" else 100, "correct": 0.0},
                ],
                # 故意与验证排序冲突，防止误用测试结果选方案。
                "final_test": [{"source_class": "all", "regret": 100 if variant == "value" else 0}],
            }
            for cohort, regret in zip(comparison.DATASETS, regrets[variant])
        }}

    class Pool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, function, *args):
            future = Future()
            future.set_result(function(*args))
            return future

    monkeypatch.setattr(comparison, "run_learning", fake_learning)
    monkeypatch.setattr(comparison, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(comparison, "run_experiment", lambda *args, **kwargs: pytest.fail("pilot 不应确认测试"))
    output = tmp_path / "comparison"
    result = comparison.run_pilot(output, seeds=(4, 9), epochs=5, jobs=2)

    assert result["selected_variant"] == "value"
    assert {row["variant"]: row["regret"] for row in result["validation_ranking"]} == {
        "baseline": 6, "data": 3, "coverage": 2, "value": 1, "combined": 1.5,
    }
    assert len(calls) == 10
    for variant in result["variants"]:
        assert {(seed, epochs, fit_every) for name, seed, epochs, fit_every in calls if name == variant} == {
            (4, 5, 100), (9, 5, 100),
        }
    expected_hash = hashlib.sha256((tmp_path / "learning_datasets/test.csv").read_bytes()).hexdigest()
    assert result["common_test_sha256"] == expected_hash
    assert json.loads((output / "summary.json").read_text())["selected_variant"] == "value"


@pytest.mark.parametrize("changed_file", ["summary.json", "test.csv"])
def test_final_rejects_changed_frozen_inputs_before_training(comparison, tmp_path, monkeypatch, changed_file):
    data = tmp_path / "learning_datasets"
    output = tmp_path / "comparison"
    output.mkdir()
    protocol = {
        "status": "pilot_complete", "selected_variant": "value",
        "variants": {"value": {
            "data_dir": str(data), "value_model": "rbf", "coverage_every": 0,
            "data_summary_sha256": hashlib.sha256((data / "summary.json").read_bytes()).hexdigest(),
        }},
        "common_test_sha256": hashlib.sha256((data / "test.csv").read_bytes()).hexdigest(),
    }
    locked = output / "summary.json"
    locked.write_text(json.dumps(protocol))
    before = locked.read_bytes()
    changed = data / changed_file
    changed.write_bytes(changed.read_bytes() + b"changed")
    monkeypatch.setattr(comparison, "run_experiment", lambda *args, **kwargs: pytest.fail("指纹变化后不应启动训练"))

    with pytest.raises(AssertionError):
        comparison.run_final(output)
    assert locked.read_bytes() == before

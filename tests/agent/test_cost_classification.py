"""完整候选的成本分类：允许改类、保留并列、测试侧不参与成本选择。"""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("classify_tasks", ROOT / "script/classify_tasks.py")
classification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(classification)


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_cost_choice_uses_only_train_validation_and_fixed_full_layout_split():
    layouts = np.repeat(np.arange(1, 1681), 3)
    split = classification.make_split(layouts)
    assert [len(split[f"{part}_layout_ids"]) for part in ("train", "validation", "test")] == [1344, 168, 168]
    sides = [set(split[f"{part}_layout_ids"]) for part in ("train", "validation", "test")]
    assert not (sides[0] & sides[1] or sides[0] & sides[2] or sides[1] & sides[2])
    steps = np.tile([[10, 20, 20], [20, 10, 20], [20, 20, 10]], (1680, 1)).astype(float)
    costs = [0, 0.02, 0.04, 0.08, 0.16]
    before = classification.audit_costs(steps, layouts, split, costs, train_per_class=1000)
    steps[np.isin(layouts, split["test_layout_ids"])] = [10000, 1, 10000]
    after = classification.audit_costs(steps, layouts, split, costs, train_per_class=1000)
    assert before == after
    assert before[0] == 0.02
    assert {row["split"] for row in before[1]} == {"train", "validation"}
    failed, _ = classification.audit_costs(steps, layouts, split, costs, train_per_class=100000)
    assert failed is None


def test_reclassification_covers_every_source_and_retains_weak_margin_and_ties(tmp_path, monkeypatch):
    source, output = tmp_path / "source", tmp_path / "base"
    source.mkdir()
    rows = [{"task_id": layout*10+i, "layout_id": layout, "trial_id": layout, "structure_class": "mixed" if i % 2 else "free"}
            for layout in range(1, 21) for i in range(5)]
    with (source / "candidates.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    steps = np.tile([[10, 20, 20], [20, 10, 20], [20, 20, 10], [10, 10.8, 20], [10, 10.9, 20]], (20, 1))
    def compute(source_path, output_dir, layout_path, step_cost, workers):
        features = np.tile([0.1, 0.2, 0.3], (len(rows), 1))
        np.save(output_dir / "execution_steps.npy", steps)
        np.save(output_dir / "features.npy", features)
        return steps, features
    monkeypatch.setattr(classification, "compute_steps", compute)
    layout = ROOT / "data/maps/rooms_center_001/grid_layout.json"
    summary = classification.classify_tasks(source, output, layout, costs=[0.08], train_per_class=1, eval_per_class=1)
    assert summary["candidate_count"] == 100
    assert summary["cognitive_cost"] == 0.08
    counts = {name: summary["classes"][name]["task_count"] for name in ("package", "batch", "free", "ties")}
    assert counts == {"package": 40, "batch": 20, "free": 20, "ties": 20}
    all_rows = [row for name in counts for row in read(output / f"{name}.csv")]
    assert {int(row["task_id"]) for row in all_rows} == {row["task_id"] for row in rows}
    assert len(all_rows) == len(rows)
    assert any(float(row["margin"]) < 0.2 for row in read(output / "package.csv"))
    for row in all_rows:
        for name, units in (("package", 3), ("batch", 2), ("free", 6)):
            assert float(row[f"{name}_cost"]) == pytest.approx(0.1*float(row[f"{name}_steps"])+0.08*units)
            assert float(row[f"{name}_return"]) == pytest.approx(100-float(row[f"{name}_cost"]))
    selection = json.loads((output / "selection.json").read_text())
    assert selection["uses_test_for_selection"] is False
    assert all(row["split"] != "test" for row in read(output / "cost_audit.csv"))
    repeated = classification.classify_tasks(source, output, layout, costs=[0.08], train_per_class=1, eval_per_class=1, reuse_steps=True)
    assert repeated["classes"] == summary["classes"]

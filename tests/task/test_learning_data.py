"""完整候选采样、冻结成本数据集及三类等量经历。"""

import csv
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/maps/rooms_center_001"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"script/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generation = load("generate_tasks")
building = load("build_training_datasets")


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_complete_candidates_keep_mixed_and_reproduce_independent_trial_stream(tmp_path):
    selected = {}
    with (BASE / "room_structure_datasets/trials.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            selected.setdefault(row["class"], row)
            if set(selected) == {"package", "batch", "free", "mixed"}:
                break
    source = tmp_path / "source"
    source.mkdir()
    write(source / "trials.csv", list(selected.values()))
    a, b = tmp_path / "a", tmp_path / "b"
    summary = generation.generate_tasks(BASE / "grid_layout.json", source, a)
    generation.generate_tasks(BASE / "grid_layout.json", source, b)
    assert (a / "candidates.csv").read_bytes() == (b / "candidates.csv").read_bytes()
    rows = read(a / "candidates.csv")
    assert summary["candidate_count"] == 80
    assert Counter(row["structure_class"] for row in rows) == dict.fromkeys(selected, 20)
    assert len({row["task_id"] for row in rows}) == 80
    coords = [f"{event}_{axis}" for event in generation.EVENTS for axis in ("row", "col")]
    for trial in selected.values():
        tasks = [row for row in rows if row["trial_id"] == trial["trial_id"]]
        assert len({tuple(row[field] for field in coords) for row in tasks}) == 20
        assert [int(row["task_id"]) for row in tasks] == list(range((int(trial["trial_id"])-1)*20+1, int(trial["trial_id"])*20+1))
        for row in tasks:
            positions = [(row[f"{event}_row"], row[f"{event}_col"]) for event in generation.EVENTS]
            assert len(set(positions)) == 6
            assert (row["player_row"], row["player_col"]) not in positions
    write(source / "trials.csv", [selected["mixed"]])
    generation.generate_tasks(BASE / "grid_layout.json", source, b)
    assert read(b / "candidates.csv") == [row for row in rows if row["structure_class"] == "mixed"]


def test_learning_datasets_equal_all_classes_fixed_split_margin_and_prefixes(tmp_path):
    source = tmp_path / "base"
    source.mkdir()
    split = {"seed": 0, "train_layout_ids": list(range(1, 17)), "validation_layout_ids": [17, 18], "test_layout_ids": [19, 20]}
    (source / "split.json").write_text(json.dumps(split))
    (source / "summary.json").write_text(json.dumps({"step_cost": 0.1, "cognitive_cost": 0.08, "completion_bonus": 100}))
    (source / "grid_layout.json").write_bytes((BASE / "grid_layout.json").read_bytes())
    for i, kind in enumerate(("free", "package", "batch")):
        rows = [{"task_id": i*10000+layout*10+variant, "layout_id": layout, "trial_id": i*100+layout,
                 "class": kind, "margin": 1.2 if variant < 3 else 0.1,
                 "package_steps": 10, "batch_steps": 12, "free_steps": 14}
                for layout in range(1, 21) for variant in range(1, 4)]
        write(source / f"{kind}.csv", rows)
    a, b = tmp_path / "a", tmp_path / "b"
    summary = building.build_learning_datasets(source, a, total=60, eval_per_class=3)
    building.build_learning_datasets(source, b, total=60, eval_per_class=3)
    expected = {"free_package": {"free": 30, "package": 30}, "free_batch": {"free": 30, "batch": 30},
                "all": {"free": 20, "package": 20, "batch": 20}, "validation": dict.fromkeys(("free", "package", "batch"), 3),
                "test": dict.fromkeys(("free", "package", "batch"), 3)}
    datasets = {name: read(a / f"{name}.csv") for name in expected}
    for name, rows in datasets.items():
        assert Counter(row["class"] for row in rows) == expected[name]
        assert all(1.0 <= float(row["margin"]) < 1.5 for row in rows)
        assert len({row["task_id"] for row in rows}) == len(rows)
        part = name if name in ("validation", "test") else "train"
        assert {int(row["layout_id"]) for row in rows} <= set(split[f"{part}_layout_ids"])
        assert (a / f"{name}.csv").read_bytes() == (b / f"{name}.csv").read_bytes()
    ids = {(name, kind): {row["task_id"] for row in rows if row["class"] == kind}
           for name, rows in datasets.items() for kind in ("free", "package", "batch")}
    assert ids["free_package", "free"] == ids["free_batch", "free"]
    for kind, name in (("free", "free_package"), ("package", "free_package"), ("batch", "free_batch")):
        assert ids["all", kind] < ids[name, kind]
    assert summary["step_cost"] == 0.1 and summary["cognitive_cost"] == 0.08
    assert summary["completion_bonus"] == 100 and summary["margin"] == 1.0
    assert summary["max_margin"] == 1.5
    assert (source / "split.json").read_bytes() == (a / "split.json").read_bytes()


def test_margin_bins_match_nested_groups_and_test_cannot_change_sampling_rules(tmp_path):
    source = tmp_path / "base"
    source.mkdir()
    split = {"seed": 0, "train_layout_ids": list(range(1, 11)),
             "validation_layout_ids": [11, 12], "test_layout_ids": [13, 14]}
    (source / "split.json").write_text(json.dumps(split))
    (source / "summary.json").write_text(json.dumps({"step_cost": 0.1, "cognitive_cost": 0.16,
                                                     "completion_bonus": 100}))
    (source / "grid_layout.json").write_bytes((BASE / "grid_layout.json").read_bytes())
    for kind_id, kind in enumerate(("free", "package", "batch")):
        rows = []
        for part_id, (part, per_bin) in enumerate((("train", 60), ("validation", 8), ("test", 8))):
            layouts = split[f"{part}_layout_ids"]
            for bin_id in range(5):
                for index in range(per_bin):
                    rows.append({"task_id": kind_id*10000 + part_id*1000 + bin_id*100 + index,
                                 "layout_id": layouts[index % len(layouts)],
                                 "trial_id": kind_id*100+bin_id, "class": kind,
                                 "margin": 1.0 + 0.1*bin_id - 1e-12})
            rows.append({"task_id": kind_id*10000 + part_id*1000 + 999,
                         "layout_id": layouts[0], "trial_id": 999, "class": kind,
                         "margin": 1.5 - 1e-12})
        write(source / f"{kind}.csv", rows)
    a, b = tmp_path / "a", tmp_path / "b"
    first = building.build_learning_datasets(source, a, total=120, eval_per_class=10)
    matching = first["margin_matching"]
    assert matching["bins"] == [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    assert matching["actual_quotas"]["train_per_class"] == [12]*5
    assert matching["actual_quotas"]["all_per_class"] == [8]*5
    assert matching["actual_quotas"]["validation_per_class"] == [2]*5
    for name in ("free_package", "free_batch", "all", "validation", "test"):
        stats = matching["stats"][name]
        bins = [row["bin_counts"] for row in stats.values()]
        assert all(counts == bins[0] for counts in bins)
        assert all(row["max"] < 1.5 - 1e-10 for row in stats.values())

    # 测试侧一个箱不足，不能改变训练/验证比例或它们的具体抽样。
    rows = read(source / "batch.csv")
    removed = [row for row in rows if int(row["layout_id"]) in split["test_layout_ids"]
               and abs(float(row["margin"]) - 1.2) < 1e-10][1:]
    removed_ids = {row["task_id"] for row in removed}
    write(source / "batch.csv", [row for row in rows if row["task_id"] not in removed_ids])
    second = building.build_learning_datasets(source, b, total=120, eval_per_class=10)
    assert second["eval_per_class"] == {"validation": 10, "test": 7}
    assert second["margin_matching"]["actual_quotas"]["test_per_class"] == [2, 2, 1, 1, 1]
    assert second["margin_matching"]["target_proportions"] == matching["target_proportions"]
    assert second["margin_matching"]["requested_quotas"] == matching["requested_quotas"]
    for name in ("free_package", "free_batch", "all", "validation"):
        assert (a / f"{name}.csv").read_bytes() == (b / f"{name}.csv").read_bytes()
    test_stats = second["margin_matching"]["stats"]["test"]
    assert all(row["bin_counts"] == [2, 2, 1, 1, 1] for row in test_stats.values())


def regret_fixture(tmp_path, per_cell=12):
    source, reference = tmp_path / "base", tmp_path / "reference"
    source.mkdir()
    reference.mkdir()
    kinds = ("free", "package", "batch")
    split = {"seed": 0, "train_layout_ids": list(range(1, 11)),
             "validation_layout_ids": [11], "test_layout_ids": [12]}
    for directory in (source, reference):
        (directory / "split.json").write_text(json.dumps(split))
        (directory / "grid_layout.json").write_bytes((BASE / "grid_layout.json").read_bytes())
    (source / "summary.json").write_text(json.dumps({"step_cost": 0.1, "cognitive_cost": 0.16,
                                                     "completion_bonus": 100}))
    evaluation = []
    task_id = 0
    for winner in kinds:
        rows = []
        for runner in kinds:
            if runner == winner:
                continue
            other = next(kind for kind in kinds if kind not in (winner, runner))
            for bin_id in range(3):
                # 同时覆盖0.2筛选和0.1／0.25分箱的浮点边界。
                margin, worst = 0.2 + 0.1*bin_id - 1e-12, 0.5 + 0.25*bin_id - 1e-12
                for index in range(per_cell):
                    task_id += 1
                    row = {"task_id": task_id, "layout_id": 1 + index % 10,
                           "trial_id": task_id, "class": winner, "margin": margin}
                    row.update({f"{winner}_return": 100.0, f"{runner}_return": 100 - margin,
                                f"{other}_return": 100 - worst})
                    rows.append(row)
            # 边界容差之外的弱优势候选必须排除。
            task_id += 1
            weak = dict(rows[-1], task_id=task_id, margin=0.2-2e-10)
            weak[f"{runner}_return"] = 100 - float(weak["margin"])
            rows.append(weak)
        for layout in (11, 12):
            task_id += 1
            row = dict(rows[0], task_id=task_id, layout_id=layout)
            rows.append(row)
            evaluation.append(row)
        # 每个来源保持相同列顺序，与真实基础CSV一致。
        fields = ("task_id", "layout_id", "trial_id", "class", "margin",
                  "free_return", "package_return", "batch_return")
        write(source / f"{winner}.csv", [{field: row[field] for field in fields} for row in rows])
    for name, layout in (("validation", 11), ("test", 12)):
        write(reference / f"{name}.csv", [row for row in evaluation if row["layout_id"] == layout])
    return source, reference


def regret_bins(rows):
    kinds = ("free", "package", "batch")
    counts = Counter()
    for row in rows:
        runner, margin, worst = building._regret_coordinates(row, kinds)
        key = (int(np.floor((margin - 0.2 + 1e-10) / 0.1)),
               int(np.floor((worst + 1e-10) / 0.25)))
        counts[row["class"], runner, key] += 1
    return counts


def test_regret_six_directions_nested_prefixes_boundaries_and_fixed_evaluation(tmp_path):
    source, reference = regret_fixture(tmp_path)
    a, b = tmp_path / "a", tmp_path / "b"
    summary = building.build_regret_datasets(source, a, reference, total=72)
    kinds = ("free", "package", "batch")
    datasets = {name: read(a / f"{name}.csv") for name in ("free_package", "free_batch", "all")}
    for name, rows in datasets.items():
        expected = dict.fromkeys(kinds, 24) if name == "all" else {"free": 36, name[5:]: 36}
        assert Counter(row["class"] for row in rows) == expected
        assert len({row["task_id"] for row in rows}) == len(rows)
        assert {int(row["layout_id"]) for row in rows} <= set(range(1, 11))
        assert all(float(row["margin"]) >= 0.2-1e-10 for row in rows)
    cells = regret_bins(datasets["all"])
    assert len(cells) == 18 and set(cells.values()) == {4}
    assert {key for winner, runner, key in cells} == {(0, 2), (1, 3), (2, 4)}
    ids = {(name, kind): {row["task_id"] for row in rows if row["class"] == kind}
           for name, rows in datasets.items() for kind in kinds}
    assert ids["free_package", "free"] == ids["free_batch", "free"]
    for kind, name in (("free", "free_package"), ("package", "free_package"), ("batch", "free_batch")):
        assert ids["all", kind] < ids[name, kind]
        assert set(regret_bins([row for row in datasets[name] if row["class"] == kind]).values()) == {6}
    values = summary["datasets"]["all"]["mean_regret_by_mode"].values()
    assert max(values) - min(values) < 1e-10
    assert summary["regret_matching"]["reference"] == "train_only"
    assert summary["regret_matching"]["capacity_total_per_dataset"] == 144
    assert summary["available_train"] == {kind: {"task_count": 72, "layout_count": 10} for kind in kinds}
    for name in ("validation.csv", "test.csv", "split.json", "grid_layout.json"):
        assert (a / name).read_bytes() == (reference / name).read_bytes()
        assert summary["reference_files_sha256"][name] == hashlib.sha256((reference / name).read_bytes()).hexdigest()
        assert summary["output_files_sha256"][name] == summary["reference_files_sha256"][name]

    # 改变公共测试输入不允许反过来改变训练配额或具体训练样本。
    rows = read(reference / "test.csv")
    rows[0]["free_return"] = "-10000"
    write(reference / "test.csv", rows)
    second = building.build_regret_datasets(source, b, reference, total=72)
    assert second["regret_matching"] == summary["regret_matching"]
    for name in datasets:
        assert (a / f"{name}.csv").read_bytes() == (b / f"{name}.csv").read_bytes()


def test_regret_capacity_shrinks_without_duplicates_and_rejects_empty_support(tmp_path):
    source, reference = regret_fixture(tmp_path, per_cell=4)
    output = tmp_path / "output"
    summary = building.build_regret_datasets(source, output, reference, total=72)
    assert summary["total_per_dataset"] == 36
    assert summary["regret_matching"]["capacity_total_per_dataset"] == 36
    for name in ("free_package", "free_batch", "all"):
        rows = read(output / f"{name}.csv")
        assert len(rows) == len({row["task_id"] for row in rows}) == 36
    with pytest.raises(ValueError, match="12倍数"):
        building.build_regret_datasets(source, output, reference, total=30)
    with pytest.raises(ValueError, match="独立目录"):
        building.build_regret_datasets(source, reference, reference, total=12)
    write(source / "batch.csv", read(source / "batch.csv")[:1])
    with pytest.raises(ValueError, match="共同收益差箱"):
        building.build_regret_datasets(source, tmp_path / "empty", reference, total=12)


def test_regret_real_source_rows_and_common_inputs_are_preserved(tmp_path):
    source, reference, output = BASE / "base_tasks", BASE / "learning_datasets", tmp_path / "actual"
    summary = building.build_regret_datasets(source, output, reference)
    assert summary["total_per_dataset"] == 3000
    assert summary["step_cost"] == 0.1 and summary["cognitive_cost"] == 0.16
    datasets = {name: read(output / f"{name}.csv") for name in ("free_package", "free_batch", "all")}
    split = json.loads((reference / "split.json").read_text())
    for kind in ("free", "package", "batch"):
        selected = {row["task_id"]: row for rows in datasets.values() for row in rows if row["class"] == kind}
        with (source / f"{kind}.csv").open(newline="", encoding="utf-8") as file:
            originals = {row["task_id"]: row for row in csv.DictReader(file) if row["task_id"] in selected}
        assert selected == originals
    for rows in datasets.values():
        assert len(rows) == len({row["task_id"] for row in rows}) == 3000
        assert {int(row["layout_id"]) for row in rows} <= set(split["train_layout_ids"])
    cells = regret_bins(datasets["all"])
    for winner, runner, key in cells:
        assert len({cells[kind, other, key] for kind in ("free", "package", "batch")
                    for other in ("free", "package", "batch") if kind != other}) == 1
    values = summary["datasets"]["all"]["mean_regret_by_mode"].values()
    assert max(values) - min(values) < 0.03
    for name in ("validation.csv", "test.csv", "split.json", "grid_layout.json"):
        assert (output / name).read_bytes() == (reference / name).read_bytes()

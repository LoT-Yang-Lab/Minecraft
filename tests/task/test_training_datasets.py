"""均衡训练集的来源、布局隔离及随机复现。"""

import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("build_training_datasets", ROOT / "script/build_training_datasets.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source"
    path.mkdir()
    fields = ["task_id", "layout_id", "pairing_id", "trial_id", "class", "source_class", "variant"]
    for i, kind in enumerate(("free", "package", "batch")):
        with (path / f"{kind}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows({
                "task_id": i * 10000 + layout * 100 + variant,
                "layout_id": layout,
                "pairing_id": 1,
                "trial_id": i * 1000 + layout,
                "class": kind,
                "source_class": kind,
                "variant": variant,
            } for layout in range(1, 21) for variant in range(1, 5))
    return path


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_balanced_sources_and_shared_prefixes(source, tmp_path):
    output = tmp_path / "output"
    module.build_datasets(source, output, total=60, test_per_class=3)
    datasets = {name: read_rows(output / f"{name}.csv") for name in ("free_package", "free_batch", "all", "common_test")}
    expected = {
        "free_package": {"free": 30, "package": 30},
        "free_batch": {"free": 30, "batch": 30},
        "all": {"free": 20, "package": 20, "batch": 20},
        "common_test": {"free": 3, "package": 3, "batch": 3},
    }
    for name, rows in datasets.items():
        assert Counter(row["class"] for row in rows) == expected[name]
        assert len({row["task_id"] for row in rows}) == len(rows)
    ids = {
        (name, kind): {row["task_id"] for row in rows if row["class"] == kind}
        for name, rows in datasets.items() for kind in ("free", "package", "batch")
    }
    assert ids["free_package", "free"] == ids["free_batch", "free"]
    for kind, name in (("free", "free_package"), ("package", "free_package"), ("batch", "free_batch")):
        assert ids["all", kind] < ids[name, kind]
    source_rows = {row["task_id"]: row for kind in ("free", "package", "batch") for row in read_rows(source / f"{kind}.csv")}
    assert all(row == source_rows[row["task_id"]] for rows in datasets.values() for row in rows)


def test_layout_split_summaries_and_round_robin(source, tmp_path):
    output = tmp_path / "output"
    summary = module.build_datasets(source, output, total=60, test_per_class=3)
    split = json.loads((output / "split.json").read_text(encoding="utf-8"))
    train, test = set(split["train_layout_ids"]), set(split["test_layout_ids"])
    assert len(train) == summary["train_layout_count"] == 16
    assert len(test) == summary["test_layout_count"] == 4
    assert train.isdisjoint(test)
    assert train | test == set(range(1, 21))
    train_tasks, test_tasks = set(), set()
    for name, stats in summary["datasets"].items():
        rows = read_rows(output / f"{name}.csv")
        allowed = test if name == "common_test" else train
        assert {int(row["layout_id"]) for row in rows} <= allowed
        assert stats["task_count"] == len(rows)
        assert stats["class_counts"] == Counter(row["class"] for row in rows)
        assert stats["layout_count"] == len({row["layout_id"] for row in rows})
        (test_tasks if name == "common_test" else train_tasks).update(row["task_id"] for row in rows)
        for kind in stats["class_counts"]:
            counts = Counter(row["layout_id"] for row in rows if row["class"] == kind)
            assert max(counts.values()) - min(counts.values()) <= 1
    assert train_tasks.isdisjoint(test_tasks)


def test_seed_repeats_and_changes_selection(source, tmp_path):
    a, b, c = (tmp_path / name for name in ("a", "b", "c"))
    for path, seed in ((a, 0), (b, 0), (c, 1)):
        module.build_datasets(source, path, total=60, test_per_class=3, seed=seed)
    assert {path.name for path in a.iterdir()} == {path.name for path in b.iterdir()}
    for path in a.iterdir():
        assert path.read_bytes() == (b / path.name).read_bytes()
    assert (a / "split.json").read_bytes() != (c / "split.json").read_bytes()
    assert (a / "all.csv").read_bytes() != (c / "all.csv").read_bytes()


def test_filtered_source_keeps_existing_layout_split(source, tmp_path):
    output = tmp_path / "output"
    module.build_datasets(source, output, total=60, test_per_class=3, seed=0)
    original = (output / "split.json").read_bytes()
    split = json.loads(original)
    removed = set(split["train_layout_ids"][:3] + split["test_layout_ids"][:1])
    filtered = tmp_path / "filtered"
    filtered.mkdir()
    for path in source.glob("*.csv"):
        rows = read_rows(path)
        with (filtered / path.name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(row for row in rows if int(row["layout_id"]) not in removed)
    summary = module.build_datasets(filtered, output, total=60, test_per_class=3, seed=1)
    assert (output / "split.json").read_bytes() == original
    assert summary["split_seed"] == 0 and summary["seed"] == 1
    assert summary["available_layout_count"] == 16 and summary["layout_count"] == 20
    for name in ("free_package", "free_batch", "all", "common_test"):
        allowed = set(split["test_layout_ids"] if name == "common_test" else split["train_layout_ids"])
        rows = read_rows(output / f"{name}.csv")
        assert {int(row["layout_id"]) for row in rows} <= allowed - removed

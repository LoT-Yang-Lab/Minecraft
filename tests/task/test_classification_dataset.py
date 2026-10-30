"""验证严格结构分类数据的等量抽样、来源、布局隔离和成本边界。"""

from collections import Counter
import csv
from itertools import permutations
import json

import numpy as np
import pytest

from cognitivemap.task.grid import build_grid, build_grid_distances
from cognitivemap.task.optimal import CLASSES, EVENTS, classify_cost_interval, sequence_type
from script.build_classification_dataset import build_dataset, sample_layouts


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    work = tmp_path_factory.mktemp("classification_dataset")
    source = work / "source"
    source.mkdir()
    parts = ("train", "validation", "test")
    split = {f"{part}_layout_ids": [] for part in parts}
    # 从中心向右的一条走廊。目标物理先后顺序分别定义三类，不依赖生产CSV或SR。
    layout = {
        "size": [5, 41], "rooms": {"L10": [2, 2], **{f"L{i}": [2, 2 + 4 * i] for i in range(1, 10)}},
        "player_room": "L10", "corridors": [{"waypoints": [[2, 3], [2, 37]]}],
    }
    (source / "grid_layout.json").write_text(json.dumps(layout), encoding="utf-8")
    (source / "summary.json").write_text(json.dumps({"step_cost": 0.1, "cost_range": [0, 0.1]}), encoding="utf-8")
    cells, distances = build_grid_distances(build_grid(layout))
    indices = {tuple(pos): i for i, pos in enumerate(cells)}
    orders = (("A1", "B1", "A2", "B2", "A3", "B3"),
              ("A1", "A2", "A3", "B1", "B2", "B3"),
              ("A1", "A2", "B1", "A3", "B2", "B3"))
    for kind_index, (kind, order) in enumerate(zip(CLASSES, orders)):
        rows = []
        for part_index, part in enumerate(parts):
            for slot in range(2):
                layout_id = kind_index * 6 + part_index * 2 + slot + 1
                split[f"{part}_layout_ids"].append(layout_id)
                for variant, (dr, dc) in enumerate(((0, 0), (0, -1), (0, 1), (1, 0)), 1):
                    positions = {event: (2 + dr, 2 + 4 * room + dc)
                                 for event, room in zip(order, range(part_index + slot + 1, part_index + slot + 7))}
                    result = classify_cost_interval(distances, indices[2, 2],
                                                    {event: indices[pos] for event, pos in positions.items()})
                    assert result["class"] == kind
                    row = {"task_id": layout_id * 10 + variant, "layout_id": layout_id, "variant": variant,
                           "player_row": 2, "player_col": 2, "class": kind, "structure_class": kind,
                           "robust_class": kind}
                    row.update({f"{event}_{axis}": value for event, pos in positions.items()
                                for axis, value in zip(("row", "col"), pos)})
                    row.update({name: result[name] for name in
                                ("min_moves", "total_steps", "min_package", "min_batch", "min_free", "optimal_count")})
                    row["optimal_sequence_ids"] = "+".join(map(str, result["optimal_sequence_ids"]))
                    rows.append(row)
        with (source / f"{kind}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    (source / "split.json").write_text(json.dumps(split), encoding="utf-8")
    output = work / "output"
    summary = build_dataset(source, output, train_per_class=8, evaluation_per_class=1, seed=0)
    return work, source, output, summary


def test_layout_round_robin_avoids_replacement_and_large_group_dominance():
    rows = [{"layout_id": layout, "task_id": 100 * layout + i} for layout in (1, 2, 3) for i in range(20)]
    selected = sample_layouts(rows, 8, np.random.default_rng(0))
    assert sorted(Counter(row["layout_id"] for row in selected).values()) == [2, 3, 3]
    assert len({row["task_id"] for row in selected}) == 8


def test_dataset_balances_classes_preserves_source_and_isolates_layouts(dataset):
    _, source, output, summary = dataset
    split = json.loads((source / "split.json").read_text())
    all_rows = read_rows(output / "dataset.csv")
    assert len(all_rows) == 30 and len({row["task_id"] for row in all_rows}) == 30
    assert Counter(row["class"] for row in all_rows) == {kind: 10 for kind in CLASSES}
    seen_layouts = set()
    for part, quota in (("train", 8), ("validation", 1), ("test", 1)):
        rows = read_rows(output / f"{part}.csv")
        assert Counter(row["class"] for row in rows) == {kind: quota for kind in CLASSES}
        assert all(row["split"] == part for row in rows)
        assert rows == [row for row in all_rows if row["split"] == part]
        layouts = {int(row["layout_id"]) for row in rows}
        assert layouts <= set(split[f"{part}_layout_ids"])
        assert not layouts & seen_layouts
        seen_layouts.update(layouts)
        for row in rows:
            original = {r["task_id"]: r for r in read_rows(source / f"{row['class']}.csv")}[row["task_id"]]
            assert all(row[name] == value for name, value in original.items())
    assert summary["label_checks"] == 30 and summary["endpoint_checks"] == 60
    assert summary["label_mismatches"] == summary["duplicate_task_count"] == 0
    assert set(summary["layout_overlap_counts"].values()) == {0}
    assert summary["source_dataset_kind"] == "base" and summary["execution_filter"] is False
    assert "未按20%收益优势筛选" in summary["sampling_rule"]


def test_labels_hold_for_all_sequences_throughout_cost_interval(dataset):
    _, _, output, _ = dataset
    cells, distances = build_grid_distances(build_grid(json.loads((output / "grid_layout.json").read_text())))
    indices = {tuple(pos): i for i, pos in enumerate(cells)}
    sequences = [seq for seq in permutations(EVENTS)
                 if all(seq.index(f"A{i}") < seq.index(f"B{i}") for i in (1, 2, 3))]
    assert len(sequences) == 90
    units = {"package": 3, "batch": 2, "free": 6}
    for row in read_rows(output / "dataset.csv"):
        positions = {event: indices[int(row[f"{event}_row"]), int(row[f"{event}_col"])] for event in EVENTS}
        start = indices[int(row["player_row"]), int(row["player_col"])]
        moves = []
        for sequence in sequences:
            route = [start, *[positions[event] for event in sequence]]
            moves.append(sum(int(distances[a, b]) for a, b in zip(route, route[1:])))
        assert min(moves) == int(row["min_moves"])
        best_ids = [i + 1 for i, cost in enumerate(moves) if cost == min(moves)]
        assert row["optimal_sequence_ids"] == "+".join(map(str, best_ids))
        for cost in (0, 0.025, 0.05, 0.075, 0.1):
            totals = [0.1 * (steps + 6) + cost * units[sequence_type(seq)] for steps, seq in zip(moves, sequences)]
            assert {sequence_type(seq) for seq, total in zip(sequences, totals)
                    if np.isclose(total, min(totals), rtol=0, atol=1e-10)} == {row["class"]}


def test_seed_reproduces_all_csv_and_snapshots(dataset):
    work, source, output, _ = dataset
    repeated = work / "repeated"
    build_dataset(source, repeated, train_per_class=8, evaluation_per_class=1, seed=0)
    for name in ("dataset.csv", "train.csv", "validation.csv", "test.csv", "grid_layout.json", "split.json"):
        assert (output / name).read_bytes() == (repeated / name).read_bytes()
    for name in ("grid_layout.json", "split.json"):
        assert (output / name).read_bytes() == (source / name).read_bytes()
    different = work / "different"
    build_dataset(source, different, train_per_class=8, evaluation_per_class=1, seed=1)
    assert (output / "validation.csv").read_bytes() != (different / "validation.csv").read_bytes()


def test_builder_uses_source_cost_interval_and_rejects_upper_endpoint_tie(dataset):
    work, source, _, _ = dataset
    changed = work / "endpoint_tie_source"
    changed.mkdir()
    for path in source.iterdir():
        (changed / path.name).write_bytes(path.read_bytes())
    metadata = {"step_cost": 0.1, "cost_range": [0, 0.2]}
    (changed / "summary.json").write_text(json.dumps(metadata), encoding="utf-8")
    cells, distances = build_grid_distances(build_grid(json.loads((changed / "grid_layout.json").read_text())))
    indices = {tuple(pos): i for i, pos in enumerate(cells)}
    row = read_rows(changed / "free.csv")[0]
    result = classify_cost_interval(distances, indices[2, 2],
                                   {event: indices[int(row[f"{event}_row"]), int(row[f"{event}_col"])]
                                    for event in EVENTS}, 0.1, (0, 0.2))
    assert result["structure_class"] == "free"
    assert result["class"] == "excluded" and result["exclusion_reason"] == "endpoint_tie"
    with pytest.raises(AssertionError):
        build_dataset(changed, work / "endpoint_tie_output", train_per_class=8, evaluation_per_class=1)


def test_source_pool_description_is_preserved_without_changing_samples(dataset):
    work, source, output, _ = dataset
    changed = work / "described_source"
    changed.mkdir()
    for path in source.iterdir():
        (changed / path.name).write_bytes(path.read_bytes())
    metadata = json.loads((changed / "summary.json").read_text(encoding="utf-8"))
    metadata["pool_description"] = "原基础池，不按相对收益优势筛选"
    (changed / "summary.json").write_text(json.dumps(metadata), encoding="utf-8")
    repeated = work / "described_output"
    summary = build_dataset(changed, repeated, train_per_class=8, evaluation_per_class=1, seed=0)
    assert summary["source_pool_description"] == metadata["pool_description"]
    for name in ("dataset.csv", "train.csv", "validation.csv", "test.csv"):
        assert (repeated / name).read_bytes() == (output / name).read_bytes()


def test_builder_rejects_explicit_high_gain_source(tmp_path):
    source = tmp_path / "high_gain"
    source.mkdir()
    (source / "summary.json").write_text(json.dumps({"source_dataset_kind": "high_gain"}), encoding="utf-8")
    with pytest.raises(ValueError, match="必须从原基础池抽样"):
        build_dataset(source, tmp_path / "output")
    assert not (tmp_path / "output").exists()

"""核对纯类布局生成具体格子任务后的筛选、追溯和采样复现。"""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import pytest

from cognitivemap.task.grid import build_grid, build_grid_distances
from cognitivemap.task.optimal import CLASSES, EVENTS, EVENT_SEQUENCES, classify_task
from script.generate_structure_tasks import generate_tasks


ROOT = Path(__file__).resolve().parents[2]
LAYOUT_PATH = ROOT / "data/maps/rooms_center_001/grid_layout.json"
SOURCE_DIR = LAYOUT_PATH.parent / "room_structure_datasets"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_source(path, rows):
    """复制正式源的少量完整记录，保留地图来源指纹。"""
    path.mkdir()
    for kind in CLASSES:
        source = read_csv(SOURCE_DIR / f"{kind}.csv")
        with (path / f"{kind}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=source[0].keys())
            writer.writeheader()
            writer.writerows(row for row in rows if row["class"] == kind)
    (path / "summary.json").write_bytes((SOURCE_DIR / "summary.json").read_bytes())


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    work = tmp_path_factory.mktemp("structure_tasks")
    # 这些正式源记录同时覆盖稳定标签、跨类并列、类别改变和零保留布局。
    selected = {"package": {501, 519, 854}, "batch": {1, 2, 3}, "free": {121, 194, 197}}
    rows = [
        row
        for kind in CLASSES
        for row in read_csv(SOURCE_DIR / f"{kind}.csv")
        if int(row["trial_id"]) in selected[kind]
    ]
    assert len(rows) == 9
    source = work / "source"
    write_source(source, rows)
    output = work / "output"
    summary = generate_tasks(LAYOUT_PATH, source, output, candidates_per_layout=4, seed=42)
    return {"work": work, "source": source, "output": output, "rows": rows, "summary": summary}


def test_candidate_positions_keep_room_assignments_and_fixed_player(generated):
    layout = json.loads(LAYOUT_PATH.read_text(encoding="utf-8"))
    grid = build_grid(layout)
    rows = read_csv(generated["output"] / "candidates.csv")
    source = {row["trial_id"]: row for row in generated["rows"]}
    variants = defaultdict(set)
    assert [int(row["task_id"]) for row in rows] == list(range(1, 37))
    for row in rows:
        original = source[row["trial_id"]]
        assert all(row[name] == original[name] for name in ("layout_id", "pairing_id", "trial_id"))
        assert row["source_class"] == original["class"]
        player = (int(row["player_row"]), int(row["player_col"]))
        assert player == tuple(layout["rooms"]["L10"])
        positions = []
        for event in EVENTS:
            pos = (int(row[f"{event}_row"]), int(row[f"{event}_col"]))
            assert row[event] == original[event]
            assert grid[pos] == int(original[event][1:])
            positions.append(pos)
        assert len({player, *positions}) == 7
        variants[row["trial_id"]].add(tuple(positions))
    assert set(variants) == set(source)
    assert all(len(combinations) == 4 for combinations in variants.values())


def test_exact_reclassification_filters_every_candidate_and_keeps_all_optimal_sequences(generated):
    output = generated["output"]
    layout = json.loads(LAYOUT_PATH.read_text(encoding="utf-8"))
    cells, distances = build_grid_distances(build_grid(layout))
    indices = {tuple(cell): index for index, cell in enumerate(cells)}
    start = indices[tuple(layout["rooms"]["L10"])]
    candidates = read_csv(output / "candidates.csv")
    accepted = {}
    expected_sequences = set()
    for row in candidates:
        targets = {event: indices[(int(row[f"{event}_row"]), int(row[f"{event}_col"]))] for event in EVENTS}
        result = classify_task(distances, start, targets)
        assert row["class"] == result["class"]
        assert row["optimal_types"] == "+".join(result["optimal_types"])
        for name in ("min_moves", "total_steps", "min_package", "min_batch", "min_free", "optimal_count"):
            assert int(row[name]) == result[name]
        assert int(row["accepted"]) == int(result["class"] == row["source_class"])
        if int(row["accepted"]):
            accepted[row["task_id"]] = row
            expected_sequences.update((row["task_id"], str(index)) for index in result["optimal_sequence_ids"])
    rejected = [row for row in candidates if not int(row["accepted"])]
    assert any(row["class"] == "mixed" for row in rejected)
    assert any(row["class"] in CLASSES for row in rejected)
    exported = []
    for kind in CLASSES:
        rows = read_csv(output / f"{kind}.csv")
        assert rows
        assert all(row["source_class"] == row["class"] == kind and row["accepted"] == "1" for row in rows)
        exported.extend(rows)
    assert {row["task_id"]: row for row in exported} == accepted
    assert sorted(map(int, accepted)) != list(range(1, len(accepted) + 1))
    sequence_rows = read_csv(output / "optimal_sequences.csv")
    assert {(row["task_id"], row["sequence_id"]) for row in sequence_rows} == expected_sequences
    assert len(sequence_rows) == len(expected_sequences)
    sequence_table = read_csv(output / "sequences.csv")
    assert len(sequence_table) == 90
    assert {int(row["sequence_id"]): tuple(row["event_order"].split()) for row in sequence_table} == dict(enumerate(EVENT_SEQUENCES, 1))


def test_summary_includes_zero_retained_layouts_and_matches_all_candidate_counts(generated):
    output = generated["output"]
    summary = generated["summary"]
    candidates = read_csv(output / "candidates.csv")
    layout_rows = read_csv(output / "concrete_layout_summary.csv")
    grouped = defaultdict(list)
    for row in candidates:
        grouped[row["trial_id"]].append(row)
    assert {row["trial_id"] for row in layout_rows} == set(grouped)
    assert len(layout_rows) == summary["concrete_layout_count"] == 9
    for row in layout_rows:
        actual = grouped[row["trial_id"]]
        accepted = sum(int(candidate["accepted"]) for candidate in actual)
        assert int(row["candidate_count"]) == len(actual) == 4
        assert int(row["accepted_count"]) == accepted
        assert int(row["rejected_count"]) == len(actual) - accepted
        assert float(row["acceptance_rate"]) == pytest.approx(accepted / len(actual))
        counts = Counter(candidate["class"] for candidate in actual)
        assert all(int(row[f"{kind}_count"]) == counts[kind] for kind in (*CLASSES, "mixed"))
    assert any(row["accepted_count"] == "0" for row in layout_rows)
    assert summary["seed"] == 42
    assert summary["candidates_per_layout"] == 4
    assert summary["candidate_count"] == len(candidates) == 36
    assert summary["accepted_count"] == sum(int(row["accepted"]) for row in candidates)
    assert summary["rejected_count"] == summary["candidate_count"] - summary["accepted_count"]
    assert summary["optimal_sequence_records"] == len(read_csv(output / "optimal_sequences.csv"))
    for kind in CLASSES:
        rows = [row for row in candidates if row["source_class"] == kind]
        layouts = [row for row in layout_rows if row["source_class"] == kind]
        stats = summary["classes"][kind]
        assert stats["concrete_layout_count"] == len(layouts)
        assert stats["candidate_count"] == len(rows)
        assert stats["accepted_count"] == sum(int(row["accepted"]) for row in rows)
        assert stats["rejected_count"] == len(rows) - stats["accepted_count"]
        assert stats["acceptance_rate"] == pytest.approx(stats["accepted_count"] / len(rows))
        assert stats["zero_retained_layout_count"] == sum(row["accepted_count"] == "0" for row in layouts)
        counts = Counter(row["class"] for row in rows)
        assert stats["actual_class_counts"] == {name: counts[name] for name in (*CLASSES, "mixed")}
    assert json.loads((output / "summary.json").read_text(encoding="utf-8")) == summary
    assert (output / "grid_layout.json").read_bytes() == LAYOUT_PATH.read_bytes()


def test_seed_is_reproducible_and_subset_selection_preserves_each_layout_stream(generated):
    work, source = generated["work"], generated["source"]
    repeated, changed = work / "repeat", work / "changed_seed"
    generate_tasks(LAYOUT_PATH, source, repeated, candidates_per_layout=4, seed=42)
    generate_tasks(LAYOUT_PATH, source, changed, candidates_per_layout=4, seed=43)
    tables = ("candidates", *CLASSES, "optimal_sequences", "sequences", "concrete_layout_summary")
    for name in tables:
        assert (repeated / f"{name}.csv").read_bytes() == (generated["output"] / f"{name}.csv").read_bytes()
    assert (changed / "candidates.csv").read_bytes() != (repeated / "candidates.csv").read_bytes()

    subset_source, subset_output = work / "subset_source", work / "subset_output"
    write_source(subset_source, [row for row in generated["rows"] if row["trial_id"] in ("519", "2", "194")])
    generate_tasks(LAYOUT_PATH, subset_source, subset_output, candidates_per_layout=4, seed=42)
    fields = ["class", "accepted", "player_row", "player_col", *[field for event in EVENTS for field in (f"{event}_row", f"{event}_col")]]
    complete = {(row["trial_id"], row["variant"]): tuple(row[field] for field in fields) for row in read_csv(repeated / "candidates.csv")}
    subset = {(row["trial_id"], row["variant"]): tuple(row[field] for field in fields) for row in read_csv(subset_output / "candidates.csv")}
    assert len(subset) == 12
    assert all(complete[key] == value for key, value in subset.items())


def test_source_classification_must_match_the_current_map(generated):
    source = generated["work"] / "wrong_map_source"
    write_source(source, generated["rows"])
    summary_path = source / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["layout_sha256"] = "0" * 64
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="地图不一致"):
        generate_tasks(LAYOUT_PATH, source, generated["work"] / "wrong_map_output", candidates_per_layout=4, seed=42)

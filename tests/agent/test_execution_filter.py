"""历史单目标模型回归测试（legacy_agent）。"""

"""初态执行期望与按原类别保留任务的筛选规则。"""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cognitivemap.legacy_agent import SCHEMAS, SCHEMA_UNITS, SRController
from cognitivemap.legacy_agent.normative import (
    build_initial_values, build_navigation_steps, build_normative_values,
)
from cognitivemap.task import DeliveryEnv


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/maps/rooms_center_001"
EVENTS = ("A1", "A2", "A3", "B1", "B2", "B3")
spec = importlib.util.spec_from_file_location("filter_execution_tasks", ROOT / "script/filter_execution_tasks.py")
filtering = importlib.util.module_from_spec(spec)
spec.loader.exec_module(filtering)


@pytest.mark.parametrize("layout", [(0, 2, 4, 1, 3, 6), (1, 3, 4, 2, 5, 6)])
@pytest.mark.parametrize("cost", [0, 0.02, 1])
def test_initial_recursion_matches_full_state_values(layout, cost):
    neighbors = ((1,), (0, 2, 3), (1,), (1, 4, 5), (3,), (3, 6), (5,))
    sr = SRController()
    sr.reset(neighbors)
    steps = build_navigation_steps(sr)
    env = SimpleNamespace(
        start_pos=0, targets=dict(zip(EVENTS, layout)), completion_bonus=100, step_cost=0.1,
    )
    values = build_normative_values(env, sr, steps, cognitive_cost=cost)
    for start in range(len(neighbors)):
        env.start_pos = start
        actual = build_initial_values(env, sr, steps, cognitive_cost=cost)
        np.testing.assert_allclose(actual, values[start, 0], rtol=0, atol=1e-10)


def test_initial_package_commits_to_delivery_and_charges_each_interaction():
    distances = np.abs(np.arange(9)[:, None] - np.arange(9))
    env = SimpleNamespace(
        start_pos=0, targets=dict(zip(EVENTS, (1, 2, 5, 8, 3, 6))),
        completion_bonus=100, step_cost=0.1,
    )
    sr = SimpleNamespace(get_goal_values=lambda pos, targets: -distances[pos, targets].astype(float))
    # Package: 0→A1(1)→B1(8)→A3(5)→B3(6)→A2(2)→B2(3)。
    # Batch: 0→1→2→5→6→8→3；Free: 0→1→2→3→5→6→8。
    steps = np.asarray([17, 13, 8]) + 6
    penalties = np.asarray([3, 2, 6]) * 0.02
    np.testing.assert_allclose(
        build_initial_values(env, sr, distances), 100 - 0.1 * steps - penalties,
    )


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_sources(path, groups):
    path.mkdir()
    fields = next(row.keys() for rows in groups.values() for row in rows)
    for kind in ("package", "batch", "free"):
        with (path / f"{kind}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(groups[kind])


def small_row(task_id, kind, positions):
    cells = [(row, col) for row in range(1, 4) for col in range(1, 4)]
    return {
        "task_id": str(task_id), "layout_id": str(task_id // 10),
        "trial_id": str(task_id), "class": kind, "source_class": kind,
        "player_row": "2", "player_col": "2",
        **{f"{name}_{axis}": str(value)
           for name, index in zip(EVENTS, positions)
           for axis, value in zip(("row", "col"), cells[index])},
    }


def test_filter_keeps_source_rows_and_summaries_match_actual_execution(tmp_path, small_layout):
    positions = {
        "free": (7, 5, 6, 2, 3, 8),
        "package": (6, 1, 0, 3, 2, 7),
        "batch": (1, 6, 3, 7, 8, 5),
    }
    kinds = ("package", "batch", "free")
    groups = {
        kind: [small_row(10 * (i + 1), kind, positions[kind]),
               small_row(10 * (i + 1) + 1, kind, positions[kinds[(i + 1) % 3]])]
        for i, kind in enumerate(kinds)
    }
    source, output = tmp_path / "source", tmp_path / "output"
    write_sources(source, groups)
    before = {path.name: path.read_bytes() for path in source.iterdir()}
    summary = filtering.filter_tasks(source, output, small_layout)
    audit = read_rows(output / "audit.csv")
    assert summary["source_count"] == 6
    assert summary["accepted_count"] == summary["rejected_count"] == 3
    assert summary["step_cost"] == 0.1 and summary["cognitive_cost"] == 0.02
    assert summary["schemas"] == list(SCHEMAS) and summary["cognitive_units"] == SCHEMA_UNITS
    assert json.loads((output / "summary.json").read_text()) == summary
    assert (output / "grid_layout.json").read_bytes() == small_layout.read_bytes()
    for kind, rows in groups.items():
        path = source / f"{kind}.csv"
        assert path.read_bytes() == before[path.name]
        assert summary["source_files_sha256"][path.name] == hashlib.sha256(before[path.name]).hexdigest()
        assert read_rows(output / path.name) == rows[:1]
        stats = summary["classes"][kind]
        assert (stats["source_count"], stats["accepted_count"], stats["strict_mismatch_count"], stats["tie_count"]) == (2, 1, 1, 0)
        assert stats["rejected_count"] == 1 and stats["acceptance_rate"] == 0.5
        assert stats["source_trial_count"] == 2 and stats["accepted_trial_count"] == 1
        assert stats["source_layout_count"] == stats["accepted_layout_count"] == 1
    for row in audit:
        env = DeliveryEnv(small_layout, next(item for rows in groups.values() for item in rows if item["task_id"] == row["task_id"]))
        sr = SRController()
        sr.reset(env.neighbors)
        expected = build_normative_values(env, sr, build_navigation_steps(sr))[env.start_pos, 0]
        for i, kind in enumerate(kinds):
            assert float(row[f"{kind}_return"]) == pytest.approx(expected[i])
            assert float(row[f"{kind}_return"]) == pytest.approx(
                100 - 0.1 * float(row[f"{kind}_steps"]) - 0.02 * SCHEMA_UNITS[SCHEMAS[i]],
            )
        source_index = SCHEMAS.index(row["source_schema"])
        assert float(row["margin"]) == pytest.approx(expected[source_index] - np.delete(expected, source_index).max())
        assert bool(int(row["accepted"])) == (int(row["task_id"]) % 10 == 0)


def test_filter_rejects_all_ties_without_relabelling(tmp_path, small_layout):
    positions = (0, 7, 8, 6, 3, 1)
    groups = {kind: [small_row(i, kind, positions)] for i, kind in enumerate(("package", "batch", "free"), 1)}
    source, output = tmp_path / "source", tmp_path / "output"
    write_sources(source, groups)
    summary = filtering.filter_tasks(source, output, small_layout, step_cost=0.3, cognitive_cost=0)
    assert summary["step_cost"] == 0.3 and summary["cognitive_cost"] == 0
    assert summary["accepted_count"] == 0 and summary["rejected_count"] == 3
    for kind in groups:
        assert read_rows(output / f"{kind}.csv") == []
        stats = summary["classes"][kind]
        assert stats["tie_count"] == 1 and stats["strict_mismatch_count"] == 0
    for row in read_rows(output / "audit.csv"):
        assert row["best_schemas"] == "+".join(SCHEMAS)
        assert row["accepted"] == "0" and abs(float(row["margin"])) < 1e-10


def test_real_free_trials_filter_execution_mismatch_without_using_model_predictions(tmp_path):
    selected = {}
    with (BASE / "structure_tasks/free.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["task_id"] in {"169033", "106618"}:
                selected[row["task_id"]] = row
            if len(selected) == 2:
                break
    assert len(selected) == 2
    groups = {}
    for kind in ("package", "batch"):
        with (BASE / f"structure_tasks/{kind}.csv").open(encoding="utf-8", newline="") as file:
            groups[kind] = [next(csv.DictReader(file))]
    groups["free"] = list(selected.values())
    source, output = tmp_path / "source", tmp_path / "output"
    write_sources(source, groups)
    filtering.filter_tasks(source, output, BASE / "grid_layout.json")
    assert read_rows(output / "free.csv") == [selected["106618"]]
    audit = {row["task_id"]: row for row in read_rows(output / "audit.csv")}
    for task_id, expected in (("169033", [85.94, 89.36, 89.28]), ("106618", [85.14, 88.96, 89.48])):
        row = audit[task_id]
        np.testing.assert_allclose([float(row[f"{kind}_return"]) for kind in ("package", "batch", "free")], expected)
    assert audit["169033"]["best_schemas"] == "Batch" and audit["169033"]["accepted"] == "0"
    assert audit["106618"]["best_schemas"] == "Free" and audit["106618"]["accepted"] == "1"

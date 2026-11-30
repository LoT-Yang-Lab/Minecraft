"""格子题库报告的精确收益比较、布局去重及失败重试。"""

import csv
import hashlib
import json

import pytest

from script.exp1_cell_task_selection.step3_select_and_summarize import COST_DIRS, select_and_summarize


def make_inputs(directory):
    # 两个不同的有编号任务共享 level2；改变配对后，IV 的任务仍可共享相同的 level3。
    tasks = [
        (12, 0, 100, 1000, "2-2-2", "I", "Package"),
        (8, 1, 100, 1000, "2-2-2", "I", "Package"),
        (3, 2, 101, 1000, "2-2-2", "IV", "Package"),
        (44, 3, 104, 1003, "3-2-1", "VII", "Batch"),
        (99, 4, 105, 1011, "3-2-1", "VI", "Package"),
    ]
    path = directory / "theoretical_pool.csv"
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows([
            ("level0", "level1", "level2", "level3", "region_occupancy", "structure_group", "shortest_pattern"),
            *tasks,
        ])
    pool_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    (directory / "sampling_manifest.json").write_text(json.dumps({
        "pool_sha256": pool_hash, "map_sha256": "test-map", "retained_tasks": len(tasks),
    }))
    for cost, name in COST_DIRS.items():
        target_dir = directory / name
        target_dir.mkdir()
        (target_dir / "execution_manifest.json").write_text(json.dumps({
            "theoretical_pool_sha256": pool_hash, "map_sha256": "test-map", "item_cost": float(cost),
            "step_cost": 0.1, "task_count": len(tasks), "executions": 3 * len(tasks),
            "conditions": ["Basic", "Package", "Batch"],
        }))
        with (target_dir / "task_executions.csv").open("w", newline="") as stream:
            wr = csv.writer(stream)
            wr.writerow(("level0", "condition", "sequence", "pattern", "n_steps", "V"))
            for level0, *_, target in tasks:
                # 44 号任务在零成本时并列，正成本时 Batch 严格胜出 0.02。
                v_batch = "1.02" if level0 == 44 and cost == "0.02" else "1.00"
                v_package = "1.20" if target == "Package" else "1.00"
                basic = "Package" if level0 == 99 else "Mixed"
                wr.writerows((
                    (level0, "Basic", "", basic, 10, "1.00"),
                    (level0, "Package", "", "Package", 10, v_package),
                    (level0, "Batch", "", "Batch", 10, v_batch),
                ))


def test_candidate_summary_by_cost_and_physical_ids(tmp_path):
    make_inputs(tmp_path)
    report_dir = tmp_path / "report"
    rows = select_and_summarize(tmp_path, report_dir)
    lookup = {(r["item_cost"], r["region_occupancy"], r["structure_group"], r["shortest_pattern"]): r for r in rows}
    totals = lookup["0", "2-2-2", "ALL", "Package"]
    assert [totals[k] for k in ("n_level0", "n_level1", "n_level2", "n_level3")] == [3, 3, 2, 1]
    assert lookup["0", "3-2-1", "VII", "Batch"]["n_level0"] == 0
    assert str(lookup["0.02", "3-2-1", "VII", "Batch"]["advantage_min"]) == "0.02"
    with (tmp_path / "item_cost_0/package_candidates.csv").open() as stream:
        selected = list(csv.DictReader(stream))
    assert [r["level0"] for r in selected] == ["12", "8", "3"]
    assert selected[-1]["reserved_for_probe"] == "True"
    assert "| XI ·" in (report_dir / "structure_summary.md").read_text()


def test_report_refuses_incomplete_and_mismatched_runs(tmp_path):
    make_inputs(tmp_path)
    report_dir = tmp_path / "report"
    path = tmp_path / "item_cost_0p02/task_executions.csv"
    original = path.read_text()
    first, last = original.splitlines(keepends=True)[1], original.splitlines(keepends=True)[-1]
    for broken in (original.replace(first, first.replace("12,", "8,"), 1), original + last, original[:-len(last)]):
        path.write_text(broken)
        with pytest.raises(ValueError):
            select_and_summarize(tmp_path, report_dir)
        assert not (tmp_path / "item_cost_0/package_candidates.csv").exists()

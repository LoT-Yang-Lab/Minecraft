"""核验高优势任务的统一收益规则与固定block课程的数据边界。"""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import pytest

from cognitivemap.task.optimal import CLASSES
from script.build_high_gain_tasks import GAIN_FIELDS, build_dataset
from script.build_task_blocks import MASTER_COUNTS, SCHEDULES, build_blocks


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_source(path, train_counts=None, validation_count=210, reward_cases=None):
    """构造无需SR/距离重算的源收益快照，保留额外字段检查完整原行来源。"""
    path.mkdir()
    train_counts = train_counts or {kind: count + 20 for kind, count in MASTER_COUNTS.items()}
    split = {"train_layout_ids": [1, 2, 3, 4], "validation_layout_ids": [11, 12, 13, 14],
             "test_layout_ids": [21, 22], "rule": "测试用固定布局边界"}
    metadata = {"step_cost": 0.5, "cost_range": [0, 0.1], "cognitive_cost": 0.1,
                "completion_bonus": 100, "gamma_sr": 0.95, "navigation_goal_reward": 10,
                "execution_rule": "保留源执行定义", "class_rule": "保留源类别定义",
                "player_rule": "保留其他源规则", "class_counts": {"stale": 1},
                "candidate_count": 12345, "excluded_count": 12000,
                "exclusion_reasons": {"old_stage": 12000}, "robust_class_counts": {"old_stage": 350},
                "structure_counts": {"old_stage": 400}, "execution_counts": {"package": {"accepted": 30}},
                "optimal_sequence_records": 40000, "occupancy_layout_count": 1680}
    (path / "summary.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    (path / "split.json").write_text(json.dumps(split, ensure_ascii=False), encoding="utf-8")
    (path / "grid_layout.json").write_text('{"测试地图快照": true}\n', encoding="utf-8")
    task_id = 0
    for kind_index, kind in enumerate(CLASSES):
        rows = []
        if reward_cases is None:
            specs = [(part, slot, (100, 60, 20))
                     for part, count in (("train", train_counts[kind]), ("validation", validation_count), ("test", 3))
                     for slot in range(count)]
        else:
            specs = [("train", slot, rewards) for slot, rewards in enumerate(reward_cases[kind])]
        for part, slot, (best, second, third) in specs:
            task_id += 1
            rewards = {kind: best, CLASSES[(kind_index + 1) % 3]: second,
                       CLASSES[(kind_index + 2) % 3]: third}
            layouts = split[f"{part}_layout_ids"]
            rows.append({"task_id": task_id, "layout_id": layouts[slot % len(layouts)],
                         "split": part, "class": kind, "robust_class": kind, "structure_class": kind,
                         "greedy_best_mode": kind, "source_payload": f"保留任务{task_id}",
                         **{f"greedy_reward_{mode}": rewards[mode] for mode in CLASSES}})
        write_rows(path / f"{kind}.csv", rows)
    return path


@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    work = tmp_path_factory.mktemp("task_blocks")
    source = write_source(work / "source")
    gain = work / "gain"
    gain_summary = build_dataset(source, gain)
    blocks = work / "blocks"
    block_summary = build_blocks(gain, blocks)
    return work, source, gain, blocks, gain_summary, block_summary


def test_high_gain_uses_runner_up_for_all_classes_and_strict_threshold(tmp_path):
    # 最佳/第二/第三名按每类循环映射；第三名更差不能把恰好20%的任务救回。
    cases = {kind: [(100, 70, 1), (100, 80, -100), (100, 81, -100),
                    (0, -2, -3), (-1, -2, -3), (50, 39, -100),
                    (48, 38.4, -100), (0.1, 0.08, -1)] for kind in CLASSES}
    source = write_source(tmp_path / "source", reward_cases=cases)
    output = tmp_path / "gain"
    summary = build_dataset(source, output, min_ratio=0.2)
    assert summary["class_counts"] == {kind: 2 for kind in CLASSES}
    assert summary["candidate_count"] == summary["source_task_count"] == 24
    assert summary["accepted_count"] == 6 and summary["excluded_count"] == 18
    for kind_index, kind in enumerate(CLASSES):
        original = read_rows(source / f"{kind}.csv")
        rows = read_rows(output / f"{kind}.csv")
        assert [row["task_id"] for row in rows] == [original[0]["task_id"], original[5]["task_id"]]
        assert [float(row["best_reward"]) for row in rows] == [100, 50]
        assert [float(row["second_reward"]) for row in rows] == [70, 39]
        assert [float(row["relative_gain"]) for row in rows] == [0.3, 0.22]
        assert {row["second_mode"] for row in rows} == {CLASSES[(kind_index + 1) % 3]}


def test_high_gain_preserves_source_rows_metadata_and_layout_split(datasets):
    _, source, gain, _, summary, _ = datasets
    original_summary = json.loads((source / "summary.json").read_text())
    split = json.loads((source / "split.json").read_text())
    for name in ("step_cost", "cost_range", "cognitive_cost", "execution_rule", "class_rule", "player_rule"):
        assert summary[name] == original_summary[name]
    assert summary["source_stage_summary"] == original_summary
    for name in ("exclusion_reasons", "robust_class_counts", "structure_counts", "execution_counts",
                 "optimal_sequence_records", "occupancy_layout_count"):
        assert name not in summary
    for name in ("grid_layout.json", "split.json"):
        assert (gain / name).read_bytes() == (source / name).read_bytes()
    total = 0
    for kind in CLASSES:
        original = {row["task_id"]: row for row in read_rows(source / f"{kind}.csv")}
        rows = read_rows(gain / f"{kind}.csv")
        assert len(rows) == len(original) == summary["class_counts"][kind]
        for row in rows:
            assert {key: value for key, value in row.items() if key not in GAIN_FIELDS} == original[row["task_id"]]
            assert int(row["layout_id"]) in split[f"{row['split']}_layout_ids"]
        for part in ("train", "validation", "test"):
            assert summary["split_class_counts"][part][kind] == sum(row["split"] == part for row in rows)
        total += len(rows)
    assert summary["task_count"] == total
    assert summary["layout_coverage"]["train"]["selected_layout_count"] == 4
    for path, expected in summary["input_sha256"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected


def test_blocks_have_shared_prefixes_unique_train_tasks_and_fixed_validation(datasets):
    _, _, gain, output, _, summary = datasets
    master = read_rows(output / "master.csv")
    blocks = read_rows(output / "blocks.csv")
    validation = read_rows(output / "validation.csv")
    assert len(master) == summary["master_row_count"] == 3600
    assert len(blocks) == summary["schedule_row_count"] == 8400
    assert len(validation) == summary["validation_task_count"] == 600
    assert Counter(row["class"] for row in validation) == {kind: 200 for kind in CLASSES}
    originals = {row["task_id"]: row for kind in CLASSES for row in read_rows(gain / f"{kind}.csv")}
    validation_ids = {row["task_id"] for row in validation}
    assert len(validation_ids) == len(validation)
    for row in validation:
        assert row == originals[row["task_id"]] and row["split"] == "validation"
    for row in master:
        assert {key: value for key, value in row.items() if key not in ("block", "kind_index")} == originals[row["task_id"]]
        assert row["split"] == "train" and row["task_id"] not in validation_ids
    assert not {row["layout_id"] for row in master} & {row["layout_id"] for row in validation}
    for block in range(1, 21):
        block_master = [row for row in master if int(row["block"]) == block]
        assert Counter(row["class"] for row in block_master) == MASTER_COUNTS
        assert len({row["task_id"] for row in block_master}) == 180
        for schedule, counts in SCHEDULES.items():
            rows = [row for row in blocks if int(row["block"]) == block and row["schedule"] == schedule]
            assert len(rows) == sum(counts.values())
            assert [int(row["trial"]) for row in rows] == list(range(1, len(rows) + 1))
            assert Counter(row["phase"] for row in rows) == counts
            for kind, count in counts.items():
                prefix = [row for row in block_master if row["class"] == kind][:count]
                phase_rows = [row for row in rows if row["phase"] == kind]
                assert [row["task_id"] for row in phase_rows] == [row["task_id"] for row in prefix]
                assert [int(row["phase_trial"]) for row in phase_rows] == list(range(1, count + 1))
                assert all(row["class"] == row["phase"] for row in phase_rows)
    assert summary["within_block_duplicate_task_count"] == 0
    assert summary["layout_overlap_counts"] == {"train_validation": 0}
    assert summary["task_overlap_counts"] == {"train_validation": 0}
    assert summary["cross_block_reused_task_count"] > 0
    for name in ("grid_layout.json", "split.json"):
        assert (output / name).read_bytes() == (gain / name).read_bytes()


def test_seed_reproduces_outputs_and_validation_is_independent_of_block_count(datasets):
    work, source, gain, output, _, _ = datasets
    gain_again = work / "gain_again"
    build_dataset(source, gain_again)
    for name in ("package.csv", "batch.csv", "free.csv", "summary.json"):
        assert (gain / name).read_bytes() == (gain_again / name).read_bytes()
    repeated = work / "repeated"
    build_blocks(gain, repeated)
    for name in ("master.csv", "blocks.csv", "validation.csv", "summary.json"):
        assert (output / name).read_bytes() == (repeated / name).read_bytes()
    fewer = work / "fewer"
    build_blocks(gain, fewer, n_blocks=2)
    assert (output / "validation.csv").read_bytes() == (fewer / "validation.csv").read_bytes()
    master = read_rows(output / "master.csv")
    assert read_rows(fewer / "master.csv") == [row for row in master if int(row["block"]) <= 2]
    first = [row["task_id"] for row in master if row["block"] == "1"]
    second = [row["task_id"] for row in master if row["block"] == "2"]
    assert first != second and set(first) != set(second)
    changed = work / "changed"
    build_blocks(gain, changed, n_blocks=2, seed=1)
    assert (fewer / "master.csv").read_bytes() != (changed / "master.csv").read_bytes()
    assert (fewer / "validation.csv").read_bytes() != (changed / "validation.csv").read_bytes()


@pytest.mark.parametrize("part,actual,required", [("train", 29, 30), ("validation", 199, 200)])
def test_capacity_shortage_reports_actual_and_required_without_replacement(tmp_path, part, actual, required):
    train_counts = {kind: count for kind, count in MASTER_COUNTS.items()}
    if part == "train":
        train_counts["package"] = actual
    source = write_source(tmp_path / "source", train_counts=train_counts,
                          validation_count=actual if part == "validation" else 200)
    gain = tmp_path / "gain"
    build_dataset(source, gain)
    with pytest.raises(ValueError, match=f"{part}/package容量不足：实际{actual}，需求{required}"):
        build_blocks(gain, tmp_path / "blocks")
    assert not (tmp_path / "blocks").exists()


@pytest.mark.parametrize("corruption", ["split", "class", "reward"])
def test_high_gain_rejects_source_split_or_label_inconsistency(tmp_path, corruption):
    source = write_source(tmp_path / "source")
    rows = read_rows(source / "package.csv")
    if corruption == "split":
        rows[0]["split"] = "validation"
        message = "split与源占位布局划分不一致"
    elif corruption == "class":
        rows[0]["greedy_best_mode"] = "batch"
        message = "class与greedy_best_mode不一致"
    else:
        rows[0]["greedy_reward_batch"] = "101"
        message = "与实际最高收益不一致"
    write_rows(source / "package.csv", rows)
    with pytest.raises(ValueError, match=message):
        build_dataset(source, tmp_path / "gain")

"""从高优势任务构造共享前缀的固定训练block及独立固定validation。"""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.build_classification_dataset import sample_layouts
from script.build_high_gain_tasks import CLASSES, DATASETS, _load_source, _sha256, _write_csv


MASTER_COUNTS = {"package": 30, "batch": 60, "free": 90}
SCHEDULES = {
    "p30_b30": {"package": 30, "batch": 30},
    "p30_b60": {"package": 30, "batch": 60},
    "p30_b30_f30": {"package": 30, "batch": 30, "free": 30},
    "p30_b60_f90": {"package": 30, "batch": 60, "free": 90},
}
BLOCK_FIELDS = ("block", "schedule", "trial", "phase", "phase_trial", "task_id", "layout_id", "class", "relative_gain")


def build_blocks(source_dir=DATASETS / "high_gain", output_dir=DATASETS / "blocks",
                 n_blocks=20, validation_per_class=200, seed=0):
    """block内按类无放回；block间独立重抽，四种课程共享同block前缀。"""
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    if n_blocks < 1 or validation_per_class < 1 or seed < 0:
        raise ValueError("n_blocks、validation_per_class必须为正整数，seed必须非负")
    source_summary, _, fields, frames = _load_source(source_dir)
    if "relative_gain" not in fields:
        raise ValueError("源任务缺少relative_gain，请先运行build_high_gain_tasks.py")
    available = {
        part: {kind: [row for row in rows if row["split"] == part] for kind, rows in frames.items()}
        for part in ("train", "validation")
    }
    capacity = {part: {kind: len(rows) for kind, rows in kinds.items()} for part, kinds in available.items()}
    for part, quotas in (("train", MASTER_COUNTS), ("validation", {kind: validation_per_class for kind in CLASSES})):
        for kind, required in quotas.items():
            if capacity[part][kind] < required:
                raise ValueError(f"{part}/{kind}容量不足：实际{capacity[part][kind]}，需求{required}（不放回抽样）")

    # block编号从1开始，编号0专门用于validation，使两类抽样随机流互不依赖。
    validation = []
    for kind_index, kind in enumerate(CLASSES):
        validation.extend(sample_layouts(available["validation"][kind], validation_per_class,
                                         np.random.default_rng([seed, 0, kind_index])))
    master, blocks, per_block = [], [], {}
    for block in range(1, n_blocks + 1):
        chosen = {}
        for kind_index, kind in enumerate(CLASSES):
            chosen[kind] = sample_layouts(available["train"][kind], MASTER_COUNTS[kind],
                                          np.random.default_rng([seed, block, kind_index]))
            master.extend({**row, "block": block, "kind_index": index}
                          for index, row in enumerate(chosen[kind], 1))
        block_rows = [row for rows in chosen.values() for row in rows]
        per_block[str(block)] = {
            "task_count": len(block_rows), "class_counts": dict(MASTER_COUNTS),
            "layout_count": len({row["layout_id"] for row in block_rows}),
            "duplicate_task_count": len(block_rows) - len({row["task_id"] for row in block_rows}),
        }
        for schedule, counts in SCHEDULES.items():
            trial = 0
            for kind, count in counts.items():
                for phase_trial, row in enumerate(chosen[kind][:count], 1):
                    trial += 1
                    blocks.append({"block": block, "schedule": schedule, "trial": trial,
                                   "phase": kind, "phase_trial": phase_trial,
                                   **{name: row[name] for name in ("task_id", "layout_id", "class", "relative_gain")}})

    train_layouts = {row["layout_id"] for row in master}
    validation_layouts = {row["layout_id"] for row in validation}
    master_ids = {row["task_id"] for row in master}
    validation_ids = {row["task_id"] for row in validation}
    layout_overlap = len(train_layouts & validation_layouts)
    task_overlap = len(master_ids & validation_ids)
    if layout_overlap or task_overlap:
        raise ValueError("抽样结果的train与validation出现布局或任务重叠")
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "master.csv", master, [*fields, "block", "kind_index"])
    _write_csv(output_dir / "blocks.csv", blocks, BLOCK_FIELDS)
    _write_csv(output_dir / "validation.csv", validation, fields)
    for name in ("grid_layout.json", "split.json"):
        shutil.copyfile(source_dir / name, output_dir / name)
    source_names = ("summary.json", "split.json", "grid_layout.json", *(f"{kind}.csv" for kind in CLASSES))
    output_names = ("master.csv", "blocks.csv", "validation.csv", "split.json", "grid_layout.json")
    summary = {
        "source_dataset_kind": "blocks",
        "params": {"n_blocks": n_blocks, "validation_per_class": validation_per_class, "seed": seed},
        "n_blocks": n_blocks, "validation_per_class": validation_per_class, "seed": seed,
        "master_class_counts_per_block": dict(MASTER_COUNTS),
        "master_row_count": len(master), "schedule_row_count": len(blocks),
        "validation_task_count": len(validation),
        "validation_class_counts": dict(Counter(row["class"] for row in validation)),
        "schedules": {name: {"phase_counts": counts, "trial_count": sum(counts.values())}
                      for name, counts in SCHEDULES.items()},
        "source_capacity": capacity, "blocks": per_block,
        "train_layout_count": len(train_layouts), "validation_layout_count": len(validation_layouts),
        "layout_overlap_counts": {"train_validation": layout_overlap},
        "task_overlap_counts": {"train_validation": task_overlap},
        "within_block_duplicate_task_count": sum(item["duplicate_task_count"] for item in per_block.values()),
        "cross_block_reused_task_count": len(master) - len(master_ids),
        "source_dir": str(source_dir.resolve()), "source_min_ratio": source_summary.get("min_ratio"),
        "sampling_rule": "仅从源train每block按布局轮转无放回抽Package30/Batch60/Free90；block间独立重抽并允许复用；同block四种课程复用各类前缀",
        "validation_rule": "所有block和课程共享同一份validation；仅从源validation按类固定无放回抽样，与train占位布局隔离",
        "index_rule": "block、kind_index、trial、phase_trial均从1开始；kind_index是master中每类内部序号；phase为类别名称",
        "random_rule": "train随机流为[seed,block,kind_index]，block从1开始；validation为[seed,0,kind_index]，随机流中的类别序号从0开始",
        "input_sha256": {str((source_dir / name).resolve()): _sha256(source_dir / name) for name in source_names},
        "code_sha256": {str(path.resolve()): _sha256(path) for path in
                        (Path(__file__), ROOT / "script/build_classification_dataset.py",
                         ROOT / "script/build_high_gain_tasks.py")},
        "output_sha256": {name: _sha256(output_dir / name) for name in output_names},
    }
    for name in ("step_cost", "cost_range", "cognitive_cost", "completion_bonus", "gamma_sr",
                 "navigation_goal_reward", "cognitive_units", "tie_rtol", "tie_atol", "execution_rule", "class_rule"):
        if name in source_summary:
            summary[name] = source_summary[name]
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DATASETS / "high_gain")
    parser.add_argument("--output-dir", type=Path, default=DATASETS / "blocks")
    parser.add_argument("--n-blocks", type=int, default=20)
    parser.add_argument("--validation-per-class", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    summary = build_blocks(args.source_dir, args.output_dir, args.n_blocks, args.validation_per_class, args.seed)
    print(f"{summary['n_blocks']}个block；master {summary['master_row_count']}行；"
          f"课程 {summary['schedule_row_count']}行；固定validation {summary['validation_task_count']}任务；输出：{args.output_dir}")


if __name__ == "__main__":
    main()

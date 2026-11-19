"""按三模式实际收益的相对优势，筛出不改变原标签的高优势任务。"""

import argparse
import csv
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import shutil

from cognitivemap.task.optimal import CLASSES


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/maps/rooms_center_001"
DATASETS = BASE / "task_datasets"
PARTS = ("train", "validation", "test")
GAIN_FIELDS = ("best_reward", "second_reward", "second_mode", "relative_gain")


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _load_source(source_dir):
    """核验标签、任务唯一性及源占位布局边界，不重新计算类别。"""
    summary = json.loads((source_dir / "summary.json").read_text(encoding="utf-8"))
    split = json.loads((source_dir / "split.json").read_text(encoding="utf-8"))
    layout_sets = {part: set(split[f"{part}_layout_ids"]) for part in PARTS}
    if any(layout_sets[a] & layout_sets[b] for i, a in enumerate(PARTS) for b in PARTS[i + 1:]):
        raise ValueError("源split.json的train、validation、test占位布局存在重叠")
    layout_parts = {layout_id: part for part, ids in layout_sets.items() for layout_id in ids}
    frames, fields, seen = {}, None, set()
    required = {"task_id", "layout_id", "class", "split", "greedy_best_mode",
                *(f"greedy_reward_{kind}" for kind in CLASSES)}
    for kind in CLASSES:
        with (source_dir / f"{kind}.csv").open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            current_fields = reader.fieldnames or []
            if not required <= set(current_fields):
                raise ValueError(f"{kind}.csv缺少字段：{sorted(required - set(current_fields))}")
            if fields is None:
                fields = current_fields
            elif fields != current_fields:
                raise ValueError("三类源CSV字段及顺序必须一致")
            frames[kind] = list(reader)
        for row in frames[kind]:
            task_id = row["task_id"]
            if task_id in seen:
                raise ValueError(f"源任务编号重复：{task_id}")
            seen.add(task_id)
            if row["class"] != kind or row["greedy_best_mode"] != kind:
                raise ValueError(f"任务{task_id}的文件类别、class与greedy_best_mode不一致")
            if layout_parts.get(int(row["layout_id"])) != row["split"]:
                raise ValueError(f"任务{task_id}的split与源占位布局划分不一致")
    return summary, split, fields, frames


def build_dataset(source_dir=DATASETS / "base", output_dir=DATASETS / "high_gain", min_ratio=0.2):
    """保留Rbest>0且(Rbest-Rsecond)/Rbest严格大于阈值的原任务。"""
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    if not math.isfinite(min_ratio) or min_ratio < 0:
        raise ValueError("min_ratio必须是有限的非负数")
    source_summary, split, source_fields, source_frames = _load_source(source_dir)
    frames = {kind: [] for kind in CLASSES}
    for kind, rows in source_frames.items():
        for row in rows:
            rewards = {mode: float(row[f"greedy_reward_{mode}"]) for mode in CLASSES}
            if not all(math.isfinite(value) for value in rewards.values()):
                raise ValueError(f"任务{row['task_id']}存在非有限收益")
            modes = sorted(CLASSES, key=rewards.get, reverse=True)
            best_reward, second_reward = rewards[modes[0]], rewards[modes[1]]
            if rewards[kind] != best_reward:
                raise ValueError(f"任务{row['task_id']}的greedy_best_mode与实际最高收益不一致")
            if best_reward <= 0:
                continue
            relative_gain = (best_reward - second_reward) / best_reward
            # 只在严格阈值判定时使用源十进制值，避免恰好20%被浮点误收。
            best_decimal = Decimal(row[f"greedy_reward_{modes[0]}"])
            second_decimal = Decimal(row[f"greedy_reward_{modes[1]}"])
            if best_decimal - second_decimal > Decimal(str(min_ratio)) * best_decimal:
                frames[kind].append({**row, "best_reward": best_reward,
                                     "second_reward": second_reward, "second_mode": modes[1],
                                     "relative_gain": relative_gain})

    output_dir.mkdir(parents=True, exist_ok=True)
    output_fields = [name for name in source_fields if name not in GAIN_FIELDS] + list(GAIN_FIELDS)
    for kind, rows in frames.items():
        _write_csv(output_dir / f"{kind}.csv", rows, output_fields)
    for name in ("grid_layout.json", "split.json"):
        shutil.copyfile(source_dir / name, output_dir / name)
    selected = [row for rows in frames.values() for row in rows]
    split_class_counts = {
        part: {kind: sum(row["split"] == part for row in rows) for kind, rows in frames.items()}
        for part in PARTS
    }
    layout_coverage = {
        part: {
            "source_layout_count": len(split[f"{part}_layout_ids"]),
            "selected_layout_count": len({row["layout_id"] for row in selected if row["split"] == part}),
            "class_layout_counts": {
                kind: len({row["layout_id"] for row in rows if row["split"] == part})
                for kind, rows in frames.items()
            },
        }
        for part in PARTS
    }
    source_names = ("summary.json", "split.json", "grid_layout.json", *(f"{kind}.csv" for kind in CLASSES))
    output_names = ("split.json", "grid_layout.json", *(f"{kind}.csv" for kind in CLASSES))
    source_task_count = sum(map(len, source_frames.values()))
    metadata_names = (
        "step_cost", "cost_range", "cognitive_cost", "completion_bonus", "gamma_sr",
        "navigation_goal_reward", "tie_rtol", "tie_atol", "cognitive_units", "classes",
        "layout_path", "layout_sha256", "player_rule", "structure_rule", "cost_rule",
        "class_rule", "robust_rule", "execution_rule", "free_rule", "id_rule",
    )
    summary = {
        **{name: source_summary[name] for name in metadata_names if name in source_summary},
        "source_dataset_kind": "high_gain",
        "pool_description": f"第二阶段以base三类已通过任务为候选，按Rbest>0且(Rbest-Rsecond)/Rbest严格大于{min_ratio:g}筛选；本层候选、通过和排除数量仅对应优势筛选，base阶段完整统计见source_stage_summary；保留所有通过行，不均衡抽样",
        "source_dir": str(source_dir.resolve()), "min_ratio": min_ratio,
        "source_stage_summary": source_summary,
        "source_task_count": source_task_count, "candidate_count": source_task_count,
        "source_class_counts": {kind: len(rows) for kind, rows in source_frames.items()},
        "task_count": len(selected), "accepted_count": len(selected),
        "excluded_count": source_task_count - len(selected),
        "class_counts": {kind: len(rows) for kind, rows in frames.items()},
        "split_class_counts": split_class_counts, "layout_coverage": layout_coverage,
        "layout_count": len({row["layout_id"] for row in selected}),
        "class_layout_counts": {kind: len({row["layout_id"] for row in rows}) for kind, rows in frames.items()},
        "duplicate_task_count": 0,
        "filter_rule": "只使用源任务三模式实际期望净收益；Rbest>0且(Rbest-Rsecond)/Rbest>min_ratio；三类统一比较第二名，不重新分类，不使用学习参数",
        "input_sha256": {str((source_dir / name).resolve()): _sha256(source_dir / name) for name in source_names},
        "code_sha256": {str(Path(__file__).resolve()): _sha256(Path(__file__))},
        "output_sha256": {name: _sha256(output_dir / name) for name in output_names},
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DATASETS / "base")
    parser.add_argument("--output-dir", type=Path, default=DATASETS / "high_gain")
    parser.add_argument("--min-ratio", type=float, default=0.2)
    args = parser.parse_args()
    summary = build_dataset(args.source_dir, args.output_dir, args.min_ratio)
    print(f"高优势任务：{summary['class_counts']}；严格阈值>{args.min_ratio}；输出：{args.output_dir}")


if __name__ == "__main__":
    main()

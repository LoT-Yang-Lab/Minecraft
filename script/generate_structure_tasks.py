"""从纯类具体布局随机生成格子任务，精确复核最优结构后筛选。"""

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from cognitivemap.task.grid import build_grid, build_grid_distances
from cognitivemap.task.optimal import CLASSES, EVENTS, EVENT_SEQUENCES, SEQUENCE_TYPES, classify_task


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LAYOUT = ROOT / "data/maps/rooms_center_001/grid_layout.json"


def generate_tasks(layout_path, source_dir, output_dir, candidates_per_layout=20, seed=42):
    """逐个具体布局无放回采样，保留全部最优顺序仍属原纯类的任务。"""
    layout_path, source_dir, output_dir = Path(layout_path), Path(source_dir), Path(output_dir)
    layout_hash = hashlib.sha256(layout_path.read_bytes()).hexdigest()
    source_summary = json.loads((source_dir / "summary.json").read_text(encoding="utf-8"))
    if source_summary["layout_sha256"] != layout_hash:
        raise ValueError("具体布局与地图不一致，请先对当前地图运行 classify_room_tasks.py")
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    grid = build_grid(layout)
    cells, distances = build_grid_distances(grid)
    indices = {tuple(pos): i for i, pos in enumerate(cells)}
    room_cells = {
        room: [indices[tuple(pos)] for pos in np.argwhere(grid == int(room[1:]))]
        for room in layout["rooms"]
    }
    player = layout["rooms"][layout["player_room"]]
    start = indices[tuple(player)]
    powers = [9**i for i in range(len(EVENTS))]
    classes = {
        kind: {
            "concrete_layout_count": 0,
            "candidate_count": 0,
            "accepted_count": 0,
            "rejected_count": 0,
            "acceptance_rate": 0.0,
            "zero_retained_layout_count": 0,
            "actual_class_counts": {name: 0 for name in (*CLASSES, "mixed")},
        }
        for kind in CLASSES
    }
    fields = [
        "task_id", "layout_id", "pairing_id", "trial_id", "variant", "source_class", "class", "accepted",
        "player_row", "player_col",
        *[field for event in EVENTS for field in (event, f"{event}_row", f"{event}_col")],
        "min_moves", "total_steps", "min_package", "min_batch", "min_free", "optimal_count", "optimal_types",
    ]
    layout_fields = [
        "layout_id", "pairing_id", "trial_id", "source_class", "candidate_count", "accepted_count",
        "rejected_count", "acceptance_rate", *[f"{name}_count" for name in (*CLASSES, "mixed")],
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(layout_path, output_dir / "grid_layout.json")
    task_id = 0
    sequence_records = 0
    occupancy_ids = set()
    source_hashes = {}
    with ExitStack() as stack:
        writers = {}
        for name in ("candidates", *CLASSES):
            file = stack.enter_context((output_dir / f"{name}.csv").open("w", encoding="utf-8", newline=""))
            writers[name] = csv.DictWriter(file, fieldnames=fields)
            writers[name].writeheader()
        file = stack.enter_context((output_dir / "optimal_sequences.csv").open("w", encoding="utf-8", newline=""))
        sequence_writer = csv.DictWriter(file, fieldnames=["task_id", "sequence_id"])
        sequence_writer.writeheader()
        file = stack.enter_context((output_dir / "concrete_layout_summary.csv").open("w", encoding="utf-8", newline=""))
        layout_writer = csv.DictWriter(file, fieldnames=layout_fields)
        layout_writer.writeheader()
        for kind in CLASSES:
            source_path = source_dir / f"{kind}.csv"
            source_hashes[source_path.name] = hashlib.sha256(source_path.read_bytes()).hexdigest()
            with source_path.open(encoding="utf-8", newline="") as file:
                concrete_layouts = sorted(csv.DictReader(file), key=lambda row: int(row["trial_id"]))
            stats = classes[kind]
            for source in concrete_layouts:
                ids = {name: int(source[name]) for name in ("layout_id", "pairing_id", "trial_id")}
                occupancy_ids.add(ids["layout_id"])
                stats["concrete_layout_count"] += 1
                rng = np.random.default_rng([seed, ids["trial_id"]])
                codes = rng.choice(9 ** len(EVENTS), size=candidates_per_layout, replace=False)
                accepted_count = 0
                actual_counts = Counter()
                for variant, code in enumerate(codes, 1):
                    task_id += 1
                    code = int(code)
                    targets = {
                        event: room_cells[source[event]][code // power % 9]
                        for event, power in zip(EVENTS, powers)
                    }
                    result = classify_task(distances, start, targets)
                    optimal_ids = result.pop("optimal_sequence_ids")
                    accepted = int(result["class"] == kind)
                    row = {
                        "task_id": task_id, **ids, "variant": variant, "source_class": kind,
                        "accepted": accepted, "player_row": player[0], "player_col": player[1], **result,
                    }
                    row["optimal_types"] = "+".join(result["optimal_types"])
                    for event in EVENTS:
                        r, c = cells[targets[event]]
                        row.update({event: source[event], f"{event}_row": int(r), f"{event}_col": int(c)})
                    writers["candidates"].writerow(row)
                    actual_counts[result["class"]] += 1
                    if accepted:
                        writers[kind].writerow(row)
                        sequence_writer.writerows({"task_id": task_id, "sequence_id": i} for i in optimal_ids)
                        sequence_records += len(optimal_ids)
                        accepted_count += 1
                stats["candidate_count"] += candidates_per_layout
                stats["accepted_count"] += accepted_count
                stats["zero_retained_layout_count"] += int(accepted_count == 0)
                for name, count in actual_counts.items():
                    stats["actual_class_counts"][name] += count
                layout_writer.writerow({
                    **ids, "source_class": kind, "candidate_count": candidates_per_layout,
                    "accepted_count": accepted_count, "rejected_count": candidates_per_layout - accepted_count,
                    "acceptance_rate": accepted_count / candidates_per_layout,
                    **{f"{name}_count": actual_counts[name] for name in (*CLASSES, "mixed")},
                })
    for stats in classes.values():
        stats["rejected_count"] = stats["candidate_count"] - stats["accepted_count"]
        stats["acceptance_rate"] = stats["accepted_count"] / stats["candidate_count"] if stats["candidate_count"] else 0.0
    accepted_count = sum(stats["accepted_count"] for stats in classes.values())
    summary = {
        "seed": seed,
        "candidates_per_layout": candidates_per_layout,
        "occupancy_layout_count": len(occupancy_ids),
        "concrete_layout_count": sum(stats["concrete_layout_count"] for stats in classes.values()),
        "candidate_count": task_id,
        "accepted_count": accepted_count,
        "rejected_count": task_id - accepted_count,
        "optimal_sequence_records": sequence_records,
        "classes": classes,
        "layout_path": str(layout_path.resolve()),
        "layout_sha256": layout_hash,
        "source_dir": str(source_dir.resolve()),
        "source_files_sha256": source_hashes,
        "generator": "script/generate_structure_tasks.py",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "classifier_sha256": hashlib.sha256((ROOT / "src/cognitivemap/task/optimal.py").read_bytes()).hexdigest(),
        "player_rule": "固定在 L10（S）中心；坐标从零开始",
        "sampling_rule": "每个具体布局无放回均匀采样六目标的9^6种局部格子组合；随机流由seed和trial_id决定",
        "acceptance_rule": "全部最优事件顺序属于原纯类才保留；异类和跨类并列不保留、不改投其他类别",
        "cost_rule": "真实四邻接移动步数，另加六次交互；不计认知成本",
        "id_rule": "layout_id为占位布局，trial_id为具体布局，task_id为候选具体任务；筛选后task_id允许有空洞",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "sequences.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["sequence_id", "event_order", "type"])
        writer.writeheader()
        writer.writerows({"sequence_id": i, "event_order": " ".join(events), "type": kind}
                         for i, (events, kind) in enumerate(zip(EVENT_SEQUENCES, SEQUENCE_TYPES), 1))
    table = "\n".join(
        f"| {kind} | {stats['concrete_layout_count']} | {stats['candidate_count']} | {stats['accepted_count']} | "
        f"{stats['acceptance_rate']:.2%} | {stats['zero_retained_layout_count']} |"
        for kind, stats in classes.items()
    )
    readme = f"""# 随机格子具体任务

运行入口：`python script/generate_structure_tasks.py`。所有任务共用固定地图，player位于S中心。
占位布局用layout_id标识，具体布局用trial_id标识，随机位置的具体任务用task_id标识。
每个纯类具体布局生成{candidates_per_layout}个候选，种子为{seed}。候选均匀无放回采样，不补采或配平类别。
逐任务精确比较90条合法顺序，仅保留全部最优顺序仍属于原纯类的任务；允许同类并列最优。

| 来源类别 | 具体布局 | 候选 | 保留 | 通过率 | 零保留具体布局 |
|---|---:|---:|---:|---:|---:|
{table}

候选共{task_id}个，保留{accepted_count}个。拒绝的候选不会转入其他类别。

- candidates.csv：全部候选，source_class为来源类别，class为复核类别，accepted为0或1。
- package.csv、batch.csv、free.csv：通过筛选的任务，字段与candidates.csv一致。
- optimal_sequences.csv、sequences.csv：保留任务的全部最优顺序引用及90条顺序定义。
- concrete_layout_summary.csv：每个具体布局的候选数、保留数及实际类别计数，包含零保留布局。
- summary.json、grid_layout.json：复现参数、来源指纹及固定地图快照。

player_row/player_col与六目标的*_row/*_col均为从零开始的整体地图坐标。
各事件的原名称字段（例如A1）保存所属房间（例如L3）。位置由房间与配对约束确定，目标互不重叠。
task_id覆盖全部候选，筛选后的各类文件允许编号不连续。六次交互计入total_steps，不影响最优结构类别。
本脚本只生成和筛选任务，不执行Agent训练。
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-path", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument("--source-dir", type=Path, help="具体布局分类目录，默认布局旁的room_structure_datasets")
    parser.add_argument("--output-dir", type=Path, help="具体任务输出目录，默认布局旁的structure_tasks")
    parser.add_argument("--candidates-per-layout", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    source_dir = args.source_dir or args.layout_path.parent / "room_structure_datasets"
    output_dir = args.output_dir or args.layout_path.parent / "structure_tasks"
    summary = generate_tasks(args.layout_path, source_dir, output_dir, args.candidates_per_layout, args.seed)
    print(f"已处理{summary['concrete_layout_count']}个具体布局，生成{summary['candidate_count']}个候选，保留{summary['accepted_count']}个具体任务")
    for kind, stats in summary["classes"].items():
        print(f"  {kind}: {stats['accepted_count']}/{stats['candidate_count']}，通过率{stats['acceptance_rate']:.2%}，零保留布局{stats['zero_retained_layout_count']}个")
    print(f"结果目录：{output_dir.resolve()}")


if __name__ == "__main__":
    main()

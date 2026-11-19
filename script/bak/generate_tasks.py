"""从全部具体房间布局生成格子候选，不按旧结构类别筛选。"""

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from cognitivemap.task.grid import build_grid
from cognitivemap.task.optimal import EVENTS


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAP = ROOT / "data/maps/rooms_center_001"


def generate_tasks(layout_path, source_dir, output_dir, candidates_per_layout=20, seed=42):
    """每个具体布局无放回采样局部位置；保留全部来源类别与候选。"""
    layout_path, source_dir, output_dir = Path(layout_path), Path(source_dir), Path(output_dir)
    source_path = source_dir / "trials.csv"
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    grid = build_grid(layout)
    room_cells = {room: np.argwhere(grid == int(room[1:])) for room in layout["rooms"]}
    player = layout["rooms"][layout["player_room"]]
    with source_path.open(encoding="utf-8", newline="") as file:
        trials = sorted(csv.DictReader(file), key=lambda row: int(row["trial_id"]))
    fields = [
        "task_id", "layout_id", "pairing_id", "trial_id", "variant", "structure_class",
        "player_row", "player_col",
        *[field for event in EVENTS for field in (event, f"{event}_row", f"{event}_col")],
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(layout_path, output_dir / "grid_layout.json")
    counts = Counter()
    with (output_dir / "candidates.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for trial in trials:
            trial_id = int(trial["trial_id"])
            rng = np.random.default_rng([seed, trial_id])
            codes = rng.choice(9 ** len(EVENTS), size=candidates_per_layout, replace=False)
            for variant, code in enumerate(codes, 1):
                row = {
                    "task_id": (trial_id - 1) * candidates_per_layout + variant,
                    **{key: trial[key] for key in ("layout_id", "pairing_id", "trial_id")},
                    "variant": variant, "structure_class": trial["class"],
                    "player_row": player[0], "player_col": player[1],
                }
                for i, event in enumerate(EVENTS):
                    r, c = room_cells[trial[event]][int(code) // (9 ** i) % 9]
                    row.update({event: trial[event], f"{event}_row": int(r), f"{event}_col": int(c)})
                writer.writerow(row)
                counts[trial["class"]] += 1
    summary = {
        "seed": seed, "candidates_per_layout": candidates_per_layout,
        "occupancy_layout_count": len({row["layout_id"] for row in trials}),
        "concrete_layout_count": len(trials), "candidate_count": sum(counts.values()),
        "structure_class_counts": dict(counts),
        "layout_path": str(layout_path.resolve()),
        "layout_sha256": hashlib.sha256(layout_path.read_bytes()).hexdigest(),
        "source_path": str(source_path.resolve()),
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "candidates_sha256": hashlib.sha256((output_dir / "candidates.csv").read_bytes()).hexdigest(),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sampling_rule": "全部具体布局各无放回抽取20个六目标局部格子组合（数量可通过参数修改）；随机流为[seed,trial_id]",
        "classification_rule": "structure_class仅为旧房间结构标签，不限制采样和保留；成本分类由classify_tasks.py完成",
        "player_rule": "固定中心房间中心；行列坐标从零开始",
        "id_rule": "task_id=(trial_id-1)*candidates_per_layout+variant，variant从1开始",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "README.md").write_text(f"""# 完整格子候选任务

从 `{source_path.name}` 的全部 {len(trials)} 个具体布局生成，每个布局 {candidates_per_layout} 个不同格子组合，共 {sum(counts.values())} 个任务。
随机种子为 {seed}，各布局使用独立的 `[seed, trial_id]` 随机流。player 固定在中心房间中心。

`candidates.csv` 保存全部候选。`structure_class` 是原房间最短序列标签，包含 mixed，不作为筛选条件。
分类需运行 `script/classify_tasks.py`，按当前固定执行器的三模式期望步数和冻结成本重新划分。
`summary.json` 保存数量、来源和地图指纹；`grid_layout.json` 是地图快照。
""", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-path", type=Path, default=DEFAULT_MAP / "grid_layout.json")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_MAP / "room_structure_datasets")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MAP / "candidate_tasks")
    parser.add_argument("--candidates-per-layout", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = generate_tasks(args.layout_path, args.source_dir, args.output_dir, args.candidates_per_layout, args.seed)
    print(f"全部 {summary['concrete_layout_count']} 个具体布局生成 {summary['candidate_count']} 个候选，包含旧 mixed 类。")
    print(f"保存到 {args.output_dir}")


if __name__ == "__main__":
    main()

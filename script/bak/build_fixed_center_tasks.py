"""固定十房间地图及中央起点，按唯一最优事件结构保存随机格子任务。"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.task.grid import build_grid, build_grid_distances
from cognitivemap.task.optimal import EVENTS, EVENT_SEQUENCES, SEQUENCE_TYPES
from script.build_normative_tasks import sequence_costs
from script.classify_room_tasks import enumerate_layouts, enumerate_trials

KINDS = ("package", "batch", "mixed")
POSITION_CODES = 9 ** len(EVENTS)
SOURCE_MAP = ROOT / "data/maps/rooms_center_001/grid_layout.json"
DEFAULT_DATASETS = ROOT / "data/maps/rooms_fixed_center_candidates_001"


def classify_costs(costs):
    """返回三类成本的最优类别索引、相对次优优势和跨类别并列标记。"""
    costs = np.asarray(costs)
    ordered = np.sort(costs, axis=1)
    advantage = ordered[:, 1] - ordered[:, 0]
    return costs.argmin(axis=1), advantage, advantage == 0


def build_datasets(output_dir=DEFAULT_DATASETS, samples_per_layout=600, seed=0,
                   force=False, layout_path=SOURCE_MAP):
    """每具体布局无放回随机采样，只排除跨类并列，不作其他筛选。"""
    output_dir, layout_path = Path(output_dir), Path(layout_path)
    sources = (Path(__file__), layout_path, ROOT / "script/classify_room_tasks.py",
               ROOT / "script/build_normative_tasks.py", ROOT / "src/cognitivemap/task/grid.py",
               ROOT / "src/cognitivemap/task/optimal.py")
    config = {"samples_per_layout": samples_per_layout, "seed": seed,
              "source_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in sources}}
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    summary_path = output_dir / "summary.json"
    if summary_path.exists() and not force:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary["config_hash"] != digest:
            raise ValueError("生成参数或源文件改变；请设置force=True重新生成")
        if any(hashlib.sha256((output_dir / name).read_bytes()).hexdigest() != value
               for name, value in summary["output_sha256"].items()):
            raise ValueError("数据文件被修改；请设置force=True重新生成")
        return summary

    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.unlink(missing_ok=True)
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    grid = build_grid(layout)
    cells, distances = build_grid_distances(grid)
    start_position = layout["rooms"]["L10"]
    start = next(i for i, cell in enumerate(cells) if tuple(cell) == tuple(start_position))
    tiles = np.array([np.flatnonzero(grid[tuple(cells.T)] == room) for room in range(1, 10)])
    occupancies = enumerate_layouts()
    layouts = pd.DataFrame(enumerate_trials(occupancies)).rename(columns={"trial_id": "room_trial_id"})
    n = len(layouts) * samples_per_layout
    positions = np.empty((n, 6), dtype=np.int16)
    costs = np.empty((n, 3), dtype=np.int16)
    codes = np.empty(n, dtype=np.int32)
    room_ids = np.repeat(layouts.room_trial_id.to_numpy(dtype=np.int32), samples_per_layout)
    audit = []
    for row in layouts.itertuples(index=False):
        task_slice = slice((row.room_trial_id - 1) * samples_per_layout, row.room_trial_id * samples_per_layout)
        code = np.random.default_rng([seed, row.room_trial_id]).choice(POSITION_CODES, samples_per_layout,
                                                                      replace=False)
        digits = code[:, None] // (9 ** np.arange(len(EVENTS))) % 9
        rooms = np.array([getattr(row, event) for event in EVENTS])
        pos = tiles[rooms[None, :], digits]
        cost = sequence_costs(distances, np.full(samples_per_layout, start), pos)[0]
        winner, _, tied = classify_costs(cost)
        codes[task_slice], positions[task_slice], costs[task_slice] = code, pos, cost
        audit.append({"room_trial_id": row.room_trial_id, "layout_id": row.layout_id,
                      "pairing_id": row.pairing_id, "sampled": samples_per_layout, "tied": int(tied.sum()),
                      **{kind: int(((winner == i) & ~tied).sum()) for i, kind in enumerate(KINDS)}})
        if row.room_trial_id % 1000 == 0:
            print(f"已计算 {row.room_trial_id:,}/{len(layouts):,} 个具体布局", flush=True)

    winner, advantages, tied = classify_costs(costs)
    distribution, reports, counts = [], [], {}
    bins = np.arange(int(advantages.max()) + 1)
    for i, kind in enumerate(KINDS):
        selected = (winner == i) & ~tied
        delta = advantages[selected]
        counts[kind] = int(selected.sum())
        np.savez_compressed(output_dir / f"{kind}.npz",
                            task_id=(room_ids[selected].astype(np.uint64) - 1) * POSITION_CODES
                                    + codes[selected].astype(np.uint64) + 1,
                            room_trial_id=room_ids[selected], position_code=codes[selected],
                            positions=positions[selected], costs=costs[selected], advantage=delta)
        histogram = np.bincount(delta, minlength=len(bins))
        distribution.extend({"kind": kind, "advantage": int(value), "count": int(count),
                             "proportion": float(count / len(delta))} for value, count in zip(bins, histogram))
        reports.append({"kind": kind, "count": len(delta), "share_of_sampled": len(delta) / n,
                        "share_of_retained": len(delta) / int((~tied).sum()),
                        "mean_advantage": float(delta.mean()), "median_advantage": float(np.median(delta)),
                        "p10": float(np.quantile(delta, .1)), "p90": float(np.quantile(delta, .9)),
                        "min": int(delta.min()), "max": int(delta.max())})

    shutil.copyfile(layout_path, output_dir / "grid_layout.json")
    np.save(output_dir / "grid_cells.npy", cells.astype(np.int16))
    np.save(output_dir / "distances.npy", distances.astype(np.int16))
    layouts.to_csv(output_dir / "room_layouts.csv", index=False)
    pd.DataFrame(audit).to_csv(output_dir / "layout_sampling.csv", index=False)
    pd.DataFrame(distribution).to_csv(output_dir / "distribution.csv", index=False)
    pd.DataFrame(reports).to_csv(output_dir / "class_summary.csv", index=False)
    pd.DataFrame({"sequence_id": np.arange(1, len(EVENT_SEQUENCES) + 1),
                  "event_order": [" ".join(order) for order in EVENT_SEQUENCES],
                  "kind": ["mixed" if kind == "free" else kind for kind in SEQUENCE_TYPES]}).to_csv(
                      output_dir / "sequences.csv", index=False)
    settings = {**config, "config_hash": digest, "event_order": list(EVENTS), "class_order": list(KINDS),
                "sequence_counts": {kind: SEQUENCE_TYPES.count("free" if kind == "mixed" else kind)
                                    for kind in KINDS},
                "player_rule": "固定L10中心格；不随机选择起点；L10不放目标。",
                "layout_rule": "外围九房间各最多一个目标；1680占位布局各枚举六种AB配对。",
                "sampling_rule": "每具体布局以default_rng([seed, room_trial_id])从9**6位置码无放回采样。",
                "position_code_rule": "六位九进制，低位至高位对应A1 A2 A3 B1 B2 B3；各房格子按行优先编号0..8。",
                "position_rule": "positions存grid_cells.npy的行索引，依次对应A1 A2 A3 B1 B2 B3。",
                "task_id_rule": "(room_trial_id-1)*9**6+position_code+1；uint64，全局唯一。",
                "cost_rule": "真实四邻接最短移动距离；枚举90条合法事件顺序；不含交互、认知成本、奖金或SR。",
                "class_rule": "三类中唯一最小成本者；跨类别并列丢弃，同类内部多条最优顺序允许。",
                "advantage_rule": "次小类别成本减最小类别成本；全部正优势保留，不另设阈值。",
                "distribution_rule": "各类别内部按任务数归一化；每类proportion之和为1。"}
    (output_dir / "settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    outputs = ["grid_layout.json", "grid_cells.npy", "distances.npy", "room_layouts.csv", "layout_sampling.csv",
               "distribution.csv", "class_summary.csv", "sequences.csv", "settings.json",
               *(f"{kind}.npz" for kind in KINDS)]
    summary = {"config_hash": digest, "total_tasks": n, "retained_tasks": int((~tied).sum()),
               "tied_tasks": int(tied.sum()), "class_counts": counts, "layout_count": len(occupancies),
               "concrete_layout_count": len(layouts), "samples_per_layout": samples_per_layout, "seed": seed,
               "player_room": "L10", "player_position": start_position, "player_index": start,
               "walkable_cells": len(cells), "grid_shape": list(grid.shape), "event_order": list(EVENTS),
               "class_order": list(KINDS), "class_summary": reports, "settings": settings,
               "output_sha256": {name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
                                 for name in outputs}, "elapsed_seconds": time.perf_counter() - started}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATASETS)
    parser.add_argument("--samples-per-layout", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layout-path", type=Path, default=SOURCE_MAP)
    parser.add_argument("--force", action="store_true")
    result = build_datasets(**vars(parser.parse_args()))
    print(f"候选{result['total_tasks']:,}；保留{result['retained_tasks']:,}；并列丢弃{result['tied_tasks']:,}")

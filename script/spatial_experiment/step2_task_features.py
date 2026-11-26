"""第二步：按指定优势提取区域候选题，保存起点与六个任务点的房间及格子距离。"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from script.organization_experiment.common import POSITIONS, load_world
from script.spatial_experiment.step1_screen_tasks import DATA_DIR, REGIONS, ROUTE_CLASSES
from script.task_screening.step2_task_features import PAIRS, POINTS, task_distance_features


def extract_features(data_dir, advantage):
    """每个区域一份文件，按任务编号保存。两个模板和各竞争路线的成本与距离特征逐行对齐。"""
    if advantage < 0:
        raise ValueError("优势步数须为非负整数")
    data_dir = Path(data_dir)
    trials = pd.read_csv(data_dir / "region_trials.csv.gz")
    eligible = trials.loc[
        trials.optimal_sequence_count.eq(1) & trials.outcome.isin(REGIONS)
        & trials.advantage_steps.eq(advantage)
    ]
    candidates = eligible.sort_values("task_id")
    if not candidates.task_id.is_unique:
        raise ValueError("同一任务不能重复进入候选集")

    world, start = load_world()
    positions = candidates[list(POSITIONS)].to_numpy(dtype=int)
    room, cell = task_distance_features(world, start, positions)
    columns = np.array([f"{POINTS[i]}-{POINTS[j]}" for i, j in PAIRS])
    minimum_columns = [f"min_{label}" for label in ROUTE_CLASSES]
    destination = data_dir / f"advantage_{advantage}"
    destination.mkdir(exist_ok=True)
    for region in REGIONS:
        mask = candidates.outcome.eq(region).to_numpy()
        group = candidates.loc[mask]
        np.savez_compressed(
            destination / f"{region.lower()}.npz",
            task_ids=group.task_id.to_numpy(), layout_ids=group.layout_id.to_numpy(),
            positions=positions[mask], templates=group.template.to_numpy(dtype=str),
            template_regions=group.template_region.to_numpy(dtype=str),
            min_actions=group[minimum_columns].to_numpy(dtype=float),
            optimal_sequence_count=group.optimal_sequence_count.to_numpy(dtype=int),
            room_hops=room[mask], cell_steps=cell[mask], feature_columns=columns,
        )
        print(f"{region}：{len(group):,} 个候选，{group.layout_id.nunique():,} 个房间布局。")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="第一步生成的分类结果目录")
    parser.add_argument("--advantage", type=int, required=True, help="首先清理该区域节省的确切步数")
    args = parser.parse_args()
    extract_features(args.data_dir, args.advantage)

"""在零负载的逐步热图中，每格选最多五个几何差异大的 level2，保存原题。"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from script.exp1_cell_task_selection.plot_level2_step_gap_by_structure import (
    DATA_DIR, GROUPS, GROUP_NAMES, OCCUPANCY_BY_GROUP, STEM, read_step_gaps, representative_mask,
)
from script.exp1_cell_task_selection.step1_sample_and_screen import CELL_FIELDS, cell_layout_ids
from script.exp1_task_selection.experiment_map import MAP_PATH, load_map
from script.task_screening.step1_generate_tasks import cell_distances
from script.task_screening.step2_task_features import ORIGINS, TARGETS, squared_distances

MAX_GAP = 12
PER_CELL = 5
CELL_KEY = ["structure_group", "step_gap"]
TASK_COLUMNS = [
    "region_occupancy", "structure_group", "structure_name", "step_gap", "selection_rank",
    "level0", "level1", "level2", "level3", "start_cell", *CELL_FIELDS,
    "basic_steps", "package_steps", "batch_steps", "nearest_selected_rms", "same_geometry_as_another",
]


def select_by_distance(level2_ids, features, limit=PER_CELL):
    """返回入选布局的行下标。RMS 同分时一律取最小的未选 level2。"""
    if limit < 1:
        raise ValueError("每格名额必须为正")
    order = np.argsort(level2_ids, kind="stable")
    if len(order) <= limit:
        return order

    # 从最小编号出发，取距它最远的一点作首选，再取距首选最远的一点。
    # 只查询到一个锚点的距离，每个 RMS 都已在六种整对换名中取最小值。
    points = np.ascontiguousarray(features[order], dtype=np.float32)
    from_seed = squared_distances(points, points[:1])[:, 0]
    selected = [int(np.argmax(from_seed))]
    nearest = np.full(len(points), np.inf, dtype=np.float32)
    while len(selected) < limit:
        last = selected[-1]
        from_last = squared_distances(points, points[last:last + 1])[:, 0]
        np.minimum(nearest, from_last, out=nearest)
        nearest[last] = -np.inf  # 已选项不再参加，即使余下布局全都同形也不会重复选择。
        selected.append(int(np.argmax(nearest)))
    return order[selected]


def select_layouts(data_dir):
    sample = json.loads((data_dir / "sampling_manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256(MAP_PATH.read_bytes()).hexdigest() != sample["map_sha256"]:
        raise ValueError("计算特征的地图与采样、执行记录不一致")
    room_map = load_map()
    start = sample["start_cell"]
    distance = cell_distances(room_map)
    cost_dir = data_dir / "item_cost_0"

    # 在完整题库中选定每个 level2 的代表，再根据这道具体题的实际步差截取窗口。
    tasks, expected_level2 = read_step_gaps(data_dir, include_task_details=True)
    keep, _, _ = representative_mask(tasks)
    if keep.sum() != expected_level2:
        raise ValueError("代表任务数与采样清单的 level2 总数不符")
    pool = tasks.loc[keep & tasks["step_gap"].between(-MAX_GAP, MAX_GAP)]
    del tasks, keep
    groups = pool.groupby(CELL_KEY, observed=True, sort=False)
    grid = pd.MultiIndex.from_product([GROUPS, range(-MAX_GAP, MAX_GAP + 1)], names=CELL_KEY)
    counts = groups.size().reindex(grid, fill_value=0)
    heatmap = cost_dir / f"{STEM}_exact_abs_le_{MAX_GAP}.csv"
    if heatmap.exists():
        reference = pd.read_csv(heatmap).set_index(CELL_KEY)["level2_count"]
        if not counts.equals(reference.reindex(grid)) or len(reference) != len(counts):
            raise ValueError("重建的候选数与热图的逐格布局数不一致")

    selected_rows = []
    summary_rows = []
    for (group, gap), n in counts.items():
        region, name = OCCUPANCY_BY_GROUP[group], GROUP_NAMES[group]
        n_selected, zero_pairs, min_rms = 0, 0, np.nan
        if n:
            members = groups.get_group((group, gap))
            # 七点顺序为起点、A/B/C、a/b/c。查实验地图的格子最短路得到 21 个特征。
            sites = members.loc[:, list(CELL_FIELDS)].to_numpy()
            points = np.column_stack((np.full(len(sites), start, dtype=np.int32), sites))
            features = distance[points[:, ORIGINS], points[:, TARGETS]]
            indices = select_by_distance(members["level2"].to_numpy(), features)
            chosen = members.iloc[indices]
            n_selected = len(chosen)

            # 对最终入选组计算真实两两 RMS。单题没有邻居；不同 level2 也可能完全同形。
            nearest_rms = np.full(n_selected, np.nan)
            if n_selected > 1:
                pair_sq = squared_distances(features[indices], features[indices])
                zero_pairs = int(np.count_nonzero(np.triu(pair_sq == 0, k=1)))
                np.fill_diagonal(pair_sq, np.inf)
                nearest_rms = np.sqrt(pair_sq.min(axis=1).astype(np.float64))
                min_rms = nearest_rms.min()
            for rank, (record, rms) in enumerate(zip(chosen.to_dict("records"), nearest_rms, strict=True), 1):
                record.update(region_occupancy=region, structure_name=name, start_cell=start, selection_rank=rank,
                              nearest_selected_rms=rms, same_geometry_as_another=bool(rms == 0))
                selected_rows.append(record)
        summary_rows.append((region, group, name, gap, n, n_selected, min_rms, zero_pairs))

    selected = pd.DataFrame(selected_rows, columns=TASK_COLUMNS)
    summary = pd.DataFrame(summary_rows, columns=[
        "region_occupancy", "structure_group", "structure_name", "step_gap",
        "candidate_count", "selected_count", "min_pair_rms", "zero_distance_pairs",
    ])
    if not summary["selected_count"].eq(summary["candidate_count"].clip(upper=PER_CELL)).all():
        raise ValueError("存在未按每格名额选取的布局")
    if not selected.empty:
        level2, level3 = cell_layout_ids(selected.loc[:, list(CELL_FIELDS)].to_numpy(), len(room_map.cells))
        if (not selected["level2"].is_unique or not selected["level2"].eq(level2).all()
                or not selected["level3"].eq(level3).all()
                or not (selected["batch_steps"] - selected["package_steps"]).eq(selected["step_gap"]).all()):
            raise ValueError("入选原题的配对编号、点位编号或实际步差不符")

    output = cost_dir / f"abs_gap_le_{MAX_GAP}_selected_{PER_CELL}"
    output.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output / "selected_tasks.csv", index=False, float_format="%.8f")
    summary.to_csv(output / "cell_summary.csv", index=False, float_format="%.8f")
    print(f"{len(pool):,} 个候选布局，{counts.gt(0).sum()} 个非空格，共选 {len(selected):,} 道具体任务。\n{output}")
    return selected, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="含采样清单和零负载执行表的目录")
    args = parser.parse_args()
    select_layouts(args.data_dir)

"""零负载、每布局抽样 500 题的 Package 候选中，每种可用配送结构选 10 题。"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from script.exp1_cell_task_selection.step1_sample_and_screen import CELL_FIELDS, DATA_DIR, LEVEL1_TABLE
from script.exp1_task_selection.experiment_map import MAP_PATH, load_map
from script.exp1_task_selection.layout_groups import GROUP_NAMES
from script.task_screening.step2_task_features import squared_distances, task_distance_features

# 零负载时每少一次动作多得 0.1。先分配稀有的高优势题；列表保留每个名额。
GAIN_SLOTS = np.array([7, 6, 6, 5, 5, 4, 4, 4, 4, 4])
SEED = 20261129


def select_structure(tasks, room_map, start_cell, rng):
    """每种房间取送点位最多选一次。满足收益配额时，兼顾矩阵覆盖和格子距离。"""
    # 同一格子级 level2 的换名版本可能因 Agent 的并列规则而有不同收益。
    # 仅合并同一优势档的版本；最后保留实测达标的原始 level0。
    tasks = tasks[tasks["gain_steps"].isin(GAIN_SLOTS)].sort_values("level0")
    tasks = tasks.drop_duplicates(["level2", "gain_steps"]).reset_index(drop=True)
    gaps = tasks["gain_steps"].to_numpy()
    site_ids, site = np.unique(tasks["room_level3"], return_inverse=True)
    matrix_ids, matrix = np.unique(tasks["delivery_matrix"], return_inverse=True)
    supports = np.zeros((GAIN_SLOTS.max() + 1, len(site_ids)), dtype=bool)
    supports[gaps, site] = True
    used_sites = np.zeros(len(site_ids), dtype=bool)
    matrix_counts = np.zeros(len(matrix_ids), dtype=int)

    # 七个点（固定起点和六个取送点）给出 21 个格子最短距离。比较时允许整对换名。
    cells = tasks.loc[:, list(CELL_FIELDS)].to_numpy()
    _, features = task_distance_features(room_map, start_cell, cells)
    nearest = np.full(len(tasks), np.inf)
    tie_order = rng.permutation(len(tasks))
    chosen = []
    for slot, gap in enumerate(GAIN_SLOTS):
        eligible = np.flatnonzero((gaps == gap) & ~used_sites[site])
        # 优先较少入选的区域配送矩阵；同等覆盖下选离已选题最远的，最后用固定种子破并列。
        order = np.lexsort((tie_order[eligible], -nearest[eligible], matrix_counts[matrix[eligible]]))
        remaining = GAIN_SLOTS[slot + 1:]
        rejected_sites = set()
        for idx in eligible[order]:
            room = site[idx]
            if room in rejected_sites:
                continue
            used_sites[room] = True
            # 每个余下的优势名额都要能分到一个不同的房间布局。
            # 当前房间一旦会挤掉后面的名额，换同房间的格子任务也无济于事。
            if remaining.size:
                options = csr_matrix(supports[remaining][:, ~used_sites])
                matching = maximum_bipartite_matching(options, perm_type="column")
                if (matching < 0).any():
                    used_sites[room] = False
                    rejected_sites.add(room)
                    continue
            chosen.append(idx)
            matrix_counts[matrix[idx]] += 1
            distances = squared_distances(features, features[[idx]])[:, 0]
            nearest = np.minimum(nearest, distances)
            break
        else:
            raise ValueError("现有房间点位布局不能同时满足 10 题及四档收益配额")
    return tasks.iloc[chosen]


def select_package_tasks(data_dir, room_layouts):
    """衔接第三步候选表与原始房间标签，整份题单选齐后写出。"""
    manifest = json.loads((data_dir / "sampling_manifest.json").read_text(encoding="utf-8"))
    if (hashlib.sha256(MAP_PATH.read_bytes()).hexdigest() != manifest["map_sha256"]
            or hashlib.sha256(room_layouts.read_bytes()).hexdigest() != manifest["level1_sha256"]):
        raise ValueError("地图或房间编号表与生成候选题时的版本不同")
    room_map = load_map()
    directory = data_dir / "item_cost_0"
    candidates = pd.read_csv(directory / "package_candidates.csv")
    gains = candidates[["basic_steps", "batch_steps"]].min(axis=1) - candidates["package_steps"]
    if (not candidates["item_cost"].eq(0).all()
            or not np.allclose(gains / 10, candidates["advantage"], rtol=0, atol=1e-9)):
        raise ValueError("本步骤只适用于零负载、每动作成本 0.1 的实际收益优势")
    candidates["gain_steps"] = gains
    candidates = candidates.loc[gains >= GAIN_SLOTS.min()]

    # 原始房间表的 level2、level3 单列保存，避免与候选表中格子级的同名编号混淆。
    rooms = pd.read_csv(room_layouts, usecols=["level1", "level2", "level3", "delivery_matrix", "kappa"])
    rooms = rooms.rename(columns={"level2": "room_level2", "level3": "room_level3"})
    candidates = candidates.merge(rooms, on="level1", how="left", validate="many_to_one")
    if candidates["room_level3"].isna().any():
        raise ValueError("候选题含未知的 level1 房间布局")

    selection = []
    for group_index, group in enumerate(GROUP_NAMES):
        pool = candidates[candidates["structure_group"] == group]
        if pool.empty:
            print(f"{group}：优势达标候选为 0")
            continue
        rng = np.random.default_rng([SEED, group_index])
        try:
            selected = select_structure(pool, room_map, manifest["start_cell"], rng)
        except ValueError as error:
            raise ValueError(f"结构 {group}：{error}") from error
        selection.append(selected)
        print(f"{group}：入选 {len(selected)} 题，来自 {selected['room_level3'].nunique()} 种房间点位布局")

    table = pd.concat(selection, ignore_index=True)
    output = directory / "advantage_ge_0p4" / "package_10_per_structure.csv"
    output.parent.mkdir(exist_ok=True)
    table.to_csv(output, index=False)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR / "samples_500", help="格子实验数据目录")
    parser.add_argument("--room-layouts", type=Path, default=LEVEL1_TABLE, help="采样所用的房间布局表")
    args = parser.parse_args()
    print(select_package_tasks(args.data_dir, args.room_layouts))

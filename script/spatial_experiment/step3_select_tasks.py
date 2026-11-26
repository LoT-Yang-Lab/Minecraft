"""第三步：在每个有利区域内均衡选择两种模板，并使入选任务的格子距离结构尽量分散。"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from script.organization_experiment.common import POSITIONS
from script.spatial_experiment.step1_screen_tasks import DATA_DIR, REGIONS, ROUTE_CLASSES, TEMPLATES
from script.task_screening.step3_select_tasks import DEFAULT_MIN_ROOM_DISTANCE, nearest_selected, select_tasks


def region_selection_path(directory, n=30, min_room_distance=DEFAULT_MIN_ROOM_DISTANCE):
    """区分不同题数和距离门槛；默认格式与此前导出的区域试题清单一致。"""
    stem = f"selected_{n}_per_region"
    if min_room_distance != DEFAULT_MIN_ROOM_DISTANCE:
        stem += f"_room_{float(min_room_distance)!r}"
    return Path(directory) / f"{stem}.csv"


def select_from_features(data_dir, advantage, n=30, min_room_distance=DEFAULT_MIN_ROOM_DISTANCE):
    """每类选 n 题，各区域独立选择、两模板各占一半。三个区域全部选满才保存题单。"""
    if advantage < 0:
        raise ValueError("优势步数须为非负整数")
    if n < 2 or n % 2:
        raise ValueError("每个区域的题数须为正偶数，以便两种模板各占一半")
    directory = Path(data_dir) / f"advantage_{advantage}"
    groups = []
    with threadpool_limits(limits=1, user_api="blas"):
        for region in REGIONS:
            path = directory / f"{region.lower()}.npz"
            with np.load(path) as tasks:
                if "optimal_sequence_count" not in tasks or not np.all(tasks["optimal_sequence_count"] == 1):
                    raise ValueError(f"{region} 特征文件未通过唯一最优顺序筛选，请重新运行步骤 1、2")
                templates = tasks["templates"]
                if set(templates) != set(TEMPLATES):
                    raise ValueError(f"{region} 的候选未覆盖 {TEMPLATES} 两种模板")
                room, cell = tasks["room_hops"], tasks["cell_steps"]
                try:
                    chosen = select_tasks(room, cell, n, min_room_distance, equal_groups=templates)
                except ValueError as error:
                    raise ValueError(f"{region}（优势 {advantage} 步）：{error}") from error

                # 题单保留原始题号、配对格子和四种路线的成本，可逐题复查区域标签。
                group = pd.DataFrame({
                    "selection_order": np.arange(1, n + 1),
                    "task_id": tasks["task_ids"][chosen], "layout_id": tasks["layout_ids"][chosen],
                })
                group[list(POSITIONS)] = tasks["positions"][chosen]
                group["template"] = templates[chosen]
                group["template_region"] = tasks["template_regions"][chosen]
                group["outcome"] = region
                group["optimal_sequence_count"] = tasks["optimal_sequence_count"][chosen]
                group["advantage_steps"] = advantage
                minima = tasks["min_actions"][chosen]
                for column, label in enumerate(ROUTE_CLASSES):
                    group[f"min_{label}"] = pd.array(minima[:, column], dtype="Int64")

            # 将其他两区和提前离区都算作竞争路线。无法执行的类别无有限成本。
            best = group[f"min_{region}"]
            others = [f"min_{label}" for label in ROUTE_CLASSES if label != region]
            gap = group[others].min(axis=1) - best
            np.testing.assert_array_equal(gap.to_numpy(dtype=int), np.full(n, advantage))
            group["nearest_room_distance"] = nearest_selected(room[chosen])
            group["nearest_cell_distance"] = nearest_selected(cell[chosen])
            groups.append(group)
            print(f"{region}：选中 {n} 题，每种模板 {n // 2} 题；"
                  f"最小房间 RMS {group.nearest_room_distance.min():.4f}，"
                  f"最小格子 RMS {group.nearest_cell_distance.min():.4f}。")

    selection = pd.concat(groups, ignore_index=True)
    output = region_selection_path(directory, n, min_room_distance)
    selection.to_csv(output, index=False)
    parameters = dict(advantage=advantage, n=n, min_room_distance=min_room_distance,
                      optimal_sequence_count=1,
                      per_template={name: n // 2 for name in TEMPLATES})
    output.with_suffix(".json").write_text(json.dumps(parameters, indent=2) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="区域分类结果根目录")
    parser.add_argument("--advantage", type=int, required=True, help="候选任务的确切优势步数")
    parser.add_argument("--n", type=int, default=30, help="每个区域的选题数，两种模板平分")
    parser.add_argument("--min-room-distance", type=float, default=DEFAULT_MIN_ROOM_DISTANCE,
                        help="入选题两两之间的最小房间 RMS")
    args = parser.parse_args()
    print(select_from_features(args.data_dir, args.advantage, args.n, args.min_room_distance))

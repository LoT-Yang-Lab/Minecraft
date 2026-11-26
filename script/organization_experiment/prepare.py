"""核验原题单；从同优势候选中补足通过实际执行条件的三类任务。"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from script.task_screening.step3_select_tasks import nearest_selected, squared_sums
from .audit import B1Auditor
from .common import CATEGORIES, DATA_DIR, POSITIONS, SCREENING_DIR, load_world


def fill_category(category, original, feature_dir, n, min_room_distance, evaluate):
    """保留已通过的原题，按原房间门槛和最远点规则挑选通过执行检验的补题。"""
    with np.load(feature_dir / f"{category.lower()}.npz") as data:
        ids = data["task_ids"]
        candidates = pd.DataFrame(data["positions"], columns=POSITIONS)
        candidates.insert(0, "task_id", ids)
        candidates["layout_id"] = data["layout_ids"]
        for i, name in enumerate(CATEGORIES):
            candidates[f"{name}_min_actions"] = data["min_actions"][:, i]
        candidates["advantage_steps"] = int(original.advantage_steps.iloc[0])
        candidates["category"] = category
        room, cell = data["room_hops"], data["cell_steps"]

    originals = pd.Index(ids).get_indexer(original.task_id)
    if (originals < 0).any() or not ids.size:
        raise ValueError(f"{category} 的题号与候选库不一致。")
    np.testing.assert_array_equal(candidates.iloc[originals][list(POSITIONS)], original[list(POSITIONS)])
    selected = originals[original.passed.to_numpy()].tolist()
    if len(selected) > n:
        raise ValueError("目标题数小于已通过的原题数。")
    nearest_room = np.full(len(ids), np.iinfo(np.int32).max)
    nearest_cell = nearest_room.copy()
    available = np.ones(len(ids), dtype=bool)
    available[originals] = False

    def update_distances(rows):
        if len(rows):
            nearest_room[:] = np.minimum(nearest_room, squared_sums(room, room[rows]).min(axis=1))
            nearest_cell[:] = np.minimum(nearest_cell, squared_sums(cell, cell[rows]).min(axis=1))

    # 以整数平方和实施原房间门槛，包含恰好等于门槛的候选。
    dims = room.shape[1]
    cutoff = math.floor(min_room_distance**2 * dims)
    cutoff += math.sqrt(cutoff / dims) < min_room_distance
    update_distances(selected)
    audited = {}
    extra_checks = []
    while len(selected) < n:
        feasible = np.flatnonzero(available & (nearest_room >= cutoff))
        if not len(feasible):
            raise ValueError(f"{category} 仅取得 {len(selected)} 道合格题，已用尽符合房间门槛的补题。")
        # 格子距离并列时取较小题号。先查一小批可复用的结果，每加入一题即重新排序。
        ranked = feasible[np.lexsort((ids[feasible], -nearest_cell[feasible]))]
        if ranked[0] not in audited:
            batch = [i for i in ranked[:8] if i not in audited]
            result = evaluate(candidates.iloc[batch])
            extra_checks.append(result)
            for i, passed in zip(batch, result.passed, strict=True):
                audited[i] = passed
                if not passed:
                    available[i] = False
            continue
        chosen = ranked[0]
        selected.append(chosen)
        available[chosen] = False
        update_distances([chosen])

    extras = pd.concat(extra_checks, ignore_index=True) if extra_checks else pd.DataFrame()
    verified = pd.concat([original, extras], ignore_index=True).set_index("task_id")
    final = verified.loc[ids[selected]].reset_index()
    final["original_order"] = final.pop("selection_order").astype("Int64")
    final["source"] = np.where(final.original_order.notna(), "original", "replacement")
    final["selection_order"] = np.arange(1, len(final) + 1)
    final["nearest_room_distance"] = nearest_selected(room[selected])
    final["nearest_cell_distance"] = nearest_selected(cell[selected])
    if len(final) > 1 and final.nearest_room_distance.min() < min_room_distance - 1e-12:
        raise ValueError(f"{category} 最终题单未满足房间门槛。")
    return final, extras


def prepare(input_path, output_dir, epsilon_j=0.2, mixed_threshold=0.5):
    params = json.loads(input_path.with_suffix(".json").read_text(encoding="utf-8"))
    tasks = pd.read_csv(input_path)
    n = params["n"]
    if (not tasks.task_id.is_unique or not tasks.advantage_steps.eq(params["advantage"]).all()
            or tasks.category.value_counts().to_dict() != {c: n for c in CATEGORIES}):
        raise ValueError("原始题单的类别、优势或题数与对应配置不一致。")
    world, start = load_world()
    output_dir.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        auditor = B1Auditor(world, start, step_cost=0.1, item_cost=0.)

        def evaluate(rows):
            return auditor.audit_frame(rows, epsilon_j=epsilon_j, mixed_threshold=mixed_threshold)

        original = evaluate(tasks)
        original.to_csv(output_dir / "selected_audit.csv", index=False)
        final_groups, extra_groups = [], []
        for category in CATEGORIES:
            group = original.loc[original.category == category].sort_values("selection_order")
            final, extra = fill_category(category, group, input_path.parent, n,
                                         params["min_room_distance"], evaluate)
            final_groups.append(final)
            if not extra.empty:
                extra_groups.append(extra)
            print(f"{category} 原题通过 {group.passed.sum()}/{n}，最终 {len(final)} 题。", flush=True)
    approved = pd.concat(final_groups, ignore_index=True)
    approved.to_csv(output_dir / "training_tasks.csv", index=False)
    extras = pd.concat(extra_groups, ignore_index=True) if extra_groups else original.iloc[:0].copy()
    extras["used_in_training"] = extras.task_id.isin(approved.task_id)
    extras.to_csv(output_dir / "replacement_audit.csv", index=False)
    info = dict(input_file=input_path.name, **params, epsilon_j=epsilon_j, mixed_threshold=mixed_threshold,
                step_cost=0.1, item_cost=0., beam_width=1, original_count=len(tasks),
                extra_checked=len(extras), extra_used=int(extras.used_in_training.sum()))
    (output_dir / "audit_manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=SCREENING_DIR / "advantage_6/selected_30_per_class.csv")
    cli.add_argument("--output-dir", type=Path, default=DATA_DIR)
    cli.add_argument("--epsilon-j", type=float, default=0.2)
    cli.add_argument("--mixed-threshold", type=float, default=0.5)
    args = cli.parse_args()
    prepare(args.input, args.output_dir, args.epsilon_j, args.mixed_threshold)

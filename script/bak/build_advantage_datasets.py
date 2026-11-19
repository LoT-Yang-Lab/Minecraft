"""从指定近／远条件筛选正优势任务，随机构建三个等量任务池。"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/maps/rooms_center_001"


def build_datasets(source_dir=BASE / "room_task_advantage",
                   output_dir=BASE / "advantage_task_datasets", n_tasks=1200, epsilon=2, seed=0):
    """按Delta>=epsilon筛选，再等概率无放回抽样；保留原始任务信息。"""
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    tasks = pd.read_csv(source_dir / "tasks.csv")
    sources = {"batch": "near_near_far", "package": "far_far_near", "mixed": "far_far_far"}
    filenames = {"batch": "batch_like.csv", "package": "package_like.csv", "mixed": "mixed.csv"}
    names = {"batch": "Batch-like", "package": "Package-like", "mixed": "Mixed"}
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (kind, condition) in enumerate(sources.items()):
        source = tasks.loc[tasks.dataset == condition]
        eligible = source.loc[source[f"delta_{kind}"] >= epsilon]
        rng = np.random.default_rng([seed, index, 1])
        selected = eligible.iloc[rng.choice(len(eligible), size=n_tasks, replace=False)].copy()
        selected["advantage_class"] = kind
        selected.to_csv(output_dir / filenames[kind], index=False)
        rows.append({"pattern": kind, "condition": condition, "file": filenames[kind],
                     "source_tasks": len(source), "eligible_tasks": len(eligible),
                     "selected_tasks": len(selected), "rng_index": index,
                     "concrete_layouts": selected.room_trial_id.nunique(),
                     "occupancy_layouts": selected.layout_id.nunique(),
                     "min_delta": int(selected[f"delta_{kind}"].min()),
                     "median_delta": float(selected[f"delta_{kind}"].median()),
                     "max_delta": int(selected[f"delta_{kind}"].max())})
    pd.DataFrame(rows).to_csv(output_dir / "counts.csv", index=False)
    for filename in ("grid_layout.json", "room_conditions.json", "settings.json"):
        target = "source_settings.json" if filename == "settings.json" else filename
        shutil.copyfile(source_dir / filename, output_dir / target)
    inputs = [source_dir / name for name in ("tasks.csv", "grid_layout.json", "room_conditions.json", "settings.json")]
    summary = {
        "source_dir": str(source_dir.resolve()), "epsilon": epsilon,
        "tasks_per_dataset": n_tasks, "total_tasks": n_tasks * len(sources), "seed": seed,
        "feature_order": ["d_PP", "d_DD", "d_PD"],
        "selection_rule": "每类仅使用指定近／远条件；先筛选对应Delta>=epsilon，再等概率无放回抽取，不按优势大小排序",
        "rng_rule": "np.random.default_rng([seed, rng_index, 1])，rng_index见datasets；保留抽样顺序",
        "cost_rule": "真实格子最短移动步数；三类各自精确最优；不计交互、认知成本、奖金或返程，不使用SR",
        "id_rule": "保留源task_id、sample_id、layout_id、pairing_id、room_trial_id和全部位置、J、Delta；advantage_class仅为实验者筛选标签",
        "split_rule": "尚未划分训练／验证／测试；不同房内任务可能共享占位布局，后续按声明的布局划分规则隔离",
        "coverage_rule": "筛后池的达标率不代表原条件覆盖率；原始覆盖率保留在room_task_advantage/coverage.csv",
        "datasets": rows,
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "output_sha256": {name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
                          for name in filenames.values()},
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    table = "\n".join(f"| {names[row['pattern']]} | {row['condition']} | {row['eligible_tasks']:,} | {row['selected_tasks']:,} | {row['file']} |"
                      for row in rows)
    readme = f"""# 三类客观成本优势任务池

生成入口：`python script/build_advantage_datasets.py`，分析5最后一节也可执行。
固定最低优势ε={epsilon}步，每类随机保留{n_tasks:,}题，共{n_tasks * len(sources):,}题，抽样种子{seed}。

| 行为优势类别 | 来源条件（PP/DD/PD） | 合格题数 | 抽取题数 | 文件 |
|---|---|---:|---:|---|
{table}

## 筛选和抽样

每题的三类成本J是其对应事件结构的最小实际移动步数。
Delta_b=min(另外两类J)−J_b；对应Delta≥{epsilon}才合格。
在全部合格题中等概率无放回抽样，不按优势大小排序，不重新生成房内位置。
类别描述客观最优事件结构，不表示强制Agent调用某个程序。
Mixed为48条合法交错事件顺序，不等于Free程序，也不表示最优类别平局。

## 数据字段

保留源task_id、dataset（来源近／远条件）、layout_id、pairing_id、room_trial_id，
三项平均room距离、player与六目标的房间及格子位置、三个J与Delta和最优顺序记录。
新增advantage_class用于标识任务池。房间索引0—9，player固定房间9（L10）中心；格子坐标从零开始。
当前仍为十房间地图。grid_layout.json和room_conditions.json分别记录实际格子地图与特征房间图。

尚未划分训练／验证／测试，也未做学习。后续应隔离用于选参和最终评估的布局；
相同task_id不能重复分配，不同task_id也可能共享layout_id。
筛选标签、J和Delta供实验者使用，不作为Agent的监督标签或额外奖励。

summary.json保存来源校验和、阈值、种子、抽样规则及每组摘要，counts.csv保存数量与优势范围。
source_settings.json为原客观优势分析配置；本任务池的固定阈值以summary.json为准。
原始条件覆盖率仍从筛前3,000题计算，不用筛后任务池替代。
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=BASE / "room_task_advantage")
    parser.add_argument("--output-dir", type=Path, default=BASE / "advantage_task_datasets")
    parser.add_argument("--n-tasks", type=int, default=1200)
    parser.add_argument("--epsilon", type=float, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    result = build_datasets(args.source_dir, args.output_dir, args.n_tasks, args.epsilon, args.seed)
    for row in result["datasets"]:
        print(f"{row['pattern']}：{row['eligible_tasks']}题合格，已抽取{row['selected_tasks']}题 → {args.output_dir / row['file']}")

"""筛选 3–2–1 条件中优势至少 0.5 的四个训练题库，按占房布局绘制具体任务。"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd

from script.world_executions.step8_plot_structure_members import plot_members


ROOT = Path(__file__).resolve().parents[2]
CONDITION = "per_region_321_max_per_room_2"
SUBSET = "advantage_ge_0p5"
POOLS = {
    "object_tasks": (("Package", "Batch"), ("advantage",)),
    "region_tasks": (("R1", "R2"), ("min_region_advantage", "target_first_advantage")),
}


def prepare(data_dir, figure_dir):
    # 先保存四库题单，保留原始编号、六个实际格子及筛选指标，再开始绘图。
    for directory, (pools, margins) in POOLS.items():
        output = data_dir / SUBSET / directory
        output.mkdir(parents=True, exist_ok=True)
        for pool in pools:
            filename = f"{pool.lower()}_tasks.csv"
            raw = pd.read_csv(data_dir / directory / filename, dtype={"best_target_first_priorities": str})
            tasks = raw[raw[list(margins)].ge(0.5).all(axis=1)]
            if tasks.empty or tasks.world_id.duplicated().any():
                raise ValueError(f"{pool} 题单为空或含重复任务编号")
            tasks.to_csv(output / filename, index=False)

    plot_members(None, figure_dir / "structure_members", data_dir=data_dir / SUBSET)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/world_executions" / CONDITION)
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/world_executions" / CONDITION / SUBSET)
    args = parser.parse_args()
    prepare(args.data_dir, args.figure_dir)

"""每区三个房间任选两个放置取送点，逐题计算 Package、Batch 和 Mixed 的最优成本。"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from script.exp1_non_entry_centers.count_tasks import generate_task_set
from script.exp1_non_entry_centers.optimal_costs import write_cost_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--by-pair-layout", action="store_true", help="整对换号合并，每个取送配对布局计一次")
    args = parser.parse_args()
    directory = ROOT / "data/exp1_entry_allowed_centers"
    name = "optimal_costs_by_pair_layout.html" if args.by_pair_layout else "optimal_costs.html"
    figure = ROOT / "figures/exp1_entry_allowed_centers" / name
    generate_task_set(directory, allow_entry=True)
    write_cost_report(directory / "tasks.csv", figure, "入口房间可放置", by_pair_layout=args.by_pair_layout)

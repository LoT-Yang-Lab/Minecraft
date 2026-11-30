"""在相同区域题库上配对比较训练顺序、学习率和每段长度。"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.world_executions.step9_train_object_sequence import SEED, train

DEFAULT_DATA = ROOT / "data/world_executions/per_region_2_max_per_room_2/region_advantage_ge_0p1"


def run(data_dir, lengths, rates, repeats, seed, workers, *, with_replacement=True):
    """每一段先均匀抽布局，再在布局内均匀抽一道已筛选的题。"""
    sampling = "with_replacement" if with_replacement else "without_replacement"
    for length in lengths:
        design = data_dir / f"region_learning_{length}_{sampling}"
        for reverse in (False, True):
            order = design / "r2_then_r1" if reverse else design
            for alpha in rates:
                output = order if alpha == 0.1 else order / ("alpha_" + str(alpha).replace(".", "p"))
                print(f"{output}，alpha={alpha}", flush=True)
                # 抽题只依赖种子、repeat 和段长；各学习率使用相同排程，反序只交换两整段。
                train(data_dir, output, repeats, length, seed, workers, alpha=alpha, with_replacement=with_replacement,
                      reverse_blocks=reverse, blocks=("R1", "R2"), bank_name="region_tasks", region_measures=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--lengths", type=int, nargs="+", default=[30, 60])
    parser.add_argument("--rates", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--without-replacement", action="store_true", help="每段内均匀抽取不同的占房布局")
    args = parser.parse_args()
    run(args.data_dir, args.lengths, args.rates, args.repeats, args.seed, args.workers,
        with_replacement=not args.without_replacement)

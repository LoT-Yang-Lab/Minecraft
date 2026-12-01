"""并排展示各 λ 的五档题数，以及 Package 和 Batch 各自成本更低的任务比例。"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BANK = ROOT / "data/exp1_non_entry_centers/basic_mixed_lambda_bands"
FIGURE = ROOT / "figures/exp1_non_entry_centers/task_counts_by_lambda_and_band.png"


def draw_counts(ax, counts):
    cmap = LinearSegmentedColormap.from_list("counts", ["#f7f9fa", "#96b8c4"])
    ax.imshow(counts, cmap=cmap, vmin=0, vmax=counts.to_numpy().max(), aspect="auto")
    for (row, col), n in np.ndenumerate(counts.to_numpy()):
        ax.text(col, row, str(n), ha="center", va="center")
    ax.set_yticks(range(len(counts)), ["+2", "+1", "0", "−1", "−2"])
    ax.set_yticks(np.arange(0.5, len(counts) - 1), minor=True)
    ax.grid(axis="y", which="minor", color="white", linewidth=1)
    ax.set_ylabel("Advantage band")
    ax.set_title("Tasks per band  ·  78 per column", loc="left")


def draw_shares(ax, numbers, total):
    colors = {"Package": "#b1d4e1", "Tie": "#e2e3e4", "Batch": "#f1c69b"}
    shares = numbers.div(total, axis="columns")
    x = np.arange(len(total))
    bottom = np.zeros(len(total))
    for mode in ("Batch", "Tie", "Package"):
        heights = shares.loc[mode].to_numpy()
        ax.bar(x, heights, bottom=bottom, width=1, color=colors[mode], linewidth=0)
        for col, (height, n) in enumerate(zip(heights, numbers.loc[mode], strict=True)):
            if n == 0:
                continue
            y = bottom[col] + height / 2
            pct = f"{100 * height:.1f}".removesuffix(".0") + "%"
            if height < 0.05:
                # 2/78 的色块比一行文字还矮，将标注移到正上方，短线仍指向原色块。
                ax.annotate(f"{pct} ({n})", (col, y), xytext=(0, 10),
                            textcoords="offset points", ha="center", va="bottom", fontsize=7.5,
                            arrowprops=dict(arrowstyle="-", lw=0.65, color="#4a5054", shrinkB=0))
            else:
                sep = " " if height < 0.15 else "\n"
                ax.text(col, y, f"{pct}{sep}({n})", ha="center", va="center", fontsize=8)
        bottom += heights
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.set_title("Lower-cost strategy", loc="left")
    ax.legend(handles=[Patch(facecolor=c, label=k) for k, c in colors.items()],
              loc="lower right", bbox_to_anchor=(1, 1.014), borderaxespad=0,
              frameon=False, ncol=3, handlelength=1, handletextpad=0.4,
              columnspacing=0.9, fontsize=9)


def main():
    tables = [pd.read_csv(BANK / f"lambda_{tick / 10:.1f}.csv") for tick in range(11)]
    tasks = pd.concat(tables, ignore_index=True)
    rooms = ["p_a", "p_b", "p_c", "d_a", "d_b", "d_c"]
    if tasks.duplicated(["lambda", *rooms]).any() or tasks.duplicated(["lambda", "delivery_pair_layout_id"]).any():
        raise ValueError("同一 λ 的题库内有重复任务或布局")
    bands = [2, 1, 0, -1, -2]
    counts = pd.crosstab(tasks["advantage_band"], tasks["lambda"]).reindex(bands, fill_value=0)
    summary = pd.read_csv(BANK / "band_summary.csv").set_index("lambda").sort_index()
    expected = summary[[f"n_{band}" for band in bands]].to_numpy().T
    if (counts.columns.tolist() != [tick / 10 for tick in range(11)]
            or not counts.sum().eq(78).all() or not np.array_equal(counts, expected)):
        raise ValueError("各档题数与题库汇总不一致")

    # 直接比较两种程序的最小成本。平局仍计入分母，两种严格占优的分子均不包含它。
    total = tasks.groupby("lambda").size()
    numbers = pd.DataFrame({
        "Package": tasks["vp"].lt(tasks["vb"]).groupby(tasks["lambda"]).sum(),
        "Batch": tasks["vb"].lt(tasks["vp"]).groupby(tasks["lambda"]).sum(),
        "Tie": tasks["vb"].eq(tasks["vp"]).groupby(tasks["lambda"]).sum(),
    }).T
    if not numbers.sum().eq(total).all():
        raise ValueError("有任务缺少可比较的最优成本")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlepad": 9}):
        # 两个面板共用同一行和等宽列，0% 到 100% 的高度与左图五格总高相等。
        fig, (left, right) = plt.subplots(1, 2, figsize=(14.0, 3.6), layout="constrained")
        draw_counts(left, counts)
        draw_shares(right, numbers, total)
        for ax in (left, right):
            ax.set_xlim(-0.5, len(total) - 0.5)
            ax.set_xticks(range(len(total)), [f"{value:.1f}" for value in total.index])
            ax.set_xticks(np.arange(0.5, len(total) - 1), minor=True)
            ax.grid(axis="x", which="minor", color="white", linewidth=1)
            ax.tick_params(which="both", length=0, pad=4)
            ax.spines[:].set_visible(False)
            ax.set_xlabel("Load / step cost (λ)")
        FIGURE.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURE, dpi=200)
        plt.close(fig)
    print(counts.to_string())
    print(numbers.to_string())
    print(FIGURE)


if __name__ == "__main__":
    main()

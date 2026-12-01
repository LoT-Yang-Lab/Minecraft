"""按 λ 分页，比较 Object 在九个训练块中的实际选择与决策前策略概率。"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = Path("exp1_non_entry_centers/object_lambda_learning/learning_rates")
STYLES = {
    0.1: ("#0072B2", "-", "o"),
    0.2: ("#B45A02", "--", "s"),
    0.3: ("#008667", "-.", "^"),
}
MEASURES = (
    ("Observed Package choices", "choice_rate", "choice_low", "choice_high"),
    ("Package probability from Q", "p_before", "p_before_low", "p_before_high"),
)


def draw_page(data, lam):
    """一个 λ 的四个面板共享坐标。顶端数字是各块实际使用的优势档。"""
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.10, top=0.79, wspace=0.12, hspace=0.39)
    fig.text(0.09, 0.951, f"Package choice over training   |   λ = {lam:.1f}",
             fontsize=16, fontweight="semibold")
    repeats = data["n_repeats"].unique()
    if len(repeats) != 1:
        raise ValueError("同一页上每个 trial 应具有相同的独立重复次数")
    fig.text(0.09, 0.909, f"{repeats[0]} repeats   ·   Shading: pointwise 95% CI",
             color="#56636c", fontsize=9)

    orders = (("negative_first", "−2 first"), ("positive_first", "+2 first"))
    for row, (order, label) in enumerate(orders):
        trials = data.loc[data["order"] == order].sort_values("trial")
        blocks = trials.groupby("block").agg(first=("trial", "min"), last=("trial", "max"),
                                              band=("advantage_band", "first"))
        axes[row, 0].set_ylabel(label, fontweight="semibold", labelpad=10)
        for col, (title, center, lower, upper) in enumerate(MEASURES):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(title, fontsize=11, fontweight="semibold", loc="left", pad=23)
            ax.axhline(0.5, color="#8c969e", linestyle=":", linewidth=0.9, zorder=0)
            for block in blocks.itertuples():
                if block.first > 1:
                    ax.axvline(block.first - 0.5, color="#d6dbdf", linewidth=0.65, zorder=0)
                midpoint = (block.first + block.last) / 2
                band_text = f"{block.band:+d}".replace("-", "−") if block.band else "0"
                ax.text(midpoint, 1.025, band_text, transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=8, color="#52606b")
            for alpha, values in trials.groupby("alpha", sort=True):
                color, linestyle, marker = STYLES[alpha]
                x = values["trial"].to_numpy()
                ax.fill_between(x, values[lower].to_numpy(), values[upper].to_numpy(),
                                color=color, alpha=0.12, linewidth=0)
                ax.plot(x, values[center].to_numpy(), color=color, linestyle=linestyle,
                        marker=marker, markevery=6, markersize=3, linewidth=1.35,
                        label=f"α = {alpha:.1f}")
            ax.set(xlim=(0.5, 54.5), ylim=(0, 1), xticks=[1, 6, 12, 18, 24, 30, 36, 42, 48, 54],
                   yticks=[0, .25, .5, .75, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.tick_params(length=3, width=0.7, color="#8c969e", labelsize=8)
            if row == 1:
                ax.set_xlabel("Training trial", fontsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.987, 0.951),
               ncol=3, frameon=False, fontsize=9, handlelength=2.5, columnspacing=1.0)
    fig.text(0.09, 0.019, "Numbers above each panel indicate the training advantage band.",
             fontsize=8, color="#56636c")
    return fig


def plot_timecourses(summary_csv, output_dir):
    """从逐 trial 汇总表导出完整 PDF 与 λ=0.2 的单页 PNG。"""
    summary = pd.read_csv(summary_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    style = {"font.family": "DejaVu Sans", "axes.edgecolor": "#9aa4ab", "axes.linewidth": 0.7,
             "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}
    with plt.rc_context(style), PdfPages(output_dir / "learning_timecourses.pdf") as pdf:
        for lam, data in summary.groupby("lambda", sort=True):
            fig = draw_page(data, lam)
            pdf.savefig(fig)
            if lam == 0.2:
                fig.savefig(output_dir / "learning_timecourse_lambda_0p2.png", dpi=200)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "data" / EXPERIMENT / "timecourse.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures" / EXPERIMENT)
    args = parser.parse_args()
    plot_timecourses(args.summary, args.output_dir)

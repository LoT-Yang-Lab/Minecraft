"""在同一张图上比较 Q 选择概率和实际取送序列，另附跨学习率的 Q 概览。"""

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
ORDERS = {"negative_first": "−2 → +2 → −2", "positive_first": "+2 → −2 → +2"}

# 同一种程序在概率图和行为图中使用相同色相。虚实线也能区分重合的轨迹。
SEQUENCE_STYLES = {
    "Package": ("#216D88", "-"),
    "Batch": ("#B6663D", (0, (4.5, 2.2))),
    "Mixed": ("#706984", (0, (1.2, 1.5))),
}
RATE_STYLES = {
    0.1: ("#69899F", (0, (1.4, 1.6))),
    0.2: ("#AA6D45", (0, (4.5, 2.2))),
    0.3: ("#146B69", "-"),
}


def trial_axis(ax):
    """每六局的块边界用横轴短刻度表示。为 0% 和 100% 的线和区间留出空间。"""
    ax.set(xlim=(.5, 54.5), ylim=(-.05, 1.05), xticks=[1, 18, 36, 54], yticks=[0, .5, 1])
    ax.set_xticks([6 * block + .5 for block in range(1, 9)], minor=True)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(which="minor", length=1.6, width=.45, color="#9DA4A8")
    ax.tick_params(which="major", length=2.4, width=.55, pad=3)
    ax.axhline(.5, color="#E2E4E6", linewidth=.55, zorder=0)


def plot_estimate(ax, trial, mean, low, high, *, label, style):
    """连接逐局均值；色带的上下边界均来自同一时点的 200 次重复。"""
    color, line = style
    ax.fill_between(trial, low, high, color=color, alpha=.15, linewidth=0, zorder=1)
    ax.plot(trial, mean, color=color, linestyle=line, linewidth=1.45,
            solid_capstyle="round", label=label, zorder=2)


def q_page(data, lam):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.95), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.985, bottom=.20, top=.76, wspace=.16)
    fig.suptitle(f"Object choice probability   (λ = {lam:.1f})", x=.5, y=.96)
    for ax, (order, label) in zip(axes, ORDERS.items(), strict=True):
        trial_axis(ax)
        ax.set_title(label, pad=6)
        trials = data.loc[data["order"] == order]
        for alpha, values in trials.groupby("alpha", sort=True):
            values = values.sort_values("trial")
            plot_estimate(ax, values.trial, values.p_before, values.p_before_low, values.p_before_high,
                          label=f"α = {alpha:.1f}", style=RATE_STYLES[alpha])
    # 图例位于第一个面板左下角；开局附近三条轨迹都远高于此处。
    axes[0].legend(loc="lower left", bbox_to_anchor=(.012, .012), borderaxespad=0)
    axes[0].set_ylabel("P(Package)", labelpad=4)
    fig.supxlabel("Trial", y=.052, fontsize=8)
    return fig


def combined_page(q_data, behaviors, lam, alpha):
    """两行对应两种训练顺序。第一列为决策前概率，右侧三列为实际取送序列。"""
    fig = plt.figure(figsize=(8.65, 4.0))
    grid = fig.add_gridspec(2, 5, left=.105, right=.988, bottom=.135, top=.75,
                            width_ratios=[1, .12, 1, 1, 1], wspace=.15, hspace=.25)
    axes = [[fig.add_subplot(grid[row, col]) for col in (0, 2, 3, 4)] for row in range(2)]
    fig.suptitle(f"Reversal learning   (λ = {lam:.1f}, α = {alpha:.1f})", x=.5, y=.977)
    for left, right, label in ((0, 0, "Choice from Q"), (1, 3, "Observed sequences")):
        x0 = axes[0][left].get_position().x0
        x1 = axes[0][right].get_position().x1
        fig.text((x0 + x1)/2, .87, label, ha="center", va="center", size=8.6, weight="semibold")
        fig.add_artist(plt.Line2D([x0, x1], [.844, .844], transform=fig.transFigure,
                                  color="#B4BDC2", linewidth=.55))
    for row, (order, label) in enumerate(ORDERS.items()):
        q = q_data.loc[q_data["order"] == order].sort_values("trial")
        ax = axes[row][0]
        plot_estimate(ax, q.trial, q.p_before, q.p_before_low, q.p_before_high,
                      label="Package", style=SEQUENCE_STYLES["Package"])
        # 两个程序穷尽顶层选择；对置信区间取补集时需交换上、下界。
        plot_estimate(ax, q.trial, 1-q.p_before, 1-q.p_before_high, 1-q.p_before_low,
                      label="Batch", style=SEQUENCE_STYLES["Batch"])
        for col, agent in enumerate(("Basic", "Object", "Location"), start=1):
            part = behaviors.loc[(behaviors["order"] == order) & (behaviors["agent"] == agent)]
            for name, style in SEQUENCE_STYLES.items():
                values = part.loc[part["pattern"] == name].sort_values("trial")
                plot_estimate(axes[row][col], values.trial, values.rate, values.ci_low, values.ci_high,
                              label=name, style=style)
        for col, (ax, name) in enumerate(zip(axes[row], ("Object", "Basic", "Object", "Location"), strict=True)):
            trial_axis(ax)
            ax.tick_params(labelbottom=row == 1, labelleft=col == 0)
            if row == 0:
                ax.set_title(name, pad=4, fontsize=8.5)
        bounds = axes[row][0].get_position()
        fig.text(.023, (bounds.y0 + bounds.y1)/2, label, rotation=90, va="center", ha="center", size=8)
    # Basic 的实际曲线只在 0% 和 100%，共用图例放在中间；略向下避开 50% 的参考线。
    axes[0][1].legend(loc="center", bbox_to_anchor=(.48, .42), facecolor="white",
                      frameon=True, edgecolor="none", framealpha=1)
    fig.supxlabel("Trial", y=.045, fontsize=8)
    return fig


def plot_timecourses(q_csv, behavior_csv, output_dir):
    """保留原结果入口。Q 概览每个 λ 一页，综合图每个 (λ, α) 一页。"""
    q_data = pd.read_csv(q_csv)
    behaviors = pd.read_csv(behavior_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    style = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
             "font.size": 8, "text.color": "#22292D", "axes.labelcolor": "#22292D",
             "figure.titlesize": 11, "figure.titleweight": "semibold", "axes.titlesize": 8.5,
             "axes.edgecolor": "#899298", "axes.linewidth": .55, "axes.spines.top": False,
             "axes.spines.right": False, "xtick.color": "#50585D", "ytick.color": "#50585D",
             "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.frameon": False,
             "legend.fontsize": 7, "legend.handlelength": 2.1, "legend.labelspacing": .26,
             "legend.borderpad": .3, "pdf.fonttype": 42}
    with plt.rc_context(style):
        with PdfPages(output_dir / "object_q_timecourses.pdf") as pdf:
            for lam, data in q_data.groupby("lambda", sort=True):
                fig = q_page(data, lam)
                pdf.savefig(fig)
                if lam == .2:
                    fig.savefig(output_dir / "object_q_lambda_0p2.png", dpi=300)
                plt.close(fig)
        q_groups = q_data.groupby(["lambda", "alpha"])
        with PdfPages(output_dir / "actual_sequence_timecourses.pdf") as pdf:
            for (lam, alpha), data in behaviors.groupby(["lambda", "alpha"], sort=True):
                fig = combined_page(q_groups.get_group((lam, alpha)), data, lam, alpha)
                pdf.savefig(fig)
                if lam == .2 and alpha == .3:
                    fig.savefig(output_dir / "actual_sequences_lambda_0p2_alpha_0p3.png", dpi=300)
                plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q-summary", type=Path, default=ROOT / "data" / EXPERIMENT / "timecourse.csv")
    parser.add_argument("--behavior-summary", type=Path,
                        default=ROOT / "data" / EXPERIMENT / "actual_sequence_timecourse.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures" / EXPERIMENT)
    args = parser.parse_args()
    plot_timecourses(args.q_summary, args.behavior_summary, args.output_dir)

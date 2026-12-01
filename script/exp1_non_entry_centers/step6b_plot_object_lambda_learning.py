"""从按 λ 汇总的训练结果绘制 Object 的实际 Package 选择率。"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = Path("exp1_non_entry_centers/object_lambda_learning")


def plot_package_rate(summary_csv, output_png):
    """从汇总表读取选择率与 95% 区间；带 order 列时叠加两种顺序及其均值。"""
    df = pd.read_csv(summary_csv).sort_values("lambda")
    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    style = {"font.family": "DejaVu Sans", "axes.edgecolor": "#78848b",
             "axes.spines.top": False, "axes.spines.right": False}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(7.2, 4.5), constrained_layout=True)
        ax.set_axisbelow(True)
        ax.axhline(0.5, color="#c7cdd1", linestyle=":", linewidth=0.9, zorder=0)
        if "order" in df.columns:
            # 同一 λ 的三点使用同一横坐标。曲线接近时，嵌套的空心符号仍能显示各组。
            curves = [
                ("negative_first", "−2 → +2 → −2", "#9B6411", "--", "o", 8),
                ("positive_first", "+2 → −2 → +2", "#2270A2", "-.", "s", 5),
                ("mean", "Equal-weight mean", "#202932", "-", ".", 3),
            ]
            groups = df.groupby("order")
            for order, label, color, linestyle, marker, size in curves:
                values = groups.get_group(order)
                x = values["lambda"].to_numpy()
                ax.fill_between(x, values["ci_low"].to_numpy(), values["ci_high"].to_numpy(),
                                color=color, alpha=.14, linewidth=0, zorder=1)
                ax.plot(x, values["package_rate"], color=color, linestyle=linestyle, marker=marker,
                        markersize=size, markerfacecolor=color if order == "mean" else "none",
                        linewidth=1.4, label=label)
            ax.legend(title="Shaded 95% CI", title_fontsize=8.5,
                      loc="lower right", frameon=False, fontsize=9, handlelength=3)
        else:
            rate = df["package_rate"]
            yerr = [rate - df["ci_low"], df["ci_high"] - rate]
            ax.errorbar(df["lambda"], rate, yerr=yerr, fmt="o-", color="#9B6411",
                        linewidth=1.6, elinewidth=1.4, markersize=4.5, capsize=4,
                        label="Mean (95% CI)")
            ax.legend(loc="lower right", frameon=False, fontsize=9)
        ax.set(xlim=(-0.035, 1.035), ylim=(0, 1),
               xlabel="Load / step cost (λ)", ylabel="Package choice rate")
        ax.set_xticks(np.arange(11) / 10)
        ax.set_yticks(np.arange(5) / 4)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title("Object agent", loc="left", fontweight="semibold", pad=9)
        fig.savefig(output_png, dpi=200, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    plot_package_rate(ROOT / "data" / EXPERIMENT / "order_summary.csv",
                      ROOT / "figures" / EXPERIMENT / "package_choice_by_lambda.png")

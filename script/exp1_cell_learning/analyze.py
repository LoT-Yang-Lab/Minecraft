"""汇总实验一的程序偏好、真实训练行为与同题的 Basic–Object 区分度。"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import t

from script.world_executions.step10_plot_object_learning import AGENTS, format_axis, plot_curves, summarize


ROOT = Path(__file__).resolve().parents[2]
ORDERS = {"P_then_B": ("Package", "Batch"), "B_then_P": ("Batch", "Package")}
CONDITION = ["block_length", "order", "alpha"]
MEASURES = [
    "basic_target_rate", "object_target_rate", "target_rate_diff",
    "behavior_disagreement", "balanced_accuracy", "balanced_accuracy_untrained", "balanced_accuracy_change",
    "basic_reward", "object_reward", "reward_diff", "object_win_rate", "reward_tie_rate", "object_loss_rate",
]
STYLE = {
    "font.family": ["DejaVu Sans", "Noto Sans CJK JP", "Droid Sans Fallback"],
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#84919a", "xtick.color": "#36434d", "ytick.color": "#36434d",
}


def repeat_summary(frame):
    """输入每个独立 repeat 的一行指标。差值先在 repeat 内配对，再求均值和 t 区间。"""
    mean = frame.mean()
    half_width = t.ppf(.975, len(frame) - 1) * frame.sem() if len(frame) > 1 else mean * np.nan
    result = {"n_repeats": len(frame)}
    for name in frame:
        result[name] = mean[name]
        result[f"{name}_lo95"] = mean[name] - half_width[name]
        result[f"{name}_hi95"] = mean[name] + half_width[name]
    return result


def summarize_agents(trials, length, blocks):
    """在同一具体题上比较两个 Agent。全阶段与末十局的分母均为各自窗口内的配对局数。"""
    keys = ["repeat", "trial"]
    trial_fields = ["level0", "block", "block_trial"]
    # 三个 Agent 须逐题配对；错误题序不能只凭相同的 trial 编号合并。
    schedules = trials[keys + trial_fields].drop_duplicates()
    if schedules.duplicated(keys).any() or not schedules.block_trial.eq((schedules.trial - 1) % length + 1).all():
        raise ValueError("三个 Agent 的具体题或阶段内序号不一致")

    pairs = trials.loc[trials.agent.eq("Object"), keys + trial_fields + ["behavior", "reward"]].copy()
    basic = trials.loc[trials.agent.eq("Basic"), keys + ["behavior", "reward"]]
    pairs = pairs.merge(basic, on=keys, suffixes=("_object", "_basic"), validate="one_to_one")
    if pairs.groupby("level0").behavior_basic.nunique().gt(1).any():
        raise ValueError("同一道具体题上 Basic 出现多个序列类别，无法用固定类别辨认 Agent")
    if not pairs.behavior_object.isin(("Package", "Batch")).all():
        raise ValueError("当前 Object 的两个程序应分别生成 Package 和 Batch 序列")
    pairs["basic_target_rate"] = pairs.behavior_basic.eq(pairs.block)
    pairs["object_target_rate"] = pairs.behavior_object.eq(pairs.block)
    pairs["target_rate_diff"] = pairs.object_target_rate.astype(int) - pairs.basic_target_rate.astype(int)
    pairs["behavior_disagreement"] = pairs.behavior_basic.ne(pairs.behavior_object)

    # 已知题目后，固定并列的 Basic 只有一个序列类别。与它相同判为 Basic，否则判为 Object。
    # Basic 识别率为 1，Object 识别率等于类别不一致率，两者等权得到辨认正确率。
    pairs["balanced_accuracy"] = (1 + pairs.behavior_disagreement.astype(int)) / 2
    # 冻结零 Q 时，Object 均匀选两种程序。在 Basic 走 Mixed 的题上能辨认 100%，
    # 在 Basic 走 P/B 的题上，Basic 全对而 Object 对一半，两个 Agent 等权得 75%。
    pairs["balanced_accuracy_untrained"] = .75 + .25 * pairs.behavior_basic.eq("Mixed")
    pairs["balanced_accuracy_change"] = pairs.balanced_accuracy - pairs.balanced_accuracy_untrained
    pairs = pairs.rename(columns={"reward_basic": "basic_reward", "reward_object": "object_reward"})
    pairs["reward_diff"] = pairs.object_reward - pairs.basic_reward
    pairs["object_win_rate"] = pairs.reward_diff.gt(1e-9)
    pairs["object_loss_rate"] = pairs.reward_diff.lt(-1e-9)
    pairs["reward_tie_rate"] = ~(pairs.object_win_rate | pairs.object_loss_rate)

    rows = []
    for phase, block in enumerate(blocks, start=1):
        phase_trials = pairs.loc[pairs.block.eq(block)]
        for window, width in (("full_block", length), ("last_10", min(10, length))):
            window_trials = phase_trials.loc[phase_trials.block_trial.gt(length - width)]
            per_repeat = window_trials.groupby("repeat")[MEASURES].mean()
            rows.append(dict(block_index=phase, block=block, window=window, trials_per_repeat=width,
                             n_pairs=len(window_trials), **repeat_summary(per_repeat)))
    return rows


def summarize_switches(trials, length, blocks):
    """以进入阶段前的 Q 为起点，追踪本阶段有利程序的更新后概率。"""
    obj = trials.loc[trials.agent.eq("Object")].sort_values(["repeat", "trial"])
    rows = []
    for phase, block in enumerate(blocks, start=1):
        probability = f"p_{block.lower()}_after"
        data = obj.loc[obj.block.eq(block), ["repeat", "trial", "block_trial", probability]]
        end = data.loc[data.block_trial.eq(length)].set_index("repeat")[probability]
        stats = pd.DataFrame({"end_probability": end})
        if phase == 1:
            stats["start_probability"] = 0.5
        else:
            stats["start_probability"] = obj.loc[obj.trial.eq(length)].set_index("repeat")[probability]
        stats["probability_change"] = stats.end_probability - stats.start_probability
        tail = data.loc[data.block_trial.gt(length - 10)]
        stats["last10_probability"] = tail.groupby("repeat")[probability].mean()
        rows.append(dict(block_index=phase, block=block, start_trial=(phase - 1) * length, end_trial=phase * length,
                         **repeat_summary(stats)))
    return rows


def learning_figures(curves, length, figure_dir):
    """与旧实验相同，行分别显示学习率，列分别显示训练顺序，每个点保留其逐局波动。"""
    alphas = sorted(curves.alpha.unique())
    repeats = int(curves.n_repeats.iloc[0])
    for metric, agents, filename, title, xlabel, interval in (
        ("program_probability", ("Object",), "program_preferences.png", "Object 更新后的程序选择概率",
         "已完成训练局数", "t"),
        ("observed_behavior", AGENTS, "training_behaviors.png", "三个 Agent 当局实际取送序列的比例",
         "训练局数", "Wilson"),
    ):
        observed = metric == "observed_behavior"
        width = 16.6 if observed else 9.7
        fig = plt.figure(figsize=(width, 2.1 * len(alphas) + 1.8))
        half = fig.add_gridspec(1, 2, left=.82 / width, right=.988, bottom=.10, top=.81,
                                wspace=.10 if observed else .16)
        fig.text(.82 / width, .95, f"{title}    ·    {length} + {length} 局", fontsize=16, weight="bold")
        for c, (order, blocks) in enumerate(ORDERS.items()):
            grid = half[0, c].subgridspec(len(alphas), len(agents), hspace=.19, wspace=.12)
            box = half[0, c].get_position(fig)
            fig.text((box.x0 + box.x1) / 2, .855, " → ".join(blocks), ha="center", weight="bold", fontsize=12)
            for r, alpha in enumerate(alphas):
                condition = curves.loc[curves.order.eq(order) & curves.alpha.eq(alpha) & curves.metric.eq(metric)]
                for col, agent in enumerate(agents):
                    ax = fig.add_subplot(grid[r, col])
                    plot_curves(ax, condition.loc[condition.agent.eq(agent)])
                    boundary = length + .5 if observed else length
                    format_axis(ax, 1 if observed else 0, 2 * length, boundary, blocks)
                    ax.tick_params(labelbottom=r == len(alphas)-1, labelleft=col == 0 and c == 0, labelsize=8)
                    if r == 0 and observed:
                        ax.set_title(agent, fontsize=10)
                    if col == 0 and c == 0:
                        ax.set_ylabel(f"α = {alpha:g}", size=10, weight="semibold")
        handles, labels = fig.axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(.99, .992),
                   frameon=False, ncol=len(labels), fontsize=10)
        fig.supxlabel(xlabel, fontsize=10, y=.042)
        fig.text(.985, .012, f"{repeats} 次独立重复，逐点 95% {interval} 区间", ha="right",
                 fontsize=8, color="#53626c")
        fig.savefig(figure_dir / filename, dpi=170)
        plt.close(fig)


def comparison_figure(summary, path):
    """展示两个阶段末十局的同题差异，各学习率在同一阶段并排，横线标记机会或零差水平。"""
    tail = summary.loc[summary.window.eq("last_10")]
    lengths = sorted(tail.block_length.unique())
    alphas = sorted(tail.alpha.unique())
    x = np.array([0, 1, 2.55, 3.55])
    phases = [(order, block) for order, blocks in ORDERS.items() for block in blocks]
    colors = plt.colormaps["viridis"](np.linspace(.18, .74, len(alphas)))
    fig, axes = plt.subplots(3, len(lengths), squeeze=False, sharex=True, sharey="row",
                             figsize=(5.2 * len(lengths) + .9, 7.7))
    fig.subplots_adjust(left=.11, right=.985, bottom=.18, top=.835, hspace=.31, wspace=.17)
    fig.text(.11, .94, "同一任务上，Basic 与 Object 的差异", fontsize=16, weight="bold")
    fig.text(.11, .895, "每个训练阶段最后 10 局", fontsize=10, color="#53626c")
    metrics = [("balanced_accuracy", "Agent 辨认正确率", .5, 100),
               ("target_rate_diff", "目标序列率差\n（百分点）", 0, 100),
               ("reward_diff", "平均每局收益差", 0, 1)]
    for col, length in enumerate(lengths):
        axes[0, col].set_title(f"{length} + {length} 局", weight="bold", fontsize=11)
        for row, (measure, label, reference, scale) in enumerate(metrics):
            ax = axes[row, col]
            for i, alpha in enumerate(alphas):
                selected = tail.loc[tail.block_length.eq(length) & tail.alpha.eq(alpha)]
                ordered = selected.set_index(["order", "block"]).loc[phases]
                estimate = ordered[measure].to_numpy() * scale
                low = ordered[f"{measure}_lo95"].to_numpy() * scale
                high = ordered[f"{measure}_hi95"].to_numpy() * scale
                offset = .15 * (i - (len(alphas) - 1) / 2)
                ax.errorbar(x + offset, estimate, yerr=np.vstack((estimate - low, high - estimate)),
                            fmt="o", markersize=4.8, capsize=2.4, elinewidth=1.3, color=colors[i],
                            label=f"α = {alpha:g}")
            ax.axhline(reference * scale, lw=1, ls="--", c="#7c8790")
            ax.axvline(1.775, lw=.8, ls=":", c="#bec7cd")
            ax.grid(axis="y", color="#e0e6e9", lw=.7)
            ax.set_axisbelow(True)
            ax.set_xlim(-.52, 4.07)
            if measure == "balanced_accuracy":
                # 不同学习率共享一份题序。空心点表示在这些原题上枚举未训练 Object
                # 的两种等概率选择所得的期望；每个阶段画一次即可。
                same_schedule = tail.loc[tail.block_length.eq(length) & tail.alpha.eq(alphas[0])]
                reference_rates = same_schedule.set_index(["order", "block"])["balanced_accuracy_untrained"].loc[phases]
                ax.plot(x - .32, reference_rates.to_numpy() * 100, ls="none", marker="D", mfc="white",
                        mec="#384853", mew=1.1, ms=4.5, label="Q = 0（首行）")
                ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            if col == 0:
                ax.set_ylabel(label, fontsize=10)
        last = axes[-1, col]
        last.set_xticks(x, [block for _, block in phases], fontsize=9)
        for middle, blocks in zip((.5, 3.05), ORDERS.values()):
            last.text(middle, -.34, " → ".join(blocks), transform=last.get_xaxis_transform(),
                      ha="center", fontsize=9.5, weight="semibold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(.99, .98), frameon=False,
               ncol=len(labels), fontsize=9)
    fig.text(.11, .039, "两种 Agent 等可能。与同题 Basic 的序列类别一致时判为 Basic，其余判为 Object。空心点为未训练时的期望。",
             fontsize=8.5, color="#53626c")
    fig.text(.11, .015, "序列率差和收益差均为 Object 减 Basic。误差线为跨独立重复的逐项 95% t 区间。",
             fontsize=8.5, color="#53626c")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def analyze(data_dir, figure_dir):
    fields = CONDITION + ["repeat", "trial", "block", "block_trial", "level0", "agent", "behavior", "reward",
                          "p_package_after", "p_batch_after"]
    trials = pd.read_csv(data_dir / "trials.csv.gz", usecols=fields)
    all_curves, paired_rows, switch_rows = [], [], []
    for (length, order, alpha), runs in trials.groupby(CONDITION, sort=False):
        condition = dict(block_length=length, order=order, alpha=alpha)
        blocks = ORDERS[order]
        curves, transition, end = summarize(runs, blocks)
        if transition != length or end != 2 * length:
            raise ValueError(f"阶段长度与训练记录不符 {condition}")
        all_curves.append(curves.assign(**condition))
        paired_rows.extend({**condition, **row} for row in summarize_agents(runs, length, blocks))
        switch_rows.extend({**condition, **row} for row in summarize_switches(runs, length, blocks))

    curves = pd.concat(all_curves, ignore_index=True)
    paired = pd.DataFrame(paired_rows)
    curves.to_csv(data_dir / "learning_curves.csv", index=False, float_format="%.10g")
    paired.to_csv(data_dir / "paired_agent_summary.csv", index=False, float_format="%.10g")
    pd.DataFrame(switch_rows).to_csv(data_dir / "switch_summary.csv", index=False, float_format="%.10g")
    figure_dir.mkdir(exist_ok=True, parents=True)
    with plt.rc_context(STYLE):
        for length, length_curves in curves.groupby("block_length"):
            output = figure_dir / f"block_{length}"
            output.mkdir(exist_ok=True)
            learning_figures(length_curves, length, output)
        comparison_figure(paired, figure_dir / "basic_object_comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/exp1_cell_learning")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/exp1_cell_learning")
    args = parser.parse_args()
    analyze(args.data_dir, args.figure_dir)

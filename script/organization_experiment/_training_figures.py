"""取送组织实验与区域收益实验共用的逐局行为、执行成本和程序概率图。"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator, PercentFormatter
from scipy.special import softmax
from scipy.stats import t

AGENTS = ("Basic", "Object", "Location")
AGENT_COLORS = ("#257969", "#70479C", "#A94727")
PATTERNS = ("Package", "Batch", "Mixed")
PATTERN_COLORS = ("#9B6411", "#AD376F", "#2269A5")
REGIONS = ("R1", "R2", "R3")
REGION_COLORS = ("#387A58", "#7054A4", "#C85C26")
STYLES = ("-", "--", "-.")


def training_metrics(training, window=10):
    """返回原始逐局记录、各重复的连续尾随均值和 Object 开局选择记录。"""
    observed = training.sort_values(["width", "repeat", "agent", "trial"]).copy()
    for kind in PATTERNS:
        observed[kind] = observed.pattern.eq(kind).astype(float).where(observed.completed)
    observed["cost"] = observed.cost.where(observed.completed)
    by_trial = observed.copy()
    metrics = [*PATTERNS, "cost"]
    # 两套实验使用同一连续窗口。跨块的第一个时点仍包含前一块最后九局。
    by_trial[metrics] = observed.groupby(["width", "repeat", "agent"])[metrics].transform(
        lambda column: column.rolling(window, min_periods=1).mean())
    valid = by_trial[list(PATTERNS)].notna().all(axis=1)
    np.testing.assert_allclose(by_trial.loc[valid, list(PATTERNS)].sum(axis=1), 1)
    obj = observed.loc[observed.agent.eq("Object")]
    np.testing.assert_allclose(obj.p_package + obj.p_batch, 1)
    assert not obj.loc[obj.completed, "pattern"].eq("Mixed").any()
    return observed, by_trial, obj


def region_policy(observed, beta):
    """从每个重复的初始与局末 Q 计算三区均可选时的概率，再跨重复汇总。"""
    location = observed.loc[observed.agent.eq("Location")]
    before = {f"q_{region.lower()}_before": region for region in REGIONS}
    after = {f"q_{region.lower()}_after": region for region in REGIONS}
    keys = ["width", "repeat", "trial"]
    initial = location.loc[location.trial.eq(1), [*keys, *before]].rename(columns=before).assign(trial=0)
    updated = location[[*keys, *after]].rename(columns=after)
    values = pd.concat([initial, updated], ignore_index=True)
    policy = values[keys].copy()
    policy[list(REGIONS)] = softmax(beta * values[list(REGIONS)].to_numpy(), axis=1)
    np.testing.assert_allclose(policy[list(REGIONS)].sum(axis=1), 1)
    return policy


def time_curve(axis, runs, column, label, color, style, probability=False):
    """每个重复在各时点贡献一个数值，误差带为逐点 95% t 区间。"""
    summary = runs.groupby("trial")[column].agg(["mean", "sem", "count"])
    error = t.ppf(0.975, summary["count"] - 1) * summary["sem"]
    values = summary["mean"]
    lower, upper = values - error, values + error
    if probability:
        lower, upper = lower.clip(lower=0), upper.clip(upper=1)
    axis.plot(summary.index, values, color=color, ls=style, lw=1.8, label=label)
    axis.fill_between(summary.index, lower, upper, color=color, lw=0, alpha=0.14)


def phase_axis(axis, stages, annotation_height):
    for name, first, last in stages.itertuples():
        if first > 1:
            axis.axvline(first - 0.5, c="#84919B", lw=0.85, ls=":", zorder=1)
        axis.text((first + last) / 2, annotation_height, name, ha="center", va="bottom",
                  fontsize=8, color="#48545D", transform=axis.get_xaxis_transform())
    axis.set_xlim(0.5, stages["max"].max() + 0.5)
    axis.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#E5E9EC", lw=0.7)


def width_labels(fig, axes, widths):
    for width, axis in zip(widths, axes[:, 0]):
        box = axis.get_position()
        fig.text(0.008, box.y0 + box.height / 2, width, ha="left", va="center",
                 weight="bold", fontsize=13, color="#293C47")


def plot_training_behaviors(by_trial, policy, stages, widths, window=10):
    """三列为已完成训练局的真实序列，末列为相同三区可选条件下的 Location 学习状态。"""
    nrows = len(widths)
    fig, axes = plt.subplots(nrows, 4, figsize=(15.7, 3.55 * nrows), sharex=True, sharey="col", squeeze=False)
    palette = ListedColormap(PATTERN_COLORS)
    palette.set_bad("white")
    example_repeat = by_trial["repeat"].min()
    total_trials = int(stages["max"].max())
    repeats = by_trial["repeat"].nunique()
    for row, width in enumerate(widths):
        for column, agent in enumerate(AGENTS):
            axis = axes[row, column]
            group = by_trial.loc[by_trial.width.eq(width) & by_trial.agent.eq(agent)]
            for kind, color, style in zip(PATTERNS, PATTERN_COLORS, STYLES):
                time_curve(axis, group, kind, kind, color, style, probability=True)
            # 色条为同一示范重复的实际序列，能与下方平均曲线按局对照。
            strip = axis.inset_axes([0, 1.025, 1, 0.08])
            example = group.loc[group["repeat"].eq(example_repeat)]
            codes = example.pattern.where(example.completed).map(dict(zip(PATTERNS, range(len(PATTERNS)))))
            strip.imshow(codes.to_numpy(dtype=float)[None, :], cmap=palette, vmin=-0.5, vmax=2.5,
                         extent=(0.5, total_trials + 0.5, 0, 1), aspect="auto", interpolation="nearest")
            strip.set_axis_off()
            phase_axis(axis, stages, 1.115)
            if row == 0:
                axis.set_title(agent, loc="left", fontsize=12, weight="bold", pad=38)
            axis.set_ylim(-0.025, 1.025)
            axis.set_yticks([0, 0.25, 0.5, 0.75, 1])
            axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if column:
                axis.tick_params(labelleft=False)
        axes[row, 0].set_ylabel("完整序列比例")

        axis = axes[row, 3]
        runs = policy.loc[policy.width.eq(width)]
        for region, color, style in zip(REGIONS, REGION_COLORS, STYLES):
            time_curve(axis, runs, region, region, color, style, probability=True)
        phase_axis(axis, stages, 1.115)
        axis.axhline(1 / len(REGIONS), color="#84919B", lw=0.8, ls=":", zorder=0)
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.set_ylabel("首选区域的概率")
        if row == 0:
            axis.set_title("Location 区域选择（三个区域均可选）", loc="left", fontsize=12, weight="bold", pad=38)
    axes[0, 0].set_xlim(-0.5, total_trials + 0.5)
    axes[0, 0].set_xticks([0, *stages["max"]])
    fig.supxlabel("训练局次", y=0.068, fontsize=10)
    fig.text(0.52, 0.026, f"色条为重复 {example_repeat}。前三列为最近 {window} 局的行为比例，第四列为三个区域均可选时的首选概率，横虚线为 1/3。"
             f"阴影为 {repeats} 次独立重复均值的 95% 区间。", ha="center", fontsize=8, color="#54636E")
    fig.suptitle("训练中的实际取送序列与区域选择", x=0.092, y=0.986, ha="left", weight="bold")
    for axis, anchor in [(axes[0, 0], 0.735), (axes[0, 3], 0.994)]:
        handles, labels = axis.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", ncol=3, bbox_to_anchor=(anchor, 0.996))
    fig.subplots_adjust(left=0.09, right=0.986, top=0.80, bottom=0.145, hspace=0.34, wspace=0.29)
    width_labels(fig, axes, widths)
    return fig


def plot_training_cost_policy(by_trial, obj, stages, widths, window=10):
    """比较共同题序上的整局执行成本，右列展示 Object 当局开局选择概率。"""
    nrows = len(widths)
    fig, axes = plt.subplots(nrows, 2, figsize=(11.9, 3.4 * nrows), sharex=True, sharey="col", squeeze=False)
    for row, width in enumerate(widths):
        cost_ax, policy_ax = axes[row]
        for agent, color, style in zip(AGENTS, AGENT_COLORS, STYLES):
            group = by_trial.loc[by_trial.width.eq(width) & by_trial.agent.eq(agent)]
            time_curve(cost_ax, group, "cost", agent, color, style)
        for kind, color, style in zip(PATTERNS[:2], PATTERN_COLORS, STYLES):
            time_curve(policy_ax, obj.loc[obj.width.eq(width)], "p_" + kind.lower(), kind, color, style, probability=True)
        for axis in axes[row]:
            phase_axis(axis, stages, 1.025)
        cost_ax.set_ylabel("执行成本")
        policy_ax.set_ylabel("选择概率")
        policy_ax.set_ylim(-0.025, 1.025)
        policy_ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for column, title in enumerate(["完成一局的实际成本", "Object 的开局程序选择"]):
        axes[0, column].set_title(title, loc="left", weight="bold", pad=23)
        axes[-1, column].set_xlabel("训练局次")
        axes[-1, column].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    repeats = by_trial["repeat"].nunique()
    fig.text(0.52, 0.026, f"左列按最近 {window} 局跨阶段滚动平均，右列为当局开局概率。"
             f"阴影为 {repeats} 次独立重复均值的 95% 区间。", ha="center", fontsize=8, color="#54636E")
    fig.subplots_adjust(left=0.120, right=0.986, bottom=0.18, top=0.89, wspace=0.225, hspace=0.33)
    width_labels(fig, axes, widths)
    return fig

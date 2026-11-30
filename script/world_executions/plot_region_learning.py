"""汇总区域训练的逐局偏好、首次交互区域和提前离区次数，比较配对训练条件。"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import norm, t

from script.world_executions.step10_plot_object_learning import AGENTS, check_paired_runs, format_axis

ROOT = Path(__file__).resolve().parents[2]
SUBSET = Path("world_executions/per_region_2_max_per_room_2/region_advantage_ge_0p1")
REGIONS = ("R1", "R2", "R3")
COLORS = ("#087E75", "#7951A3", "#B66520")
STYLES = ("-", "--", "-.")


def summarize(trials, settings):
    """在每个 trial 跨独立重复计算曲线；按阶段的诊断先在每个重复内部平均。"""
    n = settings["repeats"]
    length = settings["trials_per_block"]
    blocks = settings["blocks"]
    expected = pd.MultiIndex.from_product([AGENTS, range(1, 2 * length + 1)], names=["agent", "trial"])
    counts = trials.groupby(["agent", "trial"]).size().reindex(expected)
    if (len(trials) != n * len(expected) or trials.repeat.nunique() != n or not counts.eq(n).all()
            or trials.duplicated(["repeat", "agent", "trial"]).any()
            or not trials.block.eq(np.where(trials.trial <= length, blocks[0], blocks[1])).all()):
        raise ValueError("训练记录、阶段或重复数与 settings.json 不一致")
    if not trials.first_region.isin(REGIONS).all() or not trials.n_premature.between(0, 5).all():
        raise ValueError("首次交互区域或提前离区次数无效")
    crit = t.ppf(0.975, n - 1)
    z = norm.ppf(0.975)
    location = trials.loc[trials.agent.eq("Location")]
    # 初始点读取首次更新前的 Q。其余时点均为当局更新后；偏好统一假设三区都有工作可做。
    initial = location.loc[location.trial.eq(1), ["trial", "q_before"]].rename(columns={"q_before": "q"})
    values = pd.concat([initial.assign(trial=0), location[["trial", "q_after"]].rename(columns={"q_after": "q"})])
    q = np.asarray(values.q.map(json.loads).tolist(), dtype=float)
    if q.shape != (len(values), 3) or not np.isfinite(q).all():
        raise ValueError("Location 每条 Q 记录须按 R1、R2、R3 顺序保存三个有限值")
    probs = pd.DataFrame(softmax(settings["beta"] * q, axis=1), columns=REGIONS)
    probs["trial"] = values.trial.to_numpy()

    curves = []
    for region in REGIONS:
        summary = probs.groupby("trial")[region].agg(["mean", "sem"])
        err = crit * summary.pop("sem")
        curves.append(summary.assign(lo95=(summary["mean"] - err).clip(lower=0),
                                     hi95=(summary["mean"] + err).clip(upper=1),
                                     agent="Location", category=region, metric="region_preference",
                                     interval="pointwise_t").reset_index())
        # 实际行为每局只有一次首次交互。按 0/1 事件计算比例，并用 Wilson 区间处理边界值。
        for agent, frame in trials.groupby("agent"):
            freq = frame.first_region.eq(region).groupby(frame.trial).mean()
            denom = 1 + z**2 / n
            center = (freq + z**2 / (2*n)) / denom
            radius = z * np.sqrt(freq * (1-freq) / n + z**2 / (4*n*n)) / denom
            curves.append(pd.DataFrame({"mean": freq, "lo95": (center-radius).clip(lower=0),
                                        "hi95": (center+radius).clip(upper=1)}).assign(
                agent=agent, category=region, metric="first_interaction", interval="pointwise_wilson").reset_index())
    # 次数诊断按阶段统计，避免把同一重复内的多局误当作独立样本。
    within = trials.groupby(["agent", "block", "repeat"]).n_premature.mean()
    audit = within.groupby(["agent", "block"]).agg(["mean", "sem"])
    err = crit * audit.pop("sem")
    audit = audit.assign(lo95=audit["mean"] - err, hi95=audit["mean"] + err,
                         n_repeats=n, interval="pointwise_t").reset_index()
    return pd.concat(curves, ignore_index=True).assign(n_repeats=n), audit


def render(data_dir, figure_dir, length, *, with_replacement=True):
    """同一训练长度输出两张图。学习率分行，左右面板组呈现相反的训练顺序。"""
    sampling = "with_replacement" if with_replacement else "without_replacement"
    run_dir = data_dir / f"region_learning_{length}_{sampling}"
    orders = [run_dir, run_dir / "r2_then_r1"]
    alphas = (0.1, 0.2, 0.3)
    frames = []
    for order_index, directory in enumerate(orders):
        order = ("R1", "R2") if order_index == 0 else ("R2", "R1")
        for alpha in alphas:
            sub = Path() if alpha == 0.1 else Path("alpha_" + str(alpha).replace(".", "p"))
            run = directory / sub
            settings = json.loads((run / "settings.json").read_text())
            if settings["layout_sampling_with_replacement"] != with_replacement:
                raise ValueError(f"目录与布局抽样方式不符：{run}")
            if settings["alpha"] != alpha or tuple(settings["blocks"]) != order or settings["trials_per_block"] != length:
                raise ValueError(f"目录与训练参数不符：{run}")
            if sub != Path():
                check_paired_runs(directory, run)
            if order_index:
                check_paired_runs(orders[0] / sub, run, reverse=True)
            trials = pd.read_csv(run / "trials.csv", usecols=[
                "repeat", "agent", "trial", "block", "first_region", "n_premature", "q_before", "q_after"])
            curves, audit = summarize(trials, settings)
            curves.to_csv(run / "learning_curves.csv", index=False)
            audit.to_csv(run / "premature_switches_by_block.csv", index=False)
            frames.append(curves.assign(alpha=alpha, order=order_index))
    summary = pd.concat(frames, ignore_index=True)
    repeats = summary.n_repeats.unique().item()
    output = figure_dir / run_dir.name
    output.mkdir(parents=True, exist_ok=True)
    legend = [Line2D([], [], label=r, color=c, ls=s) for r,c,s in zip(REGIONS, COLORS, STYLES)]
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        for metric, agents, filename, label, xlabel, ci in (
            ("region_preference", ("Location",), "program_preferences.png", "Region preference (all three available)",
             "Completed training trials", "t"),
            ("first_interaction", AGENTS, "training_behaviors.png", "First interaction proportion",
             "Training trial", "Wilson"),
        ):
            fig, axes = plt.subplots(len(alphas), 2 * len(agents), figsize=(18.5 if len(agents) == 3 else 10, 8.7),
                                     sharex=True, sharey=True)
            fig.subplots_adjust(left=.065 if len(agents) == 3 else .10, right=.988, bottom=.09,
                                top=.855, hspace=.30, wspace=.16)
            for group, blocks in enumerate((("R1", "R2"), ("R2", "R1"))):
                left, right = (axes[0, i].get_position() for i in (group*len(agents), (group+1)*len(agents)-1))
                fig.text((left.x0+right.x1)/2, .921, " → ".join(blocks), ha="center", fontweight="bold")
                for row, alpha in enumerate(alphas):
                    for col, agent in enumerate(agents):
                        ax = axes[row, group * len(agents) + col]
                        panel = summary.loc[(summary.order == group) & (summary.alpha == alpha)
                                            & (summary.metric == metric) & (summary.agent == agent)]
                        for region, color, style in zip(REGIONS, COLORS, STYLES):
                            line = panel.loc[panel.category.eq(region)].sort_values("trial")
                            ax.fill_between(line.trial, line.lo95, line.hi95, color=color, alpha=.13, linewidth=0)
                            ax.plot(line.trial, line["mean"], color=color, ls=style, lw=1.55)
                        if metric == "region_preference":
                            format_axis(ax, 0, 2*length, length, blocks)
                        else:
                            format_axis(ax, 1, 2*length, length+.5, blocks)
                        if row == 0:
                            ax.set_title(agent, fontsize=10)
                        if group == col == 0:
                            ax.set_ylabel(f"α = {alpha:g}", fontweight="bold")
            fig.legend(handles=legend, loc="upper center", ncol=3, frameon=False)
            fig.supxlabel(xlabel, y=.035, fontsize=10)
            fig.supylabel(label, x=.008, fontsize=10)
            fig.text(.987, .012, f"{repeats} independent repeats  ·  Pointwise 95% {ci} intervals",
                     ha="right", fontsize=8, color="#56616B")
            fig.savefig(output / filename, dpi=200, facecolor="white")
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / SUBSET)
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures" / SUBSET)
    parser.add_argument("--lengths", type=int, nargs="+", default=[30, 60], help="训练阶段长度")
    parser.add_argument("--without-replacement", action="store_true", help="读取块内无放回抽样的实验")
    args = parser.parse_args()
    for length in args.lengths:
        render(args.data_dir, args.figure_dir, length, with_replacement=not args.without_replacement)

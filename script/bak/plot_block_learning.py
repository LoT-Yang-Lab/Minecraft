"""绘制独立学习block的三模式概率均值、95% t区间及逐block轨迹。"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/maps/rooms_center_001"
DEFAULT_RESULTS = BASE / "task_datasets/block_learning"
DEFAULT_FIGURES = ROOT / "figures/block_learning"
KINDS = ("package", "batch", "free")
NAMES = dict(zip(KINDS, ("Package", "Batch", "Free")))
SHORT_NAMES = dict(zip(KINDS, ("P", "B", "F")))
COLORS = dict(zip(KINDS, ("#b77a19", "#b91b64", "#2563eb")))
STYLES = dict(zip(KINDS, ("--", "-.", "-")))
STYLE = {"font.family": "Noto Sans CJK JP", "font.size": 11,
         "axes.spines.top": False, "axes.spines.right": False,
         "svg.fonttype": "none", "figure.facecolor": "white"}


def load_results(result_dir=DEFAULT_RESULTS):
    """返回settings、原始history行、summary行及各方案trial/block索引的字典。"""
    result_dir = Path(result_dir)
    settings = json.loads((result_dir / "settings.json").read_text(encoding="utf-8"))
    with (result_dir / "history.csv").open(encoding="utf-8", newline="") as file:
        history = [{**row, "block": int(row["block"]), "trial": int(row["trial"]),
                    **{f"{kind}_pi": float(row[f"{kind}_pi"]) for kind in KINDS}}
                   for row in csv.DictReader(file)]
    with (result_dir / "summary.csv").open(encoding="utf-8", newline="") as file:
        summary = [{key: value if key == "schedule" else int(value) if key in ("trial", "blocks") else float(value)
                    for key, value in row.items()} for row in csv.DictReader(file)]
    trials = {name: np.arange(sum(stage["count"] for stage in stages) + 1)
              for name, stages in settings["schedules"].items()}
    blocks = tuple(sorted({row["block"] for row in history}))
    if len(blocks) != settings["n_blocks"]:
        raise ValueError("history.csv的独立block数与settings.json不一致")
    indexed = {(row["schedule"], row["block"], row["trial"]): row for row in history}
    expected = {(name, block, int(trial)) for name, times in trials.items() for block in blocks for trial in times}
    if len(indexed) != len(history) or set(indexed) != expected:
        raise ValueError("history.csv须唯一且完整覆盖每个方案、block及trial 0至末尾")
    aggregated = {(row["schedule"], row["trial"]): row for row in summary}
    if len(aggregated) != len(summary) or set(aggregated) != {(name, int(t)) for name, times in trials.items() for t in times}:
        raise ValueError("summary.csv须唯一且完整覆盖每个方案的trial 0至末尾")
    probabilities = np.asarray([[row[f"{kind}_pi"] for kind in KINDS] for row in history])
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-10)):
        raise ValueError("每个block的三模式概率必须在0—1内且和为1")
    for row in summary:
        if row["blocks"] != len(blocks):
            raise ValueError("summary.csv各时刻必须使用全部独立block")
        means = np.asarray([row[f"{kind}_pi_mean"] for kind in KINDS])
        actual = np.mean([[indexed[row["schedule"], block, row["trial"]][f"{kind}_pi"]
                           for kind in KINDS] for block in blocks], axis=0)
        if not np.allclose(means, actual, rtol=0, atol=1e-10):
            raise ValueError("summary.csv概率均值与逐block记录不一致")
        for kind, mean in zip(KINDS, means):
            low, high = row[f"{kind}_pi_ci_low"], row[f"{kind}_pi_ci_high"]
            if not np.isfinite([low, high]).all() or not low <= mean <= high:
                raise ValueError("95% t区间必须有限且包含对应概率均值")
    return {"result_dir": result_dir, "settings": settings, "history": history, "summary": summary,
            "trials": trials, "blocks": blocks}


def _summary_values(results, schedule, kind):
    rows = sorted((row for row in results["summary"] if row["schedule"] == schedule), key=lambda row: row["trial"])
    mean, low, high = (np.asarray([row[f"{kind}_pi_{field}"] for row in rows])
                       for field in ("mean", "ci_low", "ci_high"))
    # 只裁剪显示范围，不修改CSV或返回结果中的原始区间。
    return mean, np.clip(low, 0, 1), np.clip(high, 0, 1)


def _axis(ax, results, schedule):
    stages = results["settings"]["schedules"][schedule]
    boundaries = np.r_[0, np.cumsum([stage["count"] for stage in stages])]
    total = int(boundaries[-1])
    ticks = MaxNLocator(nbins=6, integer=True).tick_values(0, total)
    ax.set(xticks=np.unique(np.r_[ticks[(ticks >= 0) & (ticks <= total)], boundaries]),
           xlim=(0, total), ylim=(0, 1), xlabel="已完成的训练 trial")
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color="#dbe1e7", linewidth=.6)
    ax.set_axisbelow(True)
    for stage, start, end in zip(stages, boundaries[:-1], boundaries[1:]):
        ax.text((start + end) / 2, 1.025, f"{SHORT_NAMES[stage['kind']]} · {start + 1}—{end}",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9,
                color=COLORS[stage["kind"]])
    for boundary in boundaries[1:-1]:
        ax.axvline(boundary, color="#64748b", linestyle=":", linewidth=1, zorder=1)
    return boundaries


def _curve(ax, results, schedule, kind, errorbars=False):
    trials = results["trials"][schedule]
    mean, low, high = _summary_values(results, schedule, kind)
    ax.fill_between(trials, low, high, color=COLORS[kind], alpha=.13, linewidth=0)
    ax.plot(trials, mean, color=COLORS[kind], linestyle=STYLES[kind], linewidth=2, label=NAMES[kind])
    if errorbars:
        ends = np.cumsum([stage["count"] for stage in results["settings"]["schedules"][schedule]])
        ax.errorbar(trials[ends], mean[ends], yerr=np.maximum(0, np.vstack((mean[ends] - low[ends], high[ends] - mean[ends]))),
                    fmt="none", ecolor=COLORS[kind], elinewidth=1, capsize=3, alpha=.85)


def _finish(fig, results, title, figure_dir, stem, individual=False):
    settings = results["settings"]
    fig.suptitle(title, y=.985, fontsize=16)
    fig.legend(handles=[Line2D([], [], color=COLORS[kind], linestyle=STYLES[kind], linewidth=2, label=NAMES[kind])
                        for kind in KINDS], loc="upper center", bbox_to_anchor=(.5, .945), ncol=3, frameon=False)
    detail = "细浅线为各block轨迹，粗线为均值。" if individual else "曲线为block均值；阶段末标出误差线。"
    note = (f"同一固定validation {settings['validation_count']}题；{settings['n_blocks']}个block各自重置参数；每时刻三模式均值之和为100%。\n"
            f"{detail}阴影及误差线为逐时刻95% t置信区间，以block为独立单位，包含任务抽样与训练随机性，不是验证题内误差。\n"
            f"α={settings['alpha']:g}，ε={settings['epsilon']:g}，初始Q={settings['initial_value']:g}；"
            f"标准化固定于{settings['normalization_count']:,}个训练盘面；区间仅在图上裁到0—100%，CSV保留原值。")
    fig.text(.5, .015, note, ha="center", va="bottom", fontsize=9, color="#475569", linespacing=1.55)
    if figure_dir is not None:
        figure_dir = Path(figure_dir)
        figure_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "svg"):
            fig.savefig(figure_dir / f"{stem}.{suffix}", dpi=160, bbox_inches="tight", facecolor="white")
    return fig


def plot_policy_progress(results, figure_dir=None, *, model_label=""):
    """返回四条件2×2主图，三模式均值配跨block的95% t区间。"""
    if len(results["settings"]["schedules"]) != 4:
        raise ValueError("2×2主图需要四种训练条件")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharey=True)
        for ax, (schedule, stages) in zip(axes.flat, results["settings"]["schedules"].items()):
            for kind in KINDS:
                _curve(ax, results, schedule, kind, errorbars=True)
            _axis(ax, results, schedule)
            ax.set_title(" → ".join(f"{stage['count']}{SHORT_NAMES[stage['kind']]}" for stage in stages), y=1.11)
        for ax in axes[:, 0]:
            ax.set_ylabel("固定验证集平均选择概率 π")
        fig.subplots_adjust(left=.065, right=.985, bottom=.18, top=.83, hspace=.47, wspace=.13)
        title = "独立block学习：四种训练顺序的策略变化"
        return _finish(fig, results, f"{model_label}｜{title}" if model_label else title, figure_dir, "policy_progress")


def plot_block_progress(results, schedule, figure_dir=None, *, model_label=""):
    """返回指定条件的三面板，各模式展示全部block、均值和95% t区间。"""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.7), sharex=True, sharey=True)
        for ax, kind in zip(axes, KINDS):
            for block in results["blocks"]:
                rows = sorted((row for row in results["history"] if row["schedule"] == schedule and row["block"] == block),
                              key=lambda row: row["trial"])
                ax.plot(results["trials"][schedule], [row[f"{kind}_pi"] for row in rows],
                        color=COLORS[kind], linewidth=.7, alpha=.2)
            _curve(ax, results, schedule, kind)
            _axis(ax, results, schedule)
            ax.set_title(NAMES[kind], y=1.11)
        axes[0].set_ylabel("固定验证集平均选择概率 π")
        stages = results["settings"]["schedules"][schedule]
        title = " → ".join(f"{stage['count']}{SHORT_NAMES[stage['kind']]}" for stage in stages)
        fig.subplots_adjust(left=.06, right=.99, bottom=.26, top=.72, wspace=.13)
        title = f"{title}：每个独立block的学习轨迹"
        return _finish(fig, results, f"{model_label}｜{title}" if model_label else title,
                       figure_dir, f"block_{schedule}", individual=True)


def plot_learning_rate_comparison(results_by_alpha, figure_dir=None, *, model_label=""):
    """每种任务结构返回一张三模式分图，比较学习率的均值与跨block区间。"""
    reference = next(iter(results_by_alpha.values()))
    settings = reference["settings"]
    colors = plt.get_cmap("tab10")(np.arange(len(results_by_alpha)) % 10)
    figures = {}
    with plt.rc_context(STYLE):
        for schedule, stages in settings["schedules"].items():
            fig, axes = plt.subplots(1, 3, figsize=(17, 6), sharex=True, sharey=True)
            for ax, kind in zip(axes, KINDS):
                for (alpha, results), color in zip(results_by_alpha.items(), colors):
                    trials = results["trials"][schedule]
                    mean, low, high = _summary_values(results, schedule, kind)
                    ends = np.cumsum([stage["count"] for stage in stages])
                    ax.fill_between(trials, low, high, color=color, alpha=.1, linewidth=0)
                    ax.plot(trials, mean, color=color, linewidth=1.8, label=f"α={alpha:g}")
                    ax.errorbar(trials[ends], mean[ends],
                                yerr=np.maximum(0, np.vstack((mean[ends] - low[ends], high[ends] - mean[ends]))),
                                fmt="none", ecolor=color, elinewidth=.8, capsize=2, alpha=.75)
                _axis(ax, reference, schedule)
                ax.set_title(NAMES[kind], y=1.11)
            axes[0].set_ylabel("固定验证集平均选择概率 π")
            title = " → ".join(f"{stage['count']}{SHORT_NAMES[stage['kind']]}" for stage in stages)
            title = f"{title}：不同学习率下的策略变化"
            fig.suptitle(f"{model_label}｜{title}" if model_label else title, y=.985, fontsize=16)
            fig.legend(handles=[Line2D([], [], color=color, linewidth=2, label=f"α={alpha:g}")
                                for alpha, color in zip(results_by_alpha, colors)],
                       loc="upper center", bbox_to_anchor=(.5, .925), ncol=len(results_by_alpha), frameon=False)
            note = (f"同一固定validation {settings['validation_count']}题；每个学习率均使用相同的{settings['n_blocks']}个独立block；每个block重置参数。\n"
                    "曲线为block均值，阴影和阶段末误差线为逐时刻95% t置信区间，以block为独立单位；各面板同一学习率的概率之和为100%。\n"
                    f"ε={settings['epsilon']:g}，初始Q={settings['initial_value']:g}；任务、验证集与随机种子保持一致；区间仅在图上裁到0—100%。")
            fig.text(.5, .015, note, ha="center", va="bottom", fontsize=9, color="#475569", linespacing=1.55)
            fig.subplots_adjust(left=.06, right=.99, bottom=.25, top=.72, wspace=.13)
            if figure_dir is not None:
                destination = Path(figure_dir)
                destination.mkdir(parents=True, exist_ok=True)
                for suffix in ("png", "svg"):
                    fig.savefig(destination / f"rates_{schedule}.{suffix}", dpi=160, bbox_inches="tight", facecolor="white")
            figures[schedule] = fig
    return figures


def make_figures(result_dir=DEFAULT_RESULTS, figure_dir=DEFAULT_FIGURES):
    """读取一次结果，返回并保存主图及四张逐block图。"""
    results = load_results(result_dir)
    figures = {"policy_progress": plot_policy_progress(results, figure_dir)}
    figures.update({f"block_{schedule}": plot_block_progress(results, schedule, figure_dir)
                    for schedule in results["settings"]["schedules"]})
    return figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURES)
    args = parser.parse_args()
    for figure in make_figures(args.result_dir, args.figure_dir).values():
        plt.close(figure)
    print(f"block学习主图与四张分图已保存为PNG/SVG：{args.figure_dir}")


if __name__ == "__main__":
    main()

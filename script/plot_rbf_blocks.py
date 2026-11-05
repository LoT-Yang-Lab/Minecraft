"""比较九维线性与固定 RBF 模型的逐 trial 学习和跨 block 置信区间。"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, ScalarFormatter
import numpy as np

from script.plot_block_learning import COLORS, KINDS, NAMES, SHORT_NAMES, STYLE, _axis


MODELS = ("linear9", "rbf9")
MODEL_NAMES = {"linear9": "九维线性（30参数）", "rbf9": "固定RBF（54参数）"}
MODEL_STYLES = {"linear9": "--", "rbf9": "-"}
MODEL_COLORS = {"linear9": "#64748b", "rbf9": "#7c3aed"}
MODEL_NOTE = "九维输入相同，RBF中心及宽度固定不学习"


def _values(results, schedule, metric, bounded=False):
    rows = sorted((row for row in results["summary"] if row["schedule"] == schedule),
                  key=lambda row: row["trial"])
    mean, low, high = (np.array([row[f"{metric}_{field}"] for row in rows])
                       for field in ("mean", "ci_low", "ci_high"))
    if bounded:
        low, high = np.clip(low, 0, 1), np.clip(high, 0, 1)
    return mean, low, high


def _curve(ax, results, schedule, metric, model, color, bounded=False, model_names=MODEL_NAMES):
    times = results["trials"][schedule]
    mean, low, high = _values(results, schedule, metric, bounded)
    linestyle = ("--", "-")[tuple(model_names).index(model)]
    ax.plot(times, mean, color=color, linestyle=linestyle, linewidth=1.8,
            label=model_names[model])
    ax.fill_between(times, low, high, color=color, alpha=.1, linewidth=0)
    ends = np.cumsum([stage["count"] for stage in results["settings"]["schedules"][schedule]])
    ax.errorbar(times[ends], mean[ends],
                yerr=np.maximum(0, np.vstack((mean[ends] - low[ends], high[ends] - mean[ends]))),
                fmt="none", ecolor=color, elinewidth=1., capsize=3, alpha=.8)


def _schedule_name(stages):
    return " → ".join(f"{stage['count']}{SHORT_NAMES[stage['kind']]}" for stage in stages)


def _title(model_names):
    return " vs ".join(name.split("（")[0] for name in model_names.values())


def _finish(fig, reference, title, figure_dir, stem, alpha=None, legend_colors=None,
            model_names=MODEL_NAMES, model_note=MODEL_NOTE):
    settings = reference["settings"]
    if legend_colors is None:
        legend_colors = dict(zip(model_names, MODEL_COLORS.values()))
    fig.suptitle(title, y=.985, fontsize=17)
    fig.legend(handles=[Line2D([], [], color=legend_colors[model], linestyle=style,
                               linewidth=2, label=model_names[model])
                        for model, style in zip(model_names, ("--", "-"))],
               loc="upper center", bbox_to_anchor=(.5, .96), ncol=2, frameon=False)
    rate = f"α={alpha:g}；" if alpha is not None else "横轴为等间距学习率类别；"
    note = (f"同一固定验证集{settings['validation_count']}题；每个模型使用相同的{settings['n_blocks']}个独立block，每个block重置参数。\n"
            "曲线为block均值；阴影及误差条为逐时刻95% t置信区间，以block为独立单位，不是验证题内误差。\n"
            f"{rate}任务、随机种子与探索协议相同；{model_note}；概率区间仅在图上裁到0—100%。")
    fig.text(.5, .015, note, ha="center", va="bottom", fontsize=9, color="#475569", linespacing=1.55)
    if figure_dir is not None:
        destination = Path(figure_dir)
        destination.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "svg"):
            fig.savefig(destination / f"{stem}.{suffix}", dpi=160, bbox_inches="tight", facecolor="white")
    return fig


def plot_policy_comparison(results_by_model, alpha=.01, figure_dir=None, *,
                           model_names=MODEL_NAMES, model_note=MODEL_NOTE):
    """四种任务结构×三种策略，比较线性与固定 RBF 的策略选择概率。"""
    reference = results_by_model[next(iter(model_names))][alpha]
    schedules = reference["settings"]["schedules"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(4, 3, figsize=(18, 17), sharey=True)
        for row, (schedule, stages) in enumerate(schedules.items()):
            for col, kind in enumerate(KINDS):
                ax = axes[row, col]
                for model in model_names:
                    _curve(ax, results_by_model[model][alpha], schedule, f"{kind}_pi", model,
                           COLORS[kind], bounded=True, model_names=model_names)
                _axis(ax, reference, schedule)
                ax.set_title(NAMES[kind], color=COLORS[kind], y=1.13)
                if col == 0:
                    ax.set_ylabel(f"{_schedule_name(stages)}\n平均选择概率 π")
        fig.subplots_adjust(left=.075, right=.985, bottom=.12, top=.88, hspace=.61, wspace=.15)
        return _finish(fig, reference, f"{_title(model_names)}：策略比例随训练变化", figure_dir,
                       f"policy_alpha_{alpha:g}", alpha, dict.fromkeys(model_names, "#334155"),
                       model_names, model_note)


def plot_performance_comparison(results_by_model, alpha=.01, figure_dir=None, *,
                                model_names=MODEL_NAMES, model_note=MODEL_NOTE):
    """四种结构×最优模式命中率及期望收益损失，均使用固定验证集。"""
    reference = results_by_model[next(iter(model_names))][alpha]
    colors = dict(zip(model_names, MODEL_COLORS.values()))
    schedules = reference["settings"]["schedules"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(4, 2, figsize=(15, 17))
        for row, (schedule, stages) in enumerate(schedules.items()):
            for col, metric in enumerate(("accuracy", "regret")):
                ax = axes[row, col]
                for model in model_names:
                    _curve(ax, results_by_model[model][alpha], schedule, metric, model,
                           colors[model], bounded=metric == "accuracy", model_names=model_names)
                _axis(ax, reference, schedule)
                if metric == "regret":
                    high = max(_values(results_by_model[model][alpha], schedule, metric)[2].max()
                               for model in model_names)
                    ax.set_ylim(0, max(.05, high * 1.08))
                    ax.yaxis.set_major_formatter(ScalarFormatter())
                    ax.set_yticks(np.linspace(0, ax.get_ylim()[1], 5))
                title = "最优模式命中率" if metric == "accuracy" else "期望收益损失（越低越好）"
                ax.set_title(title, y=1.13)
                if col == 0:
                    ax.set_ylabel(f"{_schedule_name(stages)}\n最优命中率")
                else:
                    ax.set_ylabel("最优期望收益 − 所选策略期望收益")
        fig.subplots_adjust(left=.09, right=.985, bottom=.12, top=.88, hspace=.61, wspace=.24)
        return _finish(fig, reference, f"{_title(model_names)}：学习效果随训练变化", figure_dir,
                       f"performance_alpha_{alpha:g}", alpha, model_names=model_names, model_note=model_note)


def plot_final_comparison(results_by_model, figure_dir=None, *,
                          model_names=MODEL_NAMES, model_note=MODEL_NOTE):
    """四种结构的训练终点，按学习率对比命中率及期望收益损失。"""
    first_model = next(iter(model_names))
    alphas = sorted(results_by_model[first_model])
    reference = results_by_model[first_model][alphas[0]]
    colors = dict(zip(model_names, MODEL_COLORS.values()))
    schedules = reference["settings"]["schedules"]
    positions = np.arange(len(alphas))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(19, 9))
        for col, (schedule, stages) in enumerate(schedules.items()):
            for row, metric in enumerate(("accuracy", "regret")):
                ax = axes[row, col]
                for model, style in zip(model_names, ("--", "-")):
                    end_values = np.array([np.array(_values(results_by_model[model][alpha], schedule, metric,
                                                             bounded=metric == "accuracy"))[:, -1]
                                           for alpha in alphas])
                    mean, low, high = end_values.T
                    ax.errorbar(positions, mean,
                                yerr=np.maximum(0, np.vstack((mean - low, high - mean))),
                                color=colors[model], linestyle=style,
                                marker="o", markersize=4, linewidth=1.8, capsize=3)
                ax.set(xticks=positions, xticklabels=[f"{alpha:g}" for alpha in alphas], xlabel="学习率 α")
                ax.grid(axis="y", color="#dbe1e7", linewidth=.6)
                ax.set_axisbelow(True)
                if row == 0:
                    ax.set_title(_schedule_name(stages), fontsize=12)
                    ax.set_ylim(0, 1)
                    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                else:
                    ax.set_ylim(bottom=0)
                if col == 0:
                    ax.set_ylabel("最终最优命中率" if row == 0 else "最终期望收益损失（越低越好）")
        fig.subplots_adjust(left=.06, right=.985, bottom=.2, top=.82, hspace=.32, wspace=.25)
        return _finish(fig, reference, f"{_title(model_names)}：不同学习率下的最终效果", figure_dir,
                       "final_comparison", model_names=model_names, model_note=model_note)

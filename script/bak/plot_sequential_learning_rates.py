"""分组比较七种学习率下的顺序学习轨迹，保留原四学习率图。"""

import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script import plot_sequential_schedules as shared


DEFAULT_RESULTS = ROOT / "data/maps/rooms_center_001/task_classification/sequential_learning_rates"
DEFAULT_FIGURES = ROOT / "figures/sequential_learning_rates"
BASE_RATES = (0.01, 0.03, 0.05, 0.1)
HIGHER_RATES = (0.1, 0.2, 0.3, 0.5)
RATE_COLORS = ("#475569", "#2563eb", "#b77a19", "#b91b64")
RATE_STYLES = (("--", "s"), ("-.", "^"), (":", "D"), ("-", "o"))


def load_results(result_dir=DEFAULT_RESULTS):
    """复用单组读取规则，核对比较中的种子、任务顺序和固定测试集。"""
    result_dir = Path(result_dir)
    settings = json.loads((result_dir / "settings.json").read_text(encoding="utf-8"))
    rates = tuple(float(rate) for rate in settings["learning_rates"])
    runs = {rate: shared.load_results(result_dir / settings["runs"][f"{rate:g}"]) for rate in rates}
    reference = runs[rates[0]]
    for rate, run in runs.items():
        np.testing.assert_allclose(run["settings"]["selected_config"]["alpha"], rate, rtol=0, atol=1e-12)
        if run["seeds"] != reference["seeds"] or run["settings"]["schedules"] != reference["settings"]["schedules"]:
            raise ValueError("学习率对照须使用相同种子和任务顺序")
        if run["settings"]["test_task_ids"] != reference["settings"]["test_task_ids"]:
            raise ValueError("学习率对照须使用同一固定测试集")
    return {"result_dir": result_dir, "settings": settings, "rates": rates,
            "runs": runs, "reference": reference}


def _schedule_label(results, schedule):
    stages = results["reference"]["settings"]["schedules"][schedule]
    return " → ".join(f"{stage['count']}{shared.SHORT_NAMES[stage['kind']]}" for stage in stages)


def _axis(ax, results, schedule, title):
    settings = results["reference"]["settings"]
    info = settings["schedule_info"][schedule]
    total = info["total_trials"]
    ax.set(xlim=(0, total), ylim=(0, 1), xlabel="已完成的训练 trial")
    ax.set_title(title, y=1.23, pad=6, fontsize=13)
    ticks = MaxNLocator(nbins=6, integer=True).tick_values(0, total)
    ax.set_xticks(np.unique(np.r_[ticks[(ticks >= 0) & (ticks <= total)], info["phase_boundaries"]]))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color="#dbe1e7", linewidth=0.6)
    ax.set_axisbelow(True)
    shared._stages(ax, settings["schedules"][schedule], info["phase_boundaries"])


def _note(results, uncertainty=False, rates=BASE_RATES):
    reference = results["reference"]
    settings = reference["settings"]
    config = settings["selected_config"]
    seeds = reference["seeds"]
    first = next(iter(settings["schedules"]))
    guided = len(settings["schedule_info"][first]["guide_trials"]) // len(settings["schedules"][first])
    spread = ("阴影为均值±1个种子样本标准差（SD，限于0—100%显示），不是置信区间。"
              if uncertainty else "每个检查点三模式的平均选择概率之和为100%；选择比例不等于条件命中率。")
    reference_note = "α=0.01为原设置" if 0.01 in rates else "α=0.1为已有对照参照"
    return (f"同一固定普通test{settings['test_count']}；曲线为{len(seeds)}个配对种子"
            f"（{seeds[0]}—{seeds[-1]}）的均值。{spread}\n"
            "色带为训练任务类别及实际trial区间，细虚线为阶段切换；各学习率使用相同任务与顺序。\n"
            f"共同先验Q0={config['prior']:g}；标准化统计固定于{settings['normalization_count']:,}个训练盘面；"
            f"每阶段前{guided}局均衡体验，其余ε={settings['epsilon']:g}；仅改变学习率α。\n"
            f"{reference_note}；此处作描述性比较，不据已查看的测试集选择最优α。")


def _finish(fig, title, handles, results, figure_dir, stem, uncertainty=False, rates=BASE_RATES):
    fig.suptitle(title, y=0.985, fontsize=17)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.946),
               ncol=len(handles), frameon=False)
    fig.text(0.5, 0.018, _note(results, uncertainty, rates), ha="center", va="bottom", fontsize=9.5,
             color="#475569", linespacing=1.65)
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.19, top=0.80, hspace=0.72, wspace=0.13)
    if figure_dir is not None:
        figure_dir = Path(figure_dir)
        figure_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "svg"):
            fig.savefig(figure_dir / f"{stem}.{suffix}", dpi=180, bbox_inches="tight", facecolor="white")
    return fig


def _plot_rates(rates):
    rates = BASE_RATES if rates is None else tuple(rates)
    if len(rates) != 4:
        raise ValueError("每张对照图须明确指定四个学习率")
    return rates


def _rate_label(rate, rates):
    annotation = "（原设置）" if rate == 0.01 else "（参照）" if rate == 0.1 and 0.01 not in rates else ""
    return f"α={rate:g}{annotation}"


def plot_free_progress(results, figure_dir=None, rates=None, suffix=""):
    """总览：每种顺序下比较四学习率的Free比例及跨种子标准差。"""
    rates = _plot_rates(rates)
    with plt.rc_context(shared.STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharey=True)
        for ax, schedule in zip(axes.flat, results["reference"]["settings"]["schedules"]):
            for rate, color, (linestyle, marker) in zip(rates, RATE_COLORS, RATE_STYLES):
                run = results["runs"][rate]
                values = shared._values(run, schedule, "free_pi")
                average, deviation = values.mean(axis=0), values.std(axis=0, ddof=1)
                trials = run["trials"][schedule]
                ax.fill_between(trials, np.clip(average - deviation, 0, 1), np.clip(average + deviation, 0, 1),
                                color=color, alpha=0.11, linewidth=0)
                ax.plot(trials, average, color=color, linestyle=linestyle, marker=marker,
                        markevery=max(1, int(trials[-1]) // 12), markersize=3.1, linewidth=1.8, clip_on=False)
            total = results["reference"]["settings"]["schedule_info"][schedule]["total_trials"]
            _axis(ax, results, schedule, f"{_schedule_label(results, schedule)}  |  共{total}局")
        for ax in axes[:, 0]:
            ax.set_ylabel("固定测试集平均Free选择概率 π")
        handles = [Line2D([], [], color=color, linestyle=style[0], marker=style[1], markersize=4,
                          label=_rate_label(rate, rates))
                   for rate, color, style in zip(rates, RATE_COLORS, RATE_STYLES)]
        title = "学习率对照：Free选择比例与种子间波动"
        if 0.01 not in rates:
            title = "高" + title
        return _finish(fig, title, handles, results, figure_dir, f"free_policy_overview{suffix}",
                       uncertainty=True, rates=rates)


def plot_policy_progress(results, schedule, figure_dir=None, rates=None, suffix=""):
    """完整对照：一个训练顺序下，四种学习率分别显示三模式平均概率。"""
    rates = _plot_rates(rates)
    with plt.rc_context(shared.STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharex=True, sharey=True)
        for ax, rate in zip(axes.flat, rates):
            run = results["runs"][rate]
            trials = run["trials"][schedule]
            for kind, schema in zip(shared.KINDS, shared.SCHEMAS):
                linestyle, marker = shared.STYLES[schema]
                ax.plot(trials, shared._values(run, schedule, f"{kind}_pi").mean(axis=0),
                        color=shared.COLORS[schema], linestyle=linestyle, marker=marker,
                        markevery=max(1, int(trials[-1]) // 12), markersize=3.2, linewidth=1.9, clip_on=False)
            _axis(ax, results, schedule, _rate_label(rate, rates))
            ax.tick_params(axis="x", labelbottom=True)
        for ax in axes[:, 0]:
            ax.set_ylabel("固定测试集平均选择概率 π")
        handles = [Line2D([], [], color=shared.COLORS[schema], linestyle=shared.STYLES[schema][0],
                          marker=shared.STYLES[schema][1], markersize=4, label=shared.NAMES[schema])
                   for schema in shared.SCHEMAS]
        total = results["reference"]["settings"]["schedule_info"][schedule]["total_trials"]
        return _finish(fig, f"{_schedule_label(results, schedule)}（共{total}局）：四种学习率的完整策略轨迹",
                       handles, results, figure_dir, f"policy_{schedule}{suffix}", rates=rates)


def final_summary(results, rates=None):
    """按训练顺序和学习率输出最终均值、样本标准差，避免只看Free比例。"""
    rows = []
    for schedule in results["reference"]["settings"]["schedules"]:
        for rate in results["rates"] if rates is None else rates:
            row = {"schedule": schedule, "label": _schedule_label(results, schedule), "alpha": rate}
            for metric in ("package_hit", "batch_hit", "free_hit", "free_pi", "accuracy", "regret"):
                values = shared._values(results["runs"][rate], schedule, metric)[:, -1]
                row[f"{metric}_mean"] = float(values.mean())
                row[f"{metric}_std"] = float(values.std(ddof=1))
            rows.append(row)
    return rows


def make_figures(result_dir=DEFAULT_RESULTS, figure_dir=DEFAULT_FIGURES):
    results = load_results(result_dir)
    figures = {}
    for rates, suffix in ((BASE_RATES, ""), (HIGHER_RATES, "_higher")):
        figures[f"free_policy_overview{suffix}"] = plot_free_progress(results, figure_dir, rates, suffix)
        for schedule in results["reference"]["settings"]["schedules"]:
            figures[f"policy_{schedule}{suffix}"] = plot_policy_progress(results, schedule, figure_dir, rates, suffix)
    return figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURES)
    args = parser.parse_args()
    for figure in make_figures(args.result_dir, args.figure_dir).values():
        plt.close(figure)
    print(f"原组与高学习率组共十张图已保存为PNG/SVG：{args.figure_dir}")


if __name__ == "__main__":
    main()

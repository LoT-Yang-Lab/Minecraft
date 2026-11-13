"""单一来源持续训练：区分精确程序概率、实际行为比例与经验稳定性。"""

import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from script.plot_normative_experiment import AGENT_NAMES, COLORS, NAMES, STYLE


FEATURES = ("d_PP", "d_DD", "d_PD")
PROGRAMS = ("package", "batch", "unigram")
BEHAVIORS = ("package", "batch", "mixed")
KEYS = ["schedule", "repeat", "agent", "trial", "group"]
DEFAULT_RESULTS = ROOT / "data/normative_agent_single_source_learning"
DEFAULT_FIGURES = ROOT / "figures/normative_agent_single_source_learning"


def exact_program_probabilities(states, features, beta, value_model):
    """批量计算当前Meta的同一softmax公式；最后两轴为任务和程序。"""
    states = np.asarray(states, dtype=np.float64)
    features = np.asarray(features, dtype=np.float64)
    if value_model == "linear":
        encoded = np.column_stack((np.ones(len(features)), features))
        values = np.einsum("...pf,nf->...np", states, encoded)
    else:
        values = np.broadcast_to(states[..., None, :], states.shape[:-1] + (len(features), 3))
    logits = beta * (values - values.max(axis=-1, keepdims=True))
    probabilities = np.exp(logits)
    return probabilities / probabilities.sum(axis=-1, keepdims=True)


def estimate_stability(trials, probabilities, window=100, tolerance=.03, tail=200,
                       min_remaining=200):
    """估计三类均值的窗口稳定性，不把有限观察等同数学收敛。

    trial=0不进入窗口。参考值为最后tail局的原始概率均值；最早稳定点
    至少观察window局，且其后仍有min_remaining局。自该点至结束的每个
    完整尾随窗口，三项均值都必须在参考值的tolerance内。
    """
    trials = np.asarray(trials)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    order = np.argsort(trials)
    trials, probabilities = trials[order], probabilities[order]
    post = trials > 0
    trials, probabilities = trials[post], probabilities[post]
    total = int(trials[-1]) if len(trials) else 0
    reference = probabilities[-tail:].mean(axis=0) if len(trials) else np.full(3, np.nan)
    rolling = pd.DataFrame(probabilities).rolling(window, min_periods=window).mean().to_numpy()
    deviation = np.max(np.abs(rolling - reference), axis=1)
    future = np.maximum.accumulate(np.where(np.isnan(deviation), np.inf, deviation)[::-1])[::-1]
    candidates = (trials >= window) & (total - trials >= min_remaining) & (future <= tolerance)
    if len(trials) < tail:
        candidates[:] = False
    found = np.flatnonzero(candidates)
    stable = int(trials[found[0]]) if len(found) else np.nan
    drift = (probabilities[-window:].mean(axis=0) - probabilities[-2 * window:-window].mean(axis=0)
             if len(trials) >= 2 * window else np.full(3, np.nan))
    return {"stable_trial": stable,
            "status": "达到预设窗口稳定标准" if len(found) else "未在观察期内稳定",
            "observed_trials": total, "window": window, "tolerance": tolerance,
            "tail": tail, "min_remaining": min_remaining,
            "tail_mean": reference, "tail_drift": drift,
            "tail_drift_max_abs": float(np.max(np.abs(drift))),
            "last_window_deviation": float(deviation[-1]) if len(deviation) else np.nan,
            "future_max_deviation": float(future[found[0]]) if len(found) else np.nan}


def _program_frame(directory, settings, tasks):
    features = tasks[list(FEATURES)].to_numpy(dtype=np.float64)
    groups = {"all": np.ones(len(tasks), dtype=bool),
              **{kind: tasks.source_class.eq(kind).to_numpy() for kind in BEHAVIORS}}
    rows = []
    with np.load(directory / "model_states.npz") as states:
        for schedule, stages in settings["schedules"].items():
            trial_count = sum(stage["count"] for stage in stages)
            trials = np.arange(trial_count + 1)
            for agent in (name for name in settings["agents"] if name != "grounded"):
                model = "linear" if agent == "linear" else "direct"
                key = f"{schedule}_{agent}_{'weights' if model == 'linear' else 'q_values'}"
                for repeat in range(settings["repeats"]):
                    probabilities = exact_program_probabilities(
                        states[key][repeat], features, settings["parameters"]["beta_meta"], model)
                    for group, mask in groups.items():
                        values = probabilities[:, mask].mean(axis=1)
                        rows.append(pd.DataFrame({"schedule": schedule, "repeat": repeat,
                                                  "agent": agent, "trial": trials, "group": group,
                                                  "task_count": int(mask.sum()),
                                                  **{f"program_{kind}": values[:, i]
                                                     for i, kind in enumerate(PROGRAMS)}}))
    return pd.concat(rows, ignore_index=True)


def _curve_summary(frame, measure, categories):
    keys = ["schedule", "agent", "group", "trial"]
    metrics = [f"{measure}_{kind}" for kind in categories]
    stats = frame.groupby(keys, sort=False)[metrics].agg(["mean", "std", "count"])
    rows = []
    for metric, category in zip(metrics, categories):
        item = stats[metric].copy()
        error = t.ppf(.975, item["count"] - 1) * item["std"] / np.sqrt(item["count"])
        item["low"], item["high"] = item["mean"] - error, item["mean"] + error
        item = item.rename(columns={"count": "n"}).drop(columns="std").reset_index()
        item["measure"], item["category"] = measure, category
        rows.append(item)
    return pd.concat(rows, ignore_index=True)


def summarize_single_source(result_dir, window=100, tolerance=.03, tail=200,
                            min_remaining=200):
    """保存精确π、实际行为曲线的重复间区间和预设经验稳定性汇总。"""
    directory = Path(result_dir)
    settings = json.loads((directory / "settings.json").read_text(encoding="utf-8"))
    tasks = pd.read_csv(directory / "test_tasks.csv")
    programs = _program_frame(directory, settings, tasks)
    programs.to_csv(directory / "program_probabilities_by_trial.csv", index=False)
    behaviors = pd.read_csv(directory / "fixed_test_by_trial.csv")
    behaviors = behaviors.loc[behaviors.agent.isin(programs.agent.unique())].copy()
    for kind in BEHAVIORS:
        behaviors[f"behavior_{kind}"] = behaviors[f"behavior_{kind}_count"] / behaviors.evaluation_count
    curves = pd.concat([_curve_summary(programs, "program", PROGRAMS),
                        _curve_summary(behaviors, "behavior", BEHAVIORS)], ignore_index=True)
    curves.to_csv(directory / "single_source_curve_summary.csv", index=False)
    records = []
    for schedule, stages in settings["schedules"].items():
        source = stages[0]["kind"]
        for agent in programs.agent.unique():
            for measure, categories in (("program", PROGRAMS), ("behavior", BEHAVIORS)):
                for group in ("all", source):
                    selected = curves.loc[(curves.schedule == schedule) & (curves.agent == agent) &
                                          (curves.measure == measure) & (curves.group == group)]
                    values = selected.pivot(index="trial", columns="category", values="mean")[list(categories)]
                    result = estimate_stability(values.index, values.to_numpy(), window, tolerance, tail, min_remaining)
                    means, drift = result.pop("tail_mean"), result.pop("tail_drift")
                    records.append({"schedule": schedule, "source_class": source, "agent": agent,
                                    "measure": measure, "group": group, **result,
                                    "late_package": means[0], "late_batch": means[1],
                                    "late_third": means[2], "third_category": categories[2],
                                    **{f"tail_{kind}": means[i] for i, kind in enumerate(categories)},
                                    **{f"drift_{kind}": drift[i] for i, kind in enumerate(categories)}})
    convergence = pd.DataFrame(records)
    convergence.to_csv(directory / "convergence_summary.csv", index=False)
    note = {"program_rule": "按每次更新后的参数计算精确softmax，再在固定题目上平均，不使用抽样程序比例",
            "behavior_rule": "由固定测试中实际抽取程序对应的真实六事件序列计数；每点固定题目与分母",
            "interval_rule": "repeat为独立单位；逐点均值和95% t区间；画图不平滑",
            "stability_rule": "先跨repeat求每trial三概率均值；trial=0排除。找最早t，使自t至结束的所有完整尾随窗口均值，三项都距最后tail局原始均值不超过tolerance；t之后至少保留min_remaining局。未满足则不报告稳定局数。",
            "limitation": "固定学习率和随机回报下不保证数学收敛；这里仅估计给定观察范围内的均值窗口稳定性，稳定值不等于100%或最优。",
            "window": window, "tolerance": tolerance, "tail": tail, "min_remaining": min_remaining}
    (directory / "single_source_analysis.json").write_text(
        json.dumps(note, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"programs": programs, "curves": curves, "convergence": convergence}


def plot_single_source(result_dir, agent, figure_dir=None):
    """每行一个单来源训练；左为精确程序π，右为同一固定混合测试的实际序列。"""
    directory = Path(result_dir)
    settings = json.loads((directory / "settings.json").read_text(encoding="utf-8"))
    curves = pd.read_csv(directory / "single_source_curve_summary.csv")
    curves = curves.loc[(curves.agent == agent) & (curves.group == "all")]
    test_count = len(pd.read_csv(directory / "test_tasks.csv"))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(settings["schedules"]), 2, figsize=(13, 11), squeeze=False)
        for row, (schedule, stages) in enumerate(settings["schedules"].items()):
            source = stages[0]["kind"]
            total = sum(stage["count"] for stage in stages)
            for col, (measure, categories) in enumerate((("program", PROGRAMS), ("behavior", BEHAVIORS))):
                ax = axes[row, col]
                selected = curves.loc[(curves.schedule == schedule) & (curves.measure == measure)]
                for kind, style in zip(categories, ("-", "--", "-.")):
                    item = selected.loc[selected.category == kind].sort_values("trial")
                    x = item.trial.to_numpy()
                    ax.plot(x, item["mean"], color=COLORS[kind], linestyle=style, linewidth=1.6, label=NAMES[kind])
                    ax.fill_between(x, np.clip(item.low, 0, 1), np.clip(item.high, 0, 1),
                                    color=COLORS[kind], alpha=.13, linewidth=0)
                ax.set_title(f"仅 {NAMES[source]} 训练：{'顶层程序概率' if col == 0 else '实际序列比例'}")
                ax.set(xlim=(0, total), ylim=(0, 1), xlabel="已完成训练 trial（更新后）", ylabel="概率／比例")
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
                ax.grid(axis="y", color="#dbe1e7", linewidth=.6)
                ax.set_axisbelow(True)
        for col, position in enumerate((.28, .76)):
            handles, labels = axes[0, col].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(position, .945),
                       ncol=3, frameon=False, columnspacing=1.3)
        fig.suptitle(f"单一类型持续训练｜{AGENT_NAMES[agent]}", fontsize=16, y=.985)
        fig.text(.5, .015,
                 f"{settings['repeats']} 次独立重复；各来源使用同一固定混合测试集（{test_count} 题，每题 {settings['evaluation_repeats']} 次抽样）。\n"
                 "左列：按更新后参数计算精确 softmax π，初始均为1/3；右列：按完整真实事件序列分类，Unigram可产生三类行为。\n"
                 "曲线不平滑；阴影为以repeat为独立单位的逐点95% t区间，区间仅在图上裁到0–100%。",
                 ha="center", va="bottom", fontsize=9, color="#475569")
        fig.subplots_adjust(left=.08, right=.98, top=.86, bottom=.13, hspace=.40, wspace=.20)
        if figure_dir is not None:
            target = Path(figure_dir)
            target.mkdir(parents=True, exist_ok=True)
            fig.savefig(target / f"single_source_{agent}.png", dpi=160, bbox_inches="tight")
        return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURES)
    args = parser.parse_args()
    result = summarize_single_source(args.result_dir)
    for name in ("abstract", "linear"):
        plt.close(plot_single_source(args.result_dir, name, args.figure_dir))
    print(result["convergence"].loc[lambda frame: frame.group.eq("all"),
                                    ["schedule", "agent", "measure", "stable_trial", "status"]].to_string(index=False))

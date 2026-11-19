"""绘制三组 agent 的训练轨迹、固定测试行为及配对差值。"""

import argparse
from itertools import product
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "data/agent_learning_comparison_multigoal"
DEFAULT_FIGURES = ROOT / "figures/agent_learning_comparison_multigoal"
AGENTS = ("direct", "linear", "grounded")
AGENT_NAMES = {"direct": "Direct-Q full", "linear": "Linear full", "grounded": "共同 Unigram"}
PROGRAMS = ("package", "batch", "unigram")
PATTERNS = ("package", "batch", "mixed")
NAMES = {"package": "Package", "batch": "Batch", "unigram": "Unigram", "mixed": "Mixed"}
COLORS = {"package": "#b77a19", "batch": "#b91b64", "unigram": "#2563eb", "mixed": "#2563eb"}
STYLES = {"package": "--", "batch": "-.", "unigram": "-", "mixed": "-"}
STYLE = {"font.family": "Noto Sans CJK JP", "font.size": 10,
         "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"}
BEHAVIOR_METRICS = tuple(f"behavior_{kind}" for kind in PATTERNS)
PROGRAM_METRICS = tuple(f"program_{kind}" for kind in PROGRAMS)


def load_results(result_dir=DEFAULT_RESULTS):
    """读取设置及三张原始记录表；保留逐 repeat 数据以便重新汇总。"""
    directory = Path(result_dir)
    settings = json.loads((directory / "settings.json").read_text(encoding="utf-8"))
    results = {"settings": settings}
    for name in ("history", "training", "checkpoints"):
        results[name] = pd.read_csv(directory / f"{name}.csv")
    history = results["history"]
    if history.duplicated(["schedule", "repeat", "agent", "trial", "group"]).any():
        raise ValueError("history.csv 的 schedule/repeat/agent/trial/group 必须唯一")
    for metrics in (BEHAVIOR_METRICS, PROGRAM_METRICS):
        values = history[list(metrics)].to_numpy(dtype=float)
        if (not np.isfinite(values).all() or (values < 0).any() or (values > 1).any()
                or not np.allclose(values.sum(axis=1), 1, atol=1e-9, rtol=0)):
            raise ValueError("history.csv 的三类概率或行为比例须在 0—1 内且和为 1")
    return results


def summarize(frame, metrics, by=("agent", "trial")):
    """返回均值及逐点 95% t 区间，独立单位是 repeat。

    先在每个 repeat 内取均值，防止测试题或重复观测被误当作独立重复。
    区间保留原始上下界；单个 repeat 的区间为 NaN。
    """
    if isinstance(metrics, str):
        metrics = [metrics]
    by = list(by)
    repeated = frame.groupby([*by, "repeat"], dropna=False, sort=True)[list(metrics)].mean()
    output = []
    for keys, rows in repeated.groupby(level=list(range(len(by))), sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(by, keys))
        row["n"] = len(rows)
        for metric in metrics:
            values = rows[metric].dropna().to_numpy(dtype=float)
            mean = values.mean() if len(values) else np.nan
            error = t.ppf(.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan
            row.update({f"{metric}_mean": mean, f"{metric}_ci_low": mean - error,
                        f"{metric}_ci_high": mean + error})
        output.append(row)
    return pd.DataFrame(output)


def paired_differences(history, agent, metrics=(*BEHAVIOR_METRICS, "movement_steps")):
    """按方案、repeat、trial、测试来源配对，计算 full 减共同 Unigram。"""
    if agent not in AGENTS[:2]:
        raise ValueError("配对差值的 agent 须为 direct 或 linear")
    keys = ["schedule", "repeat", "trial", "group"]
    full = history.loc[history.agent == agent, [*keys, *metrics]]
    grounded = history.loc[history.agent == "grounded", [*keys, *metrics]]
    paired = full.merge(grounded, on=keys, suffixes=("_full", "_grounded"), how="outer", validate="one_to_one", indicator=True)
    if not paired["_merge"].eq("both").all():
        raise ValueError("每条 full 记录必须有相同 repeat/trial/group 的 共同 Unigram 记录")
    result = paired[keys].copy()
    result["agent"] = agent
    for metric in metrics:
        result[metric] = paired[f"{metric}_full"] - paired[f"{metric}_grounded"]
    return result


def _select(results, table, schedule, group=None):
    frame = results[table]
    selected = frame[frame.schedule == schedule]
    if group is not None:
        selected = selected[selected.group == group]
    if selected.empty:
        raise ValueError(f"{table} 没有方案 {schedule!r}、来源 {group!r} 的数据")
    return selected


def _axis(ax, results, schedule, probability=True, training=False):
    stages = results["settings"]["schedules"][schedule]
    boundaries = np.r_[0, np.cumsum([stage["count"] for stage in stages])]
    ax.set_xlim((.5, boundaries[-1] + .5) if training else (0, max(1, boundaries[-1])))
    ax.set_xlabel("训练 trial（选择前）" if training else "已完成的训练 trial（更新后）")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    for boundary in boundaries[1:-1]:
        ax.axvline(boundary + (.5 if training else 0), color="#64748b", linestyle=":", linewidth=1)
    if probability:
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color="#dbe1e7", linewidth=.6)
    ax.set_axisbelow(True)


def _curves(ax, summary, metrics, labels, *, probability=True):
    x = summary.trial.to_numpy()
    for metric, label in zip(metrics, labels):
        mean, low, high = (summary[f"{metric}_{field}"].to_numpy(dtype=float)
                           for field in ("mean", "ci_low", "ci_high"))
        if probability:
            low, high = np.clip(low, 0, 1), np.clip(high, 0, 1)
        color = COLORS.get(label, "#334155")
        ax.plot(x, mean, color=color, linestyle=STYLES.get(label, "-"), linewidth=1.8, label=NAMES.get(label, label))
        ax.fill_between(x, low, high, color=color, alpha=.14, linewidth=0)


def _finish(fig, results, schedule, title, stem, figure_dir, *, legend=None, note=None):
    stages = results["settings"]["schedules"][schedule]
    order = " → ".join(f"{NAMES[stage['kind']]} × {stage['count']}" for stage in stages)
    fig.suptitle(f"{title}\n{order}", fontsize=14, y=.98)
    if legend:
        fig.legend(handles=[Line2D([], [], color=COLORS[kind], linestyle=STYLES[kind], linewidth=2, label=NAMES[kind])
                            for kind in legend],
                   loc="upper center", bbox_to_anchor=(.5, .88), ncol=3, frameon=False)
    if note is None:
        note = "曲线为跨 repeat 均值；阴影为逐点 95% t 置信区间，以 repeat 为独立单位；概率区间仅在图上裁到 0—100%。"
    settings = results["settings"]
    sample_note = f"{settings['repeats']} 个独立 repeat。"
    if stem.startswith("checkpoints"):
        per_condition = int(results["checkpoints"].task_count.iloc[0])
        sample_note += f"八类条件各 {per_condition} 题（共 {8 * per_condition} 题），每检查点复用。"
    elif not stem.startswith("training"):
        sample_note += (f"固定测试按 Package / Batch / Mixed 来源各 {settings['test_per_class']} 题"
                        f"（共 {3 * settings['test_per_class']} 题），每时点复用。")
    note = sample_note + "\n" + note
    fig.text(.5, .025, note, ha="center", va="bottom", fontsize=9, color="#475569")
    if figure_dir is not None:
        directory = Path(figure_dir)
        directory.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "svg"):
            fig.savefig(directory / f"{stem}_{schedule}.{suffix}", dpi=160, bbox_inches="tight")
    return fig


def plot_learning(results, schedule, view="behavior", group="all", figure_dir=None):
    """固定测试集更新后的行为比例（三组）或程序选择概率（两组 full）。"""
    if view not in ("behavior", "program"):
        raise ValueError("view 须为 behavior 或 program")
    agents = AGENTS if view == "behavior" else AGENTS[:2]
    kinds = PATTERNS if view == "behavior" else PROGRAMS
    metrics = [f"{view}_{kind}" for kind in kinds]
    frame = _select(results, "history", schedule, group)
    summary = summarize(frame, metrics)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(agents), figsize=(5.3 * len(agents), 5.5), sharey=True, squeeze=False)
        for ax, agent in zip(axes.flat, agents):
            _curves(ax, summary[summary.agent == agent], metrics, kinds)
            _axis(ax, results, schedule)
            ax.set_title(AGENT_NAMES[agent])
        axes[0, 0].set_ylabel("测试行为比例" if view == "behavior" else "测试程序选择概率")
        fig.subplots_adjust(left=.07, right=.985, bottom=.25, top=.75, wspace=.17)
        title = f"更新后固定测试：{'行为模式' if view == 'behavior' else '程序选择'}（来源：{NAMES.get(group, '全部')}）"
        description = ("行为按完整取送动作序列分类为 Package / Batch / Mixed，独立于选中程序。" if view == "behavior"
                       else "程序概率为 Package / Batch / Unigram 的选择概率；完整序列的行为分类另行统计。")
        note = description + "\n均值与逐点 95% t 区间以 repeat 为独立单位；区间仅在图上裁到 0—100%。"
        return _finish(fig, results, schedule, title, f"{view}_{group}", figure_dir, legend=kinds, note=note)


def plot_by_source(results, schedule, figure_dir=None):
    """三组 agent × 三类测试题来源的行为比例。"""
    frame = _select(results, "history", schedule)
    summary = summarize(frame, BEHAVIOR_METRICS, by=("agent", "group", "trial"))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 3, figsize=(16, 11), sharex=True, sharey=True)
        for row, agent in enumerate(AGENTS):
            for col, source in enumerate(PATTERNS):
                ax = axes[row, col]
                selected = summary[(summary.agent == agent) & (summary.group == source)]
                _curves(ax, selected, BEHAVIOR_METRICS, PATTERNS)
                _axis(ax, results, schedule)
                ax.set_title(f"{AGENT_NAMES[agent]}｜{NAMES[source]} 来源")
                if col == 0:
                    ax.set_ylabel("测试行为比例")
                if row < 2:
                    ax.set_xlabel("")
        fig.subplots_adjust(left=.065, right=.985, bottom=.14, top=.81, hspace=.32, wspace=.16)
        note = ("每格展示对应来源的完整取送序列行为分类比例（Package / Batch / Mixed）。\n"
                "曲线为跨 repeat 均值；阴影为逐点 95% t 区间，以 repeat 为独立单位；图中区间裁到 0—100%。")
        return _finish(fig, results, schedule, "更新后固定测试：按题目来源分组", "by_source", figure_dir,
                       legend=PATTERNS, note=note)


def plot_schedule_comparison(results, view="behavior", group="all", figure_dir=None):
    """每行一种任务结构、两列 Full；行为图叠加共同 Unigram 均值基线。"""
    kinds = PATTERNS if view == "behavior" else PROGRAMS
    metrics = [f"{view}_{kind}" for kind in kinds]
    schedules = results["settings"]["schedules"]
    short = {"package": "P", "batch": "B", "mixed": "M"}
    history = results["history"].loc[results["history"].group == group]
    summary = summarize(history, metrics, by=("schedule", "agent", "trial"))
    with plt.rc_context(STYLE):
        height = 3.1 * len(schedules) + 2.2
        fig, axes = plt.subplots(len(schedules), 2, figsize=(14, height),
                                 sharey=True, squeeze=False)
        for row, (schedule, stages) in enumerate(schedules.items()):
            order = " → ".join(f"{stage['count']}{short[stage['kind']]}" for stage in stages)
            selected = summary.loc[summary.schedule == schedule]
            for col, agent in enumerate(AGENTS[:2]):
                ax = axes[row, col]
                _curves(ax, selected.loc[selected.agent == agent], metrics, kinds)
                if view == "behavior":
                    baseline = selected.loc[selected.agent == "grounded"]
                    for metric, kind in zip(metrics, kinds):
                        ax.plot(baseline.trial, baseline[f"{metric}_mean"], color=COLORS[kind],
                                linestyle=":", linewidth=1.5, alpha=.8, label=f"共同 Unigram {NAMES[kind]}")
                _axis(ax, results, schedule)
                ax.set_yticks(np.linspace(0, 1, 5))
                ax.set_title(f"{order}  |  {AGENT_NAMES[agent]}", fontsize=11, pad=10)
                if col == 0:
                    ax.set_ylabel("测试行为比例" if view == "behavior" else "程序选择概率")
        title = "实际序列行为：Full 与共同 Unigram 基线" if view == "behavior" else "顶层程序选择概率"
        fig.suptitle(f"不同任务结构的学习对照｜{title}", fontsize=15, y=.985)
        handles = []
        for kind in kinds:
            handles.append(Line2D([], [], color=COLORS[kind], linestyle=STYLES[kind], linewidth=2,
                                  label=f"Full {NAMES[kind]}"))
            if view == "behavior":
                handles.append(Line2D([], [], color=COLORS[kind], linestyle=":", linewidth=1.5,
                                      label=f"共同 Unigram {NAMES[kind]}"))
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1 - .35 / height), ncol=3, frameon=False)
        settings = results["settings"]
        note = (f"每行一种训练结构，P/B/M 表示 Package/Batch/Mixed 来源；各行横轴按真实 trial 数显示。\n"
                f"同一固定测试集：三来源各 {settings['test_per_class']} 题；{settings['repeats']} 次独立重复；"
                "阴影为 Full 均值的逐点 95% t 区间。")
        if view == "behavior":
            note += "\n行为由完整事件序列分类；同色点线为 共同 Unigram 均值基线，基线未画置信区间。"
        else:
            note += "\n三条曲线表示 Meta 程序概率；共同 Unigram 固定选择 Unigram，其行为基线见行为总图。"
        fig.text(.5, .02, note, ha="center", va="bottom", fontsize=9, color="#475569")
        fig.subplots_adjust(left=.07, right=.985, bottom=1.05 / height,
                            top=1 - 1.55 / height, hspace=.66, wspace=.17)
        if figure_dir is not None:
            directory = Path(figure_dir)
            directory.mkdir(parents=True, exist_ok=True)
            for suffix in ("png", "svg"):
                fig.savefig(directory / f"{view}_schedules_{group}.{suffix}", dpi=160, bbox_inches="tight")
        return fig


def plot_differences(results, schedule, figure_dir=None):
    """full 与共同 Unigram 的逐 repeat 配对差值；保留正负号。"""
    frame = _select(results, "history", schedule, "all")
    metrics = (*BEHAVIOR_METRICS, "movement_steps")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(19, 8), sharex=True)
        for row, agent in enumerate(AGENTS[:2]):
            summary = summarize(paired_differences(frame, agent, metrics), metrics)
            for col, metric in enumerate(metrics):
                ax = axes[row, col]
                _curves(ax, summary, [metric], [PATTERNS[col] if col < 3 else "移动步数"], probability=False)
                _axis(ax, results, schedule, probability=False)
                ax.axhline(0, color="#64748b", linewidth=.8)
                ax.set_title(f"{AGENT_NAMES[agent]} − 共同 Unigram\n{NAMES[PATTERNS[col]] if col < 3 else '移动步数'}")
                ax.set_ylabel("行为比例差" if col < 3 else "平均移动步数差")
                if col < 3:
                    ax.set_ylim(-1, 1)
                    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        fig.subplots_adjust(left=.06, right=.985, bottom=.16, top=.79, hspace=.45, wspace=.3)
        note = "更新后同一固定测试集；先在相同 repeat 内做 full − 共同 Unigram，再对差值计算均值及逐点 95% t 区间。"
        return _finish(fig, results, schedule, "配对差值：行为比例与移动代价", "differences", figure_dir, note=note)


def plot_training_patterns(results, schedule, figure_dir=None):
    """每行一个 repeat，颜色表示训练中实际产生的动作序列模式。"""
    frame = _select(results, "training", schedule)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 1, figsize=(16, 9), sharex=True)
        cmap = ListedColormap([COLORS[kind] for kind in PATTERNS])
        norm = BoundaryNorm(np.arange(4) - .5, cmap.N)
        for ax, agent in zip(axes, AGENTS):
            data = frame[frame.agent == agent].pivot(index="repeat", columns="trial", values="pattern").sort_index().sort_index(axis=1)
            codes = data.apply(lambda column: column.map(dict(zip(PATTERNS, range(3))))).to_numpy(dtype=float)
            ax.imshow(codes, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest",
                      extent=(data.columns.min() - .5, data.columns.max() + .5, len(data) - .5, -.5))
            shown = np.unique(np.linspace(0, len(data) - 1, min(5, len(data)), dtype=int))
            ax.set_yticks(shown, [str(data.index[index]) for index in shown])
            ax.set_ylabel("repeat")
            ax.set_title(AGENT_NAMES[agent])
            _axis(ax, results, schedule, probability=False, training=True)
            ax.grid(False)
            ax.set_xlabel("训练 trial（实际执行结果）")
        fig.subplots_adjust(left=.07, right=.985, bottom=.12, top=.78, hspace=.45)
        note = "每个格子对应一次已完成训练；Package / Batch / Mixed 来自完整取送动作序列分类，与选中程序可不同。"
        return _finish(fig, results, schedule, "训练实际行为：逐 repeat 轨迹", "training_patterns", figure_dir,
                       legend=PATTERNS, note=note)


def summarize_training(results, schedule):
    """按 repeat 及训练阶段内窗口计算模式比例，再汇总训练前 policy。"""
    frame = _select(results, "training", schedule).sort_values(["agent", "repeat", "trial"]).copy()
    window = results["settings"]["window"]
    ends = np.cumsum([stage["count"] for stage in results["settings"]["schedules"][schedule]])
    frame["stage_index"] = np.searchsorted(ends, frame.trial.to_numpy(), side="left")
    for kind in PATTERNS:
        frame[f"pattern_{kind}"] = (frame.pattern == kind).astype(float)
        frame[f"pattern_{kind}"] = frame.groupby(["agent", "repeat", "stage_index"])[f"pattern_{kind}"].transform(
            lambda values: values.rolling(window, min_periods=1).mean())
    return summarize(frame, [*(f"pre_{kind}" for kind in PROGRAMS), *(f"pattern_{kind}" for kind in PATTERNS)])


def plot_training_behavior(results, schedule, figure_dir=None):
    """训练前程序概率与窗口内实际行为，避免混同于更新后固定测试。"""
    summary = summarize_training(results, schedule)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 2, figsize=(14, 11), sharex=True, sharey=True)
        for row, agent in enumerate(AGENTS):
            selected = summary[summary.agent == agent]
            for col, (prefix, kinds) in enumerate((("pre", PROGRAMS), ("pattern", PATTERNS))):
                ax = axes[row, col]
                _curves(ax, selected, [f"{prefix}_{kind}" for kind in kinds], kinds)
                _axis(ax, results, schedule, training=True)
                ax.set_title(f"{AGENT_NAMES[agent]}｜{'训练前程序概率' if col == 0 else '窗口内实际模式比例'}")
                ax.set_ylabel("程序概率" if col == 0 else "实际模式比例")
                if row < 2:
                    ax.set_xlabel("")
        for ax, kinds in zip(axes[0], (PROGRAMS, PATTERNS)):
            ax.legend(handles=[Line2D([], [], color=COLORS[kind], linestyle=STYLES[kind], linewidth=2,
                                      label=NAMES[kind]) for kind in kinds],
                      loc="upper center", bbox_to_anchor=(.5, 1.32), ncol=3, frameon=False)
        fig.subplots_adjust(left=.07, right=.985, bottom=.14, top=.75, hspace=.35, wspace=.2)
        note = (f"左列为每题更新前 policy；右列为各 repeat、各阶段内最近 {results['settings']['window']} 题的实际模式比例（阶段开头用已有题）。\n"
                "题目随训练序列变化；阴影为跨 repeat 的逐点 95% t 区间，不是固定测试表现。")
        return _finish(fig, results, schedule, "训练过程：选择前 policy 与实际动作模式", "training_behavior", figure_dir, note=note)


def plot_checkpoints(results, schedule, figure_dir=None, agent=None):
    """在固定八条件上比较阶段末程序概率，可单独展示一个 full。"""
    frame = _select(results, "checkpoints", schedule)
    trials = sorted(frame.trial.unique())
    conditions = ["_".join(parts) for parts in product(("near", "far"), repeat=3)]
    agents = AGENTS[:2] if agent is None else (agent,)
    stage_titles = {0: "初始"}
    completed = 0
    for stage in results["settings"]["schedules"][schedule]:
        completed += stage["count"]
        stage_titles[completed] = f"{NAMES[stage['kind']]} block 后"
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(agents), len(trials),
                                 figsize=(max(9, 3.3 * len(trials)), 9 if agent is None else 5.3), squeeze=False)
        for row, name in enumerate(agents):
            for col, trial in enumerate(trials):
                ax = axes[row, col]
                selected = frame[(frame.agent == name) & (frame.trial == trial)]
                values = (selected.groupby("condition")[list(PROGRAM_METRICS)].mean().reindex(conditions).to_numpy())
                im = ax.imshow(values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
                ax.set_xticks(range(3), [NAMES[kind] for kind in PROGRAMS], rotation=25 if agent is None else 0)
                labels = ([condition.replace("_", " / ") for condition in conditions] if agent is None
                          else [condition.replace("near", "近").replace("far", "远").replace("_", "")
                                for condition in conditions])
                ax.set_yticks(range(len(conditions)), labels if col == 0 or agent is not None else [])
                if agent is None:
                    title = f"{AGENT_NAMES[name]}\n更新后 trial {trial}"
                    ax.set_title(title)
                else:
                    ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False)
                    ax.set_title(stage_titles[trial], pad=25)
                    ax.set_xticks(np.arange(4) - .5, minor=True)
                    ax.set_yticks(np.arange(9) - .5, minor=True)
                    ax.grid(which="minor", color="#d4dae2", linewidth=.5)
                    ax.tick_params(which="minor", bottom=False, left=False)
                    ax.text(.5, -.08, f"trial {trial}",
                            transform=ax.transAxes, ha="center", fontsize=9, color="#475569")
                for (y, x), value in np.ndenumerate(values):
                    label = f"{value:.0%}" if agent is None else f"{value:.1%}"
                    ax.text(x, y, label, ha="center", va="center", color="white" if value > .55 else "#172554", fontsize=9)
        fig.subplots_adjust(left=.18 if agent is None else .06, right=.91,
                            bottom=.17 if agent is None else .25, top=.79 if agent is None else .70,
                            wspace=.15 if agent is None else .40, hspace=.45)
        color_ax = fig.add_axes((.93, .2, .015, .53) if agent is None else (.94, .29, .012, .37))
        fig.colorbar(im, cax=color_ax, format=PercentFormatter(1), label="平均程序选择概率")
        note = ("每次读取同一固定评估集的全部八类条件；三项顺序 d_PP / d_DD / d_PD；先逐任务 softmax，再对布局与独立重复求平均。\n"
                "Direct-Q不读取距离、所有条件共享三个Q，因此同一检查点各行相同；Linear使用含bias的三维特征。")
        title = ("检查点：距离条件与程序选择" if agent is None
                 else f"{AGENT_NAMES[agent]}：累计学习后的程序选择")
        stem = "checkpoints" if agent is None else f"checkpoints_{agent}"
        return _finish(fig, results, schedule, title, stem, figure_dir, note=note)


def make_figures(result_dir=DEFAULT_RESULTS, figure_dir=DEFAULT_FIGURES):
    """导出两张任务结构总图及每个方案的诊断图，返回 Figure 字典。"""
    results = load_results(result_dir)
    figures = {view: plot_schedule_comparison(results, view, figure_dir=figure_dir)
               for view in ("behavior", "program")}
    for schedule in results["settings"]["schedules"]:
        for name, function in (("by_source", plot_by_source), ("differences", plot_differences),
                               ("training_patterns", plot_training_patterns), ("training_behavior", plot_training_behavior),
                               ("checkpoints", plot_checkpoints)):
            figures[f"{schedule}_{name}"] = function(results, schedule, figure_dir)
    return figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURES)
    args = parser.parse_args()
    for figure in make_figures(args.result_dir, args.figure_dir).values():
        plt.close(figure)


if __name__ == "__main__":
    main()

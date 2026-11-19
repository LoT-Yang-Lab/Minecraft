"""新版多目标 SR 实验：从原始 trial 记录计算并绘制学习过程。"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import t

from cognitivemap.task.grid import build_grid


PATTERNS = ("package", "batch", "mixed")
PROGRAMS = ("package", "batch", "unigram")
PROGRAM_STYLES = {"package": "-", "batch": "--", "unigram": "-."}
AGENTS = ("abstract", "grounded", "linear")
COLORS = {"package": "#b77a19", "batch": "#b91b64", "mixed": "#2563eb", "unigram": "#2563eb"}
NAMES = {"package": "Package", "batch": "Batch", "mixed": "Mixed", "unigram": "Unigram"}
AGENT_NAMES = {"abstract": "Abstract：共享 Q", "grounded": "Grounded：固定 Unigram", "linear": "Linear：距离＋bias"}
STYLES = {"abstract": "-", "grounded": "--", "linear": "-."}
CONDITIONS = ("near_near_near", "near_near_far", "near_far_near", "near_far_far",
              "far_near_near", "far_near_far", "far_far_near", "far_far_far")
STYLE = {"font.family": "Noto Sans CJK JP", "font.size": 11, "axes.spines.top": False,
         "axes.spines.right": False, "axes.titlepad": 10, "figure.facecolor": "white",
         "axes.facecolor": "white", "savefig.facecolor": "white"}
KEYS = ["schedule", "repeat", "agent", "trial"]
BEHAVIOR = [f"behavior_{kind}" for kind in PATTERNS]


def load_results(path):
    """读取新实验原始记录；不读取或复用旧单目标执行器结果。"""
    directory = Path(path)
    results = {"settings": json.loads((directory / "settings.json").read_text(encoding="utf-8"))}
    for name in ("training", "prediction", "checkpoints", "fixed_evaluation", "condition_probabilities",
                 "calibration", "calibration_summary", "heldout_rollouts"):
        results[name] = pd.read_csv(directory / f"{name}.csv")
    return results


def summarize(frame, metrics, by):
    """重复间的均值和逐点 95% t 区间；单次重复不产生虚构区间。"""
    records = []
    for key, group in frame.groupby(list(by), sort=False, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        for metric in metrics:
            values = group[metric].dropna().to_numpy(dtype=float)
            count = len(values)
            mean = values.mean() if count else np.nan
            error = t.ppf(.975, count - 1) * values.std(ddof=1) / np.sqrt(count) if count > 1 else np.nan
            row.update({f"{metric}_mean": mean, f"{metric}_low": mean - error,
                        f"{metric}_high": mean + error, f"{metric}_n": count})
        records.append(row)
    return pd.DataFrame(records)


def training_windows(training, window=10, prediction=None):
    """每个 repeat 内计算阶段截断的尾随窗口，再由调用者跨 repeat 汇总。

    行为分母为窗内合法完成数；无完成记录时为 NaN。预测先汇总各类完成质量，
    再除以总完成质量，避免把不同完成率的逐 trial 条件概率直接平均。
    """
    frame = training.copy()
    if prediction is not None:
        frame = frame.merge(prediction[[*KEYS, *[f"predict_{kind}" for kind in PATTERNS]]],
                            on=KEYS, validate="one_to_one")
    output = []
    for _, group in frame.groupby(["schedule", "repeat", "agent", "phase"], sort=False):
        group = group.sort_values("trial").copy()
        complete = group.pattern.isin(PATTERNS).astype(float)
        count = complete.rolling(window, min_periods=1).sum()
        group["window_count"] = np.minimum(np.arange(1, len(group) + 1), window)
        group["valid_count"] = count
        group["failure_rate"] = 1 - count / group.window_count
        for kind in PATTERNS:
            group[f"behavior_{kind}"] = group.pattern.eq(kind).rolling(window, min_periods=1).sum() / count.replace(0, np.nan)
        for metric in ("steps", "movement_steps", "reward"):
            group[f"window_{metric}"] = group[metric].rolling(window, min_periods=1).mean()
        if prediction is not None:
            mass = group[[f"predict_{kind}" for kind in PATTERNS]].sum(axis=1).rolling(window, min_periods=1).sum()
            for kind in PATTERNS:
                group[f"prediction_{kind}"] = group[f"predict_{kind}"].rolling(window, min_periods=1).sum() / mass.replace(0, np.nan)
        output.append(group)
    return pd.concat(output, ignore_index=True)


def paired_windows(windows, agent="abstract"):
    """同一任务排程、repeat、trial，先配对 Full−Grounded，再计算区间。"""
    keys = ["schedule", "repeat", "trial", "phase", "phase_trial"]
    metrics = [*BEHAVIOR, "window_steps", "window_reward", "failure_rate"]
    full = windows.loc[windows.agent == agent, [*keys, *metrics]]
    baseline = windows.loc[windows.agent == "grounded", [*keys, *metrics]]
    paired = full.merge(baseline, on=keys, suffixes=("_full", "_grounded"), how="outer", validate="one_to_one", indicator=True)
    if not paired["_merge"].eq("both").all():
        raise ValueError("Full 和 Grounded 必须具有相同排程、repeat 与 trial")
    result = paired[keys].copy()
    result["agent"] = agent
    for metric in metrics:
        result[metric] = paired[f"{metric}_full"] - paired[f"{metric}_grounded"]
    return result


def _condition(value):
    return str(value).replace("near", "近").replace("far", "远").replace("_", "")


def _save(fig, figure_dir, name):
    if figure_dir is not None:
        directory = Path(figure_dir)
        directory.mkdir(parents=True, exist_ok=True)
        fig.savefig(directory / f"{name}.png", dpi=160, bbox_inches="tight")
    return fig


def _finish(fig, title, note, figure_dir, name):
    fig.suptitle(title, fontsize=15, y=.985)
    fig.text(.5, .015, note, ha="center", va="bottom", fontsize=9, color="#475569")
    return _save(fig, figure_dir, name)


def _axis(ax, results, schedule, probability=False):
    stages = results["settings"]["schedules"][schedule]
    counts = np.cumsum([stage["count"] for stage in stages])
    ax.set_xlim(.5, counts[-1] + .5)
    for boundary in counts[:-1]:
        ax.axvline(boundary + .5, color="#64748b", linewidth=1, linestyle=":")
    ax.set_xlabel("训练 trial（当局开局／真实执行）")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.grid(axis="y", color="#dbe1e7", linewidth=.6)
    ax.set_axisbelow(True)
    if probability:
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def _line(ax, summary, metric, color, label, linestyle="-", probability=False):
    x = summary.trial.to_numpy(dtype=float)
    mean, low, high = [summary[f"{metric}_{field}"].to_numpy(dtype=float) for field in ("mean", "low", "high")]
    if probability:
        low, high = np.clip(low, 0, 1), np.clip(high, 0, 1)
    ax.plot(x, mean, color=color, linewidth=1.9, linestyle=linestyle, label=label)
    ax.fill_between(x, low, high, color=color, alpha=.13, linewidth=0)


def _agents(results):
    return tuple(agent for agent in AGENTS if agent in set(results["training"].agent))


def plot_task_map(data_dir, task=None, figure_dir=None):
    """九房间真实四邻接格子地图，以及一个保存的具体任务。"""
    directory = Path(data_dir)
    layout = json.loads((directory / "grid_layout.json").read_text(encoding="utf-8"))
    grid = build_grid(layout)
    if task is None:
        task = pd.read_csv(directory / "train.csv").iloc[0]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 8))
        category = np.where(grid < 0, 0, np.where(grid == 0, 1, 2))
        ax.imshow(category, cmap=ListedColormap(["#253447", "#eac45b", "#edf1f6"]), vmin=0, vmax=2)
        for room, (r, c) in layout["rooms"].items():
            ax.text(c, r - .8, room, ha="center", fontsize=9, color="#475569")
        for name in ("player", "A1", "A2", "A3", "B1", "B2", "B3"):
            r, c = int(task[f"{name}_row"]), int(task[f"{name}_col"])
            color = "#101827" if name == "player" else ("#dc2626" if name[0] == "A" else "#2563eb")
            ax.scatter(c, r, s=290, color=color, edgecolors="white", linewidths=1.1, zorder=3)
            ax.text(c, r, "P" if name == "player" else name, color="white", weight="bold", ha="center", va="center", fontsize=10)
        ax.set_xticks(np.arange(-.5, grid.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-.5, grid.shape[0], 1), minor=True)
        ax.grid(which="minor", color="#94a3b8", linewidth=.3)
        ax.tick_params(which="minor", length=0)
        ax.set_xlabel("列：相邻可走格移动一次")
        ax.set_ylabel("行")
        fig.subplots_adjust(bottom=.13, top=.89)
        task_id = task.get("task_id", "示例")
        return _finish(fig, f"九房间具体格子任务｜{task_id}", "红色为取件 A，蓝色为匹配送件 B，黑色为起点；移动只允许上下左右。", figure_dir, "task_map")


def plot_coverage(data_dir, figure_dir=None):
    """覆盖率以筛选前各条件全部采样任务为分母，包括无明确优势实例。"""
    directory = Path(data_dir)
    tasks = pd.read_csv(directory / "coverage_tasks.csv")
    epsilon = json.loads((directory / "summary.json").read_text(encoding="utf-8"))["epsilon"]
    rows, counts = [], []
    for condition in CONDITIONS:
        selected = tasks.loc[tasks.condition == condition]
        rates = [(selected[f"delta_{kind}"] >= epsilon).mean() for kind in PATTERNS]
        rows.append([*rates, 1 - sum(rates)])
        counts.append(len(selected))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 6))
        values = np.asarray(rows)
        im = ax.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for (r, c), value in np.ndenumerate(values):
            ax.text(c, r, f"{value:.1%}", ha="center", va="center", color="white" if value > .55 else "#172033")
        ax.set_xticks(range(4), ["Package-like", "Batch-like", "Mixed", "无明确优势"])
        ax.set_yticks(range(8), [f"{_condition(c)}  n={n:,}" for c, n in zip(CONDITIONS, counts)])
        fig.colorbar(im, ax=ax, format=PercentFormatter(1), fraction=.045, pad=.04)
        fig.subplots_adjust(left=.23, right=.9, top=.87, bottom=.19)
        return _finish(fig, "筛选前三类客观优势覆盖率", f"Δ = 最强竞争结构最短移动数 − 本类最短移动数；要求 Δ≥{epsilon:g} 步。\n分母为该条件的全部采样题；四列合计100%，未按Agent执行结果筛选。", figure_dir, "coverage")


def plot_task_advantages(data_dir, figure_dir=None):
    tasks = pd.concat([pd.read_csv(Path(data_dir) / f"{split}.csv") for split in ("calibration", "train", "test")], ignore_index=True)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.7), sharey=True)
        for ax, kind in zip(axes, PATTERNS):
            selected = tasks.loc[tasks.source_class == kind]
            rivals = [other for other in PATTERNS if other != kind]
            arrays = [(selected[f"J_{rival}"] - selected[f"J_{kind}"]).to_numpy() for rival in rivals]
            artists = ax.boxplot(arrays, patch_artist=True, widths=.42, showfliers=False,
                                 medianprops={"color": "#111827", "linewidth": 1.7})
            for patch, rival in zip(artists["boxes"], rivals):
                patch.set(facecolor=COLORS[rival], alpha=.35)
            for x, values in enumerate(arrays, 1):
                ax.text(x, np.quantile(values, .75) + 1, f"中位数 {np.median(values):g}", ha="center", fontsize=10)
            ax.set_xticks([1, 2], [f"相比 {NAMES[rival]}" for rival in rivals])
            ax.set_title(f"{NAMES[kind]} 来源（n={len(selected):,}）")
            ax.axhline(0, color="#64748b", linewidth=1)
            ax.grid(axis="y", color="#dbe1e7", linewidth=.6)
        axes[0].set_ylabel("竞争结构最短移动数 − 本类最短移动数（步）")
        fig.subplots_adjust(left=.08, right=.98, top=.82, bottom=.24, wspace=.16)
        return _finish(fig, "保留任务的理论路线优势", "Package / Batch / Mixed 是互斥的6 / 36 / 48条事件顺序类别；J只计最短移动，不含6次交互。\n箱体为任务四分位区间，中线为中位数，须为1.5倍IQR范围；不显示离群点；全部保留题均参与统计。", figure_dir, "task_advantages")


def dataset_figures(data_dir, figure_dir=None):
    return {"地图": plot_task_map(data_dir, figure_dir=figure_dir),
            "覆盖率": plot_coverage(data_dir, figure_dir),
            "理论优势": plot_task_advantages(data_dir, figure_dir)}


def plot_calibration(results, figure_dir=None):
    frame = results["calibration_summary"]
    matrix = frame.pivot(index="gamma_object", columns="beta_object", values="mean_steps")
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 4.8))
        im = ax.imshow(matrix.to_numpy(), cmap="Blues", aspect="auto")
        selected = frame.loc[frame.selected.astype(bool)]
        for (r, c), value in np.ndenumerate(matrix.to_numpy()):
            flag = ((selected.gamma_object == matrix.index[r]) & (selected.beta_object == matrix.columns[c])).any()
            ax.text(c, r, f"{value:.1f}" + (" ★" if flag else ""), ha="center", va="center",
                    color="white" if im.norm(value) > .5 else "#172033")
        ax.set_xticks(range(len(matrix.columns)), [f"{x:g}" for x in matrix.columns])
        ax.set_yticks(range(len(matrix.index)), [f"{x:g}" for x in matrix.index])
        ax.set_xlabel("运动逆温度 β_O")
        ax.set_ylabel("SR折扣 γ_O")
        fig.colorbar(im, ax=ax, label="平均总动作数 T")
        fig.subplots_adjust(bottom=.23, top=.83, left=.13, right=.9)
        return _finish(fig, "独立校准集：冻结运动参数", "每候选在相同校准任务上强制执行三个程序；T包括移动和交互。★为预先规则选中的参数。\n校准不读取正式训练或固定测试的学习效果。", figure_dir, "calibration")


def plot_execution_steps(results, figure_dir=None):
    """几何标签之外，独立报告新SR下各固定程序的实际动作数。"""
    frame = results["heldout_rollouts"]
    per_task = frame.groupby(["source_class", "task_id", "program"], as_index=False).steps.mean()
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
        for ax, kind in zip(axes, PATTERNS):
            selected = per_task.loc[per_task.source_class == kind]
            arrays = [selected.loc[selected.program.str.lower() == p, "steps"].to_numpy() for p in PROGRAMS]
            artists = ax.boxplot(arrays, patch_artist=True, widths=.42, showfliers=False,
                                 medianprops={"color": "#111827", "linewidth": 1.7})
            for patch, p in zip(artists["boxes"], PROGRAMS):
                patch.set(facecolor=COLORS[p], alpha=.35)
            ax.set_xticks([1, 2, 3], [NAMES[p] for p in PROGRAMS])
            ax.set_title(f"{NAMES[kind]} 留出任务（n={selected.task_id.nunique()}）")
            ax.grid(axis="y", color="#dbe1e7", linewidth=.6)
        axes[0].set_ylabel("实际总动作数 T（移动＋6次交互）")
        axes[0].set_ylim(bottom=0)
        fig.subplots_adjust(left=.08, right=.98, top=.83, bottom=.24, wspace=.16)
        return _finish(fig, "固定多目标SR：三个程序的真实执行成本", "逐题先平均独立重复rollout，再展示题目间中位数与四分位箱线图；不经过学习后的Meta选择。\nUnigram允许全部90条合法顺序，与理论图的互斥Mixed类别不同；本图不用于重定义任务标签。", figure_dir, "execution_steps")


def plot_training_policy(results, schedule="P30_B30_M30", figure_dir=None):
    frame = results["training"].loc[results["training"].schedule == schedule]
    agents = _agents(results)
    metrics = [*[f"pre_{p}" for p in PROGRAMS], *[f"pre_Q_{p}" for p in PROGRAMS]]
    summary = summarize(frame, metrics, ("agent", "trial"))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, len(agents), figsize=(5 * len(agents), 8), squeeze=False)
        for col, agent in enumerate(agents):
            part = summary.loc[summary.agent == agent]
            for p in PROGRAMS:
                _line(axes[0, col], part, f"pre_{p}", COLORS[p], NAMES[p], PROGRAM_STYLES[p], True)
                if agent != "grounded":
                    _line(axes[1, col], part, f"pre_Q_{p}", COLORS[p], NAMES[p], PROGRAM_STYLES[p])
            if agent == "grounded":
                axes[1, col].text(.5, .5, "固定执行 Unigram\n无 Meta 价值参数", transform=axes[1, col].transAxes,
                                  ha="center", va="center", color="#64748b")
            for row in range(2):
                _axis(axes[row, col], results, schedule, probability=row == 0)
            axes[0, col].set_title(AGENT_NAMES[agent])
        axes[0, 0].set_ylabel("当局开局程序概率")
        axes[1, 0].set_ylabel("当局开局 Q（外部回报单位）")
        axes[0, -1].legend(frameon=False)
        fig.subplots_adjust(left=.07, right=.985, top=.89, bottom=.15, wspace=.23, hspace=.35)
        return _finish(fig, f"训练期间的程序选择与价值｜{schedule}", "每条曲线先记录各repeat该局更新前的Q与概率，再跨repeat求均值；阴影为95% t区间。\nLinear面对当局真实布局；Grounded不定义Meta Q、Unigram概率为1。概率区间仅在图中裁到0—100%。", figure_dir, f"training_policy_{schedule}")


def plot_trial_example(results, schedule="P30_B30_M30", repeat=0, figure_dir=None):
    frame = results["training"]
    frame = frame.loc[(frame.schedule == schedule) & (frame["repeat"] == repeat)]
    agents = _agents(results)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(agents), 1, figsize=(13, 2.7 * len(agents)), squeeze=False)
        cmap = ListedColormap([COLORS[p] for p in PATTERNS] + ["#7c8798"])
        for ax, agent in zip(axes.flat, agents):
            part = frame.loc[frame.agent == agent].sort_values("trial")
            for p in PROGRAMS:
                ax.plot(part.trial, part[f"pre_{p}"], color=COLORS[p], linestyle=PROGRAM_STYLES[p],
                        linewidth=1.5, label=NAMES[p])
            codes = [PATTERNS.index(p) if p in PATTERNS else 3 for p in part.pattern]
            ax.imshow(np.asarray(codes)[None, :], cmap=cmap, vmin=0, vmax=3, aspect="auto",
                      extent=(part.trial.min() - .5, part.trial.max() + .5, -.17, -.06))
            _axis(ax, results, schedule)
            ax.set_ylim(-.19, 1.03)
            ax.set_yticks([0, .5, 1], ["0%", "50%", "100%"])
            ax.set_ylabel("开局程序概率")
            ax.set_title(AGENT_NAMES[agent], loc="left")
        axes[0, 0].legend(loc="upper right", frameon=False, ncol=3)
        handles = [Patch(color=COLORS[p], label=f"{NAMES[p]} 序列") for p in PATTERNS]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .06), ncol=3, frameon=False)
        fig.subplots_adjust(left=.07, right=.98, top=.91, bottom=.2, hspace=.6)
        return _finish(fig, f"一次独立重复的程序概率与实际事件类别｜repeat={repeat}", "上方曲线为该局开局程序概率；下方每格为当局真实完整六事件序列的分类，灰色为未完成。\nUnigram程序允许产生Package或Batch序列；色条不是程序调用记录。", figure_dir, f"trial_example_{schedule}")


def plot_behavior_learning(results, schedule="P30_B30_M30", figure_dir=None):
    windows = training_windows(results["training"], results["settings"]["window"])
    windows = windows.loc[windows.schedule == schedule]
    summary = summarize(windows, BEHAVIOR, ("agent", "trial"))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
        for ax, kind in zip(axes, PATTERNS):
            for agent in _agents(results):
                _line(ax, summary.loc[summary.agent == agent], f"behavior_{kind}", COLORS[kind], AGENT_NAMES[agent], STYLES[agent], True)
            _axis(ax, results, schedule, probability=True)
            ax.set_title(f"{NAMES[kind]} 实际序列")
        axes[0].set_ylabel("窗内合法完成trial的行为比例")
        axes[-1].legend(frameon=False, fontsize=9)
        fig.subplots_adjust(left=.075, right=.985, top=.82, bottom=.25, wspace=.16)
        h = results["settings"]["window"]
        return _finish(fig, f"主结果：训练真实行为随经验变化｜{schedule}", f"尾随窗口h={h}，在阶段边界截断，阶段初按实际窗长计算；分母为每repeat窗内合法完成数。\n先在独立repeat内计算，再取跨repeat均值和95% t区间；未完成不计入三类分母，空窗保持未估计。", figure_dir, f"behavior_learning_{schedule}")


def plot_fixed_test_by_trial(results, evaluations, agent, schedule=None, figure_dir=None):
    """每个模型一张图；每个结构一子图，展示固定测试集三类实际序列比例。"""
    schedules = list(results["settings"]["schedules"]) if schedule is None else [schedule]
    frame = evaluations.loc[(evaluations.group == "all") & (evaluations.agent == agent) &
                            evaluations.schedule.isin(schedules)].copy()
    for metric in BEHAVIOR:
        frame[metric] = frame[f"{metric}_count"] / frame.evaluation_count
    tasks = int(frame.task_count.iloc[0])
    samples = int(frame.evaluation_count.iloc[0]) // tasks
    columns = min(2, len(schedules))
    rows = (len(schedules) + columns - 1) // columns
    with plt.rc_context(STYLE):
        figsize = (9, 5.3) if len(schedules) == 1 else (13, 3.5 * rows + 1.2)
        fig, axes = plt.subplots(rows, columns, figsize=figsize, sharey=True, squeeze=False)
        for i, name in enumerate(schedules):
            ax = axes.flat[i]
            part = frame.loc[frame.schedule == name].sort_values("trial")
            summary = summarize(part, BEHAVIOR, ("trial",)).sort_values("trial")
            stages = results["settings"]["schedules"][name]
            boundaries = np.cumsum([stage["count"] for stage in stages])
            for kind, style in zip(PATTERNS, ("-", "--", "-.")):
                _line(ax, summary, f"behavior_{kind}", COLORS[kind], NAMES[kind], style, True)
            for boundary in boundaries[:-1]:
                ax.axvline(boundary, color="#64748b", linewidth=1, linestyle=":")
            structure = " → ".join(f'{stage["count"]}{NAMES[stage["kind"]][0]}' for stage in stages)
            ax.set(title=f"{structure}（共 {boundaries[-1]} 局）", xlim=(0, boundaries[-1]), ylim=(0, 1),
                   xlabel="已完成训练 trial（更新后）")
            if i % columns == 0:
                ax.set_ylabel("固定测试集的实际序列比例")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(axis="y", color="#dbe1e7", linewidth=.6)
            ax.set_axisbelow(True)
        for ax in list(axes.flat)[len(schedules):]:
            fig.delaxes(ax)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, .95))
        fig.subplots_adjust(left=.085, right=.985, top=.84 if rows == 1 else .885,
                            bottom=.25 if rows == 1 else .135, hspace=.44, wspace=.16)
        name = f"test_behavior_schedules_{agent}" if schedule is None else f"test_behavior_by_trial_{agent}_{schedule}"
        return _finish(fig, f"{AGENT_NAMES[agent]}｜固定测试集的更新后行为",
                       f"每点为同一{tasks}题×{samples}次程序抽样，按选中程序的真实执行序列分类计数，不做滑动平均。\n"
                       "测试不学习；复用同题同程序的SR轨迹。跨repeat均值与95% t区间；每点三类比例之和为1。\n"
                       "各子图横轴范围随结构总局数变化；竖线为阶段边界，P／B／M表示Package／Batch／Mixed训练任务。",
                       figure_dir, name)


def plot_paired_differences(results, schedule="P30_B30_M30", figure_dir=None):
    windows = training_windows(results["training"], results["settings"]["window"])
    windows = windows.loc[windows.schedule == schedule]
    agents = [a for a in _agents(results) if a != "grounded"]
    metrics = [*BEHAVIOR, "window_steps"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(agents), 4, figsize=(16, 3.8 * len(agents)), squeeze=False)
        for row, agent in enumerate(agents):
            summary = summarize(paired_windows(windows, agent), metrics, ("trial",))
            for col, metric in enumerate(metrics):
                ax = axes[row, col]
                color = COLORS[PATTERNS[col]] if col < 3 else "#334155"
                _line(ax, summary, metric, color, AGENT_NAMES[agent])
                _axis(ax, results, schedule)
                ax.axhline(0, color="#64748b", linewidth=1)
                ax.set_title(f"{NAMES[PATTERNS[col]]} 比例差" if col < 3 else "总动作数差")
                if col < 3:
                    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                if col == 0:
                    ax.set_ylabel(f"{AGENT_NAMES[agent]}\n− Grounded")
        fig.subplots_adjust(left=.085, right=.985, top=.87, bottom=.17, wspace=.32, hspace=.45)
        return _finish(fig, f"同任务、同repeat配对差值｜{schedule}", "先对相同排程／repeat／trial的阶段内窗口配对，再跨repeat计算均值与95% t区间。\n行为正值表示Full更多产生该序列；动作数负值表示Full执行成本更低。差值不裁到0—100%。", figure_dir, f"paired_differences_{schedule}")


def plot_prediction_check(results, schedule="P30_B30_M30", figure_dir=None):
    windows = training_windows(results["training"], results["settings"]["window"], results["prediction"])
    windows = windows.loc[(windows.schedule == schedule) & (windows.agent == "abstract")]
    metrics = [*BEHAVIOR, *[f"prediction_{p}" for p in PATTERNS]]
    summary = summarize(windows, metrics, ("trial",))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), sharey=True)
        for ax, kind in zip(axes, PATTERNS):
            _line(ax, summary, f"behavior_{kind}", COLORS[kind], "真实训练行为", probability=True)
            _line(ax, summary, f"prediction_{kind}", "#334155", "开局π经独立执行预测", "--", True)
            _axis(ax, results, schedule, probability=True)
            ax.set_title(f"{NAMES[kind]} 序列")
        axes[0].set_ylabel("窗内行为比例")
        axes[-1].legend(frameon=False, fontsize=9)
        fig.subplots_adjust(left=.075, right=.985, top=.83, bottom=.25, wspace=.16)
        return _finish(fig, f"Abstract：程序概率经执行器后的行为预测｜{schedule}", "独立rollout使用同局任务和更新前π，不更新也不扰动训练RNG；先汇总预测完成质量，再按同一窗口归一化。\n比较执行预测与真实事件类别；不要求Unigram程序概率等于Mixed行为比例。阴影为跨repeat的95% t区间。", figure_dir, f"prediction_check_{schedule}")


def plot_checkpoints(results, schedule="P30_B30_M30", figure_dir=None):
    frame = results["checkpoints"]
    frame = frame.loc[(frame.schedule == schedule) & (frame.agent == "abstract")]
    points = sorted(frame.trial.unique())
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        for col, (prefix, ylabel) in enumerate((("Q_", "跨布局共享 Q"), ("", "程序选择概率"))):
            for p in PROGRAMS:
                summary = summarize(frame, [f"{prefix}{p}"], ("trial",))
                _line(axes[col], summary, f"{prefix}{p}", COLORS[p], NAMES[p], PROGRAM_STYLES[p], col == 1)
            axes[col].set_xticks(points, ["初始" if n == 0 else f"{n}局后" for n in points])
            axes[col].set_ylabel(ylabel)
            axes[col].grid(axis="y", color="#dbe1e7", linewidth=.6)
            if col == 1:
                axes[col].set_ylim(0, 1)
                axes[col].yaxis.set_major_formatter(PercentFormatter(1))
        axes[-1].legend(frameon=False)
        fig.subplots_adjust(left=.08, right=.98, top=.82, bottom=.25, wspace=.26)
        return _finish(fig, f"Abstract：阶段末共享价值与选择概率｜{schedule}", "各阶段使用同一固定评估集、关闭学习；Abstract不读取布局，因此不绘制八行完全重复的条件热图。\n先对每个repeat的Q做softmax，再跨repeat平均概率；不能对平均Q直接softmax替代。", figure_dir, f"checkpoints_{schedule}")


def plot_fixed_evaluation(results, schedule="P30_B30_M30", figure_dir=None):
    frame = results["fixed_evaluation"]
    frame = frame.loc[(frame.schedule == schedule) & (frame.group == "all")]
    metrics = [*BEHAVIOR, "reward"]
    summary = summarize(frame, metrics, ("agent", "trial"))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.7))
        for col, metric in enumerate(metrics):
            for agent in _agents(results):
                color = COLORS[PATTERNS[col]] if col < 3 else "#334155"
                _line(axes[col], summary.loc[summary.agent == agent], metric, color, AGENT_NAMES[agent], STYLES[agent], col < 3)
            axes[col].set_title(f"{NAMES[PATTERNS[col]]} 序列" if col < 3 else "平均外部回报")
            axes[col].set_xticks(sorted(frame.trial.unique()))
            axes[col].set_xlabel("已完成训练trial（检查点）")
            axes[col].grid(axis="y", color="#dbe1e7", linewidth=.6)
            if col < 3:
                axes[col].set_ylim(0, 1)
                axes[col].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axes[-1].legend(frameon=False, fontsize=9)
        axes[0].set_ylabel("固定测试行为比例")
        fig.subplots_adjust(left=.065, right=.985, top=.82, bottom=.25, wspace=.3)
        return _finish(fig, f"补充：固定留出测试集的检查点表现｜{schedule}", "每阶段末均评估同一组留出任务，三来源等量，不学习；独立强制执行各程序后按当前π混合。\n本图是固定测试表现，主行为曲线来自训练当局真实序列；阴影为以repeat为单位的95% t区间。", figure_dir, f"fixed_evaluation_{schedule}")


def plot_linear_conditions(results, schedule="P30_B30_M30", figure_dir=None):
    """空间特征模型的固定八条件评估；先逐题softmax，再平均。"""
    frame = results["condition_probabilities"]
    frame = frame.loc[frame.schedule == schedule]
    points = sorted(frame.trial.unique())
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(points), figsize=(3.2 * len(points) + 1.4, 6.4), sharey=True, squeeze=False)
        for ax, trial in zip(axes.flat, points):
            selected = frame.loc[frame.trial == trial]
            means = selected.groupby("condition")[[f"program_{p}" for p in PROGRAMS]].mean().reindex(CONDITIONS)
            values = means.to_numpy()
            im = ax.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
            for (r, c), value in np.ndenumerate(values):
                ax.text(c, r, f"{value:.0%}", ha="center", va="center", fontsize=10,
                        color="white" if value > .55 else "#172033")
            ax.set_xticks(range(3), [NAMES[p] for p in PROGRAMS], rotation=30, ha="right")
            ax.set_yticks(range(8), [_condition(c) for c in CONDITIONS])
            ax.set_title("初始" if trial == 0 else f"{trial}局后")
        fig.subplots_adjust(left=.08, right=.9, top=.84, bottom=.22, wspace=.2)
        fig.colorbar(im, ax=axes.ravel().tolist(), format=PercentFormatter(1), fraction=.025, pad=.03)
        return _finish(fig, f"扩展对照Linear：固定八条件程序概率｜{schedule}", "每个检查点评估同一组八条件任务，不执行、不反馈；各格先逐布局／repeat做softmax，再平均。\n每行三项之和为1。Abstract不读空间特征，其固定条件各行相同，另用共享Q图展示。", figure_dir, f"linear_conditions_{schedule}")


def window_report(results, schedule="P30_B30_M30"):
    """主行为曲线的有效分母和未完成率，保留短窗口信息供Notebook展示。"""
    frame = training_windows(results["training"], results["settings"]["window"])
    frame = frame.loc[frame.schedule == schedule]
    return frame.groupby(["agent", "phase"], sort=False).agg(
        repeats=("repeat", "nunique"), min_window=("window_count", "min"),
        max_window=("window_count", "max"), min_completed=("valid_count", "min"),
        empty_windows=("valid_count", lambda values: int(values.eq(0).sum())),
        mean_failure_rate=("failure_rate", "mean"))

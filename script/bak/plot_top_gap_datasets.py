"""展示按布局筛选后的三类任务优势及固定 SR 的实际执行差异。"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from script.plot_agent_learning import COLORS, NAMES, STYLE


KINDS = ("package", "batch", "mixed")
CONDITIONS = {"package": "远远近", "batch": "近近远", "mixed": "远远远"}
PROGRAMS = ("Package", "Batch", "Unigram")
PROGRAM_NAMES = ("Package", "Batch", "Unigram")
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASETS = ROOT / "data/maps/rooms_center_001/top_gap_task_datasets"


def _tasks(source_dir):
    directory = Path(source_dir)
    return pd.concat([pd.read_csv(directory / f"{split}.csv")
                      for split in ("calibration", "train", "test")], ignore_index=True)


def _finish(fig, figure_dir, name):
    if figure_dir is not None:
        directory = Path(figure_dir)
        directory.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "svg"):
            fig.savefig(directory / f"{name}.{suffix}", dpi=160, bbox_inches="tight")
    return fig


def dataset_report(source_dir=DEFAULT_DATASETS):
    """按类汇报候选、筛选覆盖和最终任务优势；不混合 SR 执行值。"""
    directory = Path(source_dir)
    sampled = pd.read_csv(directory / "layout_sampling.csv")
    tasks = _tasks(directory)
    rows = []
    for kind in KINDS:
        layouts = sampled.loc[sampled.source_class == kind]
        selected = tasks.loc[tasks.source_class == kind]
        delta = selected[f"delta_{kind}"]
        rows.append({"任务类别": NAMES[kind], "房间条件": CONDITIONS[kind],
                     "候选布局": len(layouts),
                     "达标布局": int(layouts.eligible_count.gt(0).sum()),
                     "选中布局": selected.room_trial_id.nunique(),
                     "采样任务": int(layouts.sampled_count.sum()),
                     "达标任务": int(layouts.eligible_count.sum()),
                     "保留任务": len(selected), "最小优势（步）": float(delta.min()),
                     "优势中位数（步）": float(delta.median())})
    return pd.DataFrame(rows).set_index("任务类别")


def plot_gap_selection(source_dir=DEFAULT_DATASETS, figure_dir=None):
    """精确计数的经验累积分布；原样本、阈值过滤、最终布局均衡筛选。"""
    directory = Path(source_dir)
    gaps = pd.read_csv(directory / "candidate_gaps.csv")
    tasks = _tasks(directory)
    epsilon = json.loads((directory / "summary.json").read_text(encoding="utf-8"))["epsilon"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
        for ax, kind in zip(axes, KINDS):
            counts = gaps.loc[gaps.source_class == kind].groupby("delta")["count"].sum().sort_index()
            eligible = counts.loc[counts.index >= epsilon]
            chosen = tasks.loc[tasks.source_class == kind, f"delta_{kind}"].value_counts().sort_index()
            curves = ((counts, "全部采样", "#64748b", ":"),
                      (eligible, "阈值达标", "#303a46", "--"),
                      (chosen, "最终选中", COLORS[kind], "-"))
            for frequencies, label, color, linestyle in curves:
                x = frequencies.index.to_numpy(dtype=float)
                y = frequencies.cumsum().to_numpy(dtype=float) / frequencies.sum()
                ax.step(np.r_[x[0] - 1, x], np.r_[0, y], where="post", color=color,
                        linestyle=linestyle, linewidth=2,
                        label=f"{label}（n={int(frequencies.sum()):,}）")
            ax.axvline(epsilon, color="#94a3b8", linewidth=1, linestyle="-.")
            ax.set_title(f"{NAMES[kind]}｜{CONDITIONS[kind]}")
            ax.set_xlabel("相对最强竞争结构的优势 Δ（步）")
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            ax.grid(axis="y", color="#dbe1e7", linewidth=.6)
            ax.legend(loc="lower right", frameon=False, fontsize=9)
        axes[0].set_ylabel("优势不超过横轴值的任务比例")
        fig.suptitle("从房内随机任务中筛选更大路线优势", fontsize=14, y=.98)
        fig.text(.5, .025,
                 f"Δ = 另两类的最小 J − 本类 J；竖线为 Δ≥{epsilon:g} 的门槛。J 为精确最短移动步数。\n"
                 "每个具体房间布局独立采样；最终按布局均衡配额保留较大 Δ。分母分别为各阶段任务数，曲线不是成功率。",
                 ha="center", va="bottom", fontsize=9, color="#475569")
        fig.subplots_adjust(left=.06, right=.985, bottom=.25, top=.84, wspace=.15)
        return _finish(fig, figure_dir, "dataset_gap_selection")


def _intervals(ax, arrays, labels, colors):
    for x, (values, color) in enumerate(zip(arrays, colors)):
        lower, median, upper = np.quantile(values, [.25, .5, .75])
        ax.errorbar(x, median, yerr=[[median - lower], [upper - median]],
                    fmt="o", color=color, markersize=7, capsize=8, linewidth=3)
        ax.annotate(f"{median:.1f}", (x, upper), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=11)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-.5, len(labels) - .5)
    ax.grid(axis="y", color="#dbe1e7", linewidth=.6)
    ax.set_axisbelow(True)


def plot_structure_advantages(source_dir=DEFAULT_DATASETS, figure_dir=None):
    """展示三类互斥结构各自相对另外两类最优路线的节省步数。"""
    tasks = _tasks(source_dir)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
        maximum = 0
        for ax, kind in zip(axes, KINDS):
            selected = tasks.loc[tasks.source_class == kind]
            rivals = [other for other in KINDS if other != kind]
            arrays = [(selected[f"J_{other}"] - selected[f"J_{kind}"]).to_numpy()
                      for other in rivals]
            maximum = max(maximum, *(np.quantile(values, .75) for values in arrays))
            _intervals(ax, arrays, [f"相比 {NAMES[other]}" for other in rivals],
                       [COLORS[other] for other in rivals])
            ax.axhline(0, color="#475569", linewidth=1)
            ax.set_title(f"{NAMES[kind]} 任务（n={len(selected):,}）")
        axes[0].set_ylabel("竞争结构最短路线 − 本类最短路线（步）")
        axes[0].set_ylim(-1, maximum * 1.18 + 2)
        fig.suptitle("筛选后三类任务各有多大客观路线优势？", fontsize=14, y=.98)
        fig.text(.5, .025,
                 "点与数字为逐题节省步数的中位数，竖线为四分位区间；统计每类全部保留任务。\n"
                 "Package、Batch、Mixed分别限定6、36、48条顺序；正值表示本类更短。只计移动，不计交互、认知成本或奖金。",
                 ha="center", va="bottom", fontsize=9, color="#475569")
        fig.subplots_adjust(left=.075, right=.985, bottom=.25, top=.83, wspace=.15)
        return _finish(fig, figure_dir, "dataset_structure_advantages")


def execution_report(result_dir):
    """先逐题平均独立执行，再汇报各来源下固定程序的平均移动数。"""
    directory = Path(result_dir)
    tasks = pd.read_csv(directory / "test_tasks.csv")[["task_id", "source_class"]]
    rollouts = pd.read_csv(directory / "test_rollouts.csv")
    per_task = rollouts.groupby(["task_id", "program"], as_index=False).movement_steps.mean()
    per_task = per_task.merge(tasks, on="task_id", validate="many_to_one")
    result = per_task.groupby(["source_class", "program"]).movement_steps.mean().unstack("program")
    result = result.reindex(index=KINDS, columns=PROGRAMS)
    result.index = result.index.map(NAMES)
    result.columns = PROGRAM_NAMES
    result.index.name = "任务来源"
    result.columns.name = "固定执行程序"
    return result


def plot_execution_steps(result_dir, figure_dir=None):
    """展示固定程序的实际SR执行步数，保持与理论结构优势分开统计。"""
    directory = Path(result_dir)
    tasks = pd.read_csv(directory / "test_tasks.csv")[["task_id", "source_class"]]
    rollouts = pd.read_csv(directory / "test_rollouts.csv")
    per_task = rollouts.groupby(["task_id", "program"], as_index=False).movement_steps.mean()
    per_task = per_task.merge(tasks, on="task_id", validate="many_to_one")
    repeats = rollouts.repeat.nunique()
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
        maximum = 0
        for ax, kind in zip(axes, KINDS):
            selected = per_task.loc[per_task.source_class == kind]
            arrays = [selected.loc[selected.program == program, "movement_steps"].to_numpy()
                      for program in PROGRAMS]
            maximum = max(maximum, *(np.quantile(values, .75) for values in arrays))
            _intervals(ax, arrays, PROGRAM_NAMES, [COLORS[k] for k in ("package", "batch", "unigram")])
            ax.set_title(f"{NAMES[kind]} 来源（n={selected.task_id.nunique()}）")
        axes[0].set_ylim(0, maximum * 1.18)
        axes[0].set_ylabel("固定程序的实际移动数（步）")
        fig.suptitle("固定 SR 下，三种程序实际需要多少步？", fontsize=14, y=.98)
        fig.text(.5, .025,
                 f"每类使用固定测试题；每题每程序先平均 {repeats} 次执行，再取任务中位数与四分位区间。\n"
                 "固定顶层程序，不经过Meta选择；Unigram允许全部合法顺序，也可产生Package或Batch。Mixed仅指任务／序列类别。",
                 ha="center", va="bottom", fontsize=9, color="#475569")
        fig.subplots_adjust(left=.075, right=.985, bottom=.25, top=.83, wspace=.15)
        return _finish(fig, figure_dir, "dataset_sr_execution_steps")

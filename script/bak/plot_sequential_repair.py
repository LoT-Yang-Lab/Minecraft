"""绘制顺序学习修复方案的独立比较图，不改写原分析4结果。"""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.plot_sequential_agent import COLORS, NAMES, SCHEMAS, STYLES, STYLE


DEFAULT_RESULTS = ROOT / "data/maps/rooms_center_001/task_classification/sequential_repair_80"
DEFAULT_FIGURES = ROOT / "figures/sequential_repair_80"
CONDITIONS = ("baseline", "repair", "repair_with_free")
CONDITION_NAMES = {"baseline": "原始基线", "repair": "修复方案", "repair_with_free": "修复＋Free训练"}
KINDS = ("package", "batch", "free")
# 保留原40局Notebook的导入接口；实际绘图使用结果文件中的种子。
SEEDS = tuple(range(20, 40))
GROUPS = ("strong_probe", "validation", "test")
METRICS = tuple(f"{kind}_{metric}" for kind in KINDS for metric in ("hit", "pi")) + ("accuracy", "regret")


def load_results(result_dir=DEFAULT_RESULTS):
    """读取固定确认实验，核对种子、trial完整性及真正用于作图的概率。"""
    result_dir = Path(result_dir)
    settings = json.loads((result_dir / "settings.json").read_text(encoding="utf-8"))
    selection = json.loads((result_dir / "selection.json").read_text(encoding="utf-8"))
    total = int(settings.get("total_trials", len(settings["dataset_ids"]["original"])))
    phase = int(settings.get("phase_trials", total // 2))
    seeds = tuple(settings["confirmation_seeds"])
    trials = np.arange(total + 1)
    with (result_dir / "history.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    history = {}
    for row in rows:
        key = (row["condition"], int(row["seed"]), int(row["trial"]), row["group"])
        if key in history:
            raise ValueError(f"history.csv含重复记录：{key}")
        history[key] = {metric: float(row[metric]) for metric in METRICS}
    expected = set(product(CONDITIONS, seeds, trials, GROUPS))
    if set(history) != expected:
        raise ValueError(f"history.csv须包含3条件×{len(seeds)}种子×{len(trials)}个trial（0—{total}）×3个评估组")
    for key, row in history.items():
        kinds = KINDS[:2] if key[-1] == "strong_probe" else KINDS
        metrics = [f"{kind}_hit" for kind in kinds] + [f"{kind}_pi" for kind in KINDS] + ["accuracy"]
        values = np.asarray([row[metric] for metric in metrics])
        if not np.isfinite(values).all() or (values < -1e-10).any() or (values > 1 + 1e-10).any():
            raise ValueError(f"命中率或策略概率必须在0—1之间：{key}")
        if not np.isclose(sum(row[f"{kind}_pi"] for kind in KINDS), 1, rtol=0, atol=1e-10):
            raise ValueError(f"三模式选择概率之和不为1：{key}")
        if not np.isfinite(row["regret"]) or row["regret"] < -1e-10:
            raise ValueError(f"期望regret必须是有限非负值：{key}")
    with (result_dir / "strong_probe.csv").open(encoding="utf-8", newline="") as file:
        probes = list(csv.DictReader(file))
    probe_layouts = {kind: len({row["layout_id"] for row in probes if row["class"] == kind})
                     for kind in KINDS[:2]}
    replacements = settings["replacement_trials"]
    free_first = sum(trial <= phase for trial in replacements)
    free_second = sum(trial > phase for trial in replacements)
    mixed_counts = {"package": phase - free_first, "batch": total - phase - free_second,
                    "free": free_first + free_second}
    schedules = {"baseline": f"{phase} P → {total - phase} B", "repair": f"{phase} P → {total - phase} B",
                 "repair_with_free": f"{mixed_counts['package']} P＋{free_first} F → "
                                     f"{mixed_counts['batch']} B＋{free_second} F"}
    seed_label = (f"{seeds[0]}—{seeds[-1]}" if seeds == tuple(range(seeds[0], seeds[-1] + 1))
                  else "、".join(map(str, seeds)))
    return {"result_dir": result_dir, "settings": settings, "selection": selection, "history": history,
            "total": total, "phase": phase, "seeds": seeds, "trials": trials, "seed_label": seed_label,
            "probe_layouts": probe_layouts, "mixed_counts": mixed_counts, "schedules": schedules,
            "test_count": len(settings["dataset_ids"]["test"])}


def _values(results, condition, group, metric):
    """保持同一种子的完整轨迹，返回seed×trial矩阵。"""
    return np.asarray([[results["history"][condition, seed, int(trial), group][metric]
                        for trial in results["trials"]] for seed in results["seeds"]])


def _training_note(results):
    """配置冻结后直接读取设置，避免把试验中的配置写进正式图。"""
    settings = results["settings"]
    config = settings["selected_config"]
    total = results["total"]
    per_phase_cover = 2 * len(SCHEMAS)
    guided = 2 * per_phase_cover
    coverage = (f"每阶段前{per_phase_cover}局每模式体验2次（共{guided}局，计入{total}局）；"
                f"余下{total - guided}局自主选择"
                if config["cover"] else f"全部{total}局自主选择")
    normalization = (f"修复：用训练侧{settings['normalization_count']:,}个盘面的坐标统计固定标准化参数；"
                     if config["normalize"] else "修复：使用原始特征；")
    return (f"{normalization}共同先验 Q0={config['prior']:g}；α={config['alpha']:g}；"
            f"{coverage} ε={settings['epsilon']:g}\n"
            f"真实收益 R={settings['completion_bonus']:g} − {settings['step_cost']:g}×动作数"
            f" − {settings['cognitive_cost']:g}×认知单元；regret保留同一收益单位；"
            "评估关闭学习与探索，最大Q并列均分")


def _axis(ax, condition, results):
    ax.set(xlim=(0, results["total"]), ylim=(0, 1), xlabel="已完成的训练 trial（0为训练前）",
           title=f"{CONDITION_NAMES[condition]}\n{results['schedules'][condition]}")
    ax.set_xticks(np.linspace(0, results["total"], 5, dtype=int))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.axvline(results["phase"], color="#64748b", linestyle=":", linewidth=1.3, zorder=1)
    ax.grid(axis="y", color="#dbe1e7", linewidth=0.6)
    ax.set_axisbelow(True)


def _legend(fig, schemas=SCHEMAS):
    handles = [Line2D([], [], color=COLORS[schema], linestyle=STYLES[schema][0],
                      marker=STYLES[schema][1], markersize=4, label=NAMES[schema]) for schema in schemas]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.91),
               ncol=len(handles), frameon=False)


def _save(fig, stem, figure_dir):
    if figure_dir is not None:
        figure_dir = Path(figure_dir)
        figure_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "svg"):
            fig.savefig(figure_dir / f"{stem}.{suffix}", dpi=180, bbox_inches="tight", facecolor="white")
    return fig


def plot_learning_progress(results, figure_dir=None):
    """强优势验证探针：按种子求均值与四分位带，不估计任务置信区间。"""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(16, 6.4), sharex=True, sharey=True)
        for condition, ax in zip(CONDITIONS, axes):
            for kind, schema in zip(KINDS[:2], SCHEMAS[:2]):
                values = _values(results, condition, "strong_probe", f"{kind}_hit")
                lower, upper = np.quantile(values, (0.25, 0.75), axis=0)
                linestyle, marker = STYLES[schema]
                ax.fill_between(results["trials"], lower, upper, color=COLORS[schema], alpha=0.15, linewidth=0)
                ax.plot(results["trials"], values.mean(axis=0), color=COLORS[schema], linestyle=linestyle,
                        marker=marker, markevery=max(1, results["total"] // 10), markersize=3.7,
                        linewidth=1.9, clip_on=False)
            _axis(ax, condition, results)
        axes[0].set_ylabel("按任务类别的正确模式选择概率")
        fig.suptitle("强优势验证探针：每次训练反馈后的条件命中率", y=0.985, fontsize=16)
        _legend(fig, SCHEMAS[:2])
        note = ("已用于原方案选参的固定验证探针；种子复核，非独立测试："
                f"Package {results['probe_layouts']['package']}、Batch {results['probe_layouts']['batch']}个不同布局；"
                f"确认种子{results['seed_label']}。\n"
                "曲线为种子均值，阴影为种子间25%—75%分位，反映训练随机性而非任务置信区间；"
                f"虚线：第{results['phase']}局后切换阶段。\n"
                + _training_note(results))
        fig.text(0.5, 0.015, note, ha="center", va="bottom", fontsize=9.5, color="#475569", linespacing=1.65)
        fig.subplots_adjust(left=0.06, right=0.985, bottom=0.27, top=0.77, wspace=0.14)
        return _save(fig, "learning_progress", figure_dir)


def plot_policy_progress(results, figure_dir=None):
    """固定普通测试集：每个trial的三模式平均选择概率。"""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(16, 6.4), sharex=True, sharey=True)
        for condition, ax in zip(CONDITIONS, axes):
            for kind, schema in zip(KINDS, SCHEMAS):
                values = _values(results, condition, "test", f"{kind}_pi")
                linestyle, marker = STYLES[schema]
                ax.plot(results["trials"], values.mean(axis=0), color=COLORS[schema], linestyle=linestyle,
                        marker=marker, markevery=max(1, results["total"] // 10), markersize=3.7,
                        linewidth=1.9, clip_on=False)
            _axis(ax, condition, results)
        axes[0].set_ylabel("固定普通测试集平均选择概率 π")
        fig.suptitle("普通测试集：三种模式的逐局选择比例", y=0.985, fontsize=16)
        _legend(fig)
        note = (f"同一固定普通test{results['test_count']}；曲线为确认种子{results['seed_label']}的均值；"
                "每个trial的三模式概率之和为100%。\n"
                f"第0局为共同先验下的初始策略；竖虚线：第{results['phase']}局后切换训练阶段。"
                "本图描述模式使用比例，不表示条件正确率。\n"
                + _training_note(results))
        fig.text(0.5, 0.015, note, ha="center", va="bottom", fontsize=9.5, color="#475569", linespacing=1.65)
        fig.subplots_adjust(left=0.06, right=0.985, bottom=0.27, top=0.77, wspace=0.14)
        return _save(fig, "policy_progress", figure_dir)


def plot_final_results(results, figure_dir=None):
    """普通测试集训练结束时：条件命中率与真实收益单位下的期望regret。"""
    with plt.rc_context(STYLE):
        fig, (ax, table_ax) = plt.subplots(1, 2, figsize=(15, 6.4), gridspec_kw={"width_ratios": [1.65, 1]})
        positions = np.arange(len(CONDITIONS))
        width = 0.24
        for index, (kind, schema) in enumerate(zip(KINDS, SCHEMAS)):
            means = [_values(results, condition, "test", f"{kind}_hit")[:, -1].mean()
                     for condition in CONDITIONS]
            bars = ax.bar(positions + (index - 1) * width, means, width, color=COLORS[schema],
                          edgecolor="white", linewidth=0.8, hatch=("", "//", "..")[index])
            for bar, value in zip(bars, means):
                inside = value > 0.9
                ax.text(bar.get_x() + bar.get_width() / 2, value - 0.025 if inside else value + 0.015,
                        f"{value:.1%}", ha="center", va="top" if inside else "bottom",
                        color="white" if inside else "#1f2937", fontsize=10)
        ax.set(ylim=(0, 1), ylabel="按任务类别的正确模式选择概率", title="按类别查看条件命中率")
        ax.set_xticks(positions, [CONDITION_NAMES[condition] for condition in CONDITIONS])
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color="#dbe1e7", linewidth=0.6)
        ax.set_axisbelow(True)
        table_ax.axis("off")
        table_ax.set_title(f"整体表现（{len(results['seeds'])}种子均值）", pad=15)
        table_rows = [[CONDITION_NAMES[condition],
                       f"{_values(results, condition, 'test', 'accuracy')[:, -1].mean():.1%}",
                       f"{_values(results, condition, 'test', 'regret')[:, -1].mean():.3f}"]
                      for condition in CONDITIONS]
        table = table_ax.table(cellText=table_rows, colLabels=["条件", "整体正确率", "期望 regret ↓"],
                               cellLoc="center", colLoc="center", colWidths=[0.43, 0.27, 0.30],
                               bbox=(0, 0.35, 1, 0.50))
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        for (row, _), cell in table.get_celld().items():
            cell.set_edgecolor("#dbe1e7")
            cell.set_linewidth(0.6)
            cell.set_facecolor("#f1f5f9" if row == 0 else "white")
        table_ax.text(0.5, 0.19, "regret = 最佳模式的期望收益\n− 当前策略的期望收益；越小越好",
                      ha="center", va="center", transform=table_ax.transAxes, fontsize=10, color="#475569")
        fig.suptitle(f"训练{results['total']}局后的普通测试表现", y=0.985, fontsize=16)
        fig.legend(handles=[Patch(facecolor=COLORS[schema], hatch=("", "//", "..")[index],
                                  label=f"{NAMES[schema]}任务") for index, schema in enumerate(SCHEMAS)],
                   loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=3, frameon=False)
        counts = results["mixed_counts"]
        note = (f"固定普通test{results['test_count']}；Package、Batch、Free分别按各自任务子集计算命中率；"
                f"柱高与表格均为确认种子{results['seed_label']}的均值。\n"
                f"修复＋Free训练共{counts['package']}个Package、{counts['batch']}个Batch、{counts['free']}个Free任务；"
                "普通测试集用于冻结配置后的描述性比较。\n"
                + _training_note(results))
        fig.text(0.5, 0.015, note, ha="center", va="bottom", fontsize=9.5, color="#475569", linespacing=1.65)
        fig.subplots_adjust(left=0.07, right=0.985, bottom=0.27, top=0.77, wspace=0.20)
        return _save(fig, "final_results", figure_dir)


def make_figures(result_dir=DEFAULT_RESULTS, figure_dir=DEFAULT_FIGURES):
    results = load_results(result_dir)
    return {"learning_progress": plot_learning_progress(results, figure_dir),
            "policy_progress": plot_policy_progress(results, figure_dir),
            "final_results": plot_final_results(results, figure_dir)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURES)
    args = parser.parse_args()
    for fig in make_figures(args.result_dir, args.figure_dir).values():
        plt.close(fig)
    print(f"三张独立比较图已保存为PNG/SVG：{args.figure_dir}")


if __name__ == "__main__":
    main()

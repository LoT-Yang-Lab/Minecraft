"""绘制同一修复模型在四种顺序训练方案下的策略选择概率。"""

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.plot_sequential_agent import COLORS, NAMES, SCHEMAS, STYLES, STYLE


DEFAULT_RESULTS = ROOT / "data/maps/rooms_center_001/task_classification/sequential_schedules"
DEFAULT_FIGURES = ROOT / "figures/sequential_schedules"
KINDS = ("package", "batch", "free")
SCHEMA_BY_KIND = dict(zip(KINDS, SCHEMAS))
SHORT_NAMES = dict(zip(KINDS, ("P", "B", "F")))
METRICS = tuple(f"{kind}_{metric}" for kind in KINDS for metric in ("pi", "hit")) + ("accuracy", "regret")


def load_results(result_dir=DEFAULT_RESULTS):
    """读取各方案的真实trial范围，并检查轨迹完整性与三模式概率。"""
    result_dir = Path(result_dir)
    settings = json.loads((result_dir / "settings.json").read_text(encoding="utf-8"))
    seeds = tuple(settings["confirmation_seeds"])
    with (result_dir / "history.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    history = {}
    for row in rows:
        key = (row["schedule"], int(row["seed"]), int(row["trial"]))
        if key in history:
            raise ValueError(f"history.csv含重复记录：{key}")
        history[key] = {metric: float(row[metric]) for metric in METRICS}
    trials = {name: np.arange(info["total_trials"] + 1) for name, info in settings["schedule_info"].items()}
    expected = {(name, seed, int(trial)) for name in settings["schedules"]
                for seed in seeds for trial in trials[name]}
    if set(history) != expected:
        raise ValueError("history.csv未完整覆盖设置中的方案、种子及各方案0—最后一局的检查点")
    probabilities = np.asarray([[row[f"{kind}_pi"] for kind in KINDS] for row in history.values()])
    if not np.isfinite(probabilities).all() or (probabilities < -1e-10).any() or (probabilities > 1 + 1e-10).any():
        raise ValueError("策略选择概率必须是0—1之间的有限值")
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-10)
    return {"result_dir": result_dir, "settings": settings, "seeds": seeds, "trials": trials, "history": history}


def _values(results, schedule, metric):
    """返回同一方案的seed×trial矩阵，按种子等权求平均。"""
    return np.asarray([[results["history"][schedule, seed, int(trial)][metric]
                        for trial in results["trials"][schedule]] for seed in results["seeds"]])


def _stages(ax, stages, boundaries):
    """色带位于概率坐标之外，标明每阶段类别及实际训练局数区间。"""
    for stage, start, end in zip(stages, boundaries[:-1], boundaries[1:]):
        schema = SCHEMA_BY_KIND[stage["kind"]]
        ax.add_patch(Rectangle((start, 1.03), end - start, 0.16, transform=ax.get_xaxis_transform(),
                               facecolor=COLORS[schema], alpha=0.15, edgecolor="none", clip_on=False))
        ax.text((start + end) / 2, 1.11, f"{NAMES[schema]}\n第{start + 1}—{end}局",
                ha="center", va="center", transform=ax.get_xaxis_transform(), fontsize=9.5,
                color="#1f2937", linespacing=1.1)
    for boundary in boundaries[1:-1]:
        ax.axvline(boundary, color="#64748b", linestyle=":", linewidth=1.1, zorder=1)


def _note(results):
    settings = results["settings"]
    config = settings["selected_config"]
    seeds = results["seeds"]
    seed_label = (f"{seeds[0]}—{seeds[-1]}" if seeds == tuple(range(seeds[0], seeds[-1] + 1))
                  else "、".join(map(str, seeds)))
    first = next(iter(settings["schedules"]))
    guided_per_stage = len(settings["schedule_info"][first]["guide_trials"]) // len(settings["schedules"][first])
    return (f"固定普通test{settings['test_count']}；曲线为{len(seeds)}个种子（{seed_label}）的平均选择概率，"
            "每个检查点的三条曲线之和为100%；不表示按任务类别的正确率。\n"
            "各子图横轴为实际累计训练trial，0为训练前；上方色带标明训练类别与区间，细虚线标明阶段切换。\n"
            f"固定线性模型：固定标准化统计（{settings['normalization_count']:,}个训练盘面）；"
            f"共同先验Q0={config['prior']:g}，α={config['alpha']:g}；"
            f"每阶段前{guided_per_stage}局均衡体验，其余ε={settings['epsilon']:g}。\n"
            f"真实收益 R={settings['completion_bonus']:g} − {settings['step_cost']:g}×动作数"
            f" − {settings['cognitive_cost']:g}×认知单元；评估关闭学习与探索，最大Q并列均分。")


def plot_policy_progress(results, figure_dir=None):
    """主图：四种训练顺序分别使用真实trial横轴，概率统一为0—100%。"""
    settings = results["settings"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharey=True)
        for ax, (name, stages) in zip(axes.flat, settings["schedules"].items()):
            info = settings["schedule_info"][name]
            total = info["total_trials"]
            trials = results["trials"][name]
            for kind, schema in zip(KINDS, SCHEMAS):
                linestyle, marker = STYLES[schema]
                ax.plot(trials, _values(results, name, f"{kind}_pi").mean(axis=0),
                        color=COLORS[schema], linestyle=linestyle, marker=marker,
                        markevery=max(1, total // 12), markersize=3.2, linewidth=1.9, clip_on=False)
            title = " → ".join(f"{stage['count']}{SHORT_NAMES[stage['kind']]}" for stage in stages)
            ax.set_title(f"{title}  |  共{total}局", y=1.23, pad=6, fontsize=13)
            ax.set(xlim=(0, total), ylim=(0, 1), xlabel="已完成的训练 trial")
            ticks = MaxNLocator(nbins=6, integer=True).tick_values(0, total)
            ticks = ticks[(ticks >= 0) & (ticks <= total)]
            ax.set_xticks(np.unique(np.r_[ticks, info["phase_boundaries"]]))
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(axis="y", color="#dbe1e7", linewidth=0.6)
            ax.set_axisbelow(True)
            _stages(ax, stages, info["phase_boundaries"])
        for ax in axes[:, 0]:
            ax.set_ylabel("固定测试集平均选择概率 π")
        fig.suptitle("同一Agent：四种训练顺序下的策略变化", y=0.985, fontsize=17)
        fig.legend(handles=[Line2D([], [], color=COLORS[schema], linestyle=STYLES[schema][0],
                                  marker=STYLES[schema][1], markersize=4, label=NAMES[schema])
                            for schema in SCHEMAS], loc="upper center", bbox_to_anchor=(0.5, 0.946),
                   ncol=3, frameon=False)
        fig.text(0.5, 0.018, _note(results), ha="center", va="bottom", fontsize=9.5,
                 color="#475569", linespacing=1.65)
        fig.subplots_adjust(left=0.065, right=0.985, bottom=0.19, top=0.80, hspace=0.72, wspace=0.13)
        if figure_dir is not None:
            figure_dir = Path(figure_dir)
            figure_dir.mkdir(parents=True, exist_ok=True)
            for suffix in ("png", "svg"):
                fig.savefig(figure_dir / f"policy_progress.{suffix}", dpi=180,
                            bbox_inches="tight", facecolor="white")
        return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURES)
    args = parser.parse_args()
    plt.close(plot_policy_progress(load_results(args.result_dir), args.figure_dir))
    print(f"四种训练顺序的策略主图已保存为PNG/SVG：{args.figure_dir}")


if __name__ == "__main__":
    main()

"""显示一个线性Agent先经历Package、再经历Batch任务时的逐局策略变化。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "data/maps/rooms_center_001/task_classification/sequential_agent"
DEFAULT_FIGURES = ROOT / "figures/sequential_agent"
SCHEMAS = ("Package-all", "Batch", "Free")
NAMES = dict(zip(SCHEMAS, ("Package", "Batch", "Free")))
KINDS = ("package", "batch", "free")
COLORS = {"Package-all": "#b77a19", "Batch": "#b91b64", "Free": "#2563eb"}
STYLES = {"Package-all": ("--", "s"), "Batch": ("-.", "^"), "Free": ("-", "o")}
STYLE = {"font.family": "Noto Sans CJK JP", "font.size": 11,
         "axes.spines.top": False, "axes.spines.right": False,
         "axes.labelcolor": "#1f2937", "text.color": "#1f2937",
         "axes.titleweight": "medium", "svg.fonttype": "none", "figure.facecolor": "white"}


def load_results(result_dir=DEFAULT_RESULTS):
    """核对数据及源码版本，再检查固定测试集、Q对应概率与汇总比例。"""
    result_dir = Path(result_dir)
    results = {"result_dir": result_dir}
    for name in ("settings", "summary"):
        results[name] = json.loads((result_dir / f"{name}.json").read_text(encoding="utf-8"))
    settings = results["settings"]
    data_dir = Path(settings["data_dir"])
    selection_dir = Path(settings["selection_dir"])
    for base, hashes in ((data_dir, settings["input_files_sha256"]),
                         (selection_dir, settings["selection_files_sha256"]),
                         (ROOT, settings["source_files_sha256"])):
        for name, expected in hashes.items():
            path = base / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"{path} 与本次训练记录的SHA256不一致，请按当前数据和源码重新训练")
    results["data_summary"] = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    results["selection_summary"] = json.loads((selection_dir / "summary.json").read_text(encoding="utf-8"))
    for name in ("history", "predictions", "weights", "train", "test", "training_samples", "task_returns"):
        with (result_dir / f"{name}.csv").open(encoding="utf-8", newline="") as file:
            results[name] = list(csv.DictReader(file))
    rows = results["predictions"]
    values = np.asarray([[float(row[f"{schema}_value"]) for schema in SCHEMAS] for row in rows])
    probs = np.asarray([[float(row[f"{schema}_probability"]) for schema in SCHEMAS] for row in rows])
    best = np.isclose(values, values.max(axis=1, keepdims=True), rtol=0, atol=1e-10)
    np.testing.assert_allclose(probs, best / best.sum(axis=1, keepdims=True), rtol=0, atol=1e-12)
    test_ids = {int(row["task_id"]) for row in results["test"]}
    for row in results["history"]:
        selected = [item for item in rows if item["trial"] == row["trial"]]
        assert len(selected) == len(test_ids)
        assert {int(item["task_id"]) for item in selected} == test_ids
        for schema in SCHEMAS:
            mean = np.mean([float(item[f"{schema}_probability"]) for item in selected])
            np.testing.assert_allclose(mean, float(row[f"{schema}_fraction"]), rtol=0, atol=1e-12)
    return results


def policy_progress(results, kind=None):
    """每个trial在固定测试集或某一来源类别上的平均策略概率。"""
    trials = np.asarray([int(row["trial"]) for row in results["history"]])
    rows = results["predictions"]
    probs = np.asarray([
        np.mean([[float(row[f"{schema}_probability"]) for schema in SCHEMAS]
                 for row in rows if int(row["trial"]) == trial
                 and (kind is None or row["source_class"] == kind)], axis=0)
        for trial in trials
    ])
    return trials, probs


def _axis(ax, results, probability=True):
    phase = results["settings"]["per_phase"]
    total = int(results["history"][-1]["trial"])
    ax.axvline(phase + 0.5, color="#64748b", linestyle=":", linewidth=1.4)
    ax.set(xlim=(0, total), xlabel="已完成的训练trial（0为训练前）")
    ax.set_xticks(np.unique(np.rint(np.linspace(0, total, min(9, total + 1))).astype(int)))
    ax.grid(axis="y", color="#dbe1e7", linewidth=0.6)
    if probability:
        ax.set_ylim(-0.015, 1.015)
        ax.yaxis.set_major_formatter(PercentFormatter(1))


def _legend(fig, y):
    fig.legend(handles=[Line2D([], [], color=COLORS[schema], linestyle=STYLES[schema][0],
                              marker=STYLES[schema][1], label=NAMES[schema]) for schema in SCHEMAS],
               loc="upper center", bbox_to_anchor=(0.5, y), ncol=3, frameon=False)


def _note(results):
    settings = results["settings"]
    counts = settings["test_class_counts"]
    groups = "、".join(f"{kind.title()} {counts[kind]}个" for kind in KINDS)
    return (f"测试：原固定普通{settings['test_count']}任务（{groups}）；最大Q并列均分；关闭学习和探索\n"
            f"训练：{settings['train_count']}任务，最优相对Free期望优势≥{settings['min_relative_gain']:.0%}；"
            f"seed={settings['seed']}，ε={settings['epsilon']:g}，α={settings['alpha']:g}\n"
            f"每局仅用所选模式的真实反馈；成功奖励B={settings['completion_bonus']:g}；"
            f"动作成本{settings['step_cost']:g}，认知单位成本{settings['cognitive_cost']:g}")


def _save(fig, stem, figure_dir):
    if figure_dir is not None:
        figure_dir = Path(figure_dir)
        figure_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "svg"):
            fig.savefig(figure_dir / f"{stem}.{suffix}", dpi=180, bbox_inches="tight", facecolor="white")
    return fig


def plot_policy_progress(results, figure_dir=None):
    """主图：40次反馈后同一测试集上的三种策略比例。"""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 6))
        trials, probs = policy_progress(results)
        for index, schema in enumerate(SCHEMAS):
            style, marker = STYLES[schema]
            ax.plot(trials, probs[:, index], color=COLORS[schema], linestyle=style,
                    marker=marker, markersize=3.4, linewidth=1.8)
        _axis(ax, results)
        ax.set_ylabel("固定测试集平均选择概率 π")
        phase = results["settings"]["per_phase"]
        ax.text(phase / 2, 1.035, f"第1—{phase}局：Package来源任务", ha="center", va="bottom",
                transform=ax.get_xaxis_transform(), fontsize=10)
        ax.text(1.5 * phase + 0.5, 1.035, f"第{phase + 1}—{2 * phase}局：Batch来源任务",
                ha="center", va="bottom", transform=ax.get_xaxis_transform(), fontsize=10)
        fig.suptitle("先Package、后Batch：每次真实反馈后的策略选择变化", y=0.99, fontsize=15)
        _legend(fig, 0.92)
        fig.text(0.5, 0.01, _note(results), ha="center", va="bottom", fontsize=9, color="#475569")
        fig.subplots_adjust(left=0.085, right=0.98, bottom=0.23, top=0.78)
        return _save(fig, "policy_progress", figure_dir)


def plot_conditional_policy(results, figure_dir=None):
    """附图：按筛选后来源类别分组，各子图三线之和为1。"""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5.3), sharex=True, sharey=True)
        for kind, ax in zip(KINDS, axes):
            trials, probs = policy_progress(results, kind)
            for index, schema in enumerate(SCHEMAS):
                style, marker = STYLES[schema]
                ax.plot(trials, probs[:, index], color=COLORS[schema], linestyle=style,
                        marker=marker, markersize=2.8, linewidth=1.7)
            _axis(ax, results)
            ax.set_title(f"{kind.title()}来源测试任务（n={results['settings']['test_class_counts'][kind]}）")
        axes[0].set_ylabel("该类测试任务中的平均选择概率 π")
        fig.suptitle("逐局策略变化：分别查看三类固定测试任务", y=0.99, fontsize=15)
        _legend(fig, 0.91)
        fig.text(0.5, 0.01, "虚线为训练来源切换；各子图内三个比例相加为100%。\n" + _note(results),
                 ha="center", va="bottom", fontsize=9, color="#475569")
        fig.subplots_adjust(left=0.065, right=0.99, bottom=0.30, top=0.74, wspace=0.16)
        return _save(fig, "conditional_policy", figure_dir)


def plot_weight_progress(results, figure_dir=None):
    """四项线性参数的逐局轨迹；参数大小本身不等同于策略能力。"""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        for feature, ax in zip(results["settings"]["features"], axes.flat):
            for schema in SCHEMAS:
                rows = [row for row in results["weights"] if row["schema"] == schema]
                style, marker = STYLES[schema]
                ax.plot([int(row["trial"]) for row in rows], [float(row[feature]) for row in rows],
                        color=COLORS[schema], linestyle=style, marker=marker, markersize=2.6, linewidth=1.6)
            _axis(ax, results, probability=False)
            ax.set(title="偏置" if feature == "bias" else f"{feature} 系数", ylabel="参数值")
        fig.suptitle("线性Meta参数：每次反馈后的在线价值更新", y=0.99, fontsize=15)
        _legend(fig, 0.94)
        fig.text(0.5, 0.015, "虚线为训练来源切换；纵轴按参数分别显示。Q由偏置与三个特征项相加得到。\n"
                 + _note(results), ha="center", va="bottom", fontsize=9, color="#475569")
        fig.subplots_adjust(left=0.075, right=0.98, bottom=0.21, top=0.84, wspace=0.2, hspace=0.35)
        return _save(fig, "weight_progress", figure_dir)


def make_figures(result_dir=DEFAULT_RESULTS, figure_dir=DEFAULT_FIGURES):
    results = load_results(result_dir)
    return {"policy_progress": plot_policy_progress(results, figure_dir),
            "conditional_policy": plot_conditional_policy(results, figure_dir),
            "weight_progress": plot_weight_progress(results, figure_dir)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURES)
    args = parser.parse_args()
    for fig in make_figures(args.result_dir, args.figure_dir).values():
        plt.close(fig)
    print(f"三张图已保存为PNG/SVG：{args.figure_dir}")


if __name__ == "__main__":
    main()

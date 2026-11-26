"""逐局比较 Object 的程序偏好与三个 agent 的实际取送行为。"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import norm, t


ROOT = Path(__file__).resolve().parents[2]
AGENTS = ("Basic", "Object", "Location")
PATTERNS = ("Package", "Batch", "Mixed")
COLORS = {"Package": "#9B6411", "Batch": "#AD376F", "Mixed": "#2269A5"}
STYLES = {"Package": "-", "Batch": "--", "Mixed": "-."}


def summarize(trials, blocks=("Package", "Batch")):
    """每次独立重复在每一个 trial 贡献一个观察值。返回未平滑的曲线表。"""
    if trials.duplicated(["repeat", "agent", "trial"]).any():
        raise ValueError("同一重复、agent 和 trial 有多条记录")
    if not trials.behavior.isin(PATTERNS).all():
        raise ValueError("发现未归入三类的取送行为")
    n = trials["repeat"].nunique()
    counts = trials.groupby(["agent", "trial"]).size().unstack()
    if set(counts.index) != set(AGENTS) or not counts.eq(n).all().all():
        raise ValueError("三个 agent 的逐局记录不齐全")
    phases = trials[["trial", "block"]].drop_duplicates().sort_values("trial")
    trial_ids = np.arange(1, len(phases) + 1)
    if not np.array_equal(phases.trial, trial_ids):
        raise ValueError("trial 编号须从 1 开始，所有重复共享阶段切换时点")
    if len(blocks) != 2 or set(blocks) != {"Package", "Batch"}:
        raise ValueError("训练顺序须包含 Package、Batch 两个阶段")
    transition = phases.block.eq(blocks[0]).sum()
    expected = [blocks[0]] * transition + [blocks[1]] * (len(phases) - transition)
    if not 0 < transition < len(phases) or phases.block.tolist() != expected:
        raise ValueError(f"逐局阶段顺序与训练设置 {blocks} 不符")

    obj = trials.loc[trials.agent.eq("Object")]
    probability = obj[["p_package_after", "p_batch_after"]].to_numpy()
    if not (np.isfinite(probability).all() and (probability >= 0).all()
            and np.allclose(probability.sum(axis=1), 1)):
        raise ValueError("更新后的程序概率缺失或未归一")
    frames = []
    for name in PATTERNS[:2]:
        summary = obj.groupby("trial")[f"p_{name.lower()}_after"].agg(["mean", "sem"])
        # 两个初始 Q 均为零。这里记录的是 softmax 概率，尚未抽一次实际程序。
        summary.loc[0] = [0.5, 0]
        summary = summary.sort_index()
        error = t.ppf(.975, n - 1) * summary["sem"] if n > 1 else np.nan
        summary["lo95"] = (summary["mean"] - error).clip(lower=0)
        summary["hi95"] = (summary["mean"] + error).clip(upper=1)
        frames.append(summary.drop(columns="sem").reset_index().assign(
            metric="program_probability", agent="Object", category=name, interval="pointwise_t"))
    # 每个具体行为是否出现是二项结果；Wilson 区间也适用于全部重复均为 0 或 1。
    z = norm.ppf(.975)
    for agent, runs in trials.groupby("agent"):
        for name in PATTERNS:
            fractions = runs.behavior.eq(name).groupby(runs.trial).mean()
            denominator = 1 + z ** 2 / n
            center = (fractions + z ** 2 / (2 * n)) / denominator
            radius = z * np.sqrt(fractions * (1 - fractions) / n + z ** 2 / (4 * n ** 2)) / denominator
            frames.append(pd.DataFrame({"mean": fractions, "lo95": (center - radius).clip(lower=0),
                                        "hi95": (center + radius).clip(upper=1)}).reset_index().assign(
                metric="observed_behavior", agent=agent, category=name, interval="pointwise_wilson"))
    curves = pd.concat(frames, ignore_index=True).assign(n_repeats=n)
    return curves, int(transition), int(trial_ids[-1])


def format_axis(ax, start, end, boundary, blocks=("Package", "Batch")):
    """标明两个真实训练阶段以及切换界线，所有面板使用相同的概率尺度。"""
    ax.axvline(boundary, color="#8E98A2", lw=.9, ls=":", zorder=1)
    for label, mid in zip(blocks, ((start + boundary) / 2, (boundary + end) / 2), strict=True):
        ax.text(mid, .985, f"{label} block", transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=8, color="#56616B")
    # 为 100% 的行为曲线和阶段标签分别留出空间。
    ax.set(xlim=(start, end), ylim=(-.015, 1.12), yticks=[0, .25, .5, .75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.grid(axis="y", color="#DAE0E5", lw=.65)
    ax.set_axisbelow(True)


def plot_curves(ax, frame):
    for name in PATTERNS:
        line = frame[frame.category.eq(name)]
        if line.empty:
            continue
        ax.fill_between(line.trial, line.lo95, line.hi95, facecolor=COLORS[name], alpha=.14, linewidth=0)
        ax.plot(line.trial, line["mean"], label=name, color=COLORS[name], ls=STYLES[name], lw=1.85)


def check_paired_runs(data_dir, comparison_dir, *, reverse=False):
    """核对配对运行。比较顺序时，题单仅交换两个完整阶段，保留阶段内次序。"""
    directories = [data_dir, comparison_dir]
    settings = [json.loads((d / "settings.json").read_text()) for d in directories]
    alphas = [config["alpha"] for config in settings]
    for key in ("repeats", "trials_per_block", "seed", "step_cost", "item_cost",
                "gamma", "arrival_reward", "beta", "fixed_ties", "beam_width", "initial_q"):
        if settings[0][key] != settings[1][key]:
            raise ValueError(f"配对运行的训练条件不同：{key}")
    # 最初的 30+30 无放回运行早于此字段，按当时的默认值读取。
    if settings[0].get("layout_sampling_with_replacement", False) != settings[1].get("layout_sampling_with_replacement", False):
        raise ValueError("两个学习率的布局抽样方式不同")
    expected_blocks = settings[0]["blocks"][::-1] if reverse else settings[0]["blocks"]
    if settings[1]["blocks"] != expected_blocks:
        raise ValueError("配对运行的阶段顺序不符")
    if reverse and alphas[0] != alphas[1]:
        raise ValueError("顺序比较须使用同一学习率")
    if not reverse and alphas[0] == alphas[1]:
        raise ValueError("两组学习率相同")

    schedules = [pd.read_csv(d / "schedule.csv") for d in directories]
    # 早期排程只有房号，其交互位置固定为房间中心。与保存了格号的排程比较前补齐六列。
    if set(schedules[0].columns) != set(schedules[1].columns):
        from script.world_executions.worlds import CELL_FIELDS, load_map
        room_map = load_map()
        centers = {room: room_map.cell_ids[tuple(xy)] for room, xy in room_map.layout["rooms"].items()}
        for schedule in schedules:
            if not any(field in schedule for field in CELL_FIELDS):
                for field in CELL_FIELDS:
                    schedule[field] = schedule[field.removeprefix("cell_")].map(centers)
    if reverse:
        schedule = schedules[0].copy()
        length = settings[0]["trials_per_block"]
        schedule["trial"] = np.where(schedule.trial <= length, schedule.trial + length, schedule.trial - length)
        schedules[0] = schedule.sort_values(["repeat", "trial"]).reset_index(drop=True)
    if not schedules[0].sort_index(axis=1).equals(schedules[1].sort_index(axis=1)):
        raise ValueError("配对运行的具体题或阶段内题序不同")
    return alphas


def collect_curves(data_dir, comparison_dir=None):
    """读取一种训练顺序下的各学习率，并输出每组的逐 trial 统计。"""
    settings_path = data_dir / "settings.json"
    if not settings_path.is_file() and comparison_dir is None:
        # 旧的单组入口只需 trials.csv，不参与学习率或训练顺序的配对。
        trials = pd.read_csv(data_dir / "trials.csv")
        blocks = tuple(trials.sort_values("trial").block.drop_duplicates())
        curves, transition, end = summarize(trials, blocks)
        curves.to_csv(data_dir / "learning_curves.csv", index=False)
        return blocks, {None: curves}, {None: data_dir}, transition, end, int(curves.n_repeats.iloc[0])
    settings = json.loads(settings_path.read_text())
    blocks = tuple(settings["blocks"])
    required = ("settings.json", "schedule.csv", "trials.csv")
    if comparison_dir is None:
        candidates = [d for d in data_dir.glob("alpha_*")
                      if all((d / name).is_file() for name in required)]
    else:
        candidates = [comparison_dir]
    runs = {settings["alpha"]: data_dir}
    for directory in candidates:
        _, alpha = check_paired_runs(data_dir, directory)
        if alpha in runs:
            raise ValueError(f"有多份已完成的 α={alpha:g} 运行")
        runs[alpha] = directory
    curves = {}
    length = settings["trials_per_block"]
    for alpha, directory in runs.items():
        frame, transition, end = summarize(pd.read_csv(directory / "trials.csv"), blocks)
        if (transition, end) != (length, 2 * length):
            raise ValueError("逐局阶段长度与训练配置不符")
        frame.to_csv(directory / "learning_curves.csv", index=False)
        curves[alpha] = frame
    return blocks, curves, runs, length, 2 * length, settings["repeats"]


def render(data_dir, figure_dir, comparison_dir=None):
    """学习率分行、训练顺序分列。显式指定学习率目录时保留原来的单顺序用法。"""
    blocks, curves, runs, transition, end, repeats = collect_curves(data_dir, comparison_dir)
    orders = [(blocks, curves)]
    reverse_dir = data_dir / "batch_then_package"
    if comparison_dir is None and (reverse_dir / "settings.json").is_file():
        reverse_blocks, reverse_curves, reverse_runs, _, _, _ = collect_curves(reverse_dir)
        if reverse_runs.keys() != runs.keys():
            raise ValueError("两个顺序已完成的学习率集合不一致")
        for alpha in runs:
            check_paired_runs(runs[alpha], reverse_runs[alpha], reverse=True)
        orders.append((reverse_blocks, reverse_curves))
    alphas = sorted(runs)
    figure_dir.mkdir(exist_ok=True, parents=True)
    pilot = "   ·   Shared-center pilot" if "invalid_pilot_shared_center_cell" in data_dir.parts else ""

    # 两类输出共用行标签、坐标和图例；每个指标沿用其原有的阶段边界与置信区间。
    with plt.rc_context({"font.size": 10, "axes.spines.right": False, "axes.spines.top": False,
                         "axes.edgecolor": "#65717C", "xtick.color": "#495661", "ytick.color": "#495661"}):
        for metric, filename, agents, ylabel, xlabel, interval in (
            ("program_probability", "program_preferences.png", ("Object",),
             "Program selection probability", "Completed training trials", "t"),
            ("observed_behavior", "training_behaviors.png", AGENTS,
             "Observed sequence proportion", "Training trial", "Wilson"),
        ):
            behavior = metric == "observed_behavior"
            paired = len(orders) == 2
            width = (18.4 if behavior else 11.2) if paired else (11.6 if behavior else 7.2)
            height = 2.65 * len(alphas) + (1.50 if paired else 1.12)
            fig = plt.figure(figsize=(width, height))
            top = 1 - (1.05 if paired else .64) / height
            groups = fig.add_gridspec(1, len(orders), left=.95/width, right=1-.13/width,
                                      top=top, bottom=.65/height, wspace=.12)
            for column, (order, frames) in enumerate(orders):
                group = groups[0, column]
                grid = group.subgridspec(len(alphas), len(agents), hspace=.25, wspace=.14)
                if paired:
                    box = group.get_position(fig)
                    fig.text((box.x0 + box.x1)/2, top+.33/height, " → ".join(order),
                             fontsize=12, fontweight="bold", ha="center")
                for row, alpha in enumerate(alphas):
                    frame = frames[alpha]
                    for col, agent in enumerate(agents):
                        ax = fig.add_subplot(grid[row, col])
                        panel = frame.loc[frame.metric.eq(metric) & frame.agent.eq(agent)]
                        plot_curves(ax, panel)
                        format_axis(ax, 1 if behavior else 0, end,
                                    transition + .5 if behavior else transition, order)
                        ax.tick_params(labelbottom=row == len(alphas)-1, labelleft=col == 0)
                        if row == 0:
                            ax.set_title(agent, fontsize=11)
                        if len(alphas) > 1 and col == 0 and order == blocks:
                            ax.set_ylabel(f"α = {alpha:g}", fontweight="bold")
            handles, labels = fig.axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
            fig.supxlabel(xlabel, fontsize=10, y=.22 / height)
            fig.supylabel(ylabel, fontsize=10, x=.10 / width)
            fig.text(.985, .035 / height, f"{repeats} repeats  ·  Pointwise 95% {interval} intervals{pilot}",
                     ha="right", fontsize=8, color="#56616B")
            fig.savefig(figure_dir / filename, dpi=200)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/world_executions/object_learning")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/world_executions/per_region_2_max_per_room_1/object_learning")
    parser.add_argument("--comparison-dir", type=Path, help="仅比较该目录与基准；默认自动读取基准目录下已完成的 alpha_* 运行")
    args = parser.parse_args()
    render(args.data_dir, args.figure_dir, args.comparison_dir)

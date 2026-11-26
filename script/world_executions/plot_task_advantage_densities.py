"""从四份入选题单绘制相对收益优势密度，每题等权，每类单独归一。"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from scipy.stats import norm


ROOT = Path(__file__).resolve().parents[2]
CONDITION = "per_region_2_max_per_room_2"
BANDWIDTH = 0.045
COLORS = {"Package": "#98600E", "Batch": "#AE356F", "R1": "#237595", "R2": "#BA5734"}


def draw_panel(ax, samples, xmax, title=None):
    grid = np.linspace(0, xmax, 1201)
    for i, (name, values) in enumerate(samples.items()):
        points, counts = np.unique(values, return_counts=True)
        weights = counts / len(values)
        # 将负半轴的核尾反射回正半轴，密度在非负收益优势上积分为 1。
        kernels = norm.pdf(grid[:, None], loc=points, scale=BANDWIDTH)
        kernels += norm.pdf(grid[:, None], loc=-points, scale=BANDWIDTH)
        density = kernels @ weights
        color = COLORS[name]
        ax.fill_between(grid, density, color=color, alpha=.08)
        ax.plot(grid, density, color=color, lw=2, ls=["-", "--"][i],
                label=f"{name}  (n = {len(values)})")
        # 两行短线标出两类任务实际出现的离散取值，纵向位置仅用于分开标记。
        ax.plot(points, np.full_like(points, .018 + .027 * i), "|", markersize=5,
                transform=ax.get_xaxis_transform(), color=color, markeredgewidth=1.3)
    ax.set(xlim=(0, xmax), xlabel="Reward advantage", ylim=(0, None))
    ax.xaxis.set_major_locator(MultipleLocator(.1))
    ax.grid(axis="y", color="#DCE1E4", lw=.65)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    if title:
        ax.set_title(title, fontsize=11, loc="left", pad=10)


def render(data_dir, figure_dir):
    figure_dir.mkdir(parents=True, exist_ok=True)
    obj = {}
    for name in ("Package", "Batch"):
        table = pd.read_csv(data_dir / "object_tasks" / f"{name.lower()}_tasks.csv")
        obj[name] = table["advantage"].to_numpy()
    regions = {name: pd.read_csv(data_dir / "region_tasks" / f"{name.lower()}_tasks.csv")
               for name in ("R1", "R2")}
    metrics = {"min_region_advantage": "Regional return advantage",
               "target_first_advantage": "Target-first return vs. Basic"}
    fig, ax = plt.subplots(figsize=(6.5, 3.55), layout="constrained")
    draw_panel(ax, obj, max(v.max() for v in obj.values()) + 4 * BANDWIDTH)
    ax.set_ylabel("Probability density")
    fig.savefig(figure_dir / "object_advantage_density.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.1, 3.65), sharey=True, layout="constrained")
    xmax = max(t[list(metrics)].max().max() for t in regions.values()) + 4 * BANDWIDTH
    for ax, (field, title) in zip(axes, metrics.items(), strict=True):
        draw_panel(ax, {name: t[field].to_numpy() for name, t in regions.items()}, xmax, title)
    axes[0].set_ylabel("Probability density")
    fig.savefig(figure_dir / "region_advantage_density.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/world_executions" / CONDITION)
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/world_executions" / CONDITION)
    args = parser.parse_args()
    render(args.data_dir, args.figure_dir)

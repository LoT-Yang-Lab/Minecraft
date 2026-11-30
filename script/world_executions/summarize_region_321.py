"""统计 3–2–1 题库在双重收益门槛下的题数和占房布局数，并绘制实际优势分布。"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from script.world_executions.plot_task_advantage_densities import BANDWIDTH, COLORS, draw_panel
from script.world_executions.step8_plot_structure_members import occupancy_groups
from script.world_executions.worlds import load_map


ROOT = Path(__file__).resolve().parents[2]
CONDITION = "per_region_321_max_per_room_2"
REGIONS = ("R1", "R2")
ROOM_FIELDS = ("p_a", "p_b", "p_c", "d_a", "d_b", "d_c")
MARGINS = ("min_region_advantage", "target_first_advantage")


def summarize(data_dir, figure_dir):
    """每道具体任务等权，各题库单独归一；布局按取件房间和送达房间分别忽略编号。"""
    room_regions = load_map().room_regions
    banks = {}
    for region in REGIONS:
        bank = pd.read_csv(data_dir / "region_tasks" / f"{region.lower()}_tasks.csv")
        if bank.world_id.duplicated().any() or not bank.target_region.eq(region).all():
            raise ValueError(f"{region} 题单存在重复任务或区域标签不符")
        layout_ids = {}
        for index, members in enumerate(occupancy_groups(bank).values(), start=1):
            for member in members:
                layout_ids[member.world_id] = index
        bank["layout_id"] = bank.world_id.map(layout_ids)
        bank["target_endpoints"] = sum(bank[col].map(room_regions).eq(region).astype(int) for col in ROOM_FIELDS)
        if not bank.target_endpoints.isin([2, 3]).all():
            raise ValueError(f"{region} 有入选任务的目标区端点数与模板不符")

        # 两项净回报差都是 0.1 的倍数。统一在整数单位下比较，恰好等于阈值也入选。
        scaled = bank[list(MARGINS)].to_numpy(float) * 10
        if not np.allclose(scaled, np.rint(scaled), rtol=0, atol=1e-7) or (scaled <= 0).any():
            raise ValueError(f"{region} 的入选优势应为正且是 0.1 的倍数")
        bank[list(MARGINS)] = np.rint(scaled).astype(int)
        bank["joint_advantage"] = bank[list(MARGINS)].min(axis=1)
        banks[region] = bank

    # 同时提高两个门槛，等价于逐题使用两项优势的较小值。最后一档显示首次清空题库的阈值。
    maximum = max((int(b.joint_advantage.max()) for b in banks.values() if not b.empty), default=0)
    totals, by_size = [], []
    for unit in range(1, maximum + 2):
        for region, bank in banks.items():
            kept = bank[bank.joint_advantage >= unit]
            entry = dict(threshold=unit / 10, region=region)
            totals.append(dict(**entry, tasks=len(kept), occupancy_layouts=kept.layout_id.nunique()))
            for size in (2, 3):
                group = kept[kept.target_endpoints == size]
                by_size.append(dict(**entry, target_endpoints=size, tasks=len(group),
                                    occupancy_layouts=group.layout_id.nunique()))
    pd.DataFrame(totals).to_csv(data_dir / "threshold_counts.csv", index=False)
    pd.DataFrame(by_size).to_csv(data_dir / "threshold_counts_by_target_size.csv", index=False)

    # 两组并排的柱表示恰好取得该优势的题目比例，横轴留出未出现的离散取值。
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12.1, 3.8), sharey=True, layout="constrained")
    titles = ("Regional return advantage", "Target-first return vs. Basic", "Smaller of the two advantages")
    for ax, metric, title in zip(axes, (*MARGINS, "joint_advantage"), titles, strict=True):
        for region, offset in zip(REGIONS, (-0.021, 0.021), strict=True):
            bank = banks[region]
            points = bank[metric].value_counts(normalize=True).sort_index()
            ax.bar(points.index.to_numpy(float) / 10 + offset, points.values, width=0.04,
                   color=COLORS[region], label=f"{region}  (n = {len(bank):,})")
        axis_max = max((int(b[metric].max()) for b in banks.values() if not b.empty), default=1)
        tick_stride = max(1, (axis_max + 7) // 8)
        ax.set(xticks=np.arange(0, axis_max + 1, tick_stride) / 10, xlim=(0, axis_max / 10 + 0.06),
               xlabel="Reward advantage", title=title)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#DCE1E4", lw=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Share of selected tasks")
    _add_shared_legend(fig, axes)
    fig.savefig(figure_dir / "region_advantage_distribution.png", dpi=200)
    plt.close(fig)

    # 采用与上一实验相同的核及带宽（0.045），三项指标分别画出每个题库等权的密度。
    fig, axes = plt.subplots(1, 3, figsize=(12.1, 3.8), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, (*MARGINS, "joint_advantage"), titles, strict=True):
        samples = {region: b[metric].to_numpy(float) / 10 for region, b in banks.items() if not b.empty}
        xmax = max((values.max() for values in samples.values()), default=0.1) + 4 * BANDWIDTH
        draw_panel(ax, samples, xmax, title)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.get_legend().remove()
    # 绘制每个面板时 draw_panel 会设置坐标界限；共享轴须容纳三组曲线中的最高峰。
    peak = max((ax.dataLim.ymax for ax in axes if np.isfinite(ax.dataLim.ymax)), default=1)
    axes[0].set_ylim(0, 1.06 * peak)
    axes[0].set_ylabel("Probability density")
    _add_shared_legend(fig, axes)
    fig.savefig(figure_dir / "region_advantage_density.png", dpi=200)
    plt.close(fig)


def _add_shared_legend(fig, axes):
    """图例放在绘图区上方，三个子图共用。"""
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside upper center", frameon=False, ncols=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/world_executions" / CONDITION)
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/world_executions" / CONDITION)
    args = parser.parse_args()
    summarize(args.data_dir, args.figure_dir)

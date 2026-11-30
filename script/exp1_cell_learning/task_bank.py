"""在原始具体题上重放三种固定执行，核验步差，并比较有利程序与 Basic。"""

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from script.exp1_cell_task_selection.step1_sample_and_screen import CELL_FIELDS, cell_layout_ids
from script.exp1_cell_task_selection.fixed_rollouts import navigation_tables, rollout_batch
from script.exp1_cell_task_selection.step2_execute_agents import describe_sequence
from script.exp1_task_selection.experiment_map import load_map
from script.exp1_task_selection.layout_groups import GROUP_NAMES
from script.exp1_task_selection.step3_execute_agents import CONDITIONS


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/exp1_cell_learning"
FIGURE_DIR = ROOT / "figures/exp1_cell_learning"
SELECTED_TASKS = (ROOT / "data/exp1_cell_task_selection/samples_500/item_cost_0"
                  / "abs_gap_le_12_selected_5/selected_tasks.csv")
STRUCTURES = tuple(name for name in GROUP_NAMES if name != "IX")
GAPS = (*range(-7, 0), *range(1, 8))


def load_bank() -> pd.DataFrame:
    """每个结构、每个有符号步差保留原来的五道题，六个格子及原物品名称均一并保留。"""
    original = pd.read_csv(SELECTED_TASKS)
    keys = ["structure_group", "step_gap", "selection_rank"]
    bank = original.loc[original.structure_group.isin(STRUCTURES) & original.step_gap.isin(GAPS)]
    bank = bank.set_index(keys, verify_integrity=True)
    expected = pd.MultiIndex.from_product([STRUCTURES, GAPS, range(1, 6)], names=keys)
    if len(bank) != len(expected) or len(expected.difference(bank.index)):
        raise ValueError("每种配送结构的 14 个步差都应各有 5 个布局，名次为 1 至 5")
    bank = bank.loc[expected].reset_index()[original.columns]
    if not (bank.level0.is_unique and bank.level2.is_unique):
        raise ValueError("700 道原题的具体任务编号和格子级配对布局编号都应唯一")

    # 用原题的真实配对格子重算编号与三种执行。换一套房间连接或把点移到
    # 房间中心会改变执行步数，因此始终从实验一地图读入固定起点与导航规则。
    room_map = load_map()
    cells = bank[list(CELL_FIELDS)].to_numpy()
    level2, level3 = cell_layout_ids(cells, len(room_map.cells))
    if not (bank.level2.eq(level2).all() and bank.level3.eq(level3).all()):
        raise ValueError("原始的格子级 level2、level3 与六个取送点不符")
    with threadpool_limits(limits=1):
        navigation = navigation_tables(room_map)
        events, steps, _ = rollout_batch(cells, navigation)
    if not bank.start_cell.eq(navigation.start_cell).all():
        raise ValueError("题单起点与实验一地图的中心格不符")

    # 序列记录六次真实交互，例如 A a C c B b。大写是取件，小写是对应送达。
    # 所得收益均为完成后的实际回报：六次成功取送各得 1 分，所有动作各耗 0.1 分。
    for index, condition in enumerate(CONDITIONS):
        name = condition.lower()
        if not bank[f"{name}_steps"].eq(steps[:, index]).all():
            raise ValueError(f"{condition} 的执行步数与原选题结果不符")
        sequences = [describe_sequence(tuple(order)) for order in events[:, index].tolist()]
        bank[f"{name}_sequence"], bank[f"{name}_behavior"] = zip(*sequences)
        if condition != "Basic" and not bank[f"{name}_behavior"].eq(condition).all():
            raise ValueError(f"固定 {condition} 产生了该程序以外的序列类别")
        bank[f"{name}_return"] = (60 - steps[:, index]) / 10

    if not (bank.batch_steps - bank.package_steps).eq(bank.step_gap).all():
        raise ValueError("题单的有符号步差与 Batch 步数减 Package 步数不符")
    package_favored = bank.step_gap > 0
    bank["favored"] = np.where(package_favored, "Package", "Batch")
    bank["favored_steps"] = np.where(package_favored, bank.package_steps, bank.batch_steps)
    bank["favored_return"] = np.where(package_favored, bank.package_return, bank.batch_return)
    bank["favored_minus_basic"] = (bank.basic_steps - bank.favored_steps) / 10
    return bank


def audit_bank(bank: pd.DataFrame) -> pd.DataFrame:
    """对同一道题比较固定有利程序和 Basic；每种结构每侧 35 题，整侧 350 题。"""
    summaries = []
    for favored in ("Package", "Batch"):
        side = bank[bank.favored.eq(favored)]
        for structure in ("All", *STRUCTURES):
            rows = side if structure == "All" else side[side.structure_group.eq(structure)]
            gain = rows.favored_minus_basic
            basic = rows.basic_behavior
            summaries.append({
                "favored": favored, "structure_group": structure, "task_count": len(rows),
                "basic_package_count": basic.eq("Package").sum(),
                "basic_batch_count": basic.eq("Batch").sum(),
                "basic_mixed_count": basic.eq("Mixed").sum(),
                "different_behavior_count": basic.ne(favored).sum(),
                "different_sequence_count": rows.basic_sequence.ne(rows[f"{favored.lower()}_sequence"]).sum(),
                "return_win_count": gain.gt(0).sum(), "return_tie_count": gain.eq(0).sum(),
                "return_loss_count": gain.lt(0).sum(),
                "mixed_and_win_count": (basic.eq("Mixed") & gain.gt(0)).sum(),
                "mean_basic_return": rows.basic_return.mean(),
                "mean_package_return": rows.package_return.mean(), "mean_batch_return": rows.batch_return.mean(),
                "mean_favored_minus_basic": gain.mean(),
            })
    return pd.DataFrame(summaries)


def plot_audit(audit: pd.DataFrame, destination: Path):
    """两个面板共用题库分母。左侧给 Basic 的序列类别，右侧给固定有利程序相对 Basic 的收益。"""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    totals = audit[audit.structure_group.eq("All")].set_index("favored").loc[["Package", "Batch"]]
    panels = (
        ("Basic 的实际取送序列", (
            ("Package", "basic_package_count", "#97600E", "white"),
            ("Batch", "basic_batch_count", "#A83A71", "white"),
            ("Mixed", "basic_mixed_count", "#2269A5", "white"),
        )),
        ("固定有利程序相对 Basic 的收益", (
            ("更高", "return_win_count", "#197765", "white"),
            ("相同", "return_tie_count", "#E0E5E7", "#25343D"),
            ("更低", "return_loss_count", "#AB523A", "white"),
        )),
    )
    with plt.rc_context({"font.family": ["DejaVu Sans", "Noto Sans CJK JP", "Droid Sans Fallback"],
                         "font.size": 10, "text.color": "#26343F", "axes.labelcolor": "#465760"}):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.15), sharey=True)
        fig.subplots_adjust(left=.15, right=.985, bottom=.24, top=.70, wspace=.12)
        fig.suptitle("同一任务上，Basic 与固定有利程序的表现", x=.53, y=.98, fontsize=15, weight="bold")
        for ax, (title, segments) in zip(axes, panels):
            left = np.zeros(len(totals))
            for label, column, color, ink in segments:
                counts = totals[column].to_numpy()
                shares = counts / totals.task_count.to_numpy()
                bars = ax.barh([1, 0], shares, left=left, height=.56, color=color, label=label,
                               edgecolor="white", linewidth=1.1)
                for bar, share in zip(bars, shares):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_y() + bar.get_height() / 2,
                            f"{share:.1%}", ha="center", va="center", color=ink, fontsize=9)
                left += shares
            ax.set(xlim=(0, 1), ylim=(-.55, 1.55), xticks=[0, .25, .5, .75, 1],
                   yticks=[1, 0], yticklabels=[f"{side} 有利\n{size} 题" for side, size in totals.task_count.items()])
            ax.set_title(title, fontsize=11, pad=10)
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#E4E8EB", linewidth=.65)
            ax.tick_params(length=0, labelcolor="#50616D", pad=5)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.17),
                      handlelength=1, columnspacing=1.1)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=.16)
        plt.close(fig)


if __name__ == "__main__":
    bank = load_bank()
    audit = audit_bank(bank)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    bank.to_csv(DATA_DIR / "task_bank.csv", index=False)
    audit.to_csv(DATA_DIR / "task_audit.csv", index=False, float_format="%.8f")
    plot_audit(audit, FIGURE_DIR / "task_audit.png")
    print(audit[audit.structure_group.eq("All")].to_string(index=False))

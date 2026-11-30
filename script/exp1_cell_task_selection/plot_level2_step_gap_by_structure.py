"""按配送结构统计格子级 level2 的 Package–Batch 实际步数差，以及固定中心格下的负载收益差。"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from script.exp1_cell_task_selection.step3_select_and_summarize import OCCUPANCIES
from script.exp1_task_selection.layout_groups import GROUP_NAMES

DATA_DIR = ROOT / "data/exp1_cell_task_selection/samples_500"
FIGURE_DIR = ROOT / "figures/exp1_cell_task_selection/samples_500/item_cost_0"
CENTER_DATA_DIR = ROOT / "data/exp1_task_selection/combined"
CENTER_FIGURE_DIR = ROOT / "figures/exp1_task_selection/combined"
STEM = "level2_step_gap_by_structure"
GROUPS = tuple(GROUP_NAMES)
OCCUPANCY_BY_GROUP = {group: occupancy for occupancy, groups in OCCUPANCIES.items() for group in groups}
CONDITIONS = ("Basic", "Package", "Batch")
# 每档包含右端点。零单列，左右各用四档。
UPPER_EDGES = (-13, -8, -4, -1, 0, 3, 7, 12)
BIN_LABELS = ("≤−13", "−12…−8", "−7…−4", "−3…−1", "0", "+1…+3", "+4…+7", "+8…+12", "≥+13")
REWARD_BIN_LABELS = ("≤−1.30", "(−1.30, −0.80]", "(−0.80, −0.40]", "(−0.40, 0)", "0",
                     "(0, +0.40)", "[+0.40, +0.80)", "[+0.80, +1.30)", "≥+1.30")


def read_step_gaps(data_dir, chunk_size=200_000, *, include_task_details=False):
    """对齐布局与三次执行；挑具体任务时同时读入原题的格子、布局编号和执行步数。"""
    sample = json.loads((data_dir / "sampling_manifest.json").read_text())
    cost_dir = data_dir / "item_cost_0"
    run = json.loads((cost_dir / "execution_manifest.json").read_text())
    if (run["item_cost"] != 0 or run["theoretical_pool_sha256"] != sample["pool_sha256"]
            or run["map_sha256"] != sample["map_sha256"] or tuple(run["conditions"]) != CONDITIONS):
        raise ValueError("零负载执行清单与采样清单或策略顺序不符")

    layout_columns = ["level0", "level2", "region_occupancy", "structure_group"]
    if include_task_details:
        layout_columns.extend(["level1", "level3", *sample["cell_order"]])
    layout_reader = pd.read_csv(
        data_dir / "theoretical_pool.csv", chunksize=chunk_size,
        usecols=layout_columns,
        dtype={"structure_group": pd.CategoricalDtype(GROUPS)},
    )
    run_reader = pd.read_csv(
        cost_dir / "task_executions.csv", chunksize=3 * chunk_size,
        usecols=["level0", "condition", "n_steps"],
        dtype={"condition": pd.CategoricalDtype(CONDITIONS)},
    )
    blocks = []
    with layout_reader, run_reader:
        for layouts, runs in zip(layout_reader, run_reader, strict=True):
            if len(runs) != 3 * len(layouts):
                raise ValueError("每个具体任务应有三条执行记录")
            run_ids = runs["level0"].to_numpy().reshape(-1, 3)
            modes = runs["condition"].cat.codes.to_numpy().reshape(-1, 3)
            if not (run_ids == layouts["level0"].to_numpy()[:, None]).all() or not (modes == [0, 1, 2]).all():
                raise ValueError("布局编号或 Basic、Package、Batch 的执行顺序不匹配")
            expected_regions = layouts["structure_group"].map(OCCUPANCY_BY_GROUP)
            if not layouts["region_occupancy"].eq(expected_regions).all():
                raise ValueError("配送结构与区域占用不匹配")
            steps = runs["n_steps"].to_numpy().reshape(-1, 3)
            gaps = steps[:, 2] - steps[:, 1]
            layouts["step_gap"] = pd.to_numeric(gaps, downcast="integer")
            layouts["step_bin"] = np.searchsorted(UPPER_EDGES, gaps, side="left").astype(np.int8)
            if include_task_details:
                # 按实际数值范围缩小格子和房间布局编号的存储，保持大整数 level0、level2、level3 精确。
                for field in ["level1", *sample["cell_order"]]:
                    layouts[field] = pd.to_numeric(layouts[field], downcast="unsigned")
                for condition, lengths in zip(CONDITIONS, steps.T, strict=True):
                    layouts[f"{condition.lower()}_steps"] = pd.to_numeric(lengths, downcast="integer")
            blocks.append(layouts.drop(columns="region_occupancy"))

    tasks = pd.concat(blocks, ignore_index=True)
    if (len(tasks) != sample["retained_tasks"] or len(tasks) != run["task_count"]
            or 3 * len(tasks) != run["executions"] or not tasks["level0"].is_unique):
        raise ValueError("第二步的实际题数、唯一编号数或执行记录数与清单不符")
    return tasks, sample["retained_level2"]


def reward_gap_bins(gap_cents):
    """把整数百分之一分的 V_P − V_B 分档。零在第 4 列（从 0 数），临界值归入更强的一档。"""
    magnitude = np.searchsorted([40, 80, 130], np.abs(gap_cents), side="right") + 1
    return 4 + np.sign(gap_cents) * magnitude


def read_center_gaps(data_dir, item_cost=0.0):
    """房间和中心格一一对应，原版 level2 可直接用来统计固定中心格的配对布局。"""
    theory = pd.read_csv(data_dir / "task_shortest_patterns.csv", index_col="level1",
                         usecols=["level1", "level2", "structure_group", "shortest_pattern"])
    runs = pd.read_csv(data_dir / "task_executions.csv",
                       usecols=["level1", "condition", "n_steps", "V", "map_sha256"])
    map_hash = hashlib.sha256((ROOT / "data/maps/exp1/grid_layout.json").read_bytes()).hexdigest()
    if not runs["map_sha256"].eq(map_hash).all():
        raise ValueError("执行记录与实验一地图不一致")
    # 源表将收益按最多两位小数保存。先还原为整数再相减，让平局和分档端点都可精确判断。
    scaled_rewards = 100 * runs["V"]
    cents = scaled_rewards.round().astype("int64")
    if not np.allclose(scaled_rewards, cents, rtol=0, atol=1e-9):
        raise ValueError("执行收益的精度超出 0.01 分")
    load_charge = 600 - 10 * runs["n_steps"] - cents
    if item_cost == 0:
        if load_charge.ne(0).any():
            raise ValueError("零负载步数图需要零负载执行记录")
        value_column = "n_steps"
    elif item_cost == 0.02:
        # 每局均有携带物品的动作，正负载成本应当产生正的、0.02 分整数倍的扣分。
        if load_charge.le(0).any() or load_charge.mod(2).ne(0).any():
            raise ValueError("收益图需要每动作 0.1、每动作每件负载 0.02 的执行记录")
        runs["reward_cents"] = cents
        value_column = "reward_cents"
    else:
        raise ValueError("中心格实验的负载成本可选 0 或 0.02")

    values = runs.pivot(index="level1", columns="condition", values=value_column)
    if (set(values.columns) != set(CONDITIONS) or values.isna().any().any()
            or not values.index.sort_values().equals(theory.index.sort_values())):
        raise ValueError("中心格理论题库与三种策略的实际执行记录不匹配")

    # 两种成本均按理论最短路取同一批任务，然后比较固定程序的实际执行结果。
    kept = theory.loc[theory["shortest_pattern"].isin(["Package", "Batch"]), ["level2", "structure_group"]].copy()
    values = values.loc[kept.index]
    if item_cost == 0:
        kept["step_gap"] = values["Batch"] - values["Package"]
        kept["step_bin"] = np.searchsorted(UPPER_EDGES, kept["step_gap"], side="left")
    else:
        kept["step_bin"] = reward_gap_bins(values["Package"] - values["Batch"])
    return kept.reset_index(), kept["level2"].nunique()


def representative_mask(tasks, task_id="level0"):
    """在完整题池中为每个 level2 选代表，并返回有多个编号及跨九档的布局数。"""
    repeated = tasks["level2"].duplicated(keep=False)
    variants = tasks.loc[repeated, [task_id, "level2", "step_bin", "structure_group"]]
    if variants.groupby("level2")["structure_group"].nunique().gt(1).any():
        raise ValueError("同一格子 level2 出现在多个配送结构")

    # 先找编号最多的九档；并列时取最小题号所在的档，保留该档内最小题号的原始执行记录。
    votes = variants.groupby(["level2", "step_bin"]).agg(
        frequency=(task_id, "size"), first_id=(task_id, "min"),
    ).reset_index()
    winners = votes.sort_values(["frequency", "first_id"], ascending=[False, True]).drop_duplicates("level2")
    n_cross_bin = int(votes.groupby("level2").size().gt(1).sum())
    keep = ~repeated
    keep.loc[repeated] = variants[task_id].isin(winners["first_id"])
    return keep, len(winners), n_cross_bin


def count_layouts(tasks, task_id="level0", *, exact_steps=False):
    """概览和逐步明细都统计同一组代表任务，每个 level2 仅计一次。"""
    keep, n_repeated, n_cross_bin = representative_mask(tasks, task_id)
    if exact_steps:
        # 先固定代表任务，再展开原档。即使某个整数没有布局，也为该步差保留一列。
        column = "step_gap"
        gaps = tasks[column]
        columns = range(min(0, int(gaps.min())), max(0, int(gaps.max())) + 1)
    else:
        column = "step_bin"
        columns = range(len(BIN_LABELS))
    chosen = tasks.loc[keep, ["structure_group", column]]
    counts = chosen.groupby(["structure_group", column], observed=True).size().unstack(fill_value=0)
    counts = counts.reindex(index=GROUPS, columns=columns, fill_value=0)
    return counts, n_repeated, n_cross_bin


def make_table(counts, *, item_cost=0.0, exact_steps=False):
    """保留零频数格子；分母为该配送结构下所有已执行的独立 level2。"""
    labels = REWARD_BIN_LABELS if item_cost else BIN_LABELS
    if exact_steps:
        labels = counts.columns
    gap_column = "reward_gap" if item_cost else "step_gap"
    rows = []
    for group, bins in counts.iterrows():
        total = int(bins.sum())
        for label, count in zip(labels, bins, strict=True):
            rows.append((OCCUPANCY_BY_GROUP[group], group, GROUP_NAMES[group], label, int(count),
                         total, 100 * count / total if total else np.nan))
    return pd.DataFrame(rows, columns=["region_occupancy", "structure_group", "structure_name", gap_column,
                                        "level2_count", "structure_total", "row_percent"])


def plot_distribution(counts, output, *, population="第二步全部执行布局", item_cost=0.0, exact_steps=False,
                      visible_gaps=None, training_counts=None):
    """用深浅表示行内占比，紫色为 Batch 占优，蓝色为 Package 占优。"""
    # 先在全部布局上计算行内占比和色阶，再截取要展示的列，方便与全图逐格对照。
    totals = counts.sum(axis=1)
    fractions = counts.div(totals.replace(0, np.nan), axis=0)
    peak_share = fractions.max().max()
    if visible_gaps is not None:
        counts = counts.loc[:, visible_gaps]
    shares = fractions.loc[:, counts.columns].to_numpy()
    # 行标和列标共同表示抽题范围，只有两者交叉的每个格子都实际入库时才这样标。
    if training_counts is not None:
        pool = counts.loc[training_counts.index, training_counts.columns]
        if training_counts.le(0).any().any() or training_counts.gt(pool).any().any():
            raise ValueError("训练题库的结构与步差组合不完整，或入选数超过原题池")

    if item_cost:
        labels, metric, favorable = REWARD_BIN_LABELS, "收益差", "收益更高"
        axis_note = "横轴为固定 Package 收益减去固定 Batch 收益，单位为分。"
    else:
        labels, metric, favorable = BIN_LABELS, "步数差", "步数更少"
        axis_note = "横轴为 Batch 步数减去 Package 步数。"
    # 明细图维持左侧表头的物理宽度，右侧按每个整数一列扩展画布。
    zero_col = 4
    fig_width = 18.4
    if exact_steps:
        zero_col = counts.columns.get_loc(0)
        labels = [f"{gap:+d}".replace("-", "−") if gap else "0" for gap in counts.columns]
        fig_width = max(13.5, 5.15 + 0.64 * len(labels))
    label_scale = 18.4 / fig_width
    grid_left = 0.267 * label_scale
    grid_right = 1 - 0.013 * label_scale

    violet, gray, blue = "#62348c", "#55636d", "#155b8e"
    hues = [violet] * zero_col + [gray] + [blue] * (len(labels) - zero_col - 1)
    column_colors = np.array([to_rgb(color) for color in hues])
    # 所有格共用一个线性色阶，0 为白色，图中最大占比用实色。
    intensity = np.nan_to_num(shares / peak_share)[:, :, None]
    colors = 1 - intensity * (1 - column_colors)
    ink = "#202a34"
    training_ink = "#007664"
    with plt.rc_context({"font.family": ["DejaVu Sans", "Noto Sans CJK JP", "Droid Sans Fallback"],
                         "text.color": ink, "axes.unicode_minus": True, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(fig_width, 8.0), facecolor="white")
        ax = fig.add_axes([grid_left, 0.105, grid_right - grid_left, 0.660])
        ax.imshow(colors, aspect="auto", interpolation="none" if exact_steps else "nearest")
        ax.set_axis_off()
        # 左侧文字按画布宽度对齐，垂直方向与对应的数据行对齐。
        trans = blended_transform_factory(fig.transFigure, ax.transData)
        region_x, left, name_x, total_x = np.array([0.029, 0.061, 0.091, 0.255]) * label_scale

        for row, group in enumerate(GROUPS):
            in_training = training_counts is not None and group in training_counts.index
            if in_training:
                ax.plot(left - 0.009 * label_scale, row, marker="o", ms=5.2, color=training_ink,
                        markeredgewidth=0, transform=trans, clip_on=False, scalex=False, scaley=False)
            ax.text(left, row, group, transform=trans, va="center", weight="semibold", fontsize=10,
                    color=training_ink if in_training else ink)
            ax.text(name_x, row, GROUP_NAMES[group], transform=trans, va="center", fontsize=10.2)
            ax.text(total_x, row, f"{totals[group]:,}", transform=trans, ha="right", va="center",
                    color="#475663", fontsize=9.8)
            for col, share in enumerate(shares[row]):
                if np.isnan(share):
                    # 该结构通过理论筛选的布局数为零，行内百分比没有分母。
                    ax.text(col, row, "—", ha="center", va="center", color=gray, fontsize=9.4)
                    continue
                if share == 0:
                    label = "0%"
                elif exact_steps:
                    label = "<0.01%" if share < 0.0001 else f"{share:.2%}"
                elif share < 0.001:
                    label = "<0.1%"
                else:
                    label = f"{share:.1%}"
                color = "white" if np.dot(colors[row, col], [0.2126, 0.7152, 0.0722]) < 0.51 else ink
                n = counts.iat[row, col]
                if exact_steps:
                    # 每个整数步差占一列，格内分行标明占比和布局数。
                    ax.text(col, row, f"{label}\n({n:,})", ha="center", va="center", linespacing=1.35,
                            color=color if n else "#77818a", fontsize=8.0)
                else:
                    ax.text(col, row, f"{label}（{n:,}）", ha="center", va="center", color=color, fontsize=9.4)

        for x in np.arange(0.5, len(labels) - 1):
            ax.axvline(x, color="#e1e6eb" if exact_steps else "white", lw=0.4 if exact_steps else 1.5)
        for y in np.arange(0.5, len(GROUPS) - 1):
            ax.axhline(y, color="white", lw=1.5)
        split = len(OCCUPANCIES["2-2-2"]) - 0.5
        ax.plot([0.015 * label_scale, grid_right], [split, split], transform=trans, color="#87949e", lw=1, clip_on=False,
                scalex=False, scaley=False)
        for region, groups in OCCUPANCIES.items():
            center = (GROUPS.index(groups[0]) + GROUPS.index(groups[-1])) / 2
            ax.text(region_x, center, region.replace("-", "–"), transform=trans,
                    color="#526371", ha="center", va="center", fontsize=10.5, weight="semibold")

        # 在整数刻度上方标出原来的九档，便于横向查数和对照概览图。
        if exact_steps:
            bands = np.searchsorted(UPPER_EDGES, counts.columns, side="left")
            for band in np.unique(bands):
                positions = np.flatnonzero(bands == band)
                first, last = positions[0], positions[-1]
                if first > 0:
                    ax.axvline(first - 0.5, color="#a9b5bf", lw=0.8)
                if band != 4:
                    band_label = BIN_LABELS[band]
                    if visible_gaps is not None:
                        band_label = labels[first] if first == last else f"{labels[first]}…{labels[last]}"
                    ax.text((first + last) / 2, -1.40, band_label, color=hues[first],
                            ha="center", va="center", fontsize=9)
                    ax.plot([first - 0.45, last + 0.45], [-1.19, -1.19], color=hues[first], alpha=0.38,
                            lw=0.8, clip_on=False, scalex=False, scaley=False)
        for col, label in enumerate(labels):
            ax.text(col, -0.85, label, color=column_colors[col], ha="center", va="center", fontsize=11)
        if training_counts is not None:
            # 两段线分别覆盖负、正步差；在未入选的 0 列留出断口。
            positions = np.flatnonzero(counts.columns.isin(training_counts.columns))
            for span in np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1):
                ax.plot([span[0] - .46, span[-1] + .46], [-.56, -.56], color=training_ink, lw=2.3,
                        solid_capstyle="butt", clip_on=False, scalex=False, scaley=False)
            handles = [Line2D([], [], ls="none", marker="o", ms=5.2, color=training_ink),
                       Line2D([], [], lw=2.3, color=training_ink)]
            fig.legend(handles, [f"训练题库的结构（{len(training_counts)} 种）", "训练取题的步差"],
                       loc="center right", bbox_to_anchor=(grid_right, .892), frameon=False,
                       ncol=2, handlelength=1.4, columnspacing=1.5, fontsize=11.2)
        direction_y = -1.94 if exact_steps else -1.5
        directions = [(zero_col, "持平", gray)]
        if zero_col > 0:
            directions.append(((zero_col - 1) / 2, f"Batch {favorable}", violet))
        if zero_col + 1 < len(labels):
            directions.append(((zero_col + len(labels)) / 2, f"Package {favorable}", blue))
        for x, text, color in directions:
            ax.text(x, direction_y, text, color=color, weight="bold", ha="center", va="center", fontsize=12)
        ax.text(region_x, -0.85, "区域", transform=trans, ha="center", va="center", color=gray, fontsize=10.5)
        ax.text(left, -0.85, "配送结构", transform=trans, va="center", color=gray, fontsize=10.5)
        ax.text(total_x, -0.85, "布局总数" if visible_gaps is not None else "布局数",
                transform=trans, ha="right", va="center", color=gray, fontsize=10.5)
        title = f"各配送结构中，Package 与 Batch 的实际{metric}"
        total_count = int(totals.sum())
        size_note = f"{total_count:,} 种格子级 level2"
        if visible_gaps is not None:
            title += f"（{labels[0]} 至 {labels[-1]} 步）"
            shown = int(counts.to_numpy().sum())
            size_note = f"范围内 {shown:,} / 全部 {total_count:,} 种格子级 level2"
        elif exact_steps:
            title += f"（逐步明细，{len(labels)} 列）"
        fig.text(0.035 * label_scale, 0.936, title, weight="bold", fontsize=22)
        fig.text(0.036 * label_scale, 0.884, f"{population}  ·  {size_note}  ·  负载成本为 {item_cost:g}  ·  束宽为 1",
                 fontsize=11.7, color="#475663")
        note = axis_note + "每格显示行内百分比，括号内为该档的 level2 布局数。"
        if visible_gaps is not None:
            note = axis_note + "百分比以该配送结构的全部布局为分母，括号内为该步差的布局数。"
        if totals.eq(0).any():
            note += " 横线表示该结构通过理论筛选的布局数为零。"
        fig.text(0.036 * label_scale, 0.043, note,
                 fontsize=10.6, color="#475663")
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=180, facecolor="white")
        if exact_steps:
            fig.savefig(output.with_suffix(".pdf"), facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room-centers", nargs="?", type=float, const=0.0, choices=(0.0, 0.02),
                        metavar="ITEM_COST", help="使用固定中心格题库，可指定负载成本；默认 0 画步数差，0.02 画收益差")
    parser.add_argument("--exact-steps", action="store_true", help="按精确整数步差逐列显示，另存明细 PNG、PDF 和 CSV")
    parser.add_argument("--max-abs-gap", type=int, metavar="N", help="仅显示绝对步差 ≤ N 的整步明细，百分比沿用全图分母")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--figure-dir", type=Path)
    args = parser.parse_args()
    if args.max_abs_gap is not None and args.max_abs_gap < 0:
        parser.error("--max-abs-gap 必须是非负整数")
    exact_steps = args.exact_steps or args.max_abs_gap is not None
    if exact_steps and args.room_centers == 0.02:
        parser.error("整数步差选项适用于零负载步数图，0.02 中心格图的横轴为收益差")
    item_cost = 0.0
    stem = STEM
    if args.room_centers is not None:
        item_cost = args.room_centers
        condition_dir = "item_cost_0p02" if item_cost else "combined"
        output_dir = args.data_dir or CENTER_DATA_DIR.with_name(condition_dir)
        tasks, expected_level2 = read_center_gaps(output_dir, item_cost)
        task_id = "level1"
        population = "取送点固定在房间中心  ·  理论唯一最短类别为 Package 或 Batch"
        figure_dir = args.figure_dir or CENTER_FIGURE_DIR.with_name(condition_dir)
        if item_cost:
            stem = "level2_reward_gap_by_structure"
    else:
        data_dir = args.data_dir or DATA_DIR
        output_dir = data_dir / "item_cost_0"
        tasks, expected_level2 = read_step_gaps(data_dir)
        task_id = "level0"
        population = "第二步全部执行布局"
        figure_dir = args.figure_dir or FIGURE_DIR
    if exact_steps:
        stem += "_exact"
    counts, n_repeated, n_cross_bin = count_layouts(tasks, task_id, exact_steps=exact_steps)
    if counts.to_numpy().sum() != expected_level2:
        raise ValueError("所有步差或收益档的布局数之和与理论筛选后的独立 level2 数不一致")
    table = make_table(counts, item_cost=item_cost, exact_steps=exact_steps)
    visible_gaps = None
    if args.max_abs_gap is not None:
        visible_gaps = counts.columns[np.abs(counts.columns) <= args.max_abs_gap]
        table = table.loc[table["step_gap"].isin(visible_gaps)]
        stem += f"_abs_le_{args.max_abs_gap}"
    csv_path = output_dir / f"{stem}.csv"
    table.to_csv(csv_path, index=False)
    figure_path = figure_dir / f"{stem}.png"
    training_counts = None
    bank_path = ROOT / "data/exp1_cell_learning/task_bank.csv"
    if (args.room_centers is None and args.max_abs_gap == 12 and data_dir.resolve() == DATA_DIR.resolve()
            and bank_path.is_file()):
        bank = pd.read_csv(bank_path, usecols=["structure_group", "step_gap", "level2"])
        training_counts = bank.groupby(["structure_group", "step_gap"]).level2.nunique().unstack(fill_value=0)
    plot_distribution(counts, figure_path, population=population, item_cost=item_cost, exact_steps=exact_steps,
                      visible_gaps=visible_gaps, training_counts=training_counts)
    print(f"{len(tasks):,} 个具体任务，{expected_level2:,} 个 level2，{n_repeated:,} 个有多个编号，"
          f"{n_cross_bin:,} 个跨档。\n{csv_path}\n{figure_path}")

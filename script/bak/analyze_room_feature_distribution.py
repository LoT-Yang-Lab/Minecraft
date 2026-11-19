"""枚举房间布局，统计三组平均房间距离，并按近／远构建八个数据集。"""

import argparse
import csv
import json
from itertools import combinations, product
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.classify_room_tasks import enumerate_layouts, enumerate_trials


def build_room_distances():
    """连接均计一步；岔口不是房间，中心臂连接本团块的两个接入房间。"""
    edges = [pair for group in ((1, 2, 3), (4, 5, 6), (7, 8, 9))
             for pair in combinations(group, 2)]
    edges += [(1, 4), (6, 7), (9, 3)]
    edges += [(10, room) for room in (1, 3, 4, 6, 7, 9)]
    distances = np.full((10, 10), 100, dtype=int)
    np.fill_diagonal(distances, 0)
    for a, b in edges:
        distances[a - 1, b - 1] = distances[b - 1, a - 1] = 1
    for k in range(10):
        distances = np.minimum(distances, distances[:, k, None] + distances[None, k, :])
    return distances, edges


def analyze(output_dir):
    """每个占位布局的六种配对等权计数，不使用任务标签或格子坐标。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    distances, edges = build_room_distances()
    layouts = enumerate_layouts()
    fields = ("d_PP", "d_DD", "d_PD")
    pairs = ((("A1", "A2"), ("A1", "A3"), ("A2", "A3")),
             (("B1", "B2"), ("B1", "B3"), ("B2", "B3")),
             (("A1", "B1"), ("A2", "B2"), ("A3", "B3")))
    rows, totals = [], []
    for trial in enumerate_trials(layouts):
        sums = [sum(distances[trial[a], trial[b]] for a, b in group) for group in pairs]
        totals.append(sums)
        rows.append({**trial, **dict(zip(fields, (value / 3 for value in sums)))})
    # 三段距离之和为3—9，用整数计数，避免浮点误差拆分同一档。
    levels = np.asarray(totals) - 3
    counts = np.asarray([np.bincount(levels[:, i], minlength=7) for i in range(3)])
    with (output_dir / "layout_features.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "frequencies.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("feature", "value", "count", "proportion"))
        writer.writeheader()
        writer.writerows({"feature": name, "value": (k + 3) / 3,
                          "count": int(count), "proportion": count / len(rows)}
                         for name, frequencies in zip(fields, counts)
                         for k, count in enumerate(frequencies))
    summary = {
        "layout_count": len(layouts), "pairings_per_layout": 6, "concrete_layout_count": len(rows),
        "room_order": [f"L{i}" for i in range(1, 11)],
        "edges": [[f"L{a}", f"L{b}"] for a, b in edges],
        "distances": distances.tolist(),
        "distance_rule": "同团块三房间两两相连；三条外围连接；中心连到各团块的两个接入房间；每条房间边计1步，中心可中转，不使用走廊格子长度",
        "layout_rule": "外围9房间放3个A、3个B、3个空；A按房间编号排序；每个占位布局枚举6种B配对；player固定L10",
        "counting_rule": "频数单位为具体布局，六种配对等权；d_PP/d_DD每个占位布局重复6次，d_PD逐配对计算",
        "feature_order": list(fields),
        "feature_rule": "d_PP为三个取件点两两房间距离的均值；d_DD为三个送件点两两房间距离的均值；d_PD只平均三个匹配取送对的房间距离；不归一化，trial内固定",
        "values": (np.arange(3, 10) / 3).tolist(),
        "counts": dict(zip(fields, counts.tolist())),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def plot_distribution(summary, figure_dir):
    """三个子图共用频数尺度，显示全部七个取值及整数计数。"""
    style = {"font.family": "Noto Sans CJK JP", "font.size": 12,
             "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.8), sharey=True)
        limit = max(max(counts) for counts in summary["counts"].values()) * 1.18
        for ax, name, label in zip(axes, ("d_PP", "d_DD", "d_PD"), ("取件点平均距离", "送件点平均距离", "匹配取送平均距离")):
            counts = summary["counts"][name]
            bars = ax.bar(np.arange(7), counts, width=.68, color="#3975b9")
            ax.bar_label(bars, labels=[f"{value:,}" for value in counts], padding=4, fontsize=11)
            ax.set(xticks=np.arange(7), xticklabels=["1", "4/3", "5/3", "2", "7/3", "8/3", "3"],
                   ylim=(0, limit), xlabel="平均房间距离（越小越近）", title=f"{name}：{label}")
            ax.set_ylabel("频数（具体布局数）")
            ax.grid(axis="y", color="#dfe5ec", linewidth=.7)
            ax.set_axisbelow(True)
        fig.suptitle("三组平均房间距离的分布", y=.97, fontsize=19)
        fig.text(.5, .87, f"{summary['layout_count']:,}个占位布局 × 6种配对 = {summary['concrete_layout_count']:,}个具体布局；每个具体布局等权", ha="center", color="#475569")
        fig.text(.5, .04, "每条房间连接计1步，中心L10参与寻路；不使用格子距离或接近度归一化。\n近：平均距离≤5/3；远：平均距离≥7/3；舍弃2。d_PP、d_DD不随配对变化，d_PD随配对变化。", ha="center", fontsize=11, color="#475569")
        fig.subplots_adjust(left=.065, right=.985, bottom=.23, top=.75, wspace=.23)
        figure_dir = Path(figure_dir)
        figure_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "svg"):
            fig.savefig(figure_dir / f"distribution.{suffix}", dpi=180)
        plt.close(fig)


def build_feature_datasets(source_dir, output_dir):
    """按三段距离之和分组：≤5为近，≥7为远，6舍弃。"""
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source = json.loads((source_dir / "summary.json").read_text(encoding="utf-8"))
    with (source_dir / "layout_features.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        fields, rows = reader.fieldnames, list(reader)
    names = ("d_PP", "d_DD", "d_PD")
    groups = {"_".join(group): [] for group in product(("near", "far"), repeat=3)}
    for row in rows:
        sums = [round(float(row[name]) * 3) for name in names]
        if 6 in sums:
            continue
        name = "_".join("near" if value <= 5 else "far" for value in sums)
        groups[name].append(row)
    counts = []
    for name, group in groups.items():
        with (output_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(group)
        counts.append({"dataset": name, **dict(zip(names, name.split("_"))),
                       "concrete_layout_count": len(group),
                       "occupancy_layout_count": len({row["layout_id"] for row in group})})
    with (output_dir / "counts.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(counts[0]))
        writer.writeheader()
        writer.writerows(counts)
    kept = sum(len(group) for group in groups.values())
    summary = {
        "source_dir": str(source_dir.resolve()),
        "source_layout_count": source["layout_count"], "source_concrete_layout_count": len(rows),
        "retained_concrete_layout_count": kept, "excluded_concrete_layout_count": len(rows) - kept,
        "feature_order": list(names), "near_max": 5 / 3, "far_min": 7 / 3,
        "near_values": [1, 4 / 3, 5 / 3], "far_values": [7 / 3, 8 / 3, 3], "excluded_values": [2],
        "selection_rule": "三项平均房间距离均为近或远才保留；近≤5/3，远≥7/3，等于阈值计入对应组；任意一项为2则舍弃；不均衡抽样、不按策略或收益筛选",
        "room_order": source["room_order"], "edges": source["edges"], "distances": source["distances"],
        "distance_rule": source["distance_rule"], "feature_rule": source["feature_rule"],
        "position_rule": "player和六个目标使用零起点房间索引；player=9对应L10；不包含格子坐标",
        "split_rule": "尚未划分训练与测试；不同配对可能来自同一占位布局，后续划分应按layout_id整体划分",
        "datasets": counts,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    table = "\n".join(f"| {r['dataset']} | {r['concrete_layout_count']} | {r['occupancy_layout_count']} |" for r in counts)
    text = f"""# 按平均房间距离近／远划分的八个数据集

生成入口：`python script/analyze_room_feature_distribution.py`。

文件名按d_PP、d_DD、d_PD排列，对应文档中的三项初始平均距离。
near表示平均距离≤5/3，far表示平均距离≥7/3，等于阈值计入对应组。
近的取值为1、4/3、5/3；远的取值为7/3、8/3、3。
三项均须属于近或远；任一项为2则不保留。直接使用实际房间跳数均值，不转换为接近度，也不归一化。
使用抽象房间图的最短距离，每条房间连接计1步，中心L10参与寻路，不使用格子距离。
d_PP为三个取件点两两距离的均值，d_DD为三个送件点两两距离的均值，d_PD只平均三个匹配取送对的距离。
当前图仍为十房间版本；这里只对齐docs/task-design.md的特征定义与条件名称，没有切换为文档的九房间图。

来源为1,680个占位布局及每个布局的6种配对，共{len(rows):,}个具体布局。
保留{kept:,}个，排除{len(rows) - kept:,}个；每组保存全部布局，不做等量抽样。

| 数据集（d_PP_d_DD_d_PD） | 具体布局数 | 占位布局数 |
|---|---:|---:|
{table}

每份CSV保留原始layout_id、pairing_id、trial_id、player、A1—B3和三个特征。
房间使用零起点索引0—9，player=9代表L10；这些是房间级具体布局，尚未生成房内格子位置。
八份CSV的trial_id互不重叠，但同一layout_id的不同配对可能进入不同组。
尚未划分训练／验证／测试；后续应按layout_id整体划分，避免占位布局跨集合泄漏。
counts.csv保存数量，summary.json保存阈值、房间图、距离矩阵和分组规则。
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/maps/rooms_center_001/room_feature_distribution")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/room_feature_distribution")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "data/maps/rooms_center_001/room_feature_datasets")
    args = parser.parse_args()
    result = analyze(args.output_dir)
    datasets = build_feature_datasets(args.output_dir, args.dataset_dir)
    plot_distribution(result, args.figure_dir)
    print(json.dumps({key: result[key] for key in ("layout_count", "concrete_layout_count", "values", "counts")}, ensure_ascii=False, indent=2))
    print(f"图：{args.figure_dir / 'distribution.png'}")
    print(f"八个数据集：{args.dataset_dir}")
    for row in datasets["datasets"]:
        print(f"{row['dataset']}：{row['concrete_layout_count']}个具体布局")

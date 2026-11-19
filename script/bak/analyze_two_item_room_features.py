"""九房间、每房最多两个目标的三项平均房间距离分布。"""

import argparse
from itertools import combinations_with_replacement, permutations
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from script.build_normative_tasks import FEATURES, build_layout, build_room_distances


def enumerate_features(distances):
    """占位布局不区分身份；具体布局消除整对同步重编号。"""
    groups = [rooms for rooms in combinations_with_replacement(range(9), 3)
              if max(np.bincount(rooms, minlength=9)) <= 2]
    layouts, concrete = [], []
    for a in groups:
        for b in groups:
            occupancy = np.bincount((*a, *b), minlength=9)
            if occupancy.max() > 2:
                continue
            layout_id = len(layouts) + 1
            pairings = sorted({tuple(sorted(zip(a, order))) for order in permutations(b)})
            sums = [sum(distances[rooms[i], rooms[j]] for i, j in ((0, 1), (0, 2), (1, 2)))
                    for rooms in (a, b)]
            layouts.append({"layout_id": layout_id, "a_rooms": " ".join(f"L{i + 1}" for i in a),
                            "b_rooms": " ".join(f"L{i + 1}" for i in b),
                            "double_rooms": int(np.count_nonzero(occupancy == 2)),
                            "pairing_count": len(pairings), "d_PP": sums[0] / 3, "d_DD": sums[1] / 3})
            for pairing_id, pairs in enumerate(pairings, 1):
                totals = [*sums, sum(distances[x, y] for x, y in pairs)]
                row = {"concrete_id": len(concrete) + 1, "layout_id": layout_id,
                       "pairing_id": pairing_id, "pairing_count": len(pairings),
                       "layout_weight": 1 / len(pairings)}
                for i, (x, y) in enumerate(pairs, 1):
                    row.update({f"A{i}": f"L{x + 1}", f"B{i}": f"L{y + 1}"})
                row.update({f"sum_{name[2:]}": int(value) for name, value in zip(FEATURES, totals)})
                row.update(dict(zip(FEATURES, np.asarray(totals) / 3)))
                concrete.append(row)
    return pd.DataFrame(layouts), pd.DataFrame(concrete)


def distributions(concrete, weighting):
    """以整数距离和分档；占位等权时，布局内不同配对均分权重。"""
    # 不同配对数只可能为2、3、6；先用整数权重累加，避免重复加1/3的误差。
    scale = 6 if weighting == "occupancy" else 1
    weights = (6 // concrete.pairing_count.to_numpy() if weighting == "occupancy"
               else np.ones(len(concrete), dtype=int))
    rows = []
    for name in FEATURES:
        counts = np.bincount(concrete[f"sum_{name[2:]}"] , weights=weights, minlength=10) / scale
        for total, count in enumerate(counts):
            rows.append({"feature": name, "distance_sum": total, "value": total / 3,
                         "frequency": float(count), "proportion": float(count / (weights.sum() / scale))})
    return pd.DataFrame(rows)


def plot_distribution(frequencies, total, weighting, figure_dir):
    labels = ["0", "1/3", "2/3", "1", "4/3", "5/3", "2", "7/3", "8/3", "3"]
    captions = ("取件点两两距离的均值", "送件点两两距离的均值", "匹配取送距离的均值")
    scope = ("占位布局等权；每个布局内的不同配对均分权重" if weighting == "occupancy"
             else "具体配对布局等权；每种配对占一份")
    style = {"font.family": "Noto Sans CJK JP", "font.size": 12,
             "axes.spines.top": False, "axes.spines.right": False}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), sharey=True)
        for ax, name, caption in zip(axes, FEATURES, captions):
            frame = frequencies.loc[frequencies.feature == name]
            bars = ax.bar(frame.value, frame.frequency, width=.25, color="#3975b9")
            texts = [f"{v:,.0f}" if np.isclose(v, round(v), rtol=0, atol=1e-7) else f"{v:,.1f}"
                     for v in frame.frequency]
            ax.bar_label(bars, labels=texts, padding=4, fontsize=10)
            ax.set(xticks=np.arange(10) / 3, xticklabels=labels, xlim=(-.23, 3.23),
                   ylim=(0, frequencies.frequency.max() * 1.22),
                   title=f"{name}：{caption}", xlabel="平均房间距离")
            ax.grid(axis="y", color="#dfe5ec", linewidth=.7)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("加权频数（占位布局等权）" if weighting == "occupancy" else "频数（具体布局数）")
        fig.suptitle("每个房间最多两个目标：三个特征的完整分布", y=.98, fontsize=20)
        fig.text(.5, .88, f"九房间 · 3个A和3个B · 总权重 {total:,}；{scope}",
                 ha="center", color="#475569")
        fig.text(.5, .035, "每条房间边计1步，同房距离为0；不考虑房内格子、玩家起点或策略标签。\n"
                 "d_PP、d_DD由占位唯一确定；d_PD按不同配对逐一计算，未先平均成一个特征值。",
                 ha="center", fontsize=11, color="#475569")
        fig.subplots_adjust(left=.065, right=.985, bottom=.22, top=.74, wspace=.18)
        fig.savefig(figure_dir / f"distribution_{weighting}.png", dpi=180)
        plt.close(fig)


def analyze(output_dir, figure_dir):
    output_dir, figure_dir = Path(output_dir), Path(figure_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    layout = build_layout()
    distances = build_room_distances(layout)
    layouts, concrete = enumerate_features(distances)
    layouts.to_csv(output_dir / "occupancy_layouts.csv", index=False)
    concrete.to_csv(output_dir / "concrete_layout_features.csv", index=False)
    summary = {
        "layout_count": len(layouts), "concrete_layout_count": len(concrete),
        "double_room_counts": layouts.double_rooms.value_counts().sort_index().to_dict(),
        "room_order": [f"L{i}" for i in range(1, 10)], "room_distances": distances.tolist(),
        "edges": [row["nodes"] for row in layout["corridors"]],
        "rule": "9房间、3个A与3个B，每房最多2个，允许AA/AB/BB；不含格子坐标和玩家起点。",
        "pairing_rule": "匹配边(A所在房间,B所在房间)排序去重；整对同步重编号视为同一具体布局。",
        "feature_rule": "d_PP与d_DD为三个对应端点两两距离均值；d_PD只平均三条匹配取送距离；同房距离0。",
        "weighting": {"occupancy": "每个占位总权重1，布局内不同具体配对等权。",
                      "concrete": "每个不同具体配对布局权重1。"},
        "distributions": {},
    }
    for weighting, total in (("occupancy", len(layouts)), ("concrete", len(concrete))):
        frequencies = distributions(concrete, weighting)
        frequencies.to_csv(output_dir / f"frequencies_{weighting}.csv", index=False)
        stats = {}
        for name in FEATURES:
            rows = frequencies.loc[(frequencies.feature == name) & (frequencies.frequency > 0)]
            stats[name] = {"min": float(rows.value.min()), "max": float(rows.value.max()),
                           "values": rows.value.tolist(), "frequency": rows.frequency.tolist(),
                           "mean": float((rows.value * rows.proportion).sum()),
                           "mode": float(rows.loc[rows.frequency.idxmax(), "value"])}
        summary["distributions"][weighting] = stats
        plot_distribution(frequencies, total, weighting, figure_dir)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/room_features_max2")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/room_features_max2")
    args = parser.parse_args()
    result = analyze(args.output_dir, args.figure_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))

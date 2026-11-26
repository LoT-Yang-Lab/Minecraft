"""结构筛选和区域筛选共用的加权经典 MDS 及三维图。"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.ticker import MaxNLocator
from plotly.subplots import make_subplots
from scipy.sparse.linalg import eigsh
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from script.task_screening.step2_task_features import RELABELINGS, canonical_vectors, squared_distances


def classical_mds(vectors, counts):
    """按去重结构的任务数加权，超过 8,192 个结构时改用地标近似。"""
    size = len(vectors)
    coords = np.zeros((size, 3), dtype=np.float32)
    if size <= 1:
        return coords, size
    rng = np.random.default_rng(42)
    indices = np.arange(size) if size <= 8192 else np.sort(rng.choice(size, 1536, replace=False))
    anchors = vectors[indices]
    weights = counts[indices] / counts[indices].sum()
    root_weights = np.sqrt(weights)

    gram = squared_distances(anchors, anchors).astype(np.float64)
    column_means = gram @ weights
    grand_mean = weights @ column_means
    gram -= column_means[:, None]
    gram -= column_means
    gram += grand_mean
    gram *= -0.5
    gram *= root_weights[:, None]
    gram *= root_weights
    if len(anchors) > 3:
        values, axes = eigsh(gram, k=3, which="LA", tol=1e-9, v0=rng.standard_normal(len(anchors)))
    else:
        values, axes = np.linalg.eigh(gram)
    del gram
    order = np.argsort(values)[::-1]
    # 平方距离以 float32 计算，小于相对数值精度的方向视为零。
    keep = order[values[order] > np.finfo(np.float32).eps * np.max(np.abs(values))]
    values, axes = values[keep], axes[:, keep]
    dims = len(keep)
    axes *= np.sign(axes[np.argmax(np.abs(axes), axis=0), np.arange(dims)])
    coords[indices, :dims] = axes * np.sqrt(values) / root_weights[:, None]

    remaining = np.setdiff1d(np.arange(size), indices, assume_unique=True)
    projection = root_weights[:, None] * axes / np.sqrt(values)
    for start in range(0, len(remaining), 1024):
        rows = remaining[start:start + 1024]
        squared = squared_distances(vectors[rows], anchors).astype(np.float64)
        centered = squared - (squared @ weights)[:, None] - column_means + grand_mean
        coords[rows, :dims] = -0.5 * centered @ projection
    return coords, len(anchors)


def distance_quality(vectors, coords, task_to_structure):
    """用任务对估计三维投影的归一化 Stress 与 Spearman 秩相关。"""
    if len(task_to_structure) < 2 or len(vectors) < 2:
        return np.nan, np.nan
    # 按任务抽样，不同任务可属于同一结构。与原分析一致，固定抽 50,000 对。
    rng = np.random.default_rng(43)
    first = rng.integers(len(task_to_structure), size=50_000)
    second = rng.integers(len(task_to_structure) - 1, size=len(first))
    second += second >= first
    left, right = task_to_structure[first], task_to_structure[second]
    a, b = vectors[left].astype(float), vectors[right].astype(float)
    squared = np.full(len(left), np.inf)
    for order in RELABELINGS:
        np.minimum(squared, np.mean((a - b[:, order]) ** 2, axis=1), out=squared)
    original = np.sqrt(squared)
    reduced = np.linalg.norm(coords[left] - coords[right], axis=1)
    total = np.linalg.norm(original)
    stress = np.linalg.norm(original - reduced) / total if total else np.nan
    rho = spearmanr(original, reduced).statistic if np.ptp(original) and np.ptp(reduced) else np.nan
    return stress, rho


def fit_task_projections(features, selected_rows, scales):
    """同一套距离分别拟合跨类与类内坐标，坐标按候选题的输入行号对齐。"""
    names = tuple(features)
    points, quality, totals = {}, [], {}
    embeddings = {name: {"task_ids": features[name]["tasks"]} for name in names}
    with threadpool_limits(limits=4, user_api="blas"):
        for scale in scales:
            raw = np.concatenate([features[name][scale] for name in names])
            vectors, inverse, counts = np.unique(canonical_vectors(raw), axis=0, return_inverse=True, return_counts=True)
            shared, used = classical_mds(vectors, counts)
            quality.append([scale, "shared", "All", len(raw), len(vectors), used,
                            *distance_quality(vectors, shared, inverse)])
            # 全局结构编号可跨类关联，各类子集另外独立拟合。
            totals[scale] = np.zeros((len(vectors), len(names)), dtype=np.int32)
            points[scale] = {}
            start = 0
            for label, name in enumerate(names):
                tasks = features[name]["tasks"]
                ids = inverse[start:start + len(tasks)]
                start += len(tasks)
                keys, first, local, counts = np.unique(ids, return_index=True, return_inverse=True, return_counts=True)
                coords, used = classical_mds(vectors[keys], counts)
                totals[scale][keys, label] = counts
                points[scale][name] = {
                    "ids": keys, "examples": tasks[first], "counts": counts, "chosen": local[selected_rows[name]],
                    "shared": shared[keys], "category": coords,
                }
                embeddings[name].update({
                    f"{scale}_structure": ids, f"{scale}_shared": shared[ids], f"{scale}_category": coords[local],
                })
                quality.append([scale, "category", name, len(tasks), len(keys), used,
                                *distance_quality(vectors[keys], coords, local)])

    quality = pd.DataFrame(quality, columns=["scale", "fit", "category", "n_tasks", "n_structures",
                                             "n_landmarks", "stress", "spearman"])
    return points, totals, embeddings, quality


def topology_figure(fit, groups, totals, selections, colors, highlight=True):
    """画可旋转的格子 MDS；前景标注随视角转动且始终位于候选点云上方。"""
    names = tuple(groups)
    shared = fit == "shared"
    panels = 1 if shared else len(names)
    fig = make_subplots(
        rows=1, cols=panels, specs=[[{"type": "scene"}] * panels], horizontal_spacing=0.04,
        subplot_titles=None if shared else [f"{name} · {groups[name]['counts'].sum():,} 候选" for name in names],
    )

    # 每个面板画出所有格子结构，入选题的真实坐标也参与轴范围计算。
    foreground = [[] for _ in range(panels)]
    for label, name in enumerate(names):
        panel = 0 if shared else label
        group = groups[name]
        xyz = group[fit]
        info = np.column_stack([group["ids"], group["counts"], group["examples"]])
        hover = f"<b>{name}</b><br>示例题号 %{{customdata[2]}}<br>结构编号 %{{customdata[0]}}<br>本类题数 %{{customdata[1]}}"
        if shared:
            info = np.column_stack([info, totals[group["ids"]]])
            hover += "".join(f"<br>{kind} %{{customdata[{3+i}]}} 题" for i, kind in enumerate(names))
        fig.add_trace(go.Scatter3d(
            x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers", name=name, showlegend=shared,
            marker=dict(color=colors[name], size=2.3, opacity=0.16),
            customdata=info.astype("int32"), hovertemplate=hover + "<extra></extra>",
        ), row=1, col=panel + 1)

        # 三维场景标注绘在点云的上层。旋转或缩放时跟随原坐标，密集的候选点不会挡住菱形。
        if highlight:
            for idx, task in zip(group["chosen"], selections[name].itertuples()):
                x, y, z = xyz[idx]
                foreground[panel].append(dict(
                    x=x, y=y, z=z, text="◆", showarrow=False, xanchor="center", yanchor="middle",
                    font=dict(size=14, color="#BC321D", shadow="0 0 2px white, 0 0 2px white"),
                    borderpad=0, hovertext=(f"{name} · 入选第 {task.selection_order} 题"
                                           f"<br>任务编号 {task.task_id}<br>布局编号 {task.layout_id}"),
                ))

    for panel, markers in enumerate(foreground, 1):
        fig.update_scenes(annotations=markers, row=1, col=panel)
    axis = dict(showbackground=False, gridcolor="#E0E4E8", zeroline=False, nticks=4)
    fig.update_scenes(xaxis=dict(title="MDS 1", **axis), yaxis=dict(title="MDS 2", **axis),
                      zaxis=dict(title="MDS 3", **axis), aspectmode="data", dragmode="orbit")
    fig.update_layout(
        template="plotly_white", height=500 if shared else 420,
        margin=dict(l=0, r=0, t=20 if shared else 50, b=42 if shared else 0),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.03, yanchor="top"),
    )
    return fig


def selection_preview(groups, advantage, show_chosen=True):
    """同一图展示各类独立拟合的候选点云和入选任务。"""
    names = tuple(groups)
    gray, orange, outline = "#A9B3BD", "#ED603F", "#71271C"
    # 将实际字体名存入文字对象，调用方稍后保存或在 notebook 中显示时仍能正确显示中文。
    fonts = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei", "Droid Sans Fallback", "DejaVu Sans"]
    font_name = FontProperties(fname=findfont(FontProperties(family=fonts))).get_name()
    with plt.rc_context({"grid.color": "#DFE4E8", "grid.linewidth": 0.55, "font.family": font_name}):
        fig = plt.figure(figsize=(12.9, 5.0))
        fig.subplots_adjust(left=0.01, right=0.98, bottom=0.07, top=0.76, wspace=0.05)
        fig.text(0.04, 0.94, "格子拓扑空间中的候选与入选任务" if show_chosen else "格子拓扑空间中的候选任务",
                 fontsize=20, fontweight="bold", color="#202A31", va="center")
        fig.text(0.04, 0.875, f"优势恰为 {advantage} 步 · 三个类别独立拟合的三维 MDS",
                 fontsize=11, color="#56616B", va="center")
        legend = [Line2D([], [], marker="o", linestyle="none", color=gray, markersize=5, label="候选结构")]
        if show_chosen:
            legend.append(Line2D([], [], marker="D", linestyle="none", color=orange, markeredgecolor=outline,
                                 markersize=6, label="入选任务"))
        fig.legend(handles=legend, loc="center right", bbox_to_anchor=(0.965, 0.925), frameon=False, ncol=2)
        for panel, name in enumerate(names, 1):
            axis = fig.add_subplot(1, len(names), panel, projection="3d", computed_zorder=False)
            group = groups[name]
            xyz = group["category"]
            axis.set_title(name, fontsize=15, fontweight="bold", pad=13, color="#202A31")
            count = group["counts"].sum()
            caption = f"{len(group['chosen'])} 题入选 / {count:,} 题候选" if show_chosen else f"{count:,} 题候选"
            axis.text2D(0.5, 1.0, caption, transform=axis.transAxes, ha="center", va="bottom", color="#56616B")
            if not count:
                axis.set_axis_off()
                continue
            axis.scatter(*xyz.T, s=5, c=gray, alpha=min(0.65, 30 / np.sqrt(len(xyz))),
                         edgecolors="none", depthshade=False, zorder=2)
            if show_chosen:
                axis.scatter(*xyz[group["chosen"]].T, marker="D", s=32, c=orange, edgecolors=outline,
                             linewidths=0.75, depthshade=False, zorder=3)
            axis.set_proj_type("ortho")
            axis.view_init(elev=39, azim=-24)
            spans = np.ptp(xyz, axis=0)
            axis.set_box_aspect(np.where(spans > 0, spans, spans.max() or 1))
            for number, coord_axis in enumerate((axis.xaxis, axis.yaxis, axis.zaxis), start=1):
                coord_axis.set_major_locator(MaxNLocator(nbins=4, integer=True))
                coord_axis.set_label_text(f"MDS {number}", fontsize=9, color="#49535C")
                coord_axis.labelpad = 1
                coord_axis.line.set_color("#B1BBC3")
                coord_axis.pane.set_facecolor("white")
                coord_axis.pane.set_edgecolor("#D7DDE2")
            axis.tick_params(labelsize=8, pad=0, colors="#67717A")
    return fig

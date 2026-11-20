"""固定优势任务的 PCA 方差与二维、三维投影。"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from script.task_analysis.plot_fixed_center_tasks import COLORS, KINDS, LINES, NAMES, STYLE, _save


def plot_pca_variance(data_dir, figure_dir=None):
    """显示每类独立 PCA 的累计解释方差。"""
    frame = pd.read_csv(Path(data_dir) / "pca_variance.csv")
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for kind in KINDS:
            rows = frame.loc[frame.kind.eq(kind)].sort_values("component")
            ax.plot(rows.component, rows.cumulative_variance_ratio,
                    color=COLORS[kind], linestyle=LINES[kind], linewidth=2,
                    label=NAMES[kind])
        ax.axhline(.9, color="#64748b", linestyle=":", linewidth=1, label="90%")
        ax.set_xlabel("主成分数")
        ax.set_ylabel("累计解释方差")
        ax.set_xlim(1, frame.component.max())
        ax.set_ylim(0, 1.02)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout()
        return _save(fig, figure_dir, "pca_variance")


def plot_pca_2d(data_dir, figure_dir=None):
    """各类独立投影；每个唯一特征向量只画一个代表点。"""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
        for ax, kind in zip(axes, KINDS):
            with np.load(Path(data_dir) / f"{kind}.npz") as data:
                indices = data["representative_indices"]
                scores = data["scores"][indices]
                ratio = data["explained_variance_ratio"]
                ax.scatter(scores[:, 0], scores[:, 1], s=2, alpha=.35,
                           color=COLORS[kind], linewidths=0, rasterized=True)
                ax.set_title(f"{NAMES[kind]} · n={len(indices):,}", fontsize=12)
                ax.set_xlabel(f"PC1 ({ratio[0]:.1%})")
                ax.set_ylabel(f"PC2 ({ratio[1]:.1%})")
                ax.set_box_aspect(1)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        fig.tight_layout(w_pad=2.5)
        return _save(fig, figure_dir, "pca_2d")


def plot_pca_3d(data_dir, max_points=10000):
    """Notebook 内可旋转的独立三维投影；限额只影响显示点数。"""
    fig = make_subplots(rows=1, cols=3, specs=[[{"type": "scene"}] * 3],
                        subplot_titles=[NAMES[kind] for kind in KINDS],
                        horizontal_spacing=.035)
    for column, kind in enumerate(KINDS, 1):
        with np.load(Path(data_dir) / f"{kind}.npz") as data:
            indices = data["representative_indices"]
            total = len(indices)
            if max_points is not None and total > max_points:
                indices = np.sort(np.random.default_rng(0).choice(
                    indices, max_points, replace=False))
            scores = data["scores"][indices]
            ratio = data["explained_variance_ratio"]
            counts = data["feature_counts"][data["feature_id"][indices]]
            customdata = list(zip(data["task_id"][indices].tolist(),
                                  data["room_trial_id"][indices].tolist(),
                                  counts.tolist()))
            fig.add_trace(go.Scatter3d(
                x=scores[:, 0], y=scores[:, 1], z=scores[:, 2], mode="markers",
                marker={"size": 1.6, "color": COLORS[kind], "opacity": .55},
                name=NAMES[kind], showlegend=False, customdata=customdata,
                hovertemplate=("task_id=%{customdata[0]}<br>"
                               "room_trial_id=%{customdata[1]}<br>"
                               "相同特征任务数=%{customdata[2]}<br>"
                               "PC1=%{x:.2f}<br>PC2=%{y:.2f}<br>PC3=%{z:.2f}"
                               "<extra></extra>")), row=1, col=column)
            count_label = (f"显示 {len(indices):,}/{total:,}" if len(indices) < total
                           else f"n={total:,}")
            fig.layout.annotations[column - 1].text = f"{NAMES[kind]} · {count_label}"
            axis_style = {"showbackground": False, "showgrid": False,
                          "zeroline": False, "showline": True,
                          "linecolor": "#94a3b8", "nticks": 4}
            scene = {f"{axis}axis": dict(axis_style, title=f"PC{i + 1} ({ratio[i]:.1%})")
                     for i, axis in enumerate("xyz")}
            scene.update(aspectmode="data", camera={"eye": {"x": 1.5, "y": 1.5, "z": 1.2}})
            fig.update_scenes(scene, row=1, col=column)
    fig.update_layout(template="plotly_white", height=520,
                      margin={"l": 15, "r": 15, "t": 45, "b": 45},
                      font={"family": STYLE["font.family"], "size": 11},
                      paper_bgcolor="white", uirevision="fixed-center-features")
    return fig

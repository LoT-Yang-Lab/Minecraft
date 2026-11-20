"""固定优势任务的全量二维、三维 MDS 投影。"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from script.task_analysis.plot_fixed_center_tasks import COLORS, KINDS, NAMES, STYLE, _save


def plot_mds_2d(data_dir, figure_dir=None):
    """各类独立投影，保留全部任务，包括坐标重合的任务。"""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
        for ax, kind in zip(axes, KINDS):
            with np.load(Path(data_dir) / f"{kind}.npz") as data:
                coordinates = data["coordinates_2d"]
                ax.scatter(coordinates[:, 0], coordinates[:, 1], s=1.5,
                           alpha=.25, color=COLORS[kind], linewidths=0,
                           rasterized=True)
                ax.set_title(f"{NAMES[kind]} · n={len(coordinates):,}", fontsize=12)
                ax.set_xlabel("MDS1")
                ax.set_ylabel("MDS2")
                ax.set_box_aspect(1)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        fig.tight_layout(w_pad=2.5)
        return _save(fig, figure_dir, "mds_2d")


def plot_mds_3d(data_dir):
    """Notebook 内显示所有任务，不抽样、不合并重复坐标。"""
    fig = make_subplots(rows=1, cols=3, specs=[[{"type": "scene"}] * 3],
                        subplot_titles=[NAMES[kind] for kind in KINDS],
                        horizontal_spacing=.035)
    for column, kind in enumerate(KINDS, 1):
        with np.load(Path(data_dir) / f"{kind}.npz") as data:
            coordinates = data["coordinates_3d"]
            customdata = list(zip(data["task_id"].tolist(),
                                  data["room_trial_id"].tolist()))
            fig.add_trace(go.Scatter3d(
                x=coordinates[:, 0], y=coordinates[:, 1], z=coordinates[:, 2],
                mode="markers", marker={"size": 1.2, "color": COLORS[kind], "opacity": .4},
                name=NAMES[kind], showlegend=False, customdata=customdata,
                hovertemplate=("task_id=%{customdata[0]}<br>"
                               "room_trial_id=%{customdata[1]}<br>"
                               "MDS1=%{x:.2f}<br>MDS2=%{y:.2f}<br>MDS3=%{z:.2f}"
                               "<extra></extra>")), row=1, col=column)
            fig.layout.annotations[column - 1].text = f"{NAMES[kind]} · n={len(coordinates):,}"
            axis_style = {"showbackground": False, "showgrid": False,
                          "zeroline": False, "showline": True,
                          "linecolor": "#94a3b8", "nticks": 4}
            scene = {f"{axis}axis": dict(axis_style, title=f"MDS{i + 1}")
                     for i, axis in enumerate("xyz")}
            scene.update(aspectmode="data", camera={"eye": {"x": 1.8, "y": 1.8, "z": 1.5}})
            fig.update_scenes(scene, row=1, col=column)
    fig.update_layout(template="plotly_white", height=520,
                      margin={"l": 15, "r": 15, "t": 45, "b": 45},
                      font={"family": STYLE["font.family"], "size": 11},
                      paper_bgcolor="white", uirevision="fixed-center-mds")
    return fig

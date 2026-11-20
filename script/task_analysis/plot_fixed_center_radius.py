"""原始距离半径分组在既有 MDS 中的代表任务与投影包络。"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.spatial import ConvexHull

from script.task_analysis.plot_fixed_center_tasks import COLORS, KINDS, NAMES, STYLE, _save


def _envelopes(coordinates, labels):
    order = np.argsort(labels, kind="stable")
    boundaries = np.flatnonzero(np.diff(labels[order])) + 1
    envelopes = []
    for indices in np.split(order, boundaries):
        points = np.unique(coordinates[indices], axis=0)
        if len(points) == 1:
            continue
        if len(points) == 2 or np.linalg.matrix_rank(points - points[0], tol=1e-10) < 2:
            envelopes.append(points[[0, -1]])
        else:
            vertices = ConvexHull(points).vertices
            envelopes.append(points[np.r_[vertices, vertices[0]]])
    return envelopes


def plot_radius_centers(mds_dir, selection_dir, radius, figure_dir=None):
    """显示全部任务与每组实际 medoid；包络只表达成员在 MDS 中的投影范围。"""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
        for ax, kind in zip(axes, KINDS):
            with np.load(Path(mds_dir) / f"{kind}.npz") as data:
                coordinates = data["coordinates_2d"]
            with np.load(Path(selection_dir) / f"r_{radius:g}" / f"{kind}.npz") as data:
                labels = data["labels"]
                centers = coordinates[data["center_indices"]]
            ax.scatter(coordinates[:, 0], coordinates[:, 1], s=1.5, alpha=.2,
                       color=COLORS[kind], linewidths=0, rasterized=True, zorder=1)
            ax.add_collection(LineCollection(_envelopes(coordinates, labels),
                                            colors="#64748b", linewidths=.4,
                                            alpha=.5, rasterized=True, zorder=2))
            center_scale = np.sqrt(len(centers))
            ax.scatter(centers[:, 0], centers[:, 1],
                       s=np.clip(140 / center_scale, .6, 12), marker="x",
                       color="#111827", linewidths=.5,
                       alpha=np.clip(8 / center_scale, .12, .85), zorder=3)
            ax.set_title(f"{NAMES[kind]} · 中心数 {len(centers):,}", fontsize=12)
            ax.set_xlabel("MDS1")
            ax.set_ylabel("MDS2")
            ax.set_box_aspect(1)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        fig.suptitle(f"r = {radius:g}", fontsize=13, y=.99)
        handles = [Line2D([], [], marker="x", linestyle="none", color="#111827",
                          markersize=5, markeredgewidth=.7, label="中心代表任务"),
                   Line2D([], [], color="#64748b", linewidth=.7, label="组投影包络")]
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
                   bbox_to_anchor=(.5, -.005), fontsize=10)
        fig.tight_layout(w_pad=2.5, rect=(0, .06, 1, .95))
        return _save(fig, figure_dir, f"radius_{radius:g}")


def _envelopes_3d(coordinates, labels):
    """聚合所有成员凸包的边，NaN 分开不同线段；保留退化线段与共面轮廓。"""
    order = np.argsort(labels, kind="stable")
    boundaries = np.flatnonzero(np.diff(labels[order])) + 1
    envelopes = []
    for indices in np.split(order, boundaries):
        points = np.unique(coordinates[indices], axis=0)
        if len(points) == 1:
            continue
        centered = points - points.mean(axis=0)
        _, singular, directions = np.linalg.svd(centered, full_matrices=False)
        rank = np.count_nonzero(singular > max(singular[0], 1) * 1e-9)
        if rank <= 1:
            projected = centered @ directions[0]
            path = points[[np.argmin(projected), np.argmax(projected)]]
            envelopes.append(np.vstack((path, [np.nan] * 3)).astype(np.float32))
        elif rank == 2:
            vertices = ConvexHull(centered @ directions[:2].T).vertices
            path = points[np.r_[vertices, vertices[0]]]
            envelopes.append(np.vstack((path, [np.nan] * 3)).astype(np.float32))
        else:
            hull = ConvexHull(points)
            edges = []
            for face, neighbors in enumerate(hull.neighbors):
                for opposite, neighbor in enumerate(neighbors):
                    if face >= neighbor:
                        continue
                    # 共面三角片之间是面内对角线，不属于凸包的实际边。
                    if hull.equations[face, :3] @ hull.equations[neighbor, :3] > 1 - 1e-10:
                        continue
                    edges.append(np.delete(hull.simplices[face], opposite))
            segments = np.full((len(edges), 3, 3), np.nan, dtype=np.float32)
            segments[:, :2] = points[np.asarray(edges)]
            envelopes.append(segments.reshape(-1, 3))
    return np.concatenate(envelopes) if envelopes else np.empty((0, 3), dtype=np.float32)


def plot_radius_centers_3d(mds_dir, selection_dir, radii=(1., 2., 3., 4.), initial_radius=4.):
    """全量任务的可旋转三维投影，滑条切换原始距离半径下的中心与成员包络。"""
    radii = tuple(radii)
    fig = make_subplots(rows=1, cols=3, specs=[[{"type": "scene"}] * 3],
                        subplot_titles=[NAMES[kind] for kind in KINDS],
                        horizontal_spacing=.035)
    tasks = {}
    for column, kind in enumerate(KINDS, 1):
        with np.load(Path(mds_dir) / f"{kind}.npz") as data:
            coordinates = data["coordinates_3d"]
            tasks[kind] = (coordinates, data["task_id"])
            customdata = list(zip(data["task_id"].tolist(), data["room_trial_id"].tolist()))
        display_coordinates = coordinates.astype(np.float32)
        fig.add_trace(go.Scatter3d(
            x=display_coordinates[:, 0], y=display_coordinates[:, 1],
            z=display_coordinates[:, 2], mode="markers", name=NAMES[kind],
            marker={"size": 1, "color": COLORS[kind], "opacity": .25},
            customdata=customdata, showlegend=False,
            hovertemplate=("task_id=%{customdata[0]}<br>room_trial_id=%{customdata[1]}"
                           "<br>MDS1=%{x:.2f}<br>MDS2=%{y:.2f}<br>MDS3=%{z:.2f}<extra></extra>"),
            meta={"kind": kind, "role": "tasks"}), row=1, col=column)
        axis_style = {"showbackground": False, "showgrid": False, "zeroline": False,
                      "showline": True, "linecolor": "#94a3b8", "nticks": 4}
        scene = {}
        for axis, number in zip("xyz", range(3)):
            low, high = coordinates[:, number].min(), coordinates[:, number].max()
            padding = .05 * (high - low)
            scene[f"{axis}axis"] = dict(axis_style, title=f"MDS{number + 1}",
                                       range=[low - padding, high + padding], autorange=False)
        scene.update(aspectmode="data", camera={"eye": {"x": 1.8, "y": 1.8, "z": 1.5}},
                     uirevision=f"fixed-center-radius-{kind}")
        fig.update_scenes(scene, row=1, col=column)

    trace_indices = {}
    annotations = {}
    for radius in radii:
        trace_indices[radius] = []
        annotations[radius] = []
        for column, kind in enumerate(KINDS, 1):
            coordinates, task_ids = tasks[kind]
            with np.load(Path(selection_dir) / f"r_{radius:g}" / f"{kind}.npz") as data:
                labels = data["labels"]
                center_indices = data["center_indices"]
                center_labels = labels[center_indices]
                sizes = data["cluster_sizes"][center_labels]
                actual_radii = data["cluster_radius"][center_labels]
            envelope = _envelopes_3d(coordinates, labels)
            trace_indices[radius].append(len(fig.data))
            fig.add_trace(go.Scatter3d(
                x=envelope[:, 0], y=envelope[:, 1], z=envelope[:, 2], mode="lines",
                line={"color": "#94a3b8", "width": 1}, opacity=.2, connectgaps=False,
                name="组投影包络", legendgroup=f"envelope-r{radius:g}",
                showlegend=column == 1, visible=radius == initial_radius, hoverinfo="skip",
                meta={"kind": kind, "role": "envelope", "radius": radius}),
                row=1, col=column)
            centers = coordinates[center_indices].astype(np.float32)
            count = len(centers)
            customdata = list(zip(task_ids[center_indices].tolist(), center_labels.tolist(),
                                  sizes.tolist(), actual_radii.tolist()))
            trace_indices[radius].append(len(fig.data))
            fig.add_trace(go.Scatter3d(
                x=centers[:, 0], y=centers[:, 1], z=centers[:, 2], mode="markers",
                marker={"size": np.clip(12 / count ** .25, .7, 3.2), "symbol": "x",
                        "color": "#111827", "opacity": np.clip(8 / np.sqrt(count), .06, .85)},
                name="中心代表任务", legendgroup=f"centers-r{radius:g}",
                showlegend=column == 1, visible=radius == initial_radius,
                customdata=customdata,
                hovertemplate=("task_id=%{customdata[0]}<br>组号=%{customdata[1]}<br>"
                               "组大小=%{customdata[2]}<br>实际原距离半径=%{customdata[3]:.3f}"
                               "<extra></extra>"),
                meta={"kind": kind, "role": "centers", "radius": radius}),
                row=1, col=column)
            annotation = fig.layout.annotations[column - 1].to_plotly_json()
            annotation["text"] = f"{NAMES[kind]} · r={radius:g} · 中心数 {count:,}"
            annotations[radius].append(annotation)
    steps = [{"label": f"{radius:g}", "method": "update",
              "args": [{"visible": [index < 3 or index in trace_indices[radius]
                                     for index in range(len(fig.data))]},
                       {"annotations": annotations[radius]}]} for radius in radii]
    fig.update_layout(
        template="plotly_white", height=620, annotations=annotations[initial_radius],
        margin={"l": 15, "r": 15, "t": 45, "b": 130},
        font={"family": STYLE["font.family"], "size": 11}, paper_bgcolor="white",
        uirevision="fixed-center-radius", legend={"orientation": "h", "x": .5,
            "xanchor": "center", "y": -.04, "groupclick": "togglegroup"},
        sliders=[{"active": radii.index(initial_radius), "currentvalue": {"prefix": "r = "},
                  "steps": steps, "x": .1, "len": .8, "y": -.17, "pad": {"t": 10}}])
    return fig

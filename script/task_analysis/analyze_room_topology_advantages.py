"""分析10：固定中央起点，以无权房间和岔路拓扑计算三类事件结构优势。"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.task.optimal import EVENTS, EVENT_SEQUENCES, SEQUENCE_INDICES, SEQUENCE_TYPES, TYPE_MASKS
from cognitivemap.task.layouts import enumerate_layouts, enumerate_trials
from script.task_analysis.plot_fixed_center_tasks import KINDS, STYLE, _save, plot_advantage_distribution

SOURCE_MAP = ROOT / "data/maps/rooms_center_001/grid_layout.json"
OUTPUT_DIR = ROOT / "data/room_topology_task_advantages"
FIGURE_DIR = ROOT / "figures/room_topology_task_advantages"
MASKS = tuple(TYPE_MASKS[kind] for kind in ("package", "batch", "free"))


def topology_distances(layout):
    """保留全部房间、岔路和连接，每条无向边权重为1；不读取格子几何。"""
    nodes = list(layout["rooms"]) + list(layout["junctions"])
    indices = {node: i for i, node in enumerate(nodes)}
    distances = np.full((len(nodes), len(nodes)), len(nodes), dtype=np.int16)
    np.fill_diagonal(distances, 0)
    for corridor in layout["corridors"]:
        left, right = (indices[node] for node in corridor["nodes"])
        distances[left, right] = distances[right, left] = 1
    for index in range(len(nodes)):
        distances = np.minimum(distances, distances[:, index, None] + distances[None, index, :])
    return nodes, distances


def build_analysis(output_dir=OUTPUT_DIR, layout_path=SOURCE_MAP):
    """穷举10,080个具体房间布局，保存90条序列的拓扑成本和全部分类结果。"""
    output_dir, layout_path = Path(output_dir), Path(layout_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    nodes, distances = topology_distances(layout)
    rooms = list(layout["rooms"])
    room_indices = np.array([nodes.index(room) for room in rooms])
    player = nodes.index(layout["player_room"])
    occupancies = enumerate_layouts()
    trials = pd.DataFrame(enumerate_trials(occupancies)).rename(columns={"trial_id": "room_trial_id"})
    positions = trials[list(EVENTS)].to_numpy(dtype=np.int16)
    routes = room_indices[positions[:, SEQUENCE_INDICES]]
    steps = (distances[player, routes[:, :, 0]]
             + distances[routes[:, :, :-1], routes[:, :, 1:]].sum(axis=2)).astype(np.int16)
    costs = np.column_stack([steps[:, mask].min(axis=1) for mask in MASKS])
    best_ids = np.column_stack([np.flatnonzero(mask)[steps[:, mask].argmin(axis=1)] + 1
                                for mask in MASKS]).astype(np.int16)
    optimal_counts = np.column_stack([(steps[:, mask] == costs[:, i, None]).sum(axis=1)
                                      for i, mask in enumerate(MASKS)]).astype(np.int16)
    ordered = np.sort(costs, axis=1)
    advantages = ordered[:, 1] - ordered[:, 0]
    winners = costs.argmin(axis=1)
    tied = advantages == 0
    trials["class"] = np.where(tied, "tie", np.array(KINDS)[winners])
    trials["advantage"] = advantages
    for index, kind in enumerate(KINDS):
        trials[f"J_{kind}"] = costs[:, index]
        trials[f"best_{kind}_sequence_id"] = best_ids[:, index]
        trials[f"optimal_{kind}_sequence_count"] = optimal_counts[:, index]
    trials.to_csv(output_dir / "room_trials.csv", index=False)
    np.save(output_dir / "sequence_steps.npy", steps)
    np.save(output_dir / "distances.npy", distances)
    np.save(output_dir / "room_distances.npy", distances[np.ix_(room_indices, room_indices)])
    shutil.copyfile(layout_path, output_dir / "layout.json")
    pd.DataFrame({"node_index": range(len(nodes)), "node": nodes,
                  "kind": ["room" if node in rooms else "junction" for node in nodes]}).to_csv(
                      output_dir / "nodes.csv", index=False)
    pd.DataFrame([{"source": corridor["nodes"][0], "target": corridor["nodes"][1], "weight": 1}
                  for corridor in layout["corridors"]]).to_csv(output_dir / "edges.csv", index=False)
    sequence_types = ["mixed" if kind == "free" else kind for kind in SEQUENCE_TYPES]
    pd.DataFrame({"sequence_id": np.arange(1, len(EVENT_SEQUENCES) + 1),
                  "event_order": [" ".join(sequence) for sequence in EVENT_SEQUENCES],
                  "kind": sequence_types}).to_csv(output_dir / "sequences.csv", index=False)
    distribution, reports = [], []
    bins = np.arange(int(advantages.max()) + 1)
    for index, kind in enumerate(KINDS):
        selected = (winners == index) & ~tied
        delta = advantages[selected]
        np.savez_compressed(output_dir / f"{kind}.npz",
                            room_trial_id=trials.loc[selected, "room_trial_id"].to_numpy(),
                            layout_id=trials.loc[selected, "layout_id"].to_numpy(),
                            pairing_id=trials.loc[selected, "pairing_id"].to_numpy(),
                            positions=positions[selected], costs=costs[selected], advantage=delta,
                            best_sequence_ids=best_ids[selected], optimal_sequence_counts=optimal_counts[selected])
        histogram = np.bincount(delta, minlength=len(bins))
        distribution.extend({"kind": kind, "advantage": int(value), "count": int(count),
                             "proportion": float(count / len(delta)) if len(delta) else 0.}
                            for value, count in zip(bins, histogram))
        reports.append({"kind": kind, "count": len(delta), "share_of_all": len(delta) / len(trials),
                        "share_of_retained": len(delta) / int((~tied).sum()),
                        "mean_advantage": float(delta.mean()) if len(delta) else None,
                        "median_advantage": float(np.median(delta)) if len(delta) else None,
                        "min": int(delta.min()) if len(delta) else None,
                        "max": int(delta.max()) if len(delta) else None})
    pd.DataFrame(distribution).to_csv(output_dir / "distribution.csv", index=False)
    pd.DataFrame(reports).to_csv(output_dir / "class_summary.csv", index=False)
    tied_types = ["+".join(kind for kind, value in zip(KINDS, row) if value == row.min())
                  for row in costs[tied]]
    tie_report = pd.Series(tied_types, name="optimal_classes").value_counts().rename_axis(
        "optimal_classes").reset_index(name="count")
    tie_report.to_csv(output_dir / "tie_summary.csv", index=False)
    sources = [layout_path, Path(__file__), ROOT / "src/cognitivemap/task/layouts.py",
               ROOT / "src/cognitivemap/task/optimal.py"]
    summary = {
        "layout_count": len(occupancies), "concrete_layout_count": len(trials),
        "room_count": len(rooms), "junction_count": len(layout["junctions"]),
        "node_count": len(nodes), "edge_count": len(layout["corridors"]),
        "nodes": nodes, "room_order": rooms, "player_room": layout["player_room"],
        "player_node_index": player, "topology_diameter": int(distances.max()),
        "retained_tasks": int((~tied).sum()), "tied_tasks": int(tied.sum()),
        "class_counts": {row["kind"]: row["count"] for row in reports},
        "sequence_counts": {kind: int(mask.sum()) for kind, mask in zip(KINDS, MASKS)},
        "distance_rule": "保留10个房间和4个岔路节点；19条无向连接各记1步；每段取图最短跳数。",
        "layout_rule": "外围九房间最多各放一个目标，1680个占位布局各枚举6种AB配对；L10固定player。",
        "cost_rule": "从L10至首目标及其后五段目标间的拓扑最短距离之和；不要求返回起点。"
                     "途经目标房间不自动完成事件。无格子成本、认知成本、SR或奖励；省略相同的六次交互。",
        "class_rule": "Package、Batch、Mixed分别使用6、36、48条互斥合法事件顺序。"
                      "最短类别唯一才保留；类内可多条并列最优；跨类别并列单列tie。",
        "advantage_rule": "次优类别的最短成本减最优类别的最短成本；不是90条序列中前两条之差。",
        "pool_positions_rule": "positions依次为A1 A2 A3 B1 B2 B3所在房间的零基索引；不是格子索引。",
        "sequence_steps_rule": "行顺序对应room_trials.csv，列顺序对应sequences.csv；sequence_id从1开始。",
        "distribution_rule": "按每类保留布局数归一化；原始离散频数与平滑密度分开保存。",
        "class_summary": reports,
        "source_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    return summary


def plot_topology(data_dir=OUTPUT_DIR, figure_dir=None):
    """节点沿用原地图方位以便识别，线段的画面长度不参与拓扑距离。"""
    layout = json.loads((Path(data_dir) / "layout.json").read_text(encoding="utf-8"))
    positions = {node: (col, -row) for node, (row, col) in
                 {**layout["rooms"], **layout["junctions"]}.items()}
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.5, 6.2))
        for corridor in layout["corridors"]:
            left, right = (positions[node] for node in corridor["nodes"])
            ax.plot([left[0], right[0]], [left[1], right[1]], color="#94a3b8", linewidth=1.3, zorder=1)
        for node, (x, y) in positions.items():
            player = node == layout["player_room"]
            junction = node in layout["junctions"]
            ax.scatter(x, y, s=160 if junction else 800,
                       marker="s" if junction else "o",
                       color="#111827" if player else ("#eac45b" if junction else "#edf1f6"),
                       edgecolors="#64748b", linewidths=.8, zorder=2)
            ax.text(x, y - .95 if junction else y, node, ha="center",
                    va="top" if junction else "center", fontsize=9,
                    color="white" if player else "#1e293b", zorder=3)
        ax.set_aspect("equal")
        ax.margins(.08)
        ax.axis("off")
        fig.tight_layout()
        return _save(fig, figure_dir, "room_topology")


def plot_distribution(data_dir=OUTPUT_DIR, figure_dir=None, bandwidth=.4):
    """沿用分析9密度算法和配色，带宽单位改为拓扑步。"""
    fig = plot_advantage_distribution(data_dir, bandwidth=bandwidth)
    fig.axes[0].set_xlabel("优势 Δ（拓扑步）")
    return _save(fig, figure_dir, "advantage_distribution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-path", type=Path, default=SOURCE_MAP)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--figure-dir", type=Path, default=FIGURE_DIR)
    parser.add_argument("--bandwidth", type=float, default=.4)
    args = parser.parse_args()
    summary = build_analysis(args.output_dir, args.layout_path)
    for fig in (plot_topology(args.output_dir, args.figure_dir),
                plot_distribution(args.output_dir, args.figure_dir, args.bandwidth)):
        plt.close(fig)
    print(f"具体布局{summary['concrete_layout_count']:,}，保留{summary['retained_tasks']:,}，"
          f"并列剔除{summary['tied_tasks']:,}；{summary['class_counts']}")


if __name__ == "__main__":
    main()

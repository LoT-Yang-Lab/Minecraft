"""按固定格子地图的房间中心距离，分类外围九房间的具体布局。"""

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from cognitivemap.task.grid import build_grid, measure_grid
from cognitivemap.task.optimal import CLASSES, EVENTS, EVENT_SEQUENCES, SEQUENCE_TYPES, classify_task


def enumerate_layouts():
    """在外围九房间枚举 1680 个 A、B、空房间占位布局，编号从一开始。"""
    layouts = []
    rooms = tuple(range(9))
    for a_rooms in combinations(rooms, 3):
        remaining = tuple(room for room in rooms if room not in a_rooms)
        for b_rooms in combinations(remaining, 3):
            layouts.append(
                {
                    "layout_id": len(layouts) + 1,
                    "a_rooms": a_rooms,
                    "b_rooms": b_rooms,
                    "empty_rooms": tuple(room for room in remaining if room not in b_rooms),
                }
            )
    return layouts


def enumerate_trials(layouts=None):
    """每个占位布局按排序后的 A 和六种 B 配对生成具体布局。"""
    if layouts is None:
        layouts = enumerate_layouts()
    trial_id = 0
    for layout in layouts:
        for pairing_id, b_rooms in enumerate(permutations(layout["b_rooms"]), 1):
            targets = dict(zip(EVENTS, (*layout["a_rooms"], *b_rooms)))
            trial_id += 1
            yield {
                "layout_id": layout["layout_id"],
                "pairing_id": pairing_id,
                "trial_id": trial_id,
                "player": 9,
                **targets,
            }


def room_name(room):
    """将内部零起点房间编号写成地图中的房间名称。"""
    return f"L{room + 1}"


def layout_row(layout):
    """把布局转成便于检查的 CSV 记录。"""
    return {
        "layout_id": layout["layout_id"],
        **{name: " ".join(map(room_name, layout[name])) for name in ("a_rooms", "b_rooms", "empty_rooms")},
    }


def write_csv(path, fields, rows):
    """按固定列顺序写入 UTF-8 CSV。"""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def generate_datasets(layout_path, output_dir):
    """依据格子地图生成具体布局的中心标签、全部最优顺序与分类汇总。"""
    layout_path, output_dir = Path(layout_path), Path(output_dir)
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    metrics = measure_grid(layout, build_grid(layout))
    room_order = metrics["room_order"]
    if room_order != [room_name(i) for i in range(10)]:
        raise ValueError("分类布局必须按 L1 至 L10 提供十个房间，player 固定 L10")
    distances = np.asarray(metrics["center_distances"], dtype=int)
    if distances.shape != (10, 10) or np.any(distances < 0):
        raise ValueError("十个房间中心必须全部连通，才能比较完整任务的格子距离")
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(layout_path, output_dir / "grid_layout.json")
    layouts = enumerate_layouts()
    layout_fields = ["layout_id", "a_rooms", "b_rooms", "empty_rooms"]
    write_csv(output_dir / "layouts.csv", layout_fields, map(layout_row, layouts))
    write_csv(
        output_dir / "sequences.csv",
        ["sequence_id", "event_order", "type"],
        (
            {"sequence_id": index, "event_order": " ".join(sequence), "type": kind}
            for index, (sequence, kind) in enumerate(zip(EVENT_SEQUENCES, SEQUENCE_TYPES), 1)
        ),
    )

    trial_fields = [
        "layout_id",
        "pairing_id",
        "trial_id",
        "player",
        *EVENTS,
        "min_moves",
        "total_steps",
        "min_package",
        "min_batch",
        "min_free",
        "optimal_count",
        "optimal_types",
        "class",
    ]
    rows = []
    optimal_rows = []
    layout_counts = {layout["layout_id"]: Counter() for layout in layouts}
    mixed_types = Counter()
    for trial in enumerate_trials(layouts):
        result = classify_task(distances, trial["player"], trial)
        optimal_ids = result.pop("optimal_sequence_ids")
        optimal_types = "+".join(result["optimal_types"])
        result["optimal_types"] = optimal_types
        row = {**trial, **result}
        row.update({name: room_name(trial[name]) for name in ("player", *EVENTS)})
        rows.append(row)
        optimal_rows.extend({"trial_id": trial["trial_id"], "sequence_id": sequence_id} for sequence_id in optimal_ids)
        layout_counts[trial["layout_id"]][result["class"]] += 1
        if result["class"] == "mixed":
            mixed_types[optimal_types] += 1

    write_csv(output_dir / "trials.csv", trial_fields, rows)
    class_counts = Counter(row["class"] for row in rows)
    for name in (*CLASSES, "mixed"):
        write_csv(output_dir / f"{name}.csv", trial_fields, (row for row in rows if row["class"] == name))
    write_csv(output_dir / "optimal_sequences.csv", ["trial_id", "sequence_id"], optimal_rows)

    layout_summaries = []
    for layout in layouts:
        counts = layout_counts[layout["layout_id"]]
        uniform_class = next((name for name in CLASSES if counts[name] == 6), "")
        layout_summaries.append(
            {
                **layout_row(layout),
                "trial_count": sum(counts.values()),
                **{f"{name}_count": counts[name] for name in (*CLASSES, "mixed")},
                "uniform_class": uniform_class,
            }
        )
    write_csv(
        output_dir / "layout_summary.csv",
        [*layout_fields, "trial_count", "package_count", "batch_count", "free_count", "mixed_count", "uniform_class"],
        layout_summaries,
    )

    summary = {
        "layout_path": str(layout_path.resolve()),
        "layout_sha256": hashlib.sha256(layout_path.read_bytes()).hexdigest(),
        "generator": "script/classify_room_tasks.py",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "room_count": metrics["graph"]["room_count"],
        "graph": metrics["graph"],
        "graph_rule": "10 个房间与 4 个黄色路口组成 14 个图节点；19 条边表示可见走廊段，不等同于房间数或旧无权房间边",
        "room_order": room_order,
        "center_distances": distances.tolist(),
        "player_room": "L10",
        "target_rooms": [room_name(room) for room in range(9)],
        "layout_count": len(layouts),
        "pairings_per_layout": 6,
        "starts_per_pairing": 1,
        "trials_per_layout": 6,
        "trial_count": len(rows),
        "sequence_count": len(EVENT_SEQUENCES),
        "sequence_type_counts": {name: SEQUENCE_TYPES.count(name) for name in CLASSES},
        "class_counts": {name: class_counts[name] for name in (*CLASSES, "mixed")},
        "mixed_type_counts": dict(sorted(mixed_types.items())),
        "uniform_layout_counts": {
            name: sum(row["uniform_class"] == name for row in layout_summaries) for name in CLASSES
        },
        "optimal_sequence_records": len(optimal_rows),
        "interaction_steps": len(EVENTS),
        "cognitive_cost_included": False,
        "classification_unit": "固定 A/B 身份配对的具体布局，按 player 与目标均位于各自房间中心计算类别",
        "classification_rule": "全部最优顺序类型相同才归入纯类；跨类型并列归入 mixed",
        "layout_rule": "外围 L1 至 L9 中三个 A、三个 B、三个空房间；每房间最多一个目标，不施加小三角约束",
        "player_rule": "player 固定为 L10 中心；L10 不放目标",
        "identity_rule": "A 按房间编号升序命名；B 的六种排列定义 pairing_id",
        "distance_unit": "四邻接格子步数",
        "distance_rule": "从 L10 中心到首目标中心及五段目标中心间的真实最短格子距离之和，不要求返回起点",
        "target_position_rule": "目标固定在房间中心；房间中心标签不能直接用作房内随机目标位置的具体任务标签",
        "total_steps_rule": "min_moves 加六次交互；交互常数不影响分类",
        "uniform_class_rule": "六种配对条件全部为同一纯类时填写该类，否则留空",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_readme(output_dir, summary)
    return summary


def write_readme(output_dir, summary):
    """保存分类定义、文件关系和本次枚举数量。"""
    counts = summary["class_counts"]
    text = f"""# 房间路线结构分类数据集

生成入口：`python script/classify_room_tasks.py`。默认读取
`data/maps/rooms_center_001/grid_layout.json`，输出到布局同目录的 `room_structure_datasets/`。
可用 `--layout-path` 和 `--output-dir` 指定格子布局与输出目录；目标始终只放外围 L1 至 L9 的中心，player 固定 L10 中心。

## 枚举单位

固定地图含 {summary['room_count']} 个 3×3 房间与 {summary['graph']['junction_count']} 个黄色路口；
可见走廊图共 {summary['graph']['node_count']} 个节点、{summary['graph']['edge_count']} 条走廊段。
房间中心距离矩阵只包含 L1 至 L10 的十个中心，黄色路口参与寻路，不作为目标房间。
外围三个小三角为 L1/L2/L3、L4/L5/L6、L7/L8/L9。
外围 L1 至 L9 的三个 A 房间、三个 B 房间、三个空房间共 C(9,3)×C(6,3)={summary['layout_count']} 个无身份占位布局，
每房间最多放一个目标，不施加每个小三角必须放置 A/B 的约束。L10 不放目标，player 始终位于 L10。
每个占位布局按房间编号升序指定 A1、A2、A3；B 的六种排列指定 B1、B2、B3 的配对。
因此每个占位布局有 6 种身份配对，共 {summary['trial_count']} 个具体布局。
`layout_id` 标识占位布局，`pairing_id` 在每个占位布局内从 1 到 6，`trial_id` 是全局唯一的具体布局编号。
CSV 中目标位置使用 L1 至 L9，player 使用 L10；`empty_rooms` 只列外围三个空房间，不包含中心房。

## 分类和成本

枚举每个 Ai 先于对应 Bi 的全部 90 个合法六事件顺序，互斥分为：

| 类型 | 定义 | 顺序数量 | 纯类具体布局数量 |
|---|---|---:|---:|
| package | 三个相邻 AiBi 配对块，块顺序任意 | 6 | {counts['package']} |
| batch | 前三个全 A、后三个全 B | 36 | {counts['batch']} |
| free | 其余合法顺序 | 48 | {counts['free']} |
| mixed | 全部最优顺序跨越两种或三种类型 | — | {counts['mixed']} |

先展开唯一格子布局，再以四邻接 BFS 求全部房间中心的最短格子距离。
每个顺序的移动数为 L10 中心到首目标中心、再到后续五个目标中心的最短格子步数之和，不要求返回起点。
`min_moves` 是全局最少移动数；`total_steps=min_moves+6` 包含六次交互。
`min_package`、`min_batch`、`min_free` 是对应顺序集合内的最少移动数，均不含交互。
认知成本不参与分类。保留全部最优顺序，仅当全部最优顺序类型相同才归入纯类，绝不随机挑选代表路线。

分类描述物理最短路线的事件结构，不保证当前 SR 贪心 schema 的实际表现。
Free agent 可以执行 package 或 batch 形状的顺序；纯 free 表示最短路线无法用完整 package 或完整 batch 结构表达。
这些标签按房间中心目标计算；具体布局中目标在房内随机格子上形成具体任务后，必须按实际格子位置重新比较全部合法顺序，不能直接沿用房间中心标签。

## 文件

| 文件 | 内容 |
|---|---|
| grid_layout.json | 本次使用的唯一格子布局快照 |
| layouts.csv | {summary['layout_count']} 个占位布局 |
| trials.csv | {summary['trial_count']} 个具体布局及全部中心分类指标 |
| package.csv / batch.csv / free.csv / mixed.csv | 按具体布局的中心类别拆分，列与 trials.csv 相同 |
| sequences.csv | 90 个合法顺序及类型，sequence_id 从 1 开始 |
| optimal_sequences.csv | 每个 trial_id 的全部最优 sequence_id，共 {summary['optimal_sequence_records']} 行 |
| layout_summary.csv | 每个占位布局的 6 个具体布局的类别计数与 uniform_class |
| summary.json | 数量、10×10 中心格子距离、14 节点/19 走廊段、来源和脚本校验值 |

`trials.csv.optimal_count` 与 `optimal_sequences.csv` 中对应 trial_id 的行数相等。
`optimal_types` 按 package、batch、free 顺序用 `+` 连接。
`layout_summary.csv.uniform_class` 只在六种配对条件全部属于同一纯类时填写，否则留空；
因此占位布局的类别汇总与具体布局的中心类别可以分别检查：1680 个占位布局展开为 10080 个具体布局，房内随机位置生成的实例才称为具体任务。
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="固定从 L10 中心出发，按全部最短事件顺序分类具体布局")
    parser.add_argument(
        "--layout-path", type=Path, default=Path(__file__).resolve().parents[1] / "data/maps/rooms_center_001/grid_layout.json"
    )
    parser.add_argument("--output-dir", type=Path, help="默认保存到布局同目录的 room_structure_datasets")
    args = parser.parse_args()
    output_dir = args.output_dir or args.layout_path.parent / "room_structure_datasets"
    summary = generate_datasets(args.layout_path, output_dir)
    print(f"已分类 {summary['layout_count']} 个占位布局、{summary['trial_count']} 个具体布局")
    for name, count in summary["class_counts"].items():
        print(f"  {name}: {count}")
    print(f"结果目录：{output_dir.resolve()}")


if __name__ == "__main__":
    main()

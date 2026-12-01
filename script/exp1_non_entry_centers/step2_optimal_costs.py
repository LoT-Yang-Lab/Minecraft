"""按实际格子距离计算三种取送规则下的精确最小成本，并生成离线交互图。"""

import csv
import json
import sys
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import shortest_path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from script.exp1_non_entry_centers.step1_count_tasks import GROUP_NAMES, OUTPUT_DIR, ROOM_FIELDS
from script.exp1_non_entry_centers.worlds import CELL_FIELDS, load_map


NAMES = ("Package", "Batch", "Mixed")
STEP_COST = 0.1
FIGURE = ROOT / "figures/exp1_non_entry_centers/optimal_costs.html"


def grouped_orders():
    """事件编号 0–2 为取件，3–5 为各自的交付。整对编号在一次枚举中固定。"""
    groups = [[], [], []]
    for order in permutations(range(6)):
        if any(order.index(i) > order.index(i + 3) for i in range(3)):
            continue
        pattern = "".join("C" if event < 3 else "D" for event in order)
        label = {"CDCDCD": 0, "CCCDDD": 1}.get(pattern, 2)
        groups[label].append(order)
    assert [len(group) for group in groups] == [6, 36, 48]
    return groups


def cell_distances(room_map):
    """计算实际可走格子间的最短移动步数，每次跨门也算一步。"""
    size = len(room_map.cells)
    adjacency = np.zeros((size, size), dtype=bool)
    for cell in range(size):
        for action in room_map.actions(cell):
            adjacency[cell, room_map.move(cell, action)] = True
    paths = shortest_path(adjacency, directed=True, unweighted=True)
    if not np.isfinite(paths).all():
        raise ValueError("地图存在不可达格子，请检查配对门")
    return paths.astype(np.int32)


def sequence_costs(cells, start, distances, orders):
    """逐条记录给定取送序列的动作数、负载步数和顺序。"""
    routes = []
    for order in orders:
        position, load = start, 0
        actions, load_steps = 0, 0
        for event in order:
            target = cells[event]
            # 到下一取送点前，背包不变。格子最短路加上取/送本身的一步，
            # 全部按到达前的负载计费；最后一次投放后立即结束。
            leg_actions = int(distances[position, target]) + 1
            actions += leg_actions
            load_steps += load * leg_actions
            load += 1 if event < 3 else -1
            position = target
        sequence = "".join("ABCabc"[event] for event in order)
        routes.append((actions, load_steps, sequence))
    return routes


def minimum_cost_options(routes):
    # 按动作数升序，再按负载步数升序。在已有路径的两项成本均不高于
    # 当前路径时，任何非负 λ 下都可以用已有路径代表当前路径。
    options = []
    best_load = float("inf")
    for actions, load_steps, sequence in sorted(routes):
        if load_steps < best_load:
            options.append((actions, load_steps, sequence))
            best_load = load_steps
    return options


def layout_representatives(rows):
    """保留取→送方向，将三对货物同时换名的六种具体摆放合为一个配对布局。"""
    by_layout = defaultdict(list)
    for row in rows:
        by_layout[int(row["delivery_pair_layout_id"])].append(row)

    seen_relations = set()
    for layout_id, members in sorted(by_layout.items()):
        members.sort(key=lambda row: tuple(row[field] for field in ROOM_FIELDS))
        # 格子中心唯一确定房间。用实际格子核对全部成员的取→送配对。
        orders = {tuple(int(row[field]) for field in CELL_FIELDS) for row in members}
        relations = {tuple(sorted(zip(order[:3], order[3:]))) for order in orders}
        if len(members) != 6 or len(orders) != 6 or len(relations) != 1:
            raise ValueError(f"取送配对布局 {layout_id} 的成员应恰好对应六种换号")
        relation = relations.pop()
        if relation in seen_relations:
            raise ValueError(f"取送配对布局 {layout_id} 的配送关系已有其他编号")
        seen_relations.add(relation)
        placements = [[row[field] for field in ROOM_FIELDS] for row in members]
        yield members[0], placements


def build_data(task_table, *, by_pair_layout=False, keep_all_sequences=False):
    room_map = load_map()
    distances = cell_distances(room_map)
    start = room_map.cell_ids[tuple(room_map.layout["rooms"]["L0"])]
    orders = grouped_orders()
    tasks = []
    with task_table.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        if by_pair_layout:
            entries = layout_representatives(rows)
        else:
            entries = ((row, None) for row in rows)
        for row, placements in entries:
            cells = [int(row[field]) for field in CELL_FIELDS]
            modes = [sequence_costs(cells, start, distances, group) for group in orders]
            if not keep_all_sequences:
                modes = [minimum_cost_options(routes) for routes in modes]
            record = {
                "delivery_pair_layout_id": int(row["delivery_pair_layout_id"]),
                "g": row["structure_group"],
                "rooms": [row[field] for field in ROOM_FIELDS],
                "modes": modes,
            }
            if placements is not None:
                record["placements"] = placements
            tasks.append(record)
    if not tasks:
        raise ValueError(f"任务表为空：{task_table}")
    return {"grain": "delivery_pair_layout" if by_pair_layout else "task",
            "stepCost": STEP_COST, "groups": GROUP_NAMES.copy(), "tasks": tasks}


def write_cost_report(task_table: Path, figure: Path, placement: str, *, by_pair_layout=False):
    data = build_data(task_table, by_pair_layout=by_pair_layout)
    save_cost_figure(data, figure, placement)


def save_cost_figure(data, figure: Path, placement: str):
    """将给定布局及其精确成本函数写入同一份双图模板。"""
    data["placement"] = placement
    template = Path(__file__).with_name("cost_scatter.html").read_text(encoding="utf-8")
    html = template.replace("__COST_DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    figure.parent.mkdir(parents=True, exist_ok=True)
    figure.write_text(html, encoding="utf-8")
    print(f"{len(data['tasks']):,} 个 {data['grain']} 布局的最优成本散点图：{figure}")


def write_point_members(task_table, output):
    """在 λ=0.20 逐散点列出所有配对布局及其六种具体摆放。"""
    data = build_data(task_table, by_pair_layout=True)
    points = defaultdict(list)
    for layout in data["tasks"]:
        # 与散点图滑块相同，以整数计算与比较成本，再换算为两位小数。
        vp, vb, vm = [min(100 * steps + 20 * load for steps, load, _ in paths)
                      for paths in layout["modes"]]
        points[vp, vb].append((layout, vm))

    fields = ("vp", "vb", "point_layout_count", "point_task_count", "structure_group",
              "delivery_pair_layout_id", "delivery_pairs", "vm", "placements")
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for (vp, vb), members in sorted(points.items()):
            task_count = sum(len(layout["placements"]) for layout, _ in members)
            for layout, vm in sorted(members, key=lambda item: (item[0]["g"], item[0]["delivery_pair_layout_id"])):
                rooms = layout["rooms"]
                pairs = sorted(zip(rooms[:3], rooms[3:]))
                writer.writerow((
                    f"{vp * STEP_COST / 100:.2f}", f"{vb * STEP_COST / 100:.2f}",
                    len(members), task_count, layout["g"], layout["delivery_pair_layout_id"],
                    json.dumps(pairs, separators=(",", ":")), f"{vm * STEP_COST / 100:.2f}",
                    json.dumps(layout["placements"], separators=(",", ":")),
                ))


if __name__ == "__main__":
    table = OUTPUT_DIR / "tasks.csv"
    write_cost_report(table, FIGURE, "入口房间留空")
    write_point_members(table, OUTPUT_DIR / "lambda_0p20_point_members.csv")

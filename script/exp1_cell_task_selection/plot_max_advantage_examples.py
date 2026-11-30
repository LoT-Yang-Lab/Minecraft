"""从零负载候选库各取一道优势最大的题，对照任务的全局最短路和实际轨迹。"""

import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.environment import Action, DeliveryEnv
from cognitivemap.environment.visualization import plot_delivery_routes
from script.exp1_task_selection.experiment_map import MAP_PATH, load_map
from script.exp1_task_selection.step3_execute_agents import CONDITIONS
from script.organization_experiment.common import pattern
from script.task_screening.step1_generate_tasks import cell_distances, grouped_orders
from script.world_executions.conditions import make_agents
from script.world_executions.recording import record_trial
from script.world_executions.worlds import CELL_FIELDS, World, make_problem

DATA_DIR = ROOT / "data/exp1_cell_task_selection/samples_500"
FIGURE_DIR = ROOT / "figures/exp1_cell_task_selection/samples_500/item_cost_0/max_advantage_examples"


def maximum_example(path, target):
    """按比最近对手少用的动作数求全库最大值；并列时固定取最小 level0。"""
    others = [name.lower() + "_steps" for name in CONDITIONS if name != target]
    example = None
    maximum = -1
    count = 0
    for block in pd.read_csv(path, chunksize=100_000):
        if not block["item_cost"].eq(0).all():
            raise ValueError("步数与收益的换算要求负载成本为零")
        gains = block[others].min(axis=1) - block[target.lower() + "_steps"]
        peak = int(gains.max())
        if peak < maximum:
            continue
        tied = block.loc[gains == peak]
        first = tied.loc[tied["level0"].idxmin()]
        if peak > maximum:
            maximum, example, count = peak, first, 0
        elif first["level0"] < example["level0"]:
            example = first
        count += len(tied)
    if example is None:
        raise ValueError(f"{path} 没有候选任务")
    return example, maximum, count


def shortest_route(room_map, problem, cells):
    """枚举全部合法顺序，再沿格子最短路对其中一个全局最优顺序逐步回放。"""
    distances = cell_distances(room_map)
    start = problem.initial_state["player_pos"]
    lengths = {}
    for orders in grouped_orders():
        for order in orders:
            stops = (start, *(cells[i] for i in order))
            lengths[tuple(order)] = sum(int(distances[a, b]) for a, b in zip(stops, stops[1:]))
    minimum = min(lengths.values())
    optimal_orders = sorted(order for order, steps in lengths.items() if steps == minimum)
    order = optimal_orders[0]

    env = DeliveryEnv(room_map, step_cost=0.1, item_cost=0)
    env.reset(problem)
    for event in order:
        dest = cells[event]
        while env.player_pos != dest:
            origin = env.player_pos
            for action in room_map.actions(origin):
                neighbor = room_map.move(origin, action)
                if distances[neighbor, dest] == distances[origin, dest] - 1:
                    env.step(Action(action))
                    break
            else:
                raise ValueError("无法从当前格子沿最短路到达目标")
        kind = "PICKUP" if event < 3 else "DELIVER"
        env.step(Action(kind, "abc"[event % 3]))
    if not env.terminated or len(env.history) != minimum + 6:
        raise ValueError("最优取送顺序的实际回放与最短路计算不一致")
    return env, " ".join("ABCabc"[i] for i in order), len(optimal_orders)


def plot_example(room_map, row, target, gain, figure_dir):
    """按原始六个格子重新建题，核对实际执行记录，复原全局最短路。"""
    world_id = int(row["level0"])
    cells = tuple(int(row[field]) for field in CELL_FIELDS)
    problem = make_problem(World(world_id, tuple(room_map.cell_rooms[c] for c in cells), cells), room_map)
    agents = make_agents(room_map, step_cost=0.1, item_cost=0.0)
    runs = {}
    for name in CONDITIONS:
        env = DeliveryEnv(room_map, step_cost=0.1, item_cost=0.0)
        trial = record_trial(env, agents[name], problem, world_id=world_id, condition=name, max_steps=512)
        events = [(e["action"], e["item"]) for e in trial["interactions"]]
        sequence = " ".join(item.upper() if action == "PICKUP" else item for action, item in events)
        expected_pattern = "Mixed" if name == "Basic" else name
        key = name.lower()
        if (not trial["completed"] or pattern(events) != expected_pattern
                or sequence != row[key + "_sequence"] or trial["n_steps"] != row[key + "_steps"]
                or not isclose(trial["total_reward"], row["V_" + key], abs_tol=1e-9)):
            raise ValueError(f"任务 {world_id} 的 {name} 回放与候选记录不一致")
        runs[name] = env

    # 两个对手同样快时展示 Basic；三种策略的实际步数仍全部标在图中。
    steps = {name: len(env.history) for name, env in runs.items()}
    runner_up = min((name for name in CONDITIONS if name != target), key=steps.get)
    if steps[runner_up] - steps[target] != gain or not isclose(gain / 10, row["advantage"], abs_tol=1e-9):
        raise ValueError(f"任务 {world_id} 的实际优势与候选记录不一致")

    optimal, order, n_orders = shortest_route(room_map, problem, cells)
    optimum = len(optimal.history)
    if optimum != 6 + min(row["h_package"], row["h_batch"], row["h_mixed"]):
        raise ValueError(f"任务 {world_id} 的最短路与原始理论表不一致")
    # 目标策略已经最优时，直接用其真实轨迹展示一条最短路；否则单列全局最优供对照。
    if steps[target] == optimum:
        routes = [(f"{target} (global shortest)", runs[target])]
    else:
        routes = [("Global shortest", optimal), (target, runs[target])]
    routes.append((runner_up, runs[runner_up]))
    figure = plot_delivery_routes(routes)
    for region, rooms in room_map.layout["regions"].items():
        centers = [room_map.layout["rooms"][room] for room in rooms]
        x = sum(col for _, col in centers) / len(centers)
        y = sum(row for row, _ in centers) / len(centers)
        figure.axes[0].text(x, y, region, fontsize=8, ha="center", va="center", color="#667483",
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})
    figure.text(0.035, 0.985, f"{target} saves {gain} steps", ha="left", va="top",
                fontsize=16, weight="bold", color="#203541")
    summary = "    ·    ".join(f"{name} {steps[name]}" for name in CONDITIONS)
    figure.text(0.965, 0.983, summary + " steps", ha="right", va="top", fontsize=11, weight="bold")
    occupancy = row["region_occupancy"].replace("-", "–")
    figure.text(0.965, 0.951, f"Task {world_id}    ·    Type {row['structure_group']}    ·    {occupancy}",
                ha="right", va="top", fontsize=9, color="#52616B")

    path = figure_dir / f"{target.lower()}_{gain}_steps.png"
    figure.savefig(path, dpi=210, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(figure)
    print(f"level0={world_id} 全局最优 {optimum} 步，最优取送顺序有 {n_orders} 条：{order}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="每布局抽样 500 题的结果目录")
    parser.add_argument("--figure-dir", type=Path, default=FIGURE_DIR, help="两张 PNG 的输出目录")
    args = parser.parse_args()
    manifest = json.loads((args.data_dir / "sampling_manifest.json").read_text(encoding="utf-8"))
    if manifest["map_sha256"] != hashlib.sha256(MAP_PATH.read_bytes()).hexdigest():
        raise ValueError("当前地图与生成候选题时使用的地图不同")
    room_map = load_map()
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    for target in ("Package", "Batch"):
        source = args.data_dir / "item_cost_0" / f"{target.lower()}_candidates.csv"
        row, gain, count = maximum_example(source, target)
        path = plot_example(room_map, row, target, gain, args.figure_dir)
        print(f"{target} 最大优势 {gain} 步，共 {count} 题，图示 level0={row['level0']}：{path}")

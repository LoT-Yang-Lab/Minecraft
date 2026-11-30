"""固定策略的批量执行与原 Agent 的逐格执行对照。"""

import csv
import hashlib
import json
from decimal import Decimal

import numpy as np
import pytest

from cognitivemap.environment import DeliveryEnv
from script.exp1_cell_task_selection.fixed_rollouts import navigation_tables, rollout_batch
from script.exp1_cell_task_selection.step1_sample_and_screen import FIELDS
from script.exp1_cell_task_selection.step2_execute_agents import COST_DIRS, execute_events
from script.exp1_task_selection.experiment_map import load_map
from script.exp1_task_selection.step3_execute_agents import CONDITIONS, execute_batch
from script.task_screening.step1_generate_tasks import cell_distances
from script.world_executions.conditions import make_agents
from script.world_executions.recording import record_trial
from script.world_executions.worlds import CELL_FIELDS, World, make_problem


# 每行依次给出 A、B、C、a、b、c 所在的真实格子。覆盖两种区域占用以及 Basic 的三种序列。
CELLS = np.array([
    (10, 70, 44, 26, 72, 46),  # 2–2–2；Basic 走出 Mixed，其中一段 SR 导航比最短路多一步。
    (22, 34, 72, 64, 8, 68),   # 2–2–2；中途 Deliver a 与 Collect c 代价相同。
    (14, 0, 9, 42, 59, 36),    # 3–2–1；Basic 走出 Batch。
    (12, 1, 35, 59, 54, 47),   # 2–2–2；Package 在负载成本 0.02 时收益恰为零。
], dtype=np.int64)
LETTERS = "ABCabc"


@pytest.fixture(scope="module")
def room_map():
    return load_map()


@pytest.fixture(scope="module")
def navigation(room_map):
    return navigation_tables(room_map)


@pytest.fixture(scope="module")
def worlds(room_map):
    # level0 可超过 32 位整数。用不同的高位编号一并核对写表时的题目顺序。
    return [World(8_000_000_000 + i, tuple(room_map.cell_rooms[cell] for cell in cells), tuple(cells))
            for i, cells in enumerate(CELLS)]


@pytest.mark.parametrize("item_cost", (0, 0.02))
def test_event_rollouts_match_every_physical_step(room_map, navigation, worlds, item_cost):
    events, n_steps, load_steps = rollout_batch(CELLS, navigation)
    env = DeliveryEnv(room_map, step_cost=0.1, item_cost=item_cost)
    agents = make_agents(room_map, step_cost=0.1, item_cost=item_cost)
    for i, world in enumerate(worlds):
        problem = make_problem(world, room_map)
        for j, condition in enumerate(CONDITIONS):
            trial = record_trial(env, agents[condition], problem, world_id=world.world_id,
                                 condition=condition, max_steps=512)
            assert trial["completed"]
            letters = [e["item"].upper() if e["action"] == "PICKUP" else e["item"]
                       for e in trial["interactions"]]
            assert [LETTERS[code] for code in events[i, j]] == letters
            assert n_steps[i, j] == trial["n_steps"]
            # states[t] 是第 t 个动作前的状态。取送动作本身也要用动作前的在手件数结算。
            assert load_steps[i, j] == sum(state[1:].count(1) for state in trial["states"][:-1])
            reward = 6 - 0.1 * n_steps[i, j] - item_cost * load_steps[i, j]
            assert reward == pytest.approx(trial["total_reward"])


def test_batch_boundaries_ties_and_sr_detour(room_map, navigation):
    results = rollout_batch(CELLS, navigation)
    for i in range(len(CELLS)):
        single = rollout_batch(CELLS[i:i + 1], navigation)
        for one, all_tasks in zip(single, results, strict=True):
            np.testing.assert_array_equal(one, all_tasks[i:i + 1])

    events, n_steps, _ = results
    basic_orders = ["".join(LETTERS[code] for code in row[0]) for row in events]
    assert basic_orders == ["CBbcAa", "BbAaCc", "ABCabc", "ABCacb"]
    # 将同一条 CBbcAa 的各段换成物理最短路，总动作仅为 38，正式 SR 导航实际用了 39。
    start = room_map.cell_ids[tuple(room_map.layout["rooms"]["L0"])]
    route = [start, *CELLS[0, events[0, 0]]]
    distance = cell_distances(room_map)
    assert 6 + sum(distance[a, b] for a, b in zip(route, route[1:])) == 38
    assert n_steps[0, 0] == 39


@pytest.mark.parametrize("empty", (False, True), ids=("both-costs", "empty-single-cost"))
def test_event_execution_csv(tmp_path, worlds, empty):
    selected = [] if empty else worlds
    costs = [0.02] if empty else [0.0, 0.02]
    table = tmp_path / "theoretical_pool.csv"
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for world in selected:
            writer.writerow({"level0": world.world_id, **dict(zip(CELL_FIELDS, world.cells, strict=True))})
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    execute_events(table, tmp_path, costs=costs, workers=1, pool_hash=digest)

    for cost in costs:
        folder = tmp_path / COST_DIRS[cost]
        metadata = json.loads((folder / "execution_manifest.json").read_text(encoding="utf-8"))
        assert metadata["task_count"] == len(selected)
        assert metadata["executions"] == 3 * len(selected)
        assert metadata["theoretical_pool_sha256"] == digest
        assert metadata["item_cost"] == cost
        with (folder / "task_executions.csv").open(newline="") as stream:
            rows = csv.DictReader(stream)
            assert rows.fieldnames == ["level0", "condition", "sequence", "pattern", "n_steps", "V"]
            for row, old in zip(rows, execute_batch(selected, item_cost=cost), strict=True):
                assert [row[key] for key in rows.fieldnames[:-1]] == [str(value) for value in old[:-1]]
                assert Decimal(row["V"]) == Decimal(old[-1])
                assert len(row["V"].split(".")[1]) == (2 if cost else 1)
                if cost == 0.02 and row["level0"] == str(worlds[-1].world_id) and row["condition"] == "Package":
                    assert row["V"] == "0.00"
    if empty:
        assert not (tmp_path / COST_DIRS[0.0]).exists()

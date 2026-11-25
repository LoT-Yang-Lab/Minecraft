"""验证六种直接物理动作、动作前负载计费、完整盘面与快照隔离。"""

import json
import runpy
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import pytest

from cognitivemap.environment import Action, DeliveryEnv, Problem, RoomMap

from tests.delivery.navigation import shortest_directions

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "data/maps/rooms_pddl_001"
MAP = RoomMap(json.loads((EXAMPLE / "grid_layout.json").read_text()))
INITIAL_STATE = json.loads((EXAMPLE / "problem.json").read_text())["initial_state"]
ITEM_POSITIONS = INITIAL_STATE["item_positions"]
TARGET_POSITIONS = INITIAL_STATE["target_positions"]


def make_env(initial_state=None, goal=None, matches=None, **costs):
    """使用真实地图初始化环境，允许测试替换目标、配对与成本。"""
    problem = Problem(INITIAL_STATE if initial_state is None else initial_state, goal=goal, matches=matches)
    env = DeliveryEnv(MAP, **costs)
    env.reset(problem)
    return env


def navigate(env, target):
    """由测试调用方选择最短路方向，环境逐步执行。"""
    for direction in shortest_directions(env.map, env.player_pos, target):
        env.step(Action(direction))


def interact(env, kind, item):
    """直接指定物品取送，并核对返回记录与环境历史一致。"""
    state, reward, terminated, info = env.step(Action(kind, item))
    assert state == env.state and state is not env.state
    assert reward == info["record"].reward and terminated == env.terminated
    assert set(info) == {"record"} and info["record"] == env.history[-1]
    return info["record"]


def run_fixed_order(env, order="package"):
    """执行逐件配送或先全取再全送，跳过初态已完成的事件。"""
    items = tuple(sorted(env.problem.matches))
    if order == "package":
        sequence = [(kind, item) for item in items for kind in ("PICKUP", "DELIVER")]
    else:
        sequence = [(kind, item) for kind in ("PICKUP", "DELIVER") for item in items]
    events = []
    for kind, item in sequence:
        if env.terminated:
            break
        progress = env.state["progress"][item]
        if (kind == "PICKUP" and progress != 0) or (kind == "DELIVER" and progress == 2):
            continue
        target = (
            env.state["item_positions"][item]
            if kind == "PICKUP"
            else env.state["target_positions"][env.problem.matches[item]]
        )
        navigate(env, target)
        interact(env, kind, item)
        events.append(Action(kind, item))
    return events


def snapshot(env):
    """捕获实际状态、历史和累计反馈，用于检查非法动作或重置没有副作用。"""
    return deepcopy((env.state, env.history, env.total_reward, env.total_cost))


def test_reset_and_direct_movement_need_no_started_operation():
    """重置后能立即移动，到达物品不会自动触发取件。"""
    env = make_env()
    assert env.state == INITIAL_STATE and env.state is not env.problem.initial_state
    assert env.progress == (0, 0, 0) and not env.terminated
    assert not any(hasattr(env, name) for name in ("domain", "operation", "start", "region", "movement_region"))
    navigate(env, ITEM_POSITIONS["a"])
    assert len(env.history) == 3
    assert env.progress == (0, 0, 0)
    record = interact(env, "PICKUP", "a")
    assert record.state["item_positions"]["a"] == ITEM_POSITIONS["a"]
    assert env.state["item_positions"]["a"] is None
    assert env.progress == (1, 0, 0)
    navigate(env, TARGET_POSITIONS["goala"])
    interact(env, "DELIVER", "a")
    assert env.state["item_positions"]["a"] == TARGET_POSITIONS["goala"]
    assert env.progress == (2, 0, 0)
    assert env.problem.initial_state == INITIAL_STATE


def test_reset_accepts_peripheral_start_and_central_items_and_targets():
    """外围起点可立即取件，中央房间也可摆放物品与配送目标。"""
    initial = deepcopy(INITIAL_STATE)
    central_pickup, central_target = MAP.room_cells["L0"][0], MAP.room_cells["L0"][-1]
    initial["player_pos"] = ITEM_POSITIONS["a"]
    initial["item_positions"]["b"] = central_pickup
    initial["target_positions"]["goala"] = central_target
    initial["target_positions"]["goalb"] = central_target
    env = make_env(initial)
    record = interact(env, "PICKUP", "a")
    assert len(env.history) == 1 and record.state["player_pos"] == ITEM_POSITIONS["a"]
    assert env.progress == (1, 0, 0)
    assert len(run_fixed_order(env)) == 5
    assert env.terminated and env.progress == (2, 2, 2)
    assert env.state["item_positions"]["a"] == env.state["item_positions"]["b"] == central_target
    pickup = next(record for record in env.history if record.action == Action("PICKUP", "b"))
    assert pickup.state["player_pos"] == pickup.state["item_positions"]["b"] == central_pickup
    assert env.problem.initial_state == initial


def test_reset_resumes_a_real_peripheral_state_with_delivered_and_carried_items():
    """外围中途状态同时包含送达、携带和未取物品，恢复后能继续完成。"""
    original = make_env(item_cost=0.2)
    navigate(original, ITEM_POSITIONS["a"])
    interact(original, "PICKUP", "a")
    navigate(original, TARGET_POSITIONS["goala"])
    interact(original, "DELIVER", "a")
    navigate(original, ITEM_POSITIONS["b"])
    interact(original, "PICKUP", "b")
    initial = deepcopy(original.state)
    assert original.progress == (2, 1, 0) and MAP.cell_rooms[original.player_pos] != "L0"
    restored = make_env(initial, item_cost=0.2)
    assert restored.state == initial and not restored.history
    assert restored.total_cost == restored.total_reward == 0
    assert run_fixed_order(restored) == [Action("DELIVER", "b"), Action("PICKUP", "c"), Action("DELIVER", "c")]
    assert restored.terminated and restored.progress == (2, 2, 2)
    assert restored.problem.initial_state == original.state == initial


@pytest.mark.parametrize("field,key", [("player_pos", None), ("target_positions", "goala"), ("item_positions", "a")])
@pytest.mark.parametrize("position", [-1, len(MAP.cells)])
def test_reset_rejects_unknown_cells_without_changing_the_running_environment(field, key, position):
    """非法格子重置失败时，保留旧任务、盘面、历史对象及已有累计反馈。"""
    env = make_env(item_cost=0.2)
    navigate(env, ITEM_POSITIONS["a"])
    interact(env, "PICKUP", "a")
    problem, state, history = env.problem, env.state, env.history
    before = snapshot(env)
    invalid = deepcopy(INITIAL_STATE)
    if key is None:
        invalid[field] = position
    else:
        invalid[field][key] = position
    with pytest.raises(ValueError):
        env.reset(Problem(invalid))
    assert env.problem is problem and env.state is state and env.history is history
    assert snapshot(env) == before


@pytest.mark.parametrize("progress,position", [(0, None), (1, 40), (1, 19), (2, None), (2, 19), (3, 19)])
def test_initial_item_position_must_agree_with_backpack_progress(progress, position):
    """初态继续要求未取、携带、送达阶段与地图位置一致。"""
    initial = deepcopy(INITIAL_STATE)
    initial["progress"]["a"] = progress
    initial["item_positions"]["a"] = position
    with pytest.raises(ValueError):
        make_env(initial)


def test_colocated_objects_use_explicit_items_and_pre_action_load():
    """同格的多件物品分别取送，取送当步均按动作前负载收费。"""
    initial = deepcopy(INITIAL_STATE)
    initial["item_positions"] = {item: 19 for item in initial["item_positions"]}
    initial["target_positions"] = {target: 19 for target in initial["target_positions"]}
    env = make_env(initial, step_cost=0.1, item_cost=0.2)
    navigate(env, 19)
    before = len(env.history)
    for item in sorted(env.problem.matches):
        record = interact(env, "PICKUP", item)
        assert record.state["item_positions"][item] == 19
        assert env.state["item_positions"][item] is None
    assert env.progress == (1, 1, 1)
    for item in sorted(env.problem.matches):
        record = interact(env, "DELIVER", item)
        assert record.state["item_positions"][item] is None
        assert env.state["item_positions"][item] == 19
    records = env.history[before:]
    loads = [sum(value == 1 for value in record.state["progress"].values()) for record in records]
    assert loads == [0, 1, 2, 3, 2, 1]
    for record, load in zip(records, loads):
        assert record.state["player_pos"] == record.next_state["player_pos"] == 19
        assert record.cost == pytest.approx(0.1 + 0.2 * load)
        assert record.reward == pytest.approx(1 - record.cost)
    assert env.terminated and env.progress == (2, 2, 2)
    assert env.total_reward == pytest.approx(6 - env.total_cost)
    assert not any(record.terminated for record in env.history[:-1])


def test_illegal_actions_and_wrong_destinations_have_no_effect():
    """未满足取送前提、撞墙和未知动作均不提交盘面或费用。"""
    env = make_env()
    before = snapshot(env)
    for action in (Action("PICKUP", "a"), Action("DELIVER", "a"), Action("WAIT")):
        with pytest.raises(ValueError):
            env.step(action)
        assert snapshot(env) == before
    navigate(env, ITEM_POSITIONS["a"])
    interact(env, "PICKUP", "a")
    before = snapshot(env)
    with pytest.raises(ValueError):
        env.step(Action("PICKUP", "a"))
    assert snapshot(env) == before
    navigate(env, TARGET_POSITIONS["goalb"])
    before = snapshot(env)
    with pytest.raises(ValueError):
        env.step(Action("DELIVER", "a"))
    assert snapshot(env) == before
    wall = next(position for position in range(len(MAP.cells)) if "UP" not in MAP.actions(position))
    navigate(env, wall)
    before = snapshot(env)
    with pytest.raises(ValueError):
        env.step(Action("UP"))
    assert snapshot(env) == before


def test_invalid_input_uses_normal_python_errors_without_state_changes():
    """非动作对象与缺失物品按普通 Python 属性或字典访问规则报错。"""
    env = make_env()
    before = snapshot(env)
    with pytest.raises(AttributeError):
        env.step("UP")
    with pytest.raises(KeyError):
        env.step(Action("PICKUP", "missing"))
    with pytest.raises(KeyError):
        env.step(Action("DELIVER"))
    assert snapshot(env) == before


def test_problem_matches_determine_delivery_target():
    """送件位置由本任务配对决定，允许自定义配对。"""
    env = make_env(matches={"a": "goalb", "b": "goala", "c": "goalc"})
    navigate(env, ITEM_POSITIONS["a"])
    interact(env, "PICKUP", "a")
    navigate(env, TARGET_POSITIONS["goala"])
    before = snapshot(env)
    with pytest.raises(ValueError):
        env.step(Action("DELIVER", "a"))
    assert snapshot(env) == before
    navigate(env, TARGET_POSITIONS["goalb"])
    interact(env, "DELIVER", "a")
    assert env.state["item_positions"]["a"] == TARGET_POSITIONS["goalb"]


def test_observations_records_and_resets_keep_independent_snapshots():
    """观察、返回记录、历史记录及问题初态的嵌套字典互不污染。"""
    source = deepcopy(INITIAL_STATE)
    source["progress"]["b"] = 1
    source["item_positions"]["b"] = None
    initial = deepcopy(source)
    problem = Problem(source)
    env = DeliveryEnv(MAP)
    observation = env.reset(problem)
    source["item_positions"]["a"] = -1
    observation["progress"]["a"] = 2
    assert env.state == problem.initial_state == initial
    observation, _, _, info = env.step(Action("UP"))
    record, current = deepcopy(env.history[-1]), deepcopy(env.state)
    for key in ("item_positions", "target_positions", "progress"):
        assert env.history[-1].state[key] is not env.history[-1].next_state[key]
        assert env.history[-1].next_state[key] is not env.state[key]
        assert observation[key] is not env.state[key]
        assert info["record"].state[key] is not env.history[-1].state[key]
        assert info["record"].next_state[key] is not env.history[-1].next_state[key]
    observation["item_positions"]["a"] = -1
    info["record"].state["target_positions"]["goala"] = -1
    info["record"].next_state["progress"]["b"] = 2
    assert env.state == current and env.history[-1] == record
    navigate(env, ITEM_POSITIONS["a"])
    interact(env, "PICKUP", "a")
    assert env.history[0] == record
    for previous, following in zip(env.history, env.history[1:]):
        assert previous.next_state == following.state
        assert previous.next_state["progress"] is not following.state["progress"]
    old_records, expected = list(env.history), deepcopy(env.history)
    env.state["target_positions"]["goala"] = -1
    env.state["progress"]["c"] = 2
    assert env.history == expected and problem.initial_state == initial
    observation = env.reset(problem)
    assert observation == env.state == initial and observation is not env.state
    assert old_records == expected
    assert env.total_reward == env.total_cost == 0 and not env.history
    # 同一个环境可以接收另一份问题，旧任务与历史仍保留原始数据。
    next_problem = Problem(INITIAL_STATE, goal={"a": 1})
    assert env.reset(next_problem) == INITIAL_STATE
    assert env.problem is next_problem and problem.initial_state == initial


@pytest.mark.parametrize("order,steps,cost", [("package", 30, 3.36), ("batch", 42, 6.36)])
def test_complete_delivery_and_saved_trace_round_trip(tmp_path, order, steps, cost):
    """新地图固定顺序的步数与负载费用独立核对，保存动作可以逐步重放。"""
    env = make_env(item_cost=0.03)
    events = run_fixed_order(env, order)
    assert len(events) == 6 and env.terminated and len(env.history) == steps
    assert sum(record.action.kind in ("PICKUP", "DELIVER") for record in env.history) == 6
    assert env.total_cost == pytest.approx(cost)
    assert env.total_reward == pytest.approx(6 - cost)
    env.save(tmp_path)
    assert {path.name for path in tmp_path.iterdir()} == {"grid_layout.json", "problem.json", "trace.json"}
    data = json.loads((tmp_path / "trace.json").read_text())
    assert data["matches"] == env.problem.matches
    assert data["initial_state"] == INITIAL_STATE and data["goal"] == env.problem.goal
    assert data["parameters"] == {"step_cost": 0.1, "item_cost": 0.03}
    assert data["total_cost"] == env.total_cost and data["total_reward"] == env.total_reward
    assert data["terminated"] and len(data["steps"]) == steps
    assert data["steps"] == [asdict(record) for record in env.history]
    assert json.loads((tmp_path / "problem.json").read_text()) == env.problem.to_dict()
    for record in env.history:
        load = sum(progress == 1 for progress in record.state["progress"].values())
        assert record.cost == pytest.approx(0.1 + 0.03 * load)
        if record.action.item is None:
            assert record.state["item_positions"] == record.next_state["item_positions"]
        for state in (record.state, record.next_state):
            for item, progress in state["progress"].items():
                if progress == 1:
                    assert state["item_positions"][item] is None
                elif progress == 2:
                    assert state["item_positions"][item] == TARGET_POSITIONS[env.problem.matches[item]]
    restored_map = RoomMap(json.loads((tmp_path / "grid_layout.json").read_text()))
    restored = DeliveryEnv(restored_map, **data["parameters"])
    restored.reset(Problem.from_file(tmp_path / "problem.json"))
    for stored in data["steps"]:
        state, reward, terminated, info = restored.step(Action(**stored["action"]))
        assert state == stored["next_state"] and reward == stored["reward"]
        assert terminated == stored["terminated"] and asdict(info["record"]) == stored
    assert restored.state == env.state and restored.history == env.history
    assert restored.total_cost == pytest.approx(cost)


@pytest.mark.parametrize("expected_progress,event_count", [(1, 1), (2, 2)])
def test_partial_goal_stops_at_first_satisfying_state(expected_progress, event_count):
    """部分目标可以在取件或送件后立即结束，此后动作不产生费用。"""
    env = make_env(goal={"a": expected_progress})
    events = run_fixed_order(env)
    assert len(events) == event_count and env.terminated
    assert env.progress == (expected_progress, 0, 0)
    before = snapshot(env)
    with pytest.raises(ValueError, match="已经结束"):
        env.step(Action("UP"))
    assert snapshot(env) == before
    assert env.total_reward == pytest.approx(event_count - env.total_cost)


def test_empty_goal_terminates_without_any_step():
    """空目标在重置时就结束，不需要产生虚构动作。"""
    env = make_env(goal={})
    assert env.terminated and run_fixed_order(env) == []
    before = snapshot(env)
    with pytest.raises(ValueError, match="已经结束"):
        env.step(Action("PICKUP", "a"))
    assert snapshot(env) == before
    assert env.reset(env.problem) == INITIAL_STATE and env.terminated
    assert env.total_cost == env.total_reward == 0 and not env.history


def test_progress_tuple_uses_sorted_matches_and_existing_progress():
    """展示进度按名称排序，已有携带和已送达物品不会被重复执行。"""
    initial = deepcopy(INITIAL_STATE)
    initial["progress"] = {"a": 1, "b": 2, "c": 0}
    initial["item_positions"]["a"] = None
    initial["item_positions"]["b"] = TARGET_POSITIONS["goalb"]
    env = make_env(initial, matches={"c": "goalc", "b": "goalb", "a": "goala"})
    assert env.progress == (1, 2, 0)
    assert run_fixed_order(env) == [Action("DELIVER", "a"), Action("PICKUP", "c"), Action("DELIVER", "c")]
    assert env.terminated and env.progress == (2, 2, 2)
    assert env.problem.initial_state == initial


def test_door_transfer_is_one_step_and_can_leave_a_region():
    """门传送只计一步，经过区域边界也无需环境上下文。"""
    env = make_env()
    row, col = MAP.layout["rooms"]["L2"]
    source = MAP.cell_ids[row, col + 1]
    target = MAP.move(source, "RIGHT")
    navigate(env, source)
    assert source in MAP.region_cells["R1"] and target not in MAP.region_cells["R1"]
    before = len(env.history)
    _, reward, terminated, info = env.step(Action("RIGHT"))
    assert len(env.history) == before + 1 and env.player_pos == target
    assert info["record"] == env.history[-1] and not terminated
    assert abs(MAP.cells[source] - MAP.cells[target]).sum() > 1
    assert reward == pytest.approx(-0.1) and env.progress == (0, 0, 0)


def test_detours_and_loaded_movements_charge_actual_steps():
    """绕行按实际步数计费，取件后的每次移动立即使用新负载。"""
    env = make_env(item_cost=0.2)
    target = ITEM_POSITIONS["a"]
    shortest = len(shortest_directions(MAP, env.player_pos, target))
    env.step(Action("DOWN"))
    env.step(Action("UP"))
    navigate(env, target)
    assert len(env.history) == shortest + 2
    assert env.total_cost == pytest.approx(0.1 * (shortest + 2))
    interact(env, "PICKUP", "a")
    before = len(env.history)
    navigate(env, TARGET_POSITIONS["goala"])
    assert env.history[before:]
    assert all(record.cost == pytest.approx(0.3) for record in env.history[before:])
    assert all(record.next_state["item_positions"]["a"] is None for record in env.history[before:])


def test_run_task_executes_the_fixed_thirty_physical_steps(capsys):
    """独立示例脚本只提交六种物理动作，完成当前地图的 30 步配送轨迹。"""
    script = runpy.run_path(str(ROOT / "script/run_task.py"))
    env = make_env(item_cost=0.03)
    script["run_task"](env)
    assert env.terminated and env.progress == (2, 2, 2)
    assert len(env.history) == 30 and env.total_cost == pytest.approx(3.36)
    assert [record.action for record in env.history] == list(script["PLAN"])
    assert [
        (record.action.kind, record.action.item, record.next_state["player_pos"])
        for record in env.history
        if record.action.item
    ] == [
        ("PICKUP", "a", ITEM_POSITIONS["a"]),
        ("DELIVER", "a", TARGET_POSITIONS["goala"]),
        ("PICKUP", "b", ITEM_POSITIONS["b"]),
        ("DELIVER", "b", TARGET_POSITIONS["goalb"]),
        ("PICKUP", "c", ITEM_POSITIONS["c"]),
        ("DELIVER", "c", TARGET_POSITIONS["goalc"]),
    ]
    assert "任务完成=True" in capsys.readouterr().out

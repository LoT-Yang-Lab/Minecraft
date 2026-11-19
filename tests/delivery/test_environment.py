"""验证完整盘面、区域生命周期、逐物理步反馈及快照隔离。"""

import json
from collections import deque
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import pytest

from cognitivemap.delivery import Action, DeliveryEnv, Domain, Operation, Problem, RoomMap

EXAMPLE = Path(__file__).resolve().parents[2] / "data/maps/rooms_pddl_001"
MAP = RoomMap(json.loads((EXAMPLE / "grid_layout.json").read_text()))
INITIAL_STATE = json.loads((EXAMPLE / "problem.json").read_text())["initial_state"]
ITEM_POSITIONS = INITIAL_STATE["item_positions"]
TARGET_POSITIONS = INITIAL_STATE["target_positions"]


def make_env(initial_state=None, goal=None, domain=None, **costs):
    problem = Problem(INITIAL_STATE if initial_state is None else initial_state, goal=goal)
    return DeliveryEnv(MAP, Domain() if domain is None else domain, problem, **costs)


def run_fixed_order(env, order="package"):
    """在真实环境中完成一个固定顺序：每个目标之间沿地图最短路移动。"""
    room_map = env.map
    items = tuple(sorted(env.domain.matches))
    if order == "package":
        sequence = [(name, item) for item in items for name in ("Collect", "Deliver")]
    else:
        sequence = [(name, item) for name in ("Collect", "Deliver") for item in items]
    events = []
    for name, item in sequence:
        if env.terminated:
            break
        # 初态可以已有携带或已送达物品，固定顺序只执行尚未完成的事件。
        progress = env.state["progress"][item]
        if (name == "Collect" and progress != 0) or (name == "Deliver" and progress == 2):
            continue
        # 目标从环境的当前盘面读取；配对是 Domain 中的固定规则。
        entity = item if name == "Collect" else env.domain.matches[item]
        positions = env.state["item_positions"] if name == "Collect" else env.state["target_positions"]
        target = positions[entity]
        operation = Operation("Navigate", (f"c{env.player_pos}", f"c{target}"))
        env.start(operation)
        while not env.operation_completed and not env.terminated:
            position = env.player_pos
            region = env.movement_region
            # Agent／调用方选择方向；地图只返回合法移动及落点，环境负责真实执行。
            direction = min(
                room_map.actions(position, region),
                key=lambda a: room_map.distances[room_map.move(position, a, region), target],
            )
            env.step(direction)
        if env.terminated:
            break
        # 到达不会自动取送；指定对象后执行一次 INTERACT，才改变其任务阶段。
        cell = f"c{env.player_pos}"
        args = (item, cell) if name == "Collect" else (item, entity, cell)
        interaction = Operation(name, args)
        env.start(interaction)
        env.step(Action.INTERACT)
        events.append(interaction)
    return events


def navigate(env, target):
    """独立 BFS：进入区域后屏蔽出区边，不能用全图距离绕出区域。"""
    room_map = env.map
    operation = Operation("Navigate", (f"c{env.player_pos}", f"c{target}"))
    env.start(operation)
    incoming = [[] for _ in room_map.cells]
    cells = set(room_map.region_cells.get(env.region, ()))
    for position in range(len(room_map.cells)):
        region = env.region if position in cells else "all"
        for action in room_map.actions(position, region):
            incoming[room_map.move(position, action, region)].append(position)
    distances = {target: 0}
    queue = deque([target])
    while queue:
        position = queue.popleft()
        for source in incoming[position]:
            if source not in distances:
                distances[source] = distances[position] + 1
                queue.append(source)
    while not env.operation_completed:
        position, region = env.player_pos, env.movement_region
        direction = min(
            room_map.actions(position, region),
            key=lambda action: distances[room_map.move(position, action, region)],
        )
        env.step(direction)
    return operation


def interact(env, name, item):
    cell = f"c{env.player_pos}"
    args = (item, cell) if name == "Collect" else (item, env.domain.matches[item], cell)
    env.start(Operation(name, args))
    state, reward, terminated, info = env.step(Action.INTERACT)
    assert state == env.state and state is not env.state
    assert reward == info["record"].reward and terminated == env.terminated
    assert info["operation_completed"] and info["record"] == env.history[-1]
    return info["record"]


def snapshot(env):
    """非法调用应保留盘面、轨迹、费用及操作和区域上下文。"""
    return deepcopy((env.state, env.history, env.total_reward, env.total_cost, env.operation, env.region))


def test_initial_state_and_legal_operation_boundaries():
    env = make_env()
    assert env.state == INITIAL_STATE
    assert env.progress == (0, 0, 0) and env.operation_completed and not env.terminated
    assert env.map.cell_rooms[env.player_pos] == "L0"
    assert len(env.available_operations("Navigate")) == 90
    assert not env.available_operations("Collect") and not env.available_operations("Deliver")
    before = snapshot(env)
    assert all(env.domain.applicable(env.state, op) for op in env.available_operations())
    assert snapshot(env) == before
    operation = Operation("Navigate", ("c40", "c19"))
    assert not env.start(operation)
    assert env.operation is operation and not env.available_operations()
    with pytest.raises(ValueError, match="尚未完成"):
        env.start(Operation("Navigate", ("c40", "c19")))
    assert env.state == env.problem.initial_state and not env.history
    assert env.state is not env.problem.initial_state


@pytest.mark.parametrize("progress,position", [(0, None), (1, 40), (1, 19), (2, None)])
def test_initial_item_position_must_agree_with_backpack_progress(progress, position):
    initial = deepcopy(INITIAL_STATE)
    initial["progress"]["a"] = progress
    initial["item_positions"]["a"] = position
    with pytest.raises(ValueError):
        make_env(initial)


@pytest.mark.parametrize("order", ["package", "batch"])
def test_preconditions_are_checked_once_per_started_operation(monkeypatch, order):
    env = make_env()
    applicable = Mock(wraps=env.domain.applicable)
    monkeypatch.setattr(env.domain, "applicable", applicable)
    assert len(env.available_operations()) == 90
    applicable.assert_not_called()

    events = run_fixed_order(env, order)
    assert env.terminated and len(events) == 6
    assert applicable.call_count == 12
    checked = [call.args[1].name for call in applicable.call_args_list]
    assert checked.count("Navigate") == 6
    assert checked.count("Collect") == checked.count("Deliver") == 3


def test_two_problems_share_only_the_fixed_map_and_domain():
    first_problem = Problem(INITIAL_STATE)
    second_state = deepcopy(INITIAL_STATE)
    second_state["item_positions"]["a"] = ITEM_POSITIONS["b"]
    second_problem = Problem(second_state, goal={"a": 2}, name="another-trial")
    domain = Domain()
    first = DeliveryEnv(MAP, domain, first_problem)
    second = DeliveryEnv(MAP, domain, second_problem)
    assert first.map is second.map is MAP
    assert first.domain is second.domain is domain
    assert first.problem is first_problem and second.problem is second_problem
    assert not hasattr(first, "task") and not hasattr(second, "task")
    assert not hasattr(first_problem, "map") and not hasattr(second_problem, "map")
    navigate(first, ITEM_POSITIONS["a"])
    interact(first, "Collect", "a")
    assert second.state == second_state and not second.history
    assert second.total_cost == second.total_reward == 0
    assert first_problem.initial_state == INITIAL_STATE
    assert second_problem.initial_state == second_state


def test_navigation_state_alignment_and_one_update_per_real_step():
    env = make_env(item_cost=0.2)
    initial = deepcopy(env.state)
    target = ITEM_POSITIONS["a"]
    expected_steps = MAP.distances[env.player_pos, target]
    operation = navigate(env, target)
    assert env.state == env.domain.apply(initial, operation)
    assert env.progress == (0, 0, 0) and len(env.history) == expected_steps
    assert env.total_reward == pytest.approx(-0.1 * expected_steps)
    for index, record in enumerate(env.history):
        assert record.operation is operation and record.index == index
        assert record.reward == -record.cost
        assert set(record.state) == set(record.next_state) == set(INITIAL_STATE)
        assert record.state["player_pos"] == record.position
        assert record.next_state["player_pos"] == record.next_position
        assert record.state["item_positions"] == record.next_state["item_positions"] == ITEM_POSITIONS
        assert record.state["target_positions"] == record.next_state["target_positions"] == TARGET_POSITIONS
        assert MAP.move(record.position, record.action) == record.next_position
        assert record.operation_completed == (index == expected_steps - 1)
        if index:
            assert env.history[index - 1].next_state == record.state
            assert env.history[index - 1].next_state is not record.state
    assert env.problem.initial_state == initial


@pytest.mark.parametrize("carrying", [False, True])
def test_navigation_applies_original_operation_once_after_physical_arrival(monkeypatch, carrying):
    initial = deepcopy(INITIAL_STATE)
    if carrying:
        initial["progress"] = {"a": 1, "b": 1, "c": 2}
        initial["item_positions"] = {"a": None, "b": None, "c": TARGET_POSITIONS["goalc"]}
    env = make_env(initial, item_cost=0.2)
    apply = Mock(wraps=env.domain.apply)
    monkeypatch.setattr(env.domain, "apply", apply)
    target = TARGET_POSITIONS["goala"]
    operation = Operation("Navigate", (f"c{env.player_pos}", f"c{target}"))
    assert MAP.distances[env.player_pos, target] > 1
    env.start(operation)
    apply.assert_not_called()

    while not env.operation_completed:
        previous = deepcopy(env.state)
        position = env.player_pos
        action = min(MAP.actions(position), key=lambda action: MAP.distances[MAP.move(position, action), target])
        state, reward, _, info = env.step(action)
        assert state["player_pos"] == MAP.move(position, action)
        assert state["progress"] == initial["progress"]
        assert state["item_positions"] == previous["item_positions"] == initial["item_positions"]
        assert env.history[-1].state == previous
        assert env.history[-1].load == (2 if carrying else 0)
        assert reward == pytest.approx(-0.1 - (0.4 if carrying else 0))
        if info["operation_completed"]:
            apply.assert_called_once_with(state, operation)
            assert apply.call_args.args[1] is operation
        else:
            apply.assert_not_called()
            assert env.operation is operation
    assert env.problem.initial_state == initial


@pytest.mark.parametrize("name", ["Collect", "Deliver"])
def test_interaction_applies_once_after_valid_interact(monkeypatch, name):
    env = make_env()
    navigate(env, ITEM_POSITIONS["a"])
    if name == "Deliver":
        interact(env, "Collect", "a")
        navigate(env, TARGET_POSITIONS["goala"])
    cell = f"c{env.player_pos}"
    args = ("a", cell) if name == "Collect" else ("a", "goala", cell)
    operation = Operation(name, args)
    apply = Mock(wraps=env.domain.apply)
    monkeypatch.setattr(env.domain, "apply", apply)
    env.start(operation)
    apply.assert_not_called()
    before = snapshot(env)
    with pytest.raises(ValueError, match="必须执行 INTERACT"):
        env.step(Action.UP)
    apply.assert_not_called()
    assert snapshot(env) == before

    previous = deepcopy(env.state)
    _, _, _, info = env.step(Action.INTERACT)
    apply.assert_called_once_with(previous, operation)
    assert apply.call_args.args[1] is operation
    assert info["operation_completed"] and env.operation_completed
    assert env.state["progress"]["a"] == (1 if name == "Collect" else 2)
    assert env.state["item_positions"]["a"] == (None if name == "Collect" else TARGET_POSITIONS["goala"])


def test_backpack_positions_stay_empty_and_delivered_items_stay_put():
    initial = deepcopy(INITIAL_STATE)
    initial["progress"] = {"a": 1, "b": 1, "c": 2}
    initial["item_positions"] = {"a": None, "b": None, "c": TARGET_POSITIONS["goalc"]}
    env = make_env(initial)
    first_operation = navigate(env, TARGET_POSITIONS["goala"])
    first_records = list(env.history)
    assert len(first_records) > 1
    assert all(record.operation is first_operation for record in first_records)
    interact(env, "Deliver", "a")
    before_second_navigation = len(env.history)
    second_operation = navigate(env, TARGET_POSITIONS["goalb"])
    assert all(record.operation is second_operation for record in env.history[before_second_navigation:])
    interact(env, "Deliver", "b")
    movement_records = [record for record in env.history if record.operation.name == "Navigate"]
    for record in movement_records:
        assert record.state["item_positions"] == record.next_state["item_positions"]
        for board in (record.state, record.next_state):
            assert board["target_positions"] == TARGET_POSITIONS
            for item, progress in board["progress"].items():
                if progress == 1:
                    assert board["item_positions"][item] is None
                elif progress == 2:
                    assert board["item_positions"][item] == TARGET_POSITIONS[env.domain.matches[item]]
    assert env.terminated and env.progress == (2, 2, 2)
    assert env.state["item_positions"] == {
        item: TARGET_POSITIONS[target] for item, target in env.domain.matches.items()
    }
    assert env.problem.initial_state == initial


def test_reset_step_observations_and_history_keep_independent_nested_snapshots():
    source = deepcopy(INITIAL_STATE)
    source["progress"]["b"] = 1
    source["item_positions"]["b"] = None
    initial = deepcopy(source)
    env = make_env(source)
    observation = env.reset()
    source["item_positions"]["a"] = -1
    observation["progress"]["a"] = 2
    observation["target_positions"]["goala"] = -1
    assert env.state == env.problem.initial_state == initial
    assert env.state["item_positions"]["b"] is None
    for key in ("item_positions", "target_positions", "progress"):
        assert env.state[key] is not env.problem.initial_state[key]
        assert observation[key] is not env.state[key]

    env.start(Operation("Navigate", ("c40", "c19")))
    direction = min(MAP.actions(env.player_pos), key=lambda action: MAP.distances[MAP.move(env.player_pos, action), 19])
    observation, _, _, info = env.step(direction)
    record = env.history[-1]
    saved_record = deepcopy(record)
    current = deepcopy(env.state)
    for key in ("item_positions", "target_positions", "progress"):
        assert record.state[key] is not record.next_state[key]
        assert record.next_state[key] is not env.state[key]
        assert observation[key] is not env.state[key]
        assert info["record"].state[key] is not record.state[key]
        assert info["record"].next_state[key] is not record.next_state[key]
    observation["item_positions"]["a"] = -1
    observation["progress"]["a"] = 2
    info["record"].state["target_positions"]["goala"] = -1
    info["record"].next_state["progress"]["b"] = 2
    assert env.state == current and env.history[-1] == saved_record
    while not env.operation_completed:
        position = env.player_pos
        action = min(MAP.actions(position), key=lambda action: MAP.distances[MAP.move(position, action), 19])
        env.step(action)
    assert env.history[0] == saved_record
    for previous, following in zip(env.history, env.history[1:]):
        assert previous.next_state == following.state
        for key in ("item_positions", "target_positions", "progress"):
            assert previous.next_state[key] is not following.state[key]
    interact(env, "Collect", "a")
    navigate(env, TARGET_POSITIONS["goala"])
    old_records, expected_records = list(env.history), deepcopy(env.history)
    env.state["target_positions"]["goala"] = -1
    env.state["item_positions"]["b"] = -1
    env.state["progress"]["c"] = 2
    assert env.history == expected_records and env.problem.initial_state == initial
    reset_state = env.reset()
    assert reset_state == env.state == initial and reset_state is not env.state
    assert reset_state["item_positions"]["b"] is None
    assert old_records == expected_records
    assert env.operation_completed and env.region == "all" and not env.history
    assert env.total_cost == env.total_reward == 0


def test_zero_length_navigation_and_invalid_actions_have_no_cost(monkeypatch):
    env = make_env()
    apply = Mock(wraps=env.domain.apply)
    monkeypatch.setattr(env.domain, "apply", apply)
    before = snapshot(env)
    operation = Operation("Navigate", ("c40", "c40"))
    assert env.start(operation)
    apply.assert_called_once_with(env.state, operation)
    apply.reset_mock()
    assert snapshot(env) == before and env.operation_completed
    with pytest.raises(ValueError, match="先使用 start"):
        env.step(Action.UP)
    assert snapshot(env) == before
    env.start(Operation("Navigate", ("c40", "c19")))
    before = snapshot(env)
    for action in (Action.INTERACT, 999):
        with pytest.raises(ValueError):
            env.step(action)
        apply.assert_not_called()
        assert snapshot(env) == before


@pytest.mark.parametrize(
    "operation",
    [
        Operation("Navigate", ("c39", "c19")),
        Operation("Navigate", ("c40", "c90")),
        Operation("Navigate", ("c40", "c-1")),
        Operation("Navigate", ("c40", "x19")),
        Operation("Navigate", ("c40", "c019")),
        Operation("Collect", ("a", "c40")),
        Operation("Collect", ("a", "c90")),
        Operation("Deliver", ("a", "goala", "c40")),
        Operation("Unknown", ()),
    ],
)
def test_illegal_operations_have_no_side_effects(operation):
    env = make_env()
    before = snapshot(env)
    with pytest.raises(ValueError):
        env.start(operation)
    assert snapshot(env) == before


def test_colocated_objects_use_explicit_interactions_and_pre_action_load():
    initial = deepcopy(INITIAL_STATE)
    initial["item_positions"] = {item: 19 for item in initial["item_positions"]}
    initial["target_positions"] = {target: 19 for target in initial["target_positions"]}
    env = make_env(initial, step_cost=0.1, item_cost=0.2)
    navigate(env, 19)
    assert env.progress == (0, 0, 0)
    assert {op.args[0] for op in env.available_operations("Collect")} == {"a", "b", "c"}
    before = len(env.history)
    for item in sorted(env.domain.matches):
        record = interact(env, "Collect", item)
        assert record.state["item_positions"][item] == 19
        assert env.state["item_positions"][item] is None
    assert env.progress == (1, 1, 1)
    for item in sorted(env.domain.matches):
        record = interact(env, "Deliver", item)
        assert record.state["item_positions"][item] is None
        assert env.state["item_positions"][item] == 19
    records = env.history[before:]
    assert [record.load for record in records] == [0, 1, 2, 3, 2, 1]
    for record in records:
        assert record.position == record.next_position == 19
        assert record.cost == pytest.approx(0.1 + 0.2 * record.load)
        assert record.reward == pytest.approx(1 - record.cost)
    assert env.terminated and env.progress == (2, 2, 2)
    assert env.total_reward == pytest.approx(6 - env.total_cost)
    assert not env.available_operations()
    assert not any(record.terminated for record in env.history[:-1])


def test_illegal_collection_wrong_pair_and_wrong_physical_action_do_not_commit():
    env = make_env()
    with pytest.raises(ValueError, match="前置条件"):
        env.start(Operation("Collect", ("a", "c40")))
    navigate(env, 19)
    env.start(Operation("Collect", ("a", "c19")))
    before = snapshot(env)
    with pytest.raises(ValueError, match="INTERACT"):
        env.step(Action.UP)
    assert snapshot(env) == before
    env.step(Action.INTERACT)
    assert env.state["item_positions"]["a"] is None
    before = snapshot(env)
    with pytest.raises(ValueError, match="前置条件"):
        env.start(Operation("Collect", ("a", "c19")))
    assert not env.available_operations("Collect")
    assert snapshot(env) == before
    navigate(env, TARGET_POSITIONS["goalb"])
    before = snapshot(env)
    with pytest.raises(ValueError, match="前置条件"):
        env.start(Operation("Deliver", ("a", "goalb", f"c{env.player_pos}")))
    assert snapshot(env) == before


@pytest.mark.parametrize("order,steps,cost", [("package", 24, 2.76), ("batch", 42, 6.36)])
def test_complete_demo_and_saved_trace_round_trip(tmp_path, order, steps, cost):
    env = make_env(item_cost=0.03)
    events = run_fixed_order(env, order)
    assert len(events) == 6 and env.terminated and len(env.history) == steps
    assert sum(record.action == Action.INTERACT for record in env.history) == 6
    assert env.total_cost == pytest.approx(cost)
    assert env.total_cost == pytest.approx(sum(0.1 + 0.03 * record.load for record in env.history))
    assert env.total_reward == pytest.approx(6 - cost)
    env.save(tmp_path)
    assert {path.name for path in tmp_path.iterdir()} == {"grid_layout.json", "problem.json", "trace.json"}
    data = json.loads((tmp_path / "trace.json").read_text())
    assert "static_facts" not in data and "problem" not in data
    assert data["domain"] == {"name": env.domain.name, "matches": env.domain.matches}
    assert data["initial_state"] == INITIAL_STATE and data["goal"] == env.problem.goal
    assert data["parameters"] == {"step_cost": 0.1, "item_cost": 0.03}
    assert data["total_cost"] == env.total_cost and data["total_reward"] == env.total_reward
    assert data["terminated"] and len(data["steps"]) == steps
    assert any(stored["next_state"]["item_positions"]["a"] is None for stored in data["steps"])
    assert json.loads((tmp_path / "problem.json").read_text()) == env.problem.to_dict()
    for stored, record in zip(data["steps"], env.history):
        assert stored["state"] == record.state and stored["next_state"] == record.next_state
        assert set(stored["state"]) == set(stored["next_state"]) == set(INITIAL_STATE)
        assert stored["operation"] == {"name": record.operation.name, "args": list(record.operation.args)}
        assert stored["action"] == record.action.name and stored["reward"] == record.reward
        assert stored["load"] == sum(progress == 1 for progress in record.state["progress"].values())
        for board in (stored["state"], stored["next_state"]):
            for item, progress in board["progress"].items():
                if progress == 1:
                    assert board["item_positions"][item] is None
        for field in (
            "index",
            "position",
            "next_position",
            "cost",
            "region",
            "movement_region",
            "operation_completed",
            "terminated",
        ):
            assert stored[field] == getattr(record, field)

    restored_map = RoomMap(json.loads((tmp_path / "grid_layout.json").read_text()))
    restored_problem = Problem.from_file(tmp_path / "problem.json")
    restored = DeliveryEnv(restored_map, Domain(data["domain"]["matches"]), restored_problem, **data["parameters"])
    assert restored_problem.initial_state == env.problem.initial_state
    for stored in data["steps"]:
        if restored.operation_completed:
            restored.start(Operation(stored["operation"]["name"], tuple(stored["operation"]["args"])))
        state, reward, terminated, info = restored.step(Action[stored["action"]])
        assert state == stored["next_state"] and reward == stored["reward"]
        assert terminated == stored["terminated"] and info["operation_completed"] == stored["operation_completed"]
    assert restored.state == env.state and restored.history == env.history
    assert restored.total_cost == pytest.approx(cost)
    assert restored.total_reward == pytest.approx(env.total_reward)
    assert env.reset() == restored_problem.initial_state
    assert env.operation_completed and env.region == "all" and not env.history
    assert env.total_cost == env.total_reward == 0


@pytest.mark.parametrize("expected_progress,event_count", [(1, 1), (2, 2)])
def test_partial_goal_stops_trial_at_first_satisfying_state(expected_progress, event_count):
    env = make_env(goal={"a": expected_progress})
    events = run_fixed_order(env)
    assert len(events) == event_count and env.terminated and env.progress == (expected_progress, 0, 0)
    assert env.state["item_positions"]["a"] == (None if expected_progress == 1 else TARGET_POSITIONS["goala"])
    before = snapshot(env)
    with pytest.raises(ValueError, match="已经结束"):
        env.step(Action.INTERACT)
    with pytest.raises(ValueError, match="已经结束"):
        env.start(Operation("Navigate", (f"c{env.player_pos}", "c19")))
    assert snapshot(env) == before
    assert env.total_reward == pytest.approx(event_count - env.total_cost)


def test_empty_goal_terminates_without_any_physical_step():
    env = make_env(goal={})
    assert env.terminated and env.progress == (0, 0, 0)
    assert env.operation_completed and not env.available_operations()
    assert run_fixed_order(env) == []
    before = snapshot(env)
    with pytest.raises(ValueError, match="已经结束"):
        env.begin_region("R1")
    with pytest.raises(ValueError, match="已经结束"):
        env.start(Operation("Navigate", ("c40", "c19")))
    assert snapshot(env) == before
    assert env.reset() == INITIAL_STATE and env.terminated
    assert env.total_cost == env.total_reward == 0 and not env.history


@pytest.mark.parametrize("order", ["package", "batch"])
def test_demo_skips_existing_progress_and_progress_tuple_uses_sorted_matches(order):
    initial = deepcopy(INITIAL_STATE)
    initial["progress"] = {"a": 1, "b": 2, "c": 0}
    initial["item_positions"]["a"] = None
    initial["item_positions"]["b"] = TARGET_POSITIONS["goalb"]
    domain = Domain({"c": "goalc", "b": "goalb", "a": "goala"})
    env = make_env(initial, domain=domain)
    assert env.progress == (1, 2, 0)
    events = run_fixed_order(env, order)
    assert len(events) == 3
    assert {(op.name, op.args[0]) for op in events} == {("Deliver", "a"), ("Collect", "c"), ("Deliver", "c")}
    assert env.terminated and env.progress == (2, 2, 2)
    assert env.problem.initial_state == initial
    assert env.total_reward == pytest.approx(3 - env.total_cost)


def test_door_transfer_is_one_step_and_preserves_bound_navigation():
    env = make_env()
    door = MAP.layout["doors"][0]
    source, target = MAP.cell_ids[tuple(door["from"])], MAP.cell_ids[tuple(door["to"])]
    navigate(env, source)
    operation = Operation("Navigate", (f"c{source}", f"c{target}"))
    env.start(operation)
    before = len(env.history)
    _, reward, terminated, info = env.step(Action[door["action"]])
    assert len(env.history) == before + 1 and env.player_pos == target
    assert env.history[-1].operation is operation and info["operation_completed"] and not terminated
    assert info["record"] == env.history[-1]
    assert abs(MAP.cells[source] - MAP.cells[target]).sum() > 1
    assert reward == pytest.approx(-0.1) and env.progress == (0, 0, 0)


def test_regional_approach_locks_until_explicit_return_across_interactions():
    env = make_env(item_cost=0.03)
    env.begin_region("R1")
    assert not env.history and env.movement_region == "all"
    operation = navigate(env, ITEM_POSITIONS["a"])
    assert env.movement_region == "R1"
    assert env.history[0].movement_region == "all" and env.history[-1].movement_region == "R1"
    assert all(record.region == "R1" and record.operation is operation for record in env.history)
    assert all(
        record.next_position in MAP.region_cells["R1"] for record in env.history if record.movement_region == "R1"
    )
    interact(env, "Collect", "a")
    assert len(env.available_operations("Navigate")) == 27
    outside = Operation("Navigate", (f"c{env.player_pos}", f"c{ITEM_POSITIONS['b']}"))
    assert env.domain.applicable(env.state, outside)
    before = snapshot(env)
    with pytest.raises(ValueError, match="当前区域"):
        env.start(outside)
    assert snapshot(env) == before
    navigate(env, TARGET_POSITIONS["goala"])
    interact(env, "Deliver", "a")
    assert env.region == env.movement_region == "R1"
    before = snapshot(env)
    env.end_region()
    assert env.region == env.movement_region == "all"
    assert snapshot(env)[:-1] == before[:-1]
    assert len(env.available_operations("Navigate")) == 90
    for item, region in [("b", "R2"), ("c", "R3")]:
        env.begin_region(region)
        navigate(env, ITEM_POSITIONS[item])
        interact(env, "Collect", item)
        navigate(env, TARGET_POSITIONS[env.domain.matches[item]])
        interact(env, "Deliver", item)
        env.end_region()
    assert env.terminated


def test_region_start_inside_filters_door_and_cannot_return_mid_operation():
    env = make_env()
    before = snapshot(env)
    with pytest.raises(ValueError, match="未知区域"):
        env.begin_region("missing")
    assert snapshot(env) == before
    navigate(env, ITEM_POSITIONS["a"])
    env.begin_region("R1")
    source = MAP.cell_ids[8, 21]
    navigate(env, source)
    assert Action.RIGHT in MAP.actions(source) and Action.RIGHT not in MAP.actions(source, "R1")
    assert env.start(Operation("Navigate", (f"c{source}", f"c{source}")))
    assert env.movement_region == "R1"
    env.start(Operation("Navigate", (f"c{source}", "c19")))
    before = snapshot(env)
    with pytest.raises(ValueError):
        env.step(Action.RIGHT)
    with pytest.raises(ValueError, match="尚未完成"):
        env.end_region()
    with pytest.raises(ValueError, match="当前操作"):
        env.begin_region("R2")
    assert snapshot(env) == before


def test_navigation_bound_before_collection_still_uses_current_load():
    env = make_env(item_cost=0.2)
    navigate(env, ITEM_POSITIONS["a"])
    operation = Operation("Navigate", (f"c{env.player_pos}", f"c{TARGET_POSITIONS['goala']}"))
    interact(env, "Collect", "a")
    before = len(env.history)
    env.start(operation)
    target = TARGET_POSITIONS["goala"]
    while not env.operation_completed:
        position = env.player_pos
        action = min(MAP.actions(position), key=lambda action: MAP.distances[MAP.move(position, action), target])
        env.step(action)
    assert env.history[before:]
    assert all(record.load == 1 and record.cost == pytest.approx(0.3) for record in env.history[before:])
    assert all(record.operation is operation for record in env.history[before:])
    assert all(record.next_state["item_positions"]["a"] is None for record in env.history[before:])
    assert all(record.state["item_positions"] == record.next_state["item_positions"] for record in env.history[before:])


def test_detours_are_charged_using_actual_physical_steps():
    env = make_env()
    target = ITEM_POSITIONS["a"]
    shortest = MAP.distances[env.player_pos, target]
    env.start(Operation("Navigate", (f"c{env.player_pos}", f"c{target}")))
    env.step(Action.DOWN)
    env.step(Action.UP)
    while not env.operation_completed:
        position = env.player_pos
        action = min(MAP.actions(position), key=lambda action: MAP.distances[MAP.move(position, action), target])
        env.step(action)
    assert len(env.history) == shortest + 2
    assert env.total_cost == pytest.approx(0.1 * (shortest + 2))
    assert env.total_reward == pytest.approx(-env.total_cost)

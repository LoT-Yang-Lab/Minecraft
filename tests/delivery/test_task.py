"""验证配送字典状态、固定动作规则及独立的问题配置。"""

import json
from copy import deepcopy
from dataclasses import FrozenInstanceError

import pytest

from cognitivemap.delivery.task import Domain, Operation, Problem


@pytest.fixture
def state():
    return {
        "player_pos": 40,
        "item_positions": {"a": 19, "b": 43, "c": 79},
        "target_positions": {"goala": 4, "goalb": 64, "goalc": 61},
        "progress": {"a": 0, "b": 0, "c": 0},
    }


@pytest.fixture
def domain():
    return Domain()


def test_operation_keeps_fixed_name_and_is_immutable():
    operation = Operation("Navigate", ("c40", "c19"))
    assert str(operation) == repr(operation) == "Navigate(c40,c19)"
    assert operation == Operation("Navigate", ("c40", "c19"))
    with pytest.raises(FrozenInstanceError):
        operation.name = "Collect"


@pytest.mark.parametrize(
    "operation",
    [
        Operation("navigate", ("c40", "c19")),
        Operation("Fly", ("c40", "c19")),
        Operation("Navigate", ("c40",)),
        Operation("Navigate", ("c40", "c19", "c4")),
        Operation("Collect", ("a",)),
        Operation("Deliver", ("a", "goala")),
    ],
)
def test_unknown_actions_and_wrong_argument_counts_raise_value_error(domain, state, operation):
    with pytest.raises(ValueError):
        domain.applicable(state, operation)
    with pytest.raises(ValueError):
        domain.apply(state, operation)


@pytest.mark.parametrize(
    "operation",
    [Operation("Collect", ("unknown", "c40")), Operation("Deliver", ("a", "unknown", "c40"))],
)
def test_unknown_objects_follow_dictionary_lookup_errors(domain, state, operation):
    with pytest.raises(KeyError):
        domain.applicable(state, operation)


def test_navigation_requires_current_start(domain, state):
    assert domain.applicable(state, Operation("Navigate", ("c40", "c19")))
    assert domain.applicable(state, Operation("Navigate", ("c40", "c40")))
    assert not domain.applicable(state, Operation("Navigate", ("c19", "c4")))
    assert not domain.applicable(state, Operation("Navigate", ("C40", "c19")))


@pytest.mark.parametrize("failed_precondition", ["progress", "item_position", "player_position", "cell"])
def test_collection_requires_every_precondition(domain, state, failed_precondition):
    state["player_pos"] = 19
    operation = Operation("Collect", ("a", "c19"))
    assert domain.applicable(state, operation)
    if failed_precondition == "progress":
        state["progress"]["a"] = 1
        state["item_positions"]["a"] = None
    elif failed_precondition == "item_position":
        state["item_positions"]["a"] = 20
    elif failed_precondition == "player_position":
        state["player_pos"] = 20
    else:
        operation = Operation("Collect", ("a", "c20"))
    assert not domain.applicable(state, operation)


@pytest.mark.parametrize("failed_precondition", ["progress", "pairing", "target_position", "player_position", "cell"])
def test_delivery_requires_every_precondition(domain, state, failed_precondition):
    state["player_pos"] = 4
    state["item_positions"]["a"] = None
    state["progress"]["a"] = 1
    operation = Operation("Deliver", ("a", "goala", "c4"))
    assert domain.applicable(state, operation)
    if failed_precondition == "progress":
        state["progress"]["a"] = 0
        state["item_positions"]["a"] = 4
    elif failed_precondition == "pairing":
        state["target_positions"]["goalb"] = 4
        operation = Operation("Deliver", ("a", "goalb", "c4"))
    elif failed_precondition == "target_position":
        state["target_positions"]["goala"] = 5
    elif failed_precondition == "player_position":
        state["player_pos"] = 5
    else:
        operation = Operation("Deliver", ("a", "goala", "c5"))
    assert not domain.applicable(state, operation)


def test_domain_apply_does_not_recheck_preconditions(domain, state, monkeypatch):
    def unexpected_check(*args):
        pytest.fail("Domain.apply 应直接应用已经由环境入口检查的操作")

    monkeypatch.setattr(domain, "applicable", unexpected_check)
    moved = domain.apply(state, Operation("Navigate", ("c40", "c19")))
    collected = domain.apply(moved, Operation("Collect", ("a", "c19")))
    arrived = domain.apply(collected, Operation("Navigate", ("c19", "c4")))
    delivered = domain.apply(arrived, Operation("Deliver", ("a", "goala", "c4")))
    assert delivered["player_pos"] == delivered["item_positions"]["a"] == 4
    assert delivered["progress"]["a"] == 2


def test_collection_moves_items_into_backpack_and_navigation_preserves_positions(domain, state):
    state["player_pos"] = 19
    state["item_positions"]["b"] = 19
    collected_a = domain.apply(state, Operation("Collect", ("a", "c19")))
    assert collected_a["item_positions"] == {"a": None, "b": 19, "c": 79}
    assert collected_a["progress"] == {"a": 1, "b": 0, "c": 0}
    assert state["item_positions"]["a"] == 19
    collected_b = domain.apply(collected_a, Operation("Collect", ("b", "c19")))
    assert collected_b["item_positions"] == {"a": None, "b": None, "c": 79}
    arrived = domain.apply(collected_b, Operation("Navigate", ("c19", "c4")))
    assert arrived["player_pos"] == 4
    assert arrived["item_positions"] == collected_b["item_positions"]
    delivered = domain.apply(arrived, Operation("Deliver", ("a", "goala", "c4")))
    moved = domain.apply(delivered, Operation("Navigate", ("c4", "c64")))
    assert moved["player_pos"] == 64
    assert moved["item_positions"] == delivered["item_positions"] == {"a": 4, "b": None, "c": 79}
    assert moved["progress"] == {"a": 2, "b": 1, "c": 0}
    assert moved["target_positions"] == state["target_positions"]


def test_progress_prevents_delivery_before_collection_and_repeated_interaction(domain, state):
    state["player_pos"] = state["item_positions"]["a"] = 4
    collect = Operation("Collect", ("a", "c4"))
    deliver = Operation("Deliver", ("a", "goala", "c4"))
    assert not domain.applicable(state, deliver)
    collected = domain.apply(state, collect)
    assert collected["item_positions"]["a"] is None
    assert not domain.applicable(collected, collect)
    assert domain.applicable(collected, deliver)
    delivered = domain.apply(collected, deliver)
    assert delivered["item_positions"]["a"] == 4
    assert not domain.applicable(delivered, collect)
    assert not domain.applicable(delivered, deliver)


def test_same_cell_items_are_collected_and_delivered_individually(domain, state):
    state["player_pos"] = 19
    state["item_positions"]["b"] = 19
    state["target_positions"]["goala"] = state["target_positions"]["goalb"] = 19
    collected = domain.apply(state, Operation("Collect", ("a", "c19")))
    assert collected["progress"] == {"a": 1, "b": 0, "c": 0}
    assert collected["item_positions"] == {"a": None, "b": 19, "c": 79}
    assert domain.applicable(collected, Operation("Collect", ("b", "c19")))
    assert not domain.applicable(collected, Operation("Deliver", ("a", "goalb", "c19")))
    delivered = domain.apply(collected, Operation("Deliver", ("a", "goala", "c19")))
    assert delivered["progress"] == {"a": 2, "b": 0, "c": 0}
    assert delivered["item_positions"]["b"] == 19


def test_every_successor_is_independent_and_preserves_input_and_targets(domain, state):
    original = deepcopy(state)
    moved = domain.apply(state, Operation("Navigate", ("c40", "c19")))
    collected = domain.apply(moved, Operation("Collect", ("a", "c19")))
    arrived = domain.apply(collected, Operation("Navigate", ("c19", "c4")))
    delivered = domain.apply(arrived, Operation("Deliver", ("a", "goala", "c4")))
    assert state == original
    assert moved["progress"]["a"] == 0
    assert collected["player_pos"] == 19
    assert collected["item_positions"]["a"] is None
    assert arrived["progress"]["a"] == 1
    assert arrived["item_positions"]["a"] is None
    for before, after in [(state, moved), (moved, collected), (collected, arrived), (arrived, delivered)]:
        assert before is not after
        for key in ("item_positions", "target_positions", "progress"):
            assert before[key] is not after[key]
        assert after["target_positions"] == original["target_positions"]


def test_navigation_to_same_cell_still_returns_independent_state(domain, state):
    successor = domain.apply(state, Operation("Navigate", ("c40", "c40")))
    assert successor == state
    assert successor is not state
    successor["target_positions"]["goala"] = 5
    assert state["target_positions"]["goala"] == 4


def test_pairing_belongs_to_domain_and_custom_input_is_copied(state):
    state["player_pos"] = 64
    state["item_positions"]["a"] = None
    state["progress"]["a"] = 1
    operation = Operation("Deliver", ("a", "goalb", "c64"))
    matches = {"a": "goalb", "b": "goala", "c": "goalc"}
    domain = Domain(matches)
    matches["a"] = "goala"
    assert not Domain().applicable(state, operation)
    assert domain.applicable(state, operation)
    delivered = domain.apply(state, operation)
    assert delivered["progress"]["a"] == 2
    assert delivered["item_positions"]["a"] == state["target_positions"]["goalb"]
    assert domain.matches["a"] == "goalb"
    assert Domain({}).matches == {}


def test_problem_defaults_to_delivery_of_every_item(state):
    problem = Problem(state)
    assert problem.name == "delivery-task"
    assert problem.initial_state == state
    assert problem.goal == {"a": 2, "b": 2, "c": 2}
    assert set(vars(problem)) == {"name", "initial_state", "goal"}


def test_partial_empty_and_custom_progress_goals(domain, state):
    partial = Problem(state, goal={"a": 2})
    assert not domain.is_goal(state, partial.goal)
    state["progress"]["a"] = 2
    state["item_positions"]["a"] = state["target_positions"]["goala"]
    assert domain.is_goal(state, partial.goal)
    assert not domain.is_goal(state, Problem(state).goal)
    assert domain.is_goal(state, Problem(state, goal={}).goal)
    assert not domain.is_goal(state, {"a": 1})
    state["progress"]["b"] = 1
    state["item_positions"]["b"] = None
    assert domain.is_goal(state, {"a": 2, "b": 1})


def test_problem_initial_state_and_goal_are_deep_copies(state):
    original = deepcopy(state)
    goal = {"a": 2}
    problem = Problem(state, goal, name="partial-delivery")
    state["player_pos"] = 41
    state["item_positions"]["a"] = None
    state["target_positions"]["goala"] = 5
    state["progress"]["a"] = 1
    goal["a"] = 1
    assert problem.initial_state == original
    assert problem.goal == {"a": 2}
    assert problem.name == "partial-delivery"


def test_different_problems_need_no_map_or_spatial_computation(state):
    first = Problem(state)
    second_state = deepcopy(state)
    second_state["player_pos"] = 999
    second_state["item_positions"]["a"] = -1
    second = Problem(second_state)
    assert first.initial_state["player_pos"] == 40
    assert second.initial_state["player_pos"] == 999
    assert second.initial_state["item_positions"]["a"] == -1
    assert not hasattr(first, "map")
    assert not hasattr(second, "map")
    second.initial_state["progress"]["a"] = 1
    second.initial_state["item_positions"]["a"] = None
    assert first.initial_state["progress"]["a"] == 0


def test_problem_uses_progress_items_without_default_domain_dependency():
    state = {
        "player_pos": 3,
        "item_positions": {"parcel": 7},
        "target_positions": {"depot": 8},
        "progress": {"parcel": 0},
    }
    problem = Problem(state)
    domain = Domain({"parcel": "depot"})
    assert problem.goal == {"parcel": 2}
    moved = domain.apply(problem.initial_state, Operation("Navigate", ("c3", "c7")))
    collected = domain.apply(moved, Operation("Collect", ("parcel", "c7")))
    arrived = domain.apply(collected, Operation("Navigate", ("c7", "c8")))
    delivered = domain.apply(arrived, Operation("Deliver", ("parcel", "depot", "c8")))
    assert domain.is_goal(delivered, problem.goal)


def test_problem_json_reading_and_independent_serializable_export(state, tmp_path):
    state["progress"]["a"] = 1
    state["item_positions"]["a"] = None
    original = Problem(state, goal={"a": 2}, name="partial-delivery")
    path = tmp_path / "problem.json"
    path.write_text(json.dumps(original.to_dict()), encoding="utf-8")
    loaded = Problem.from_file(path)
    assert loaded.to_dict() == original.to_dict()
    assert loaded.initial_state["item_positions"]["a"] is None
    exported = loaded.to_dict()
    assert json.loads(json.dumps(exported)) == exported
    exported["initial_state"]["player_pos"] = 41
    exported["initial_state"]["item_positions"]["a"] = 20
    exported["initial_state"]["target_positions"]["goala"] = 5
    exported["initial_state"]["progress"]["a"] = 0
    exported["goal"]["a"] = 1
    assert loaded.initial_state == state
    assert loaded.goal == {"a": 2}
    path.write_text(json.dumps({"initial_state": state}), encoding="utf-8")
    assert Problem.from_file(path).to_dict() == Problem(state).to_dict()

"""验证物理动作、问题配置及真实步骤的数据契约。"""

import json
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict

import pytest

from cognitivemap.delivery.environment import Action, Problem, State, StepRecord


@pytest.fixture
def state():
    """提供三件物品均未取件的完整初态。"""
    return {
        "player_pos": 40,
        "item_positions": {"a": 19, "b": 43, "c": 79},
        "target_positions": {"goala": 4, "goalb": 64, "goalc": 61},
        "progress": {"a": 0, "b": 0, "c": 0},
    }


@pytest.mark.parametrize("kind", ["UP", "DOWN", "LEFT", "RIGHT", "PICKUP", "DELIVER"])
def test_action_is_immutable_and_serializes_kind_and_item(kind):
    """六种动作均保存名称，取送通过物品参数区分。"""
    item = "a" if kind in ("PICKUP", "DELIVER") else None
    action = Action(kind, item)
    assert action == Action(kind, item)
    assert asdict(action) == {"kind": kind, "item": item}
    assert hash(action) == hash(Action(kind, item))
    with pytest.raises(FrozenInstanceError):
        action.kind = "LEFT"


def test_step_record_contains_only_real_transition_data(state):
    """步骤只有真实转移字段，动作可以直接导出为 JSON 对象。"""
    successor = deepcopy(state)
    successor["player_pos"] = 39
    record = StepRecord(0, state, Action("LEFT"), successor, 0.1, -0.1, False)
    data = asdict(record)
    assert set(data) == {"index", "state", "action", "next_state", "cost", "reward", "terminated"}
    assert data["action"] == {"kind": "LEFT", "item": None}
    assert json.loads(json.dumps(data)) == data
    data["state"]["progress"]["a"] = 2
    assert record.state["progress"]["a"] == 0
    assert State is dict


def test_problem_defaults_to_delivery_of_every_item(state):
    """默认问题包含初态物品的送达目标和默认配对。"""
    problem = Problem(state)
    assert problem.name == "delivery-task"
    assert problem.initial_state == state
    assert problem.goal == {"a": 2, "b": 2, "c": 2}
    assert problem.matches == {"a": "goala", "b": "goalb", "c": "goalc"}
    assert set(vars(problem)) == {"name", "initial_state", "goal", "matches"}


def test_problem_copies_initial_state_goal_and_custom_matches(state):
    """构造后修改原始输入不会改写任务配置。"""
    original = deepcopy(state)
    goal = {"a": 1}
    matches = {"a": "goalb", "b": "goala", "c": "goalc"}
    problem = Problem(state, goal, name="partial-delivery", matches=matches)
    state["item_positions"]["a"] = None
    state["target_positions"]["goala"] = 5
    state["progress"]["a"] = 1
    goal["a"] = 2
    matches["a"] = "goala"
    assert problem.initial_state == original
    assert problem.goal == {"a": 1}
    assert problem.matches["a"] == "goalb"
    assert problem.name == "partial-delivery"
    assert Problem(state, goal={}, matches={}).goal == {}
    assert Problem(state, matches={}).matches == {}


def test_problem_accepts_custom_items_without_spatial_computation():
    """问题只保存数据，自定义物品配对和地图坐标交由环境使用。"""
    state = {
        "player_pos": 999,
        "item_positions": {"parcel": -1},
        "target_positions": {"depot": 8},
        "progress": {"parcel": 0},
    }
    problem = Problem(state, matches={"parcel": "depot"})
    assert problem.goal == {"parcel": 2}
    assert problem.matches == {"parcel": "depot"}
    assert problem.initial_state == state
    assert not hasattr(problem, "map")


def test_problem_json_reading_and_independent_export(state, tmp_path):
    """保存后可重建自定义配对，修改导出字典不影响原任务。"""
    state["progress"]["a"] = 1
    state["item_positions"]["a"] = None
    original = Problem(state, goal={"a": 2}, matches={"a": "goalb", "b": "goala", "c": "goalc"})
    path = tmp_path / "problem.json"
    path.write_text(json.dumps(original.to_dict()), encoding="utf-8")
    loaded = Problem.from_file(path)
    assert loaded.to_dict() == original.to_dict()
    exported = loaded.to_dict()
    exported["initial_state"]["progress"]["a"] = 0
    exported["goal"]["a"] = 1
    exported["matches"]["a"] = "goala"
    assert loaded.initial_state == state
    assert loaded.goal == {"a": 2}
    assert loaded.matches["a"] == "goalb"
    path.write_text(json.dumps({"initial_state": state}), encoding="utf-8")
    assert Problem.from_file(path).to_dict() == Problem(state).to_dict()

"""核对 Object 单例对照图的路径来自真实执行，而非开局计划。"""

import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from matplotlib import pyplot as plt

from cognitivemap.agents import ObjectAgent
from cognitivemap.environment import DEFAULT_MAP_PATH, Action, DeliveryEnv, Problem, RoomMap
from script.object_agent import step1_example as example

MAP = RoomMap(json.loads(DEFAULT_MAP_PATH.read_text()))


@pytest.fixture
def args(tmp_path):
    return SimpleNamespace(
        alpha=0.1,
        beta=1.0,
        gamma=0.9,
        arrival_reward=1.0,
        seed=0,
        step_cost=0.1,
        item_cost=0.0,
        learn=False,
        verbose=False,
        data_dir=tmp_path / "data",
        figure_dir=tmp_path / "figures",
    )


def independent_macro_events(steps, schema):
    """只根据真实交互及其后状态恢复边界，不使用搜索结果或 Agent 内部决策。"""
    actions, nodes, pending = [], [], None
    for record in steps:
        kind, item = record["action"]["kind"], record["action"]["item"]
        if kind not in ("PICKUP", "DELIVER"):
            continue
        if schema == "Package":
            if kind == "PICKUP":
                assert pending is None
                pending = item
            else:
                assert item == pending
                pending = None
        actions.append(f"{'CollectItem' if kind == 'PICKUP' else 'DeliverItem'}({item})")
        state = record["next_state"]
        progress = "".join(str(state["progress"][item]) for item in sorted(state["progress"]))
        nodes.append(f"{progress}@{state['player_pos']}")
    assert pending is None
    return actions, nodes


@pytest.mark.parametrize(
    "schema,nodes,edges,steps",
    [
        ("Package", 25, 27, {"optimal": 45, "beam_1": 49, "beam_10": 45}),
        ("Batch", 25, 36, {"optimal": 37, "beam_1": 43, "beam_10": 37}),
    ],
)
def test_fixed_program_comparison_exports_and_plots_actual_paths_on_one_task(
    schema, nodes, edges, steps, args, monkeypatch
):
    state = example.example_state(MAP)
    problem = Problem(state, name="shared-example-test")
    original = deepcopy((problem.to_dict(), state, MAP.layout))
    plot = Mock()
    trajectories = []

    def small_trajectory(env, agent_label, comparison_env=None):
        # 只缩小渲染，不改变真实执行或替换日志；搜索图也仅截获它的真实输入。
        trajectories.append((env, agent_label, comparison_env))
        return plt.figure(figsize=(0.5, 0.5))

    monkeypatch.setattr(example, "plot_search_graph", plot)
    monkeypatch.setattr(example, "plot_delivery", small_trajectory)
    result = example.compare_program(MAP, problem, schema, args, beam_width=1)
    directory = args.data_dir / schema.lower()
    saved_graph = json.loads((directory / "search_graph.json").read_text())
    comparisons = json.loads((directory / "comparison_trials.json").read_text())
    trace = json.loads((directory / "agent_trace.json").read_text())
    assert saved_graph == json.loads(json.dumps(result))
    assert comparisons["task"] == problem.to_dict()
    assert json.loads((directory / "problem.json").read_text()) == problem.to_dict()
    assert len(result["nodes"]) == nodes and len(result["edges"]) == edges
    assert result["schema"] == schema and result["parameters"]["program_control"] == "fixed"
    assert len(comparisons["runs"]) == 3 and len(trajectories) == 1
    expected_probabilities = [1.0, 0.0] if schema == "Package" else [0.0, 1.0]
    assert trace["selection"]["selected"] == schema
    assert trace["selection"]["probabilities"] == expected_probabilities
    assert trace["q_after"] == trace["parameters"]["initial_q"]
    assert not trace["learning"]["updated"]
    assert result["paths"]["agent"] == result["paths"]["beam_1"]

    plot.assert_called_once()
    graph, start, goals, figure_dir, plotted_paths, label = plot.call_args.args
    assert figure_dir == args.figure_dir / schema.lower()
    assert schema in label and problem.name in label
    assert start == ((0, 0, 0), state["player_pos"])
    assert len(graph) == nodes and sum(map(len, graph.values())) == edges
    exported_edges = {
        (edge["source"], edge["target"], edge["program"], edge["item"]): edge["cost"] for edge in result["edges"]
    }
    for run in comparisons["runs"]:
        name = "optimal" if run["beam_width"] is None else f"beam_{run['beam_width']}"
        observed = run["steps"]
        actual = result["paths"][name]
        assert run["schema"] == schema and run["terminated"]
        assert run["selection"]["selected"] == schema
        assert run["selection"]["probabilities"] == expected_probabilities
        assert observed[0]["state"] == problem.initial_state
        assert [record["index"] for record in observed] == list(range(len(observed)))
        assert all(left["next_state"] == right["state"] for left, right in zip(observed, observed[1:]))
        actions, completed_nodes = independent_macro_events(observed, schema)
        assert len(actions) == 6
        assert len(run["decisions"]) == 6 and all(decision["replanned"] for decision in run["decisions"])
        assert actual["actions"] == actions
        assert actual["nodes"] == [result["start"], *completed_nodes]
        assert actual["physical_steps"] == len(observed) == steps[name]
        assert actual["realized_cost"] == pytest.approx(sum(record["cost"] for record in observed))
        assert actual["realized_cost"] == pytest.approx(0.1 * steps[name])
        assert run["total_cost"] == pytest.approx(actual["realized_cost"])
        assert run["total_reward"] == pytest.approx(sum(record["reward"] for record in observed))
        path_cost = 0.0
        for source, target, action in zip(actual["nodes"], actual["nodes"][1:], actions):
            program, item = action[:-1].split("(")
            path_cost += exported_edges[source, target, program, item]
        assert actual["expected_cost"] == pytest.approx(path_cost)
        assert actual["initial_expected_cost"] == pytest.approx(run["initial_plan"]["cost"])
        plotted = plotted_paths[name]
        assert [f"{program}({item})" for program, item, _, _ in plotted] == actions
        assert sum(edge[3] for edge in plotted) == pytest.approx(path_cost)
        assert plotted[-1][2] in goals

    # 独立穷举图内所有完整宏路径，核验“optimal”高亮确实达到图的最小成本。
    pending, complete_costs = [(start, 0.0)], []
    while pending:
        node, cost = pending.pop()
        if node in goals:
            complete_costs.append(cost)
        else:
            pending.extend((edge[2], cost + edge[3]) for edge in graph[node])
    assert len(complete_costs) == (6 if schema == "Package" else 36)
    assert result["minimum_expected_cost"] == pytest.approx(min(complete_costs))
    assert result["paths"]["optimal"]["expected_cost"] == pytest.approx(min(complete_costs))
    primary_env, primary_label, wide_env = trajectories[0]
    assert primary_env.problem.to_dict() == problem.to_dict() and schema in primary_label
    assert len(primary_env.history) == steps["beam_1"]
    assert wide_env is not primary_env
    assert wide_env.problem.to_dict() == primary_env.problem.to_dict()
    assert len(wide_env.history) == steps["beam_10"]
    wide_run = next(run for run in comparisons["runs"] if run["beam_width"] == 10)
    assert [record.action.kind for record in wide_env.history] == [
        record["action"]["kind"] for record in wide_run["steps"]
    ]
    assert (problem.to_dict(), state, MAP.layout) == original


def test_batch_exports_replanned_actual_path_instead_of_initial_plan(args, monkeypatch):
    """独立反例保留开局计划与实际重规划不同的验证，不依赖展示任务恰好发生分歧。"""
    state = {
        "player_pos": 40,
        "item_positions": {"a": 52, "b": 24, "c": 2},
        "target_positions": {"goala": 5, "goalb": 85, "goalc": 3},
        "progress": dict.fromkeys("abc", 0),
    }
    monkeypatch.setattr(example, "plot_search_graph", Mock())
    monkeypatch.setattr(example, "plot_delivery", lambda *args, **kwargs: plt.figure(figsize=(0.5, 0.5)))
    result = example.compare_program(MAP, Problem(state), "Batch", args, beam_width=1)
    actual = result["paths"]["beam_1"]
    # 开局的六段各需 4、8、5、4、3、10 步，重规划将第 4 段缩短为 2 步。
    assert actual["initial_expected_cost"] == pytest.approx(3.4)
    assert actual["expected_cost"] == pytest.approx(3.2)
    assert actual["initial_actions"] != actual["actions"]
    comparisons = json.loads((args.data_dir / "batch/comparison_trials.json").read_text())
    run = next(run for run in comparisons["runs"] if run["beam_width"] == 1)
    actions, nodes = independent_macro_events(run["steps"], "Batch")
    assert actual["actions"] == actions
    assert actual["nodes"] == [result["start"], *nodes]


@pytest.mark.parametrize("schema", ["Package", "Batch"])
def test_path_recovery_requires_complete_legal_history_and_preserves_real_records(schema):
    problem = Problem(example.example_state(MAP))
    env = DeliveryEnv(MAP)
    env.reset(problem)
    agent = ObjectAgent(MAP, seed=0, beam_width=1)
    agent.q[:] = [1000, 0] if schema == "Package" else [0, 1000]
    # 显式绑定任务后建图；真实执行仍由示例自己的 act/step/observe 循环完成。
    agent.reset(problem)
    graph = agent.build_cognitive_map(problem.initial_state, schema=schema)
    start = ((0, 0, 0), problem.initial_state["player_pos"])
    goals = {node for node in graph if node[0] == (2, 2, 2)}
    example.run_task(env, agent)
    original = deepcopy(env.history)
    path = example.recover_search_path(graph, start, goals, env.history)
    assert env.history == original
    assert len(path) == 6
    assert [edge[0] for edge in path] == (
        ["CollectItem", "DeliverItem"] * 3 if schema == "Package" else ["CollectItem"] * 3 + ["DeliverItem"] * 3
    )
    first_pickup = next(index for index, record in enumerate(env.history) if record.action.kind == "PICKUP")
    with pytest.raises(ValueError):
        example.recover_search_path(graph, start, goals, env.history[: first_pickup + 1])
    corrupted = list(env.history)
    first_delivery = next(index for index, record in enumerate(corrupted) if record.action.kind == "DELIVER")
    delivered = corrupted[first_delivery].action.item
    wrong = next(item for item in problem.matches if item != delivered)
    corrupted[first_delivery] = replace(corrupted[first_delivery], action=Action("DELIVER", wrong))
    with pytest.raises(ValueError):
        example.recover_search_path(graph, start, goals, corrupted)
    assert env.history == original


def test_package_recovery_keeps_pickup_when_the_partial_goal_finishes_there():
    state = example.example_state(MAP)
    for item in ("b", "c"):
        state["progress"][item] = 2
        state["item_positions"][item] = state["target_positions"][f"goal{item}"]
    problem = Problem(state, goal={"a": 1})
    agent = ObjectAgent(MAP)
    agent.q[:] = [1000, 0]
    agent.reset(problem)
    graph = agent.build_package_cognitive_map(state)
    start = ((0, 2, 2), state["player_pos"])
    goals = {node for node in graph if node[0][0] == 1}
    env = DeliveryEnv(MAP)
    env.reset(problem)
    example.run_task(env, agent)
    path = example.recover_search_path(graph, start, goals, env.history)
    assert len(path) == 1 and path[0][0:2] == ("CollectItem", "a")
    events = [record.action for record in env.history if record.action.kind in ("PICKUP", "DELIVER")]
    assert events == [Action("PICKUP", "a")]

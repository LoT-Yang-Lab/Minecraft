"""核对 Location 默认示例的真实执行及完整区域调用认知图。"""

import json
from copy import deepcopy
from dataclasses import asdict
from itertools import permutations, product
from unittest.mock import Mock

from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.path import Path
import pytest

from cognitivemap.environment import DEFAULT_MAP_PATH, RoomMap
from script.location_agent import step1_example as example
from script.location_agent.step2_theory import build_regional_call_map


MAP = RoomMap(json.loads(DEFAULT_MAP_PATH.read_text(encoding="utf-8")))
INITIAL_STATE = example.example_state(MAP)


def edge_signatures(edges):
    return {(edge["source"], edge["target"], edge["region"]) for edge in edges}


def independent_event_graph(room_map, problem):
    """从六个事件的完整排列独立判断前提、房间清空与区域清空。"""
    initial, items = problem.initial_state, tuple("abc")
    targets = {
        (program, item): (
            initial["item_positions"][item]
            if program == "CollectItem"
            else initial["target_positions"][problem.matches[item]]
        )
        for program in ("CollectItem", "DeliverItem")
        for item in items
    }
    interactions, calls, legal_orders = set(), set(), 0
    for order in permutations(targets):
        progress = dict.fromkeys(items, 0)
        source = f"000@{initial['player_pos']}"
        call_source, region, room = source, None, None
        candidate_interactions, candidate_calls = set(), set()
        for program, item in order:
            if progress[item] != (0 if program == "CollectItem" else 1):
                break
            position = targets[program, item]
            target_room = room_map.cell_rooms[position]
            target_region = room_map.room_regions[target_room]
            if region is None:
                region = target_region
            if region != target_region or room not in (None, target_room):
                break
            room = target_room
            progress[item] += 1
            target = f"{''.join(str(progress[other]) for other in items)}@{position}"
            candidate_interactions.add((source, target, program, item, region, call_source))
            work_rooms = {
                room_map.cell_rooms[targets["CollectItem" if value == 0 else "DeliverItem", other]]
                for other, value in progress.items()
                if value != 2
            }
            if not any(room_map.room_regions[work_room] == region for work_room in work_rooms):
                candidate_calls.add((call_source, target, region))
                call_source, region, room = target, None, None
            elif room not in work_rooms:
                room = None
            source = target
        else:
            legal_orders += 1
            interactions.update(candidate_interactions)
            calls.update(candidate_calls)
    assert legal_orders > 0
    return interactions, calls


@pytest.fixture(scope="module")
def default_cognitive_map():
    """仅构建理论图，绘图测试无需再执行一次示例或 CLI。"""
    room_map = MAP
    problem = example.Problem(INITIAL_STATE, name="default-example-theory")
    agent = example.LocationAgent(room_map, beam_width=1)
    agent.reset(problem)
    return build_regional_call_map(agent), independent_event_graph(room_map, problem)


def test_default_example_clears_first_room_despite_cheaper_work_elsewhere(tmp_path, monkeypatch):
    directory = tmp_path / "data"
    figure_directory = tmp_path / "figures"
    captured = {}
    original_run_task = example.run_task

    def capture_trial(env, agent, learn=False):
        # 只截获脚本自己执行的同一局，不替换决策、成本或环境记录。
        settlement, searches = original_run_task(env, agent, learn=learn)
        captured.update(env=env, agent=agent, settlement=settlement, searches=searches)
        return settlement, searches

    plot = Mock(side_effect=AssertionError("--no-plot 不应生成轨迹图"))
    plot_map = Mock(side_effect=AssertionError("--no-plot 不应生成认知图"))
    monkeypatch.setattr(example, "run_task", capture_trial)
    monkeypatch.setattr(example, "plot_delivery", plot)
    monkeypatch.setattr(example, "plot_cognitive_map", plot_map)
    monkeypatch.setattr(
        "sys.argv",
        [
            str(example.__file__),
            "--no-plot",
            "--data-dir",
            str(directory),
            "--figure-dir",
            str(figure_directory),
        ],
    )
    original_state = deepcopy(INITIAL_STATE)
    example.main()

    env, agent = captured["env"], captured["agent"]
    state, room_map = env.problem.initial_state, env.map
    assert env.problem.name == "room-commitment-example"
    assert state == original_state == INITIAL_STATE
    assert state["player_pos"] == room_map.cell_ids[tuple(room_map.layout["rooms"]["L0"])] and state[
        "progress"
    ] == dict.fromkeys("abc", 0)
    item_rooms = {item: room_map.cell_rooms[position] for item, position in state["item_positions"].items()}
    first_room = item_rooms["a"]
    assert first_room == item_rooms["b"] != item_rooms["c"]
    assert {room_map.room_regions[room] for room in item_rooms.values()} == {"R1"}
    assert room_map.cell_rooms[state["target_positions"]["goala"]] == first_room
    assert room_map.room_regions[room_map.cell_rooms[state["target_positions"]["goalb"]]] == "R2"
    assert room_map.room_regions[room_map.cell_rooms[state["target_positions"]["goalc"]]] == "R3"

    first_selection = agent.selections[0]
    assert first_selection["q"] == [0.0, 0.0, 0.0]
    assert first_selection["available"] == ["R1"]
    assert first_selection["probabilities"] == [1.0, 0.0, 0.0]
    assert agent.beam_width == 1
    assert agent.decisions[0]["room"] is None
    assert {candidate["room"] for candidate in agent.decisions[0]["candidates"]} == set(item_rooms.values())

    events = [record for record in env.history if record.action.kind in ("PICKUP", "DELIVER")]
    actual_events = [(record.action.kind, record.action.item) for record in events]
    assert env.terminated and env.progress == (2, 2, 2)
    assert len(events) == len(agent.decisions) == len(captured["searches"]) == 6
    assert room_map.cell_rooms[events[0].state["player_pos"]] == first_room
    c_index = actual_events.index(("PICKUP", "c"))
    assert actual_events.index(("DELIVER", "a")) < c_index
    assert actual_events.index(("PICKUP", "b")) < c_index

    cheaper_excluded_work = []
    for decision in agent.decisions[1:c_index]:
        assert decision["room"] == first_room
        assert {candidate["room"] for candidate in decision["candidates"]} == {first_room}
        observed_state = env.history[decision["step"]].state
        work = agent.work_targets(observed_state)
        assert any(target["room"] == first_room for target in work)
        assert any(target["item"] == "c" and target["room"] != first_room for target in work)
        c_cost = agent.representation.mdp.expected_cost(
            observed_state["player_pos"],
            state["item_positions"]["c"],
            step_cost=agent.step_cost,
            item_cost=agent.item_cost,
            load=decision["load"],
            region="R1",
            interaction_steps=1,
        )
        cheaper_excluded_work.append(c_cost < decision["selected"]["cost"])
    assert any(cheaper_excluded_work), "示例必须真实展示更便宜的外房工作被房间承诺排除"
    assert agent.decisions[c_index]["room"] is None

    # 每次搜索只执行首条取送边；状态、执行事件和搜索日志必须对应同一局。
    for event, decision, search in zip(events, agent.decisions, captured["searches"]):
        before = env.history[decision["step"]].state
        selected = decision["selected"]
        assert decision["player_pos"] == before["player_pos"]
        assert decision["progress"] == before["progress"]
        assert decision["replanned"]
        assert search["step"] == decision["step"]
        assert search["region"] == decision["region"] and search["room"] == decision["room"]
        assert search["path"][0][0:2] == (selected["program"], selected["item"])
        assert selected["program"] == ("CollectItem" if event.action.kind == "PICKUP" else "DeliverItem")
        assert selected["item"] == event.action.item
        assert selected["target"] == event.next_state["player_pos"]
    assert [record.index for record in env.history] == list(range(len(env.history)))
    assert all(left.next_state == right.state for left, right in zip(env.history, env.history[1:]))
    assert agent.region_calls[0]["start_step"] == 0
    assert agent.region_calls[-1]["end_step"] == len(env.history)
    assert all(
        left["end_step"] == right["start_step"] for left, right in zip(agent.region_calls, agent.region_calls[1:])
    )
    assert captured["settlement"]["completed"] and not captured["settlement"]["updated"]
    assert captured["settlement"]["return"] == pytest.approx(env.total_reward)
    assert agent.q.tolist() == [0.0, 0.0, 0.0]

    saved_trace = json.loads((directory / "trace.json").read_text())
    saved_agent = json.loads((directory / "agent_trace.json").read_text())
    assert json.loads((directory / "problem.json").read_text()) == env.problem.to_dict()
    assert saved_trace["initial_state"] == state
    assert saved_trace["terminated"]
    assert saved_trace["steps"] == json.loads(json.dumps([asdict(record) for record in env.history]))
    assert saved_trace["total_cost"] == pytest.approx(sum(record.cost for record in env.history))
    assert saved_trace["total_reward"] == pytest.approx(env.total_reward)
    for name in ("selections", "decisions", "region_calls", "action_schemas"):
        assert saved_agent[name] == json.loads(json.dumps(getattr(agent, name)))
    assert saved_agent["searches"] == json.loads(json.dumps(captured["searches"]))
    assert saved_agent["learning"] == captured["settlement"]
    assert saved_agent["parameters"]["seed"] == 0
    assert saved_agent["parameters"]["beam_width"] == 1
    assert saved_agent["parameters"]["initial_q"] == saved_agent["q_after"] == [0.0, 0.0, 0.0]
    assert not saved_agent["parameters"]["learning"]

    # B=1 的一次真实执行只走三条宏边；理论仍须保留另一种区域执行顺序。
    saved_map = json.loads((directory / "region_cognitive_map.json").read_text())
    assert saved_map["task_id"] == env.problem.name
    assert saved_map["items"] == list("abc")
    assert saved_map["root"] == f"000@{INITIAL_STATE['player_pos']}"
    assert len(saved_map["projection"]["nodes"]) == len(saved_map["projection"]["edges"]) == 5
    assert set(saved_map["projection"]["nodes"]) == {"000", "211", "221", "212", "222"}
    theoretical = edge_signatures(saved_map["projection"]["edges"])
    assert theoretical == {
        ("000", "211", "R1"),
        ("211", "221", "R2"),
        ("211", "212", "R3"),
        ("221", "222", "R3"),
        ("212", "222", "R2"),
    }
    nodes = {node["id"]: node for node in saved_map["nodes"]}
    first_call_ends = [
        nodes[edge["target"]]
        for edge in saved_map["edges"]
        if edge["source"] == saved_map["root"] and edge["region"] == "R1"
    ]
    assert {node["progress"] for node in first_call_ends} == {"211"}
    assert {node["position"] for node in first_call_ends} == {
        state["item_positions"]["b"],
        state["item_positions"]["c"],
        state["target_positions"]["goala"],
    }
    observed = edge_signatures(saved_map["observed_edges"])
    assert len(observed) == len(saved_map["observed_edges"]) == len(agent.region_calls) == 3
    assert observed < theoretical
    assert observed == {
        (
            "".join(str(call["start_state"]["progress"][item]) for item in "abc"),
            "".join(str(call["end_state"]["progress"][item]) for item in "abc"),
            call["region"],
        )
        for call in agent.region_calls
    }
    plot.assert_not_called()
    plot_map.assert_not_called()
    assert not figure_directory.exists()
    assert not (directory / "comparison_trials.json").exists()


@pytest.mark.parametrize("primary_width", [1, 10, 3, None])
def test_example_exports_independent_beam_comparisons_without_changing_primary_run(
    primary_width, tmp_path, monkeypatch
):
    """主运行可指定其他束宽；三列图仍固定B=1/B=10且各自从同一个开局Q开始。"""
    directory, figure_directory = tmp_path / "data", tmp_path / "figures"
    actual_runs, rendered = {}, {}
    original_run_task = example.run_task
    original_plot_delivery = example.plot_delivery

    def capture_run(env, agent, learn=False, verbose=True):
        # 直接执行真实Agent，只截获输入和完整输出，不用预测路径冒充实际日志。
        initial = deepcopy(env.state)
        initial_q = agent.q.tolist()
        initial_rng = deepcopy(agent.rng.bit_generator.state)
        settlement, searches = original_run_task(env, agent, learn=learn, verbose=verbose)
        assert agent.beam_width not in actual_runs
        actual_runs[agent.beam_width] = (env, agent, settlement, searches, initial, initial_q, initial_rng)
        return settlement, searches

    def capture_plot(env, agent_label, comparison_env):
        rendered.update(env=env, comparison_env=comparison_env, label=agent_label)
        figure = original_plot_delivery(env, agent_label, comparison_env)
        rendered["figure"] = figure
        rendered["patch_counts"] = [len(axis.patches) for axis in figure.axes]
        return figure

    monkeypatch.setattr(example, "run_task", capture_run)
    monkeypatch.setattr(example, "plot_delivery", capture_plot)
    monkeypatch.setattr(example, "plot_cognitive_map", lambda graph: example.plt.figure(figsize=(0.5, 0.5)))
    monkeypatch.setattr(
        "sys.argv",
        [
            str(example.__file__),
            "--beam-width",
            "none" if primary_width is None else str(primary_width),
            "--learn",
            "--data-dir",
            str(directory),
            "--figure-dir",
            str(figure_directory),
        ],
    )
    example.main()

    assert set(actual_runs) == {primary_width, 1, 10}
    env1, agent1 = actual_runs[1][:2]
    env10, agent10 = actual_runs[10][:2]
    assert rendered["env"] is env1 and rendered["comparison_env"] is env10
    assert rendered["label"] == "Location"
    assert env1 is not env10 and agent1 is not agent10
    assert agent1.rng is not agent10.rng
    assert env1.history is not env10.history and agent1.decisions is not agent10.decisions
    assert actual_runs[1][4:] == actual_runs[10][4:]
    assert actual_runs[1][4] == INITIAL_STATE
    assert actual_runs[1][5] == actual_runs[10][5] == [0.0, 0.0, 0.0]
    axes = rendered["figure"].axes
    assert [len(axis.patches) for axis in axes] == rendered["patch_counts"]
    for axis, (env, agent) in zip(axes[:3], [(env1, agent1), (env1, agent1), (env10, agent10)]):
        first_region = agent.region_calls[0]["region"]
        event = next(record for record in env.history if record.action.kind in ("PICKUP", "DELIVER"))
        first_room = env.map.cell_rooms[event.next_state["player_pos"]]
        selected = {
            patch.get_gid() for patch in axis.patches if patch.get_edgecolor()[:3] == pytest.approx(to_rgb("#00765a"))
        }
        assert selected == {f"region-{first_region}", f"room-{first_room}"}
        first_labels = [text.get_gid() for text in axis.texts if text.get_text().endswith(" · first")]
        assert first_labels == [f"label-{first_room}"]

    saved = json.loads((directory / "comparison_trials.json").read_text())
    assert saved["primary_beam_width"] == primary_width
    assert saved["task"] == env1.problem.to_dict() == env10.problem.to_dict()
    assert saved["parameters"]["initial_q"] == [0.0, 0.0, 0.0]
    assert saved["parameters"]["learning"] and saved["parameters"]["seed"] == 0
    assert [run["beam_width"] for run in saved["runs"]] == [1, 10]
    for run in saved["runs"]:
        env, agent, settlement, searches = actual_runs[run["beam_width"]][:4]
        assert run["terminated"] and env.terminated
        assert run["steps"] == json.loads(json.dumps([asdict(record) for record in env.history]))
        assert run["total_cost"] == pytest.approx(env.total_cost)
        assert run["total_reward"] == pytest.approx(env.total_reward)
        assert run["learning"] == settlement and run["learning"]["q_before"] == [0.0, 0.0, 0.0]
        assert run["learning"]["updated"] and run["q_after"] == agent.q.tolist()
        assert run["searches"] == json.loads(json.dumps(searches))
        for field in ("selections", "decisions", "region_calls", "action_schemas"):
            assert run[field] == json.loads(json.dumps(getattr(agent, field)))

    # 单独的trace/agent_trace仍由CLI主束宽产生，不会被绘图对照覆盖。
    primary_env, primary_agent = actual_runs[primary_width][:2]
    primary_trace = json.loads((directory / "trace.json").read_text())
    primary_agent_trace = json.loads((directory / "agent_trace.json").read_text())
    assert primary_trace["steps"] == json.loads(json.dumps([asdict(record) for record in primary_env.history]))
    assert primary_agent_trace["parameters"]["beam_width"] == primary_width
    assert primary_agent_trace["q_after"] == primary_agent.q.tolist()
    assert (figure_directory / "task_trajectory.png").exists()
    assert (figure_directory / "cognitive_map.png").exists()


def test_single_interaction_projection_preserves_all_legal_room_committed_orders(default_cognitive_map):
    graph, (expected_interactions, expected_calls) = default_cognitive_map
    assert {
        (edge["source"], edge["target"], edge["program"], edge["item"], edge["region"], edge["call_source"])
        for edge in graph["interaction_edges"]
    } == expected_interactions
    assert edge_signatures(graph["edges"]) == expected_calls
    expected_projection = {
        (source.split("@")[0], target.split("@")[0], program, item, region)
        for source, target, program, item, region, _ in expected_interactions
    }
    projection = graph["interaction_projection"]
    assert {
        (edge["source"], edge["target"], edge["program"], edge["item"], edge["region"]) for edge in projection["edges"]
    } == expected_projection
    assert set(projection["nodes"]) == {node for edge in expected_projection for node in edge[:2]}

    # 先取 a 后，L1 仍有 b 与 a 的送件工作；此时不得提前转去 L3 取 c。
    after_a = {(target, program, item) for source, target, program, item, _ in expected_projection if source == "100"}
    assert after_a == {("110", "CollectItem", "b"), ("200", "DeliverItem", "a")}
    # 反向顺序先取 c、再进 L1 取 a 仍合法，不能因此删掉 101 节点。
    assert "101" in projection["nodes"]
    assert edge_signatures(graph["projection"]["edges"]) == {
        (source.split("@")[0], target.split("@")[0], region) for source, target, region in expected_calls
    }


def test_cognitive_map_three_panels_show_theoretical_actions_independent_of_observed_edges(default_cognitive_map):
    graph, (expected_interactions, expected_calls) = default_cognitive_map
    basic_nodes = {"".join(map(str, progress)) for progress in product(range(3), repeat=3)}
    basic_edges = {
        (source, source[:index] + str(int(stage) + 1) + source[index + 1 :])
        for source in basic_nodes
        for index, stage in enumerate(source)
        if stage != "2"
    }
    active = {
        (source.split("@")[0], target.split("@")[0]): program
        for source, target, program, _, _, _ in expected_interactions
    }
    action_regions = {
        (edge["source"], edge["target"]): edge["region"] for edge in graph["interaction_projection"]["edges"]
    }
    assert len(active) == len(action_regions) == 20
    regional_edges = {(source.split("@")[0], target.split("@")[0], region) for source, target, region in expected_calls}

    def arrows(axis):
        return [patch for patch in axis.patches if isinstance(patch, FancyArrowPatch)]

    def semantics(figure):
        return [
            (
                [
                    (
                        patch.get_gid(),
                        patch.get_edgecolor(),
                        patch.get_linewidth(),
                        patch.get_linestyle(),
                        patch.get_alpha(),
                    )
                    for patch in arrows(axis)
                ],
                [(text.get_text(), text.get_position(), text.get_color()) for text in axis.texts],
            )
            for axis in figure.axes
        ]

    figure = example.plot_cognitive_map(graph)
    try:
        assert len(figure.axes) == 3
        left, middle, right = figure.axes
        assert middle.get_title(loc="left").split() == ["b", "Action", "regions"]
        assert right.get_title(loc="left").split() == ["c", "Regional", "calls"]
        assert {text.get_text() for text in left.texts} & basic_nodes == basic_nodes
        left_arrows = arrows(left)
        assert len(left_arrows) == len(basic_edges) == 54
        assert {patch.get_gid() for patch in left_arrows} == {f"{source}->{target}" for source, target in basic_edges}
        for patch in left_arrows:
            key = tuple(patch.get_gid().split("->"))
            program = active.get(key)
            color = "#0072B2" if program == "CollectItem" else "#E69F00" if program == "DeliverItem" else "#D8DEE5"
            assert patch.get_edgecolor()[:3] == pytest.approx(to_rgb(color))

        region_colors = {"R1": "#009E73", "R2": "#0072B2", "R3": "#E69F00"}
        # 前两列共享完整基础图，只允许合法取送边的着色方式不同。
        assert {
            text.get_text(): (text.get_position(), text.get_color())
            for text in middle.texts
            if text.get_text() in basic_nodes
        } == {
            text.get_text(): (text.get_position(), text.get_color())
            for text in left.texts
            if text.get_text() in basic_nodes
        }
        assert len(left.collections) == len(middle.collections) == len(basic_nodes) == 27
        for left_node, middle_node in zip(left.collections, middle.collections):
            assert middle_node.get_offsets().data == pytest.approx(left_node.get_offsets().data)
            assert middle_node.get_sizes() == pytest.approx(left_node.get_sizes())
            assert middle_node.get_facecolors() == pytest.approx(left_node.get_facecolors())
            assert middle_node.get_edgecolors() == pytest.approx(left_node.get_edgecolors())
            assert middle_node.get_linewidths() == pytest.approx(left_node.get_linewidths())
        middle_arrows = arrows(middle)
        assert len(middle_arrows) == len(left_arrows) == 54
        assert [patch.get_gid() for patch in middle_arrows] == [patch.get_gid() for patch in left_arrows]
        for left_edge, middle_edge in zip(left_arrows, middle_arrows):
            left_path, middle_path = left_edge.get_path(), middle_edge.get_path()
            assert middle_path.codes.tolist() == left_path.codes.tolist()
            visible = left_path.codes != Path.CLOSEPOLY
            assert middle_path.vertices[visible] == pytest.approx(left_path.vertices[visible])
            assert middle_edge.get_linewidth() == left_edge.get_linewidth()
            assert middle_edge.get_linestyle() == left_edge.get_linestyle()
            assert middle_edge.get_alpha() == left_edge.get_alpha()
            key = tuple(middle_edge.get_gid().split("->"))
            region = action_regions.get(key)
            color = region_colors[region] if region else "#D8DEE5"
            assert middle_edge.get_edgecolor()[:3] == pytest.approx(to_rgb(color))

        right_arrows = arrows(right)
        assert len(right_arrows) == len(regional_edges) == 5
        assert {patch.get_gid() for patch in right_arrows} == {
            f"{source}->{target}:{region}" for source, target, region in regional_edges
        }
        assert len({patch.get_linewidth() for patch in right_arrows}) == 1
        assert all(patch.get_linestyle() in ("solid", "-") for patch in right_arrows)
        for patch in right_arrows:
            region = patch.get_gid().rsplit(":", 1)[1]
            assert patch.get_edgecolor()[:3] == pytest.approx(to_rgb(region_colors[region]))
        assert len([patch for patch in right.patches if isinstance(patch, Circle)]) == 5
        assert {text.get_text() for text in right.texts} & basic_nodes == {"000", "211", "221", "212", "222"}

        expected = semantics(figure)
        for observed in (None, [{"source": "wrong", "target": "wrong", "region": "not-a-region"}]):
            changed = deepcopy(graph)
            if observed is None:
                changed.pop("observed_edges")
            else:
                changed["observed_edges"] = observed
            changed_figure = example.plot_cognitive_map(changed)
            try:
                assert semantics(changed_figure) == expected
            finally:
                example.plt.close(changed_figure)
    finally:
        example.plt.close(figure)


def test_regional_call_map_is_pure_query_independent_of_live_context_and_search(monkeypatch):
    room_map = MAP
    problem = example.Problem(INITIAL_STATE, name="pure-regional-map-query")
    env = example.DeliveryEnv(room_map)
    env.reset(problem)
    agent = example.LocationAgent(room_map, beam_width=1)
    agent.q[:] = [4.0, 1.0, -2.0]
    agent.reset(problem)
    _, _, _, info = env.step(agent.act(env.state))
    agent.observe(info["record"])
    assert agent.region == "R1" and agent.region_calls[-1]["end_state"] is None

    state_before = deepcopy(env.state)
    problem_before = deepcopy(problem.to_dict())
    environment_before = deepcopy((env.history, env.total_cost, env.total_reward, env.terminated))
    q_before, trial_q_before = agent.q.tolist(), agent._trial_q.tolist()
    rng_before = deepcopy(agent.rng.bit_generator.state)
    names = (
        "region",
        "room",
        "_previous_region",
        "_processed_interaction",
        "last_interaction",
        "records",
        "selections",
        "decisions",
        "region_calls",
        "action_schemas",
        "planning",
        "learning",
        "ground_action",
        "_plan_queue",
        "_pending_action",
        "_last_state",
        "terminated",
    )
    agent_before = deepcopy({name: getattr(agent, name) for name in names})
    search = Mock(side_effect=AssertionError("理论区域图应枚举全部合法叶节点，不应调用束搜索"))
    monkeypatch.setattr(agent, "search", search)

    graph = build_regional_call_map(agent)

    assert graph["root"] == f"000@{INITIAL_STATE['player_pos']}"
    assert edge_signatures(graph["projection"]["edges"]) == {
        ("000", "211", "R1"),
        ("211", "221", "R2"),
        ("211", "212", "R3"),
        ("221", "222", "R3"),
        ("212", "222", "R2"),
    }
    assert graph["observed_edges"] == []
    assert env.state == state_before
    assert problem.to_dict() == problem_before
    assert (env.history, env.total_cost, env.total_reward, env.terminated) == environment_before
    assert agent.q.tolist() == q_before and agent._trial_q.tolist() == trial_q_before
    assert agent.rng.bit_generator.state == rng_before
    assert {name: getattr(agent, name) for name in names} == agent_before
    search.assert_not_called()


@pytest.mark.parametrize("all_work_in_first_region, expected", [(False, "100"), (True, "222")])
def test_regional_call_endpoints_follow_task_layout(all_work_in_first_region, expected):
    room_map = MAP
    state = deepcopy(INITIAL_STATE)
    item_rooms = ("L1", "L2", "L3") if all_work_in_first_region else ("L1", "L4", "L7")
    goal_rooms = ("L1", "L2", "L3") if all_work_in_first_region else ("L5", "L6", "L8")
    state["item_positions"] = {
        item: room_map.room_cells[room][index] for index, (item, room) in enumerate(zip("abc", item_rooms))
    }
    state["target_positions"] = {
        f"goal{item}": room_map.room_cells[room][8 - index] for index, (item, room) in enumerate(zip("abc", goal_rooms))
    }
    agent = example.LocationAgent(room_map)
    agent.reset(example.Problem(state, name=f"regional-endpoint-{expected}"))

    graph = build_regional_call_map(agent)

    first_region_edges = {
        (source, target, region)
        for source, target, region in edge_signatures(graph["projection"]["edges"])
        if source == "000" and region == "R1"
    }
    assert first_region_edges == {("000", expected, "R1")}
    assert graph["observed_edges"] == []

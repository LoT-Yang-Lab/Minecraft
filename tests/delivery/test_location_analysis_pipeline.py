"""验证位置导向专用循环任务，以及真实轨迹到认知地图的完整分析链。"""

from argparse import Namespace
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import pytest

from cognitivemap.delivery.environment import RoomMap
from script.location_agent.step2_theory import generate_theory
from script.location_agent.step3_generate_tasks import generate_tasks, prepare_tasks
from script.location_agent.step4_collect_trials import collect_trials
from script.location_agent.step5_reconstruct_map import rebuild_analysis


ROOT = Path(__file__).resolve().parents[2]
LAYOUT = ROOT / "data/maps/rooms_pddl_001/grid_layout.json"
MAP = RoomMap(json.loads(LAYOUT.read_text(encoding="utf-8")))
LEVELS = ("full", "compressed")


def test_generated_tasks_are_independent_reproducible_document_cycles():
    tasks = generate_tasks(MAP)
    rows = [task.to_dict() for task in tasks]
    assert len(rows) == 100
    assert rows == [task.to_dict() for task in generate_tasks(MAP, count=100, seed=20261119)]
    assert rows != [task.to_dict() for task in generate_tasks(MAP, count=100, seed=20261120)]
    assert len({task.name for task in tasks}) == 100

    signatures = set()
    room_choices = {entity: set() for entity in ("a", "b", "c", "goala", "goalb", "goalc")}
    for task in tasks:
        state = task.initial_state
        center = tuple(MAP.layout["rooms"][MAP.layout["player_room"]])
        assert tuple(MAP.cells[state["player_pos"]]) == center
        assert state["progress"] == {"a": 0, "b": 0, "c": 0}
        assert task.goal == {"a": 2, "b": 2, "c": 2}
        positions = {**state["item_positions"], **state["target_positions"]}
        assert len(set(positions.values())) == 6
        assert state["player_pos"] not in positions.values()
        for item, pickup, dropoff in (("a", "R1", "R2"), ("b", "R2", "R3"), ("c", "R3", "R1")):
            assert MAP.room_regions[MAP.cell_rooms[positions[item]]] == pickup
            assert MAP.room_regions[MAP.cell_rooms[positions[f"goal{item}"]]] == dropoff
        for entity, position in positions.items():
            room_choices[entity].add(MAP.cell_rooms[position])
        signatures.add(tuple(positions[entity] for entity in sorted(positions)))
    assert len(signatures) == 100
    # 每个对象均实际跨越本区三个房间，不能只对同一盘面重复改种子。
    assert all(len(rooms) == 3 for rooms in room_choices.values())


def test_generated_problems_do_not_share_mutable_state():
    first, second = generate_tasks(MAP, count=2)
    preserved = second.to_dict()
    first.initial_state["progress"]["a"] = 2
    first.initial_state["target_positions"]["goala"] = -1
    assert second.to_dict() == preserved
    assert generate_tasks(MAP, count=1)[0].initial_state["progress"]["a"] == 0


def read_jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def edge_keys(edges):
    return {(edge["source"], edge["target"], edge["region"]) for edge in edges}


@pytest.fixture(scope="module")
def small_analysis(tmp_path_factory):
    directory = tmp_path_factory.mktemp("location-cycle-analysis")
    args = Namespace(
        layout=LAYOUT,
        tasks=3,
        task_seed=20261119,
        repeats=2,
        seed=7,
        alpha=0.1,
        beta=1.0,
        gamma=0.9,
        arrival_reward=1.0,
        step_cost=0.1,
        item_cost=0.03,
        data_dir=directory / "data",
        figure_dir=directory / "figures",
        rebuild_only=False,
    )
    prepare_tasks(args)
    generate_theory(args.data_dir)
    collect_trials(args.data_dir)
    source_paths = [
        args.data_dir / name
        for name in ("configuration.json", "tasks.jsonl", "theoretical_graphs.jsonl.gz", "trials.jsonl.gz")
    ]
    source_hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
    summary = rebuild_analysis(args.data_dir)
    return args, summary, source_hashes


def test_pipeline_records_true_independent_trials_without_learning(small_analysis):
    args, summary, _ = small_analysis
    tasks = read_jsonl(args.data_dir / "tasks.jsonl")
    trials = read_jsonl(args.data_dir / "trials.jsonl.gz")
    theories = read_jsonl(args.data_dir / "theoretical_graphs.jsonl.gz")
    assert len(tasks) == len(theories) == args.tasks
    assert Counter(trial["task_id"] for trial in trials) == {task["name"]: args.repeats for task in tasks}
    assert len({trial["trial_id"] for trial in trials}) == len(trials)
    assert len({trial["seed"] for trial in trials}) == len(trials)
    assert summary["configuration"]["learning"] is False
    assert summary["totals"]["trials"] == summary["totals"]["completed"] == args.tasks * args.repeats

    for trial in trials:
        steps, settlement = trial["steps"], trial["settlement"]
        assert trial["terminated"] is True
        assert settlement["updated"] is False
        assert settlement["q_before"] == settlement["q_after"] == [0.0, 0.0, 0.0]
        assert trial["total_steps"] == len(steps)
        assert trial["total_cost"] == pytest.approx(sum(step["cost"] for step in steps))
        assert trial["total_reward"] == pytest.approx(sum(step["reward"] for step in steps))
        assert settlement["return"] == pytest.approx(trial["total_reward"])
        assert sum(settlement["returns"].values()) == pytest.approx(trial["total_reward"])
        assert sum(step["action"]["kind"] in ("PICKUP", "DELIVER") for step in steps) == 6
        assert trial["total_reward"] == pytest.approx(6 - trial["total_cost"])
        for before, after in zip(steps, steps[1:]):
            assert before["next_state"] == after["state"]
        for step in steps:
            load = sum(value == 1 for value in step["state"]["progress"].values())
            assert step["cost"] == pytest.approx(args.step_cost + args.item_cost * load)
            assert set(step) == {"index", "state", "action", "next_state", "cost", "reward", "terminated"}
            assert set(step["action"]) == {"kind", "item"}
        assert all(call["region"] in ("R1", "R2", "R3") for call in trial["region_calls"])
        assert sum(call["end_step"] - call["start_step"] for call in trial["region_calls"]) == len(steps)
        assert {schema["name"] for schema in trial["action_schemas"]} == {"Navigate", "Pickup", "Deliver"}
        for selection in trial["selections"]:
            assert selection["q"] == [0.0, 0.0, 0.0]


def test_rebuild_preserves_sources_and_compares_with_the_same_task(small_analysis):
    args, _, source_hashes = small_analysis
    summary = rebuild_analysis(args.data_dir)
    assert {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_hashes} == source_hashes
    theories = read_jsonl(args.data_dir / "theoretical_graphs.jsonl.gz")
    empirical = read_jsonl(args.data_dir / "empirical_graphs.jsonl.gz")
    comparisons = json.loads((args.data_dir / "comparisons.json").read_text(encoding="utf-8"))
    assert [row["task_id"] for row in theories] == [row["task_id"] for row in empirical]
    assert [row["task_id"] for row in theories] == [row["task_id"] for row in comparisons]
    for theory, observed, comparison in zip(theories, empirical, comparisons):
        assert comparison["execution_audit"]["issues"] == []
        assert observed["incomplete_trials"] == []
        for level in LEVELS:
            expected_ids = {edge["id"] for edge in theory["graphs"][level]["edges"]}
            actual_ids = {edge["id"] for edge in observed["graphs"][level]["edges"]}
            result = comparison["by_level"][level]
            assert set(result["missing_policy_edges"]) | set(result["missing_nonpolicy_edges"]) == (
                expected_ids - actual_ids
            )
            assert set(result["full_state"]["illegal_edges"]) == actual_ids - expected_ids == set()
            assert result["policy_consistency"] == 1
    for level, result in summary["by_level"].items():
        projection = result["projection"]
        theoretical = edge_keys(projection["theoretical_edges"])
        actual = edge_keys(projection["observed_edges"])
        assert actual <= theoretical
        assert result["totals"]["edge_coverage"] == pytest.approx(len(actual) / len(theoretical))
        # 小样本只要求正确保留缺失项，不要求采样覆盖率达到100%。
        assert 0 < result["totals"]["edge_coverage"] <= 1


def test_aggregate_scope_missing_sets_and_edge_sources_match_physical_logs(small_analysis):
    args, summary, _ = small_analysis
    tasks = read_jsonl(args.data_dir / "tasks.jsonl")
    trials = read_jsonl(args.data_dir / "trials.jsonl.gz")
    scope = summary["scope"]
    assert scope["name"] == "aggregate_cyclic_progress_projection"
    assert scope["task_count"] == len(tasks)
    assert scope["trial_count"] == len(trials)
    assert scope["repeats"] == args.repeats
    assert scope["task_ids"] == [task["name"] for task in tasks]

    def progress(state):
        return "".join(str(state["progress"][item]) for item in "abc")

    # 从物理反馈提取事件，从实际调用区间提取区域段；不读取理论边或候选记录。
    evidence = {level: defaultdict(Counter) for level in LEVELS}
    for trial in trials:
        identity = trial["task_id"], trial["trial_id"]
        event_edges, regional_edges = [], []
        for call in trial["region_calls"]:
            region = call["region"]
            segment = trial["steps"][call["start_step"] : call["end_step"]]
            event_edges.extend(
                (progress(step["state"]), progress(step["next_state"]), region)
                for step in segment
                if step["action"]["kind"] in ("PICKUP", "DELIVER")
                and step["state"]["progress"] != step["next_state"]["progress"]
            )
            regional_edges.append((progress(segment[0]["state"]), progress(segment[-1]["next_state"]), region))
        for level, keys in (("full", event_edges), ("compressed", regional_edges)):
            for key, count in Counter(keys).items():
                evidence[level][key][identity] += count

    for level, result in summary["by_level"].items():
        projection, comparison = result["projection"], result["comparison"]
        theory_nodes, observed_nodes = set(projection["theoretical_nodes"]), set(projection["observed_nodes"])
        theory_edges, observed_edges = edge_keys(projection["theoretical_edges"]), edge_keys(
            projection["observed_edges"]
        )
        assert set(comparison["missing_nodes"]) == theory_nodes - observed_nodes
        assert set(comparison["extra_nodes"]) == observed_nodes - theory_nodes
        assert edge_keys(comparison["missing_edges"]) == theory_edges - observed_edges
        assert edge_keys(comparison["extra_edges"]) == observed_edges - theory_edges
        assert comparison["exact_match"] == (theory_nodes == observed_nodes and theory_edges == observed_edges)
        assert observed_edges == set(evidence[level])
        coverage = result["coverage"]
        assert [row["trial"] for row in coverage] == list(range(1, len(trials) + 1))
        assert [row["edge_count"] for row in coverage] == sorted(row["edge_count"] for row in coverage)
        for row in coverage:
            assert row["theoretical_node_count"] == len(theory_nodes)
            assert row["theoretical_edge_count"] == len(theory_edges)
            assert row["node_coverage"] == pytest.approx(row["node_count"] / len(theory_nodes))
            assert row["edge_coverage"] == pytest.approx(row["edge_count"] / len(theory_edges))
        assert coverage[-1]["node_count"] == len(observed_nodes)
        assert coverage[-1]["edge_count"] == len(observed_edges)
        for edge in projection["observed_edges"]:
            key = edge["source"], edge["target"], edge["region"]
            recorded = Counter(
                {(source["task_id"], source["trial_id"]): source["count"] for source in edge["source_trials"]}
            )
            assert recorded == evidence[level][key]
            assert edge["count"] == sum(recorded.values())

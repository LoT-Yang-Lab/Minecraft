"""历史单目标模型回归测试（legacy_agent）。"""

"""独立枚举合法顺序，核对区间分类、SR执行筛选与可复现生成。"""

from collections import Counter, defaultdict
import csv
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import pytest

from cognitivemap.legacy_agent import SRController
from cognitivemap.task.grid import build_grid, build_grid_distances
from cognitivemap.task.optimal import CLASSES, EVENTS, EVENT_SEQUENCES
from script import generate_grid_tasks as generator


LAYOUT_PATH = Path(__file__).resolve().parents[2] / "data/maps/rooms_center_001/grid_layout.json"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def enumerate_costs(distances, start, targets):
    """独立从事件排列计算90条路线，不调用被测分类函数。"""
    records = []
    for order in permutations(EVENTS):
        if any(order.index(f"A{i}") > order.index(f"B{i}") for i in range(1, 4)):
            continue
        paired = all(order[i][0] == "A" and order[i + 1] == f"B{order[i][1]}" for i in (0, 2, 4))
        kind = "package" if paired else "batch" if all(event[0] == "A" for event in order[:3]) else "free"
        positions = (start, *(targets[event] for event in order))
        moves = sum(int(distances[a, b]) for a, b in zip(positions, positions[1:]))
        records.append((order, kind, moves))
    return records


def independent_navigation_steps(sr, goals):
    """直接解各目标的吸收链，不调用生产代码的导航期望函数。"""
    size = len(sr.neighbors)
    steps = np.full((size, size), np.nan)
    for goal in goals:
        transition = np.zeros((size, size))
        remaining = np.array([pos for pos in range(size) if pos != goal])
        for pos in remaining:
            transition[pos, list(sr.neighbors[pos])] = sr.get_action_probs(pos, goal)
        steps[remaining, goal] = np.linalg.solve(
            np.eye(len(remaining)) - transition[np.ix_(remaining, remaining)],
            np.ones(len(remaining)),
        )
        steps[goal, goal] = 0
    return steps


def independent_greedy_sequences(sr, navigation_steps, start, targets, records):
    """从90条完整排列的前缀推导候选，不复用模式状态机或执行筛选器。"""
    branches = {}
    for mode in CLASSES:
        allowed = [(i, order, kind) for i, (order, kind, _) in enumerate(records, 1)
                   if mode == "free" or kind == mode]
        next_events = defaultdict(set)
        for _, order, _ in allowed:
            for i, event in enumerate(order):
                next_events[order[:i]].add(event)
        choices = {}
        for prefix, following in next_events.items():
            pos = targets[prefix[-1]] if prefix else start
            events = sorted(following)
            scores = sr.get_goal_values(pos, [targets[event] for event in events])
            choices[prefix] = {event for event, score in zip(events, scores)
                               if np.isclose(score, max(scores), rtol=0, atol=1e-10)}
        branches[mode] = []
        for sequence_id, order, kind in allowed:
            probability = 1.0
            for i, event in enumerate(order):
                best = choices[order[:i]]
                if event not in best:
                    probability = 0
                    break
                probability /= len(best)
            if probability:
                positions = (start, *(targets[event] for event in order))
                steps = sum(navigation_steps[a, b] + 1 for a, b in zip(positions, positions[1:]))
                branches[mode].append((sequence_id, kind, probability, steps))
        assert sum(probability for _, _, probability, _ in branches[mode]) == pytest.approx(1)
    return branches


@pytest.fixture
def generated(tmp_path, monkeypatch):
    # 房间中心是否纯类完全不参与生成；保留端点并列和类别切换样本。
    selected = {1, 2, 3, 14, 121, 194, 197, 501, 519, 854}
    trials = [trial for trial in generator.enumerate_trials() if trial["trial_id"] in selected]
    monkeypatch.setattr(generator, "enumerate_trials", lambda: iter(trials))
    output = tmp_path / "grid_tasks"
    output.mkdir()
    (output / "mixed.csv").write_text("过时物理拆分\n", encoding="utf-8")
    summary = generator.generate_tasks(LAYOUT_PATH, output, candidates_per_layout=4)
    return output, summary, trials


def test_enumeration_covers_all_occupancies_and_pairings_without_center_filter():
    trials = list(generator.enumerate_trials())
    assert len(trials) == 10080
    assert len({trial["layout_id"] for trial in trials}) == 1680
    assert set(Counter(trial["layout_id"] for trial in trials).values()) == {6}
    assert [trial["trial_id"] for trial in trials] == list(range(1, 10081))
    assert len({tuple(trial[event] for event in EVENTS) for trial in trials}) == 10080
    assert any(tuple(trial[event] for event in EVENTS[:3]) == ("L1", "L2", "L3") for trial in trials)
    for trial in trials:
        assert len({trial[event] for event in EVENTS}) == 6
        assert [int(trial[event][1:]) for event in EVENTS[:3]] == sorted(int(trial[event][1:]) for event in EVENTS[:3])


def test_candidates_keep_every_trial_and_unique_room_positions(generated):
    output, summary, trials = generated
    layout = json.loads(LAYOUT_PATH.read_text(encoding="utf-8"))
    grid = build_grid(layout)
    rows = read_csv(output / "candidates.csv")
    original = {trial["trial_id"]: trial for trial in trials}
    variants = defaultdict(set)
    assert len(rows) == summary["candidate_count"] == 40
    assert {int(row["trial_id"]) for row in rows} == set(original)
    assert {"accepted", "robust_class", "structure_class"} <= rows[0].keys()
    assert not {"optimal_mode", "mode_package_cost", "mode_margin"} & rows[0].keys()
    assert not (output / "mixed.csv").exists()
    for row in rows:
        trial = original[int(row["trial_id"])]
        assert int(row["task_id"]) == (trial["trial_id"] - 1) * 4 + int(row["variant"])
        player = int(row["player_row"]), int(row["player_col"])
        assert player == tuple(layout["rooms"]["L10"])
        targets = []
        for event in EVENTS:
            pos = int(row[f"{event}_row"]), int(row[f"{event}_col"])
            assert row[event] == trial[event]
            assert grid[pos] == int(trial[event][1:])
            targets.append(pos)
        assert len({player, *targets}) == 7
        variants[row["trial_id"]].add(tuple(targets))
    assert len({row["task_id"] for row in rows}) == len(rows)
    assert all(len(positions) == 4 for positions in variants.values())
    assert summary["concrete_layout_count"] == len(trials)


def test_interval_classes_match_independent_sequence_enumeration(generated):
    output, summary, _ = generated
    layout = json.loads(LAYOUT_PATH.read_text(encoding="utf-8"))
    cells, distances = build_grid_distances(build_grid(layout))
    indices = {tuple(pos): i for i, pos in enumerate(cells)}
    start = indices[tuple(layout["rooms"]["L10"])]
    rows = read_csv(output / "candidates.csv")
    expected_sequences = set()
    for row in rows:
        targets = {event: indices[int(row[f"{event}_row"]), int(row[f"{event}_col"])] for event in EVENTS}
        records = enumerate_costs(distances, start, targets)
        assert len(records) == 90
        assert Counter(kind for _, kind, _ in records) == {"package": 6, "batch": 36, "free": 48}
        minimum = min(moves for _, _, moves in records)
        best = [i for i, (_, _, moves) in enumerate(records, 1) if moves == minimum]
        physical = {kind for _, kind, moves in records if moves == minimum}
        physical_class = next(iter(physical)) if len(physical) == 1 else "mixed"
        assert row["structure_class"] == physical_class
        assert int(row["min_moves"]) == minimum
        assert int(row["total_steps"]) == minimum + 6
        assert int(row["optimal_count"]) == len(best)
        assert row["optimal_sequence_ids"] == "+".join(map(str, best))
        assert set(row["optimal_types"].split("+")) == physical
        expected_sequences.update((row["task_id"], str(i)) for i in best)
        minima = np.array([min(moves for _, kind, moves in records if kind == name) for name in CLASSES])
        for name, moves in zip(CLASSES, minima):
            assert int(row[f"min_{name}"]) == moves
        endpoint_winners = []
        for endpoint, cost in zip(("lower", "upper"), summary["cost_range"]):
            costs = summary["step_cost"] * (minima + 6) + cost * np.array([3, 2, 6])
            winners = np.flatnonzero(np.isclose(costs, costs.min(), rtol=0, atol=1e-10))
            endpoint_winners.append(winners)
            expected_class = CLASSES[winners[0]] if len(winners) == 1 else "mixed"
            assert row[f"interval_{endpoint}_class"] == expected_class
            for name, value in zip(CLASSES, costs):
                assert float(row[f"{endpoint}_cost_{name}"]) == pytest.approx(value)
        interval_accepted = all(len(winners) == 1 for winners in endpoint_winners) and endpoint_winners[0][0] == endpoint_winners[1][0]
        kind = CLASSES[endpoint_winners[0][0]] if interval_accepted else "excluded"
        assert row["robust_class"] == kind
        if interval_accepted:
            assert row["class"] in {kind, "excluded"}
            assert float(row["interval_min_margin"]) > 0
            # 区间内部也逐条比较全部90条顺序，独立核对端点结论。
            for cost in np.linspace(*summary["cost_range"], 5):
                all_costs = [summary["step_cost"] * (moves + 6) + cost * {"package": 3, "batch": 2, "free": 6}[label]
                             for _, label, moves in records]
                winning_types = {label for (_, label, _), value in zip(records, all_costs)
                                 if np.isclose(value, min(all_costs), rtol=0, atol=1e-10)}
                assert winning_types == {kind}
        else:
            assert row["class"] == "excluded"
            assert row["accepted"] == "0"
            assert row["exclusion_reason"] in {"endpoint_tie", "class_switch"}
    actual = read_csv(output / "optimal_sequences.csv")
    assert {(row["task_id"], row["sequence_id"]) for row in actual} == expected_sequences
    assert summary["optimal_sequence_records"] == len(actual) == len(expected_sequences)
    assert any(int(row["optimal_count"]) > 1 and row["robust_class"] in CLASSES for row in rows)
    kinds = (*CLASSES, "excluded")
    exported = [row for kind in kinds for row in read_csv(output / f"{kind}.csv")]
    assert sorted(exported, key=lambda row: int(row["task_id"])) == rows
    assert summary["accepted_count"] + summary["excluded_count"] == len(rows)
    assert summary["exclusion_reasons"] == dict(Counter(row["exclusion_reason"] for row in rows if row["class"] == "excluded"))
    for kind in kinds:
        assert summary["class_counts"][kind] == sum(row["class"] == kind for row in rows)
        assert summary["robust_class_counts"][kind] == sum(row["robust_class"] == kind for row in rows)
        assert all(row["class"] == kind for row in read_csv(output / f"{kind}.csv"))
    for kind in CLASSES:
        assert summary["execution_counts"][kind] == dict(Counter(
            row["exclusion_reason"] or "accepted" for row in rows if row["robust_class"] == kind
        ))
    for kind in (*CLASSES, "mixed"):
        assert summary["structure_counts"][kind] == sum(row["structure_class"] == kind for row in rows)
    sequence_rows = read_csv(output / "sequences.csv")
    assert {int(row["sequence_id"]): tuple(row["event_order"].split()) for row in sequence_rows} == dict(enumerate(EVENT_SEQUENCES, 1))


def test_execution_matches_independent_weighted_sequence_enumeration(generated):
    output, summary, _ = generated
    layout = json.loads(LAYOUT_PATH.read_text(encoding="utf-8"))
    cells, distances = build_grid_distances(build_grid(layout))
    indices = {tuple(pos): i for i, pos in enumerate(cells)}
    start = indices[tuple(layout["rooms"]["L10"])]
    rows = read_csv(output / "candidates.csv")
    targets_by_id = {
        row["task_id"]: {event: indices[int(row[f"{event}_row"]), int(row[f"{event}_col"])] for event in EVENTS}
        for row in rows
    }
    sr = SRController(action_cost=summary["step_cost"])
    sr.reset(tuple(tuple(np.flatnonzero(row == 1)) for row in distances))
    goals = {goal for row in rows if row["robust_class"] in CLASSES
             for goal in targets_by_id[row["task_id"]].values()}
    navigation_steps = independent_navigation_steps(sr, goals)
    for row in rows:
        if row["robust_class"] == "excluded":
            assert all(value == "" for key, value in row.items()
                       if key.startswith("greedy_") or key == "planning_gap")
            continue
        targets = targets_by_id[row["task_id"]]
        records = enumerate_costs(distances, start, targets)
        branches = independent_greedy_sequences(sr, navigation_steps, start, targets, records)
        steps = np.array([sum(probability * steps for _, _, probability, steps in branches[mode])
                          for mode in CLASSES])
        rewards = summary["completion_bonus"] - summary["step_cost"] * steps - summary["cognitive_cost"] * np.array([3, 2, 6])
        for mode, expected_steps, reward in zip(CLASSES, steps, rewards):
            assert float(row[f"greedy_steps_{mode}"]) == pytest.approx(expected_steps)
            assert float(row[f"greedy_reward_{mode}"]) == pytest.approx(reward)
        assert float(row["greedy_margin"]) == pytest.approx(np.sort(rewards)[-1] - np.sort(rewards)[-2])
        winners = np.flatnonzero(np.isclose(rewards, max(rewards), rtol=0, atol=1e-10))
        reason = "greedy_tie"
        if len(winners) != 1:
            assert row["greedy_best_mode"] == "mixed"
            assert row["greedy_sequence_ids"] == row["greedy_types"] == row["planning_gap"] == ""
            assert row["greedy_sequence_count"] == "0"
        else:
            winner = CLASSES[winners[0]]
            support = branches[winner]
            types = {kind for _, kind, _, _ in support}
            assert row["greedy_best_mode"] == winner
            assert row["greedy_sequence_ids"] == "+".join(str(i) for i, _, _, _ in support)
            assert int(row["greedy_sequence_count"]) == len(support)
            assert row["greedy_types"] == "+".join(kind for kind in CLASSES if kind in types)
            minimum = min(moves for _, kind, moves in records if winner == "free" or kind == winner)
            assert float(row["planning_gap"]) == pytest.approx(steps[winners[0]] - minimum - 6)
            reason = ("greedy_mode_mismatch" if winner != row["robust_class"] else
                      "greedy_structure_mismatch" if types != {row["robust_class"]} else "")
        assert row["exclusion_reason"] == reason
        assert int(row["accepted"]) == int(not reason)
        assert row["class"] == ("excluded" if reason else row["robust_class"])
    assert any(row["robust_class"] in CLASSES and row["class"] == "excluded" for row in rows)
    assert any(int(row["greedy_sequence_count"]) > 1 and row["accepted"] == "1"
               for row in rows if row["greedy_sequence_count"])


def test_fixed_layout_split_and_seed_reproduce_all_rows(generated):
    output, summary, _ = generated
    repeat = output.parent / "repeat"
    changed = output.parent / "changed"
    generator.generate_tasks(LAYOUT_PATH, repeat, candidates_per_layout=4)
    generator.generate_tasks(LAYOUT_PATH, changed, candidates_per_layout=4, seed=43)
    for name in ("candidates", *CLASSES, "excluded", "optimal_sequences", "sequences"):
        assert (output / f"{name}.csv").read_bytes() == (repeat / f"{name}.csv").read_bytes()
    assert (output / "candidates.csv").read_bytes() != (changed / "candidates.csv").read_bytes()
    split = json.loads((output / "split.json").read_text(encoding="utf-8"))
    ids = np.random.default_rng(0).permutation(np.arange(1, 1681))
    assert split["train_layout_ids"] == sorted(map(int, ids[:1344]))
    assert split["validation_layout_ids"] == sorted(map(int, ids[1344:1512]))
    assert split["test_layout_ids"] == sorted(map(int, ids[1512:]))
    assert len(set(split["train_layout_ids"]) | set(split["validation_layout_ids"]) | set(split["test_layout_ids"])) == 1680
    rows = read_csv(output / "candidates.csv")
    for row in rows:
        assert int(row["layout_id"]) in split[f"{row['split']}_layout_ids"]
    assert json.loads((output / "summary.json").read_text(encoding="utf-8")) == summary
    assert summary["step_cost"] == 0.5
    assert summary["cost_range"] == [0, 0.1]
    assert summary["cognitive_cost"] == 0.10
    assert summary["completion_bonus"] == 100
    assert summary["sequence_type_counts"] == {"package": 6, "batch": 36, "free": 48}
    assert (output / "grid_layout.json").read_bytes() == LAYOUT_PATH.read_bytes()


def test_cost_range_changes_filter_without_changing_physical_tasks(generated):
    output, _, _ = generated
    zero = output.parent / "zero"
    wider = output.parent / "wider"
    generator.generate_tasks(LAYOUT_PATH, zero, candidates_per_layout=4, cost_range=(0.0, 0.0))
    # 上限随动作成本扩大5倍，保留原样例的成本比例与类别切换覆盖。
    generator.generate_tasks(LAYOUT_PATH, wider, candidates_per_layout=4, cost_range=(0.0, 5.0))
    original = read_csv(output / "candidates.csv")
    zero_rows = read_csv(zero / "candidates.csv")
    wider_rows = read_csv(wider / "candidates.csv")
    for row, at_zero, wide in zip(original, zero_rows, wider_rows):
        for field in ("task_id", "structure_class", "optimal_sequence_ids", "min_moves",
                      *[name for event in EVENTS for name in (f"{event}_row", f"{event}_col")]):
            assert row[field] == at_zero[field] == wide[field]
        assert at_zero["robust_class"] == (row["structure_class"] if row["structure_class"] in CLASSES else "excluded")
        if wide["robust_class"] in CLASSES:
            assert wide["robust_class"] == row["robust_class"]
        if wide["class"] in CLASSES:
            assert wide["class"] == row["class"]
    assert any(row["robust_class"] != wide["robust_class"] for row, wide in zip(original, wider_rows))
    assert all(row["class"] != "free" for row in wider_rows)


def test_execution_cost_changes_rewards_without_changing_global_tasks(generated):
    output, summary, _ = generated
    changed = output.parent / "execution_cost"
    # 维持认知成本/动作成本为10，确保样例跨过执行模式切换点。
    changed_summary = generator.generate_tasks(LAYOUT_PATH, changed, candidates_per_layout=4, cognitive_cost=5.0)
    original = read_csv(output / "candidates.csv")
    changed_rows = read_csv(changed / "candidates.csv")
    assert summary["robust_class_counts"] == changed_summary["robust_class_counts"]
    assert (output / "split.json").read_bytes() == (changed / "split.json").read_bytes()
    for before, after in zip(original, changed_rows):
        for field in before:
            if field not in {"class", "accepted", "exclusion_reason", "planning_gap"} and not field.startswith("greedy_"):
                assert before[field] == after[field]
        if before["robust_class"] in CLASSES:
            for mode, units in zip(CLASSES, (3, 2, 6)):
                assert before[f"greedy_steps_{mode}"] == after[f"greedy_steps_{mode}"]
                assert float(before[f"greedy_reward_{mode}"]) - float(after[f"greedy_reward_{mode}"]) == pytest.approx(
                    (5.0 - summary["cognitive_cost"]) * units
                )
    assert any(before["class"] != after["class"] for before, after in zip(original, changed_rows))


def test_parallel_generation_preserves_candidates_and_order(generated):
    output, _, _ = generated
    parallel = output.parent / "parallel"
    generator.generate_tasks(LAYOUT_PATH, parallel, candidates_per_layout=4, workers=2)
    for name in ("candidates", *CLASSES, "excluded", "optimal_sequences", "sequences"):
        assert (output / f"{name}.csv").read_bytes() == (parallel / f"{name}.csv").read_bytes()

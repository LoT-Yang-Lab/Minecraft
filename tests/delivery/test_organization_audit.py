"""核对宽度 1 和不限宽的执行概率、逐交互重规划与独立真实重放。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cognitivemap.environment import RoomMap
from script.organization_experiment.audit import B1Auditor, ExecutionAuditor, audit_frame, crosscheck_frame
from script.organization_experiment.common import make_problem


def one_room():
    """3×3 单房间，取送阶段可按格数与并列候选数手工枚举。"""
    return RoomMap(dict(size=[3, 3], rooms={"L0": (1, 1)}, regions={}, doors=[]))


def candidate(category):
    return dict(category=category, task_id=202, A1=5, A2=1, A3=6, B1=7, B2=3, B3=0)


def test_b1_integrates_ties_instead_of_weighting_six_event_sequences_equally():
    # 首先等概率取1或2。每条Package路径概率1/4；四条Mixed路径各1/8。
    # 两条Package路径耗时15、17步；四条Mixed耗时14、16、14、16步。
    tasks = pd.DataFrame([candidate("Mixed")])
    result = audit_frame(tasks, room_map=one_room(), start_cell=4, epsilon_j=0.05, mixed_threshold=0.5).iloc[0]
    assert result.n_paths_basic == 6
    np.testing.assert_allclose([result.p_basic_package, result.p_basic_batch, result.p_basic_mixed], [0.5, 0, 0.5])
    np.testing.assert_allclose([result.cost_package, result.cost_batch, result.cost_basic], [1.6, 1.65, 1.55])
    np.testing.assert_allclose([result.sd_cost_package, result.sd_cost_batch, result.sd_cost_basic],
                               [0.1, 0.05, np.sqrt(1.25) / 10])
    assert result.gap == pytest.approx(0.05) and result.passed


def test_each_category_uses_its_own_gap_and_only_mixed_has_probability_threshold():
    labels = ("Package", "Batch", "Mixed")
    frame = pd.DataFrame([dict(candidate(label), task_id=i) for i, label in enumerate(labels)])
    result = audit_frame(frame, room_map=one_room(), start_cell=4, epsilon_j=0.02, mixed_threshold=0.6)
    np.testing.assert_allclose(result.gap, [0.05, -0.05, 0.05])
    assert result.passed_pattern.tolist() == [True, True, False]
    assert result.passed.tolist() == [True, False, False]


def test_independent_replay_uses_actual_actions_and_fixed_object_programs():
    world = one_room()
    result = audit_frame(pd.DataFrame([candidate("Mixed")]), room_map=world, start_cell=4)
    replay = crosscheck_frame(result, room_map=world, start_cell=4, repeats=8, seed=88).set_index("condition")
    assert replay.loc["Package", "observed_p_package"] == replay.loc["Batch", "observed_p_batch"] == 1
    assert (replay[["observed_p_package", "observed_p_batch", "observed_p_mixed"]].sum(axis=1) == 1).all()
    # 每条Basic路线至多17步、至少14步，实测重放一定落在这个区间。
    assert 1.4 - 1e-12 <= replay.loc["Basic", "observed_cost"] <= 1.7 + 1e-12
    assert replay.loc["Basic", "exact_cost"] == pytest.approx(1.55)


def test_branching_navigation_includes_within_segment_variance(monkeypatch):
    auditor = B1Auditor(one_room(), 4)
    mdp = auditor.basic.representation.mdp
    usual_policy = mdp.action_probabilities

    def branching(position, target, region="all"):
        if position == 4:  # 1/4 直接向上一步到 1，3/4 向左走三步到 1
            return np.array([0.25, 0.0, 0.75, 0.0])
        if position == 3:  # 3→0→1
            return np.array([1.0, 0.0, 0.0, 0.0])
        return usual_policy(position, target, region)

    monkeypatch.setattr(mdp, "action_probabilities", branching)
    assert mdp.expected_steps(1)[4] == pytest.approx(2.5)
    assert auditor.navigation_variances(1)[4] == pytest.approx(0.75)


def test_unlimited_counts_optimal_complete_paths_per_first_edge_and_matches_real_runs():
    # 手工枚举该 3×3 盘面的 90 条合法顺序，最短的五条均为 14 步。
    # 五条路径以 a、b、c 开头的条数是 1、1、3，最后一组中有一条 Mixed。
    task = dict(category="Mixed", task_id=7, A1=1, A2=7, A3=5, B1=3, B2=6, B3=0)
    world = one_room()
    exact = audit_frame(pd.DataFrame([task]), room_map=world, start_cell=4, beam_width=None)
    row = exact.iloc[0]
    assert row.n_paths_basic == 5
    np.testing.assert_allclose([row.cost_basic, row.p_basic_batch, row.p_basic_mixed], [1.4, 0.8, 0.2])
    # 不限宽的真实 Basic 每局产生的六个物理交互都落在 14 步的最短路径上。
    replay = crosscheck_frame(exact, room_map=world, start_cell=4, repeats=16, beam_width=None)
    actual = replay.loc[replay.condition == "Basic"].iloc[0]
    assert actual.observed_cost == pytest.approx(1.4)
    assert actual.observed_cost_se == pytest.approx(0)
    assert 0 < actual.observed_p_mixed < 1


def test_unlimited_replans_from_zero_after_first_interaction(monkeypatch):
    # 首步成本10，两条完整路径余下均约1，差 3e-12。完整成本约11时两者并列；
    # 完成首边后从零计，余下成本约1，仅 Package 在并列容差内。
    problem = make_problem(next(pd.DataFrame([candidate("Mixed")]).itertuples(index=False)), 4)
    auditor = ExecutionAuditor(one_room(), 4, beam_width=None)
    graph = {}
    start = ((0, 0, 0), 4)
    for item_order in ("aabbcc", "ababcc"):
        node = start
        for depth, item in enumerate(item_order):
            progress = list(node[0])
            i = "abc".index(item)
            if progress[i] == 0:
                program = "CollectItem"
                target = problem.initial_state["item_positions"][item]
            else:
                program = "DeliverItem"
                target = problem.initial_state["target_positions"][problem.matches[item]]
            progress[i] += 1
            successor = (tuple(progress), target)
            cost = 10 if depth == 0 else 0.2
            if depth == 1 and item == "b":
                cost += 3e-12
            edge = (program, item, successor, cost)
            if edge not in graph.setdefault(node, []):
                graph[node].append(edge)
            graph.setdefault(successor, [])
            node = successor
    goals = {node}
    observed_plans = {tuple(edge[1] for edge in auditor.basic.search(graph, start, goals, None)["path"])
                      for _ in range(32)}
    assert observed_plans == {tuple("aabbcc"), tuple("ababcc")}
    monkeypatch.setattr(auditor.basic, "build_cognitive_map", lambda state: graph)
    _, _, probabilities, paths = auditor.evaluate_problem(problem, "Basic")
    assert paths == 1 and probabilities["Package"] == 1.0


def test_behavior_mass_is_exactly_one_when_all_nine_optimal_paths_are_batch():
    # 实际布局 408150 的九条路径全是 Batch。无归一化时浮点求和得到 1.0000000000000002。
    layout = Path(__file__).resolve().parents[2] / "data/maps/rooms_pddl_001/grid_layout.json"
    world = RoomMap(json.loads(layout.read_text(encoding="utf-8")))
    task = dict(task_id=408150, category="Batch", A1=24, A2=63, A3=69, B1=61, B2=73, B3=60)
    row = audit_frame(pd.DataFrame([task]), room_map=world, start_cell=34, beam_width=None).iloc[0]
    assert row.n_paths_basic == 9
    assert (row.p_basic_package, row.p_basic_batch, row.p_basic_mixed) == (0.0, 1.0, 0.0)

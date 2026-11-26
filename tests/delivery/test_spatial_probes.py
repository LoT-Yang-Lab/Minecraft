"""区域首取探针：留出整个房间布局，并在冻结价值下读取实际交互。"""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cognitivemap.environment import RoomMap
from script.spatial_experiment import step7_evaluate_probes as probes


def test_holdout_conflicts_and_frozen_physical_pickups(tmp_path, monkeypatch):
    layout = json.loads((probes.ROOT / "data/maps/rooms_pddl_001/grid_layout.json").read_text())
    world = RoomMap(layout)
    start = world.cell_ids[tuple(layout["rooms"]["L0"])]
    monkeypatch.setattr(probes, "load_world", lambda: (world, start))
    assert list(probes.CHECKPOINTS) == sorted([*range(0, 91, 5), 31, 61])
    monkeypatch.setattr(probes, "CHECKPOINTS", (0, 31, 61, 90))

    # Id 900 与训练题不重号，但共享同一房间布局，也必须排除。
    def task(task_id, layout_id, rooms, n_optimal=1):
        cells = [world.cell_ids[tuple(layout["rooms"][room])] for room in rooms]
        return dict(task_id=task_id, layout_id=layout_id, template="Matched", template_region="R1",
                    optimal_sequence_count=n_optimal, **dict(zip(probes.POSITIONS, cells)))
    a = ("L1", "L5", "L8", "L2", "L9", "L6")
    b = ("L3", "L4", "L9", "L2", "L7", "L6")
    # 布局 10 只有并列题，布局 8 同时含有唯一最优和并列题。
    data = pd.DataFrame([task(900, 7, a), task(5, 8, a), task(6, 9, b),
                         task(7, 8, a, n_optimal=2), task(8, 10, b, n_optimal=3)])
    data.to_csv(tmp_path / "region_trials.csv.gz", index=False)
    selection = pd.DataFrame({"task_id": [2], "layout_id": [7]})
    with threadpool_limits(limits=1, user_api="blas"):
        trials = probes.choose_probes(tmp_path, selection, n=2)
    assert set(trials.task_id) == {5, 6} and trials.layout_id.is_unique
    assert trials.optimal_sequence_count.eq(1).all()
    np.testing.assert_allclose(trials[["p_min_R1", "p_min_R2", "p_min_R3"]].sum(axis=1), 1)
    for region in probes.REGIONS:
        np.testing.assert_array_equal(trials[f"conflict_{region}"], trials[f"p_min_{region}"] == 0)

    q = {(agent, t): np.zeros(len(cols)) for agent, cols in probes.Q_COLUMNS.items() for t in probes.CHECKPOINTS}
    q["Location", 31] = np.array([-1000, 1000, -1000])
    for t in (61, 90):
        q["Location", t] = np.array([-1000, -1000, 1000])
    observations, rates = probes.evaluate_repeat((1, q, trials, 77))
    assert len(observations) == 24
    for _, trial, agent, task_id, _, program, item, cell, region, steps in observations:
        source = trials.set_index("task_id").loc[task_id]
        expected_cell = source[dict(a="A1", b="A2", c="A3")[item]]
        assert cell == expected_cell and region == world.room_regions[world.cell_rooms[cell]] and steps > 0
        if agent == "Location" and trial:
            expected_region = "R2" if trial == 31 else "R3"
            assert region == program == expected_region
    assert all(n == 2 for _, _, _, _, n, _, _, _ in rates)


def test_unlimited_probe_uses_plan_counts_and_frozen_program_mixture(monkeypatch):
    layout = json.loads((probes.ROOT / "data/maps/rooms_pddl_001/grid_layout.json").read_text())
    world = RoomMap(layout)
    start = world.cell_ids[tuple(layout["rooms"]["L0"])]
    monkeypatch.setattr(probes, "load_world", lambda: (world, start))
    monkeypatch.setattr(probes, "CHECKPOINTS", (0, 1))
    trials = pd.DataFrame([dict(probe=1, task_id=186034, A1=18, A2=32, A3=58,
                                B1=1, B2=76, B3=30, p_min_R1=1., p_min_R2=0., p_min_R3=0.)])

    # 本题 Basic 的七条并列最优完整计划中，四条从 R1 开始，两条从 R2，一条从 R3。
    # Package 总从 R1 开始；Batch 可从 R1 或 R3 开始，这时须按整局程序概率混合。
    with threadpool_limits(limits=1, user_api="blas"):
        kernels = probes.first_region_kernels(trials, None)
    np.testing.assert_allclose(kernels["Basic"][0], np.array([4, 2, 1]) / 7)
    np.testing.assert_allclose(kernels["Package"][0], [1, 0, 0])
    np.testing.assert_allclose(kernels["Batch"][0], [.5, 0, .5])

    history = {(agent, t): np.zeros(len(cols)) for agent, cols in probes.Q_COLUMNS.items() for t in (0, 1)}
    history["Object", 1] = np.array([-1000, 1000])
    _, rates = probes.evaluate_repeat((1, history, trials, 77), beam_width=None, kernels=kernels)
    for t, expected in [(0, [.75, 0, .25]), (1, [.5, 0, .5])]:
        np.testing.assert_allclose([row[-1] for row in rates if row[1:3] == (t, "Object")], expected)

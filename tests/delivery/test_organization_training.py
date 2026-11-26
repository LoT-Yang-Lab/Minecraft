"""取送组织实验：共同顺序、跨块学习、真实轨迹归类与回报归属。"""

import gzip
import json

import numpy as np
import pandas as pd
import pytest

from cognitivemap.agents import BaseAgent
from cognitivemap.environment import RoomMap
from script.organization_experiment import train
from script.organization_experiment.common import ROOT, pattern


@pytest.mark.parametrize("beam_width", [1, None])
def test_shared_schedule_and_trial_end_learning(tmp_path, monkeypatch, beam_width):
    layout = json.loads((ROOT / "data/maps/rooms_pddl_001/grid_layout.json").read_text())
    world = RoomMap(layout)
    start_cell = world.cell_ids[tuple(layout["rooms"]["L0"])]
    monkeypatch.setattr(train, "load_world", lambda: (world, start_cell))
    # 只检验训练和轨迹口径。执行筛选条件由独立的核验测试覆盖。
    tasks = pd.DataFrame([
        ["Package", 101, 6, 19, 49, 7, 22, 87, True],
        ["Batch", 102, 0, 5, 69, 8, 77, 51, True],
        ["Mixed", 103, 26, 32, 57, 25, 39, 89, True],
        ["Package", 104, 26, 32, 57, 25, 39, 89, False],
    ], columns=["category", "task_id", "A1", "A2", "A3", "B1", "B2", "B3", "passed"])
    widths = set()
    search = BaseAgent.search

    def record_search(agent, graph, start, goals, beam_width=1):
        widths.add((type(agent), beam_width))
        return search(agent, graph, start, goals, beam_width=beam_width)

    monkeypatch.setattr(BaseAgent, "search", record_search)
    rows = train.run_training(tasks, tmp_path, repeats=2, per_block=30, workers=1, beam_width=beam_width)
    manifest = json.loads((tmp_path / "training_manifest.json").read_text())
    assert manifest["tasks_per_block"] == 1 and manifest["repeats"] == 2
    assert manifest["beam_width"] == beam_width
    assert widths == {(agent, beam_width) for agent in train.AGENTS.values()}
    assert len(rows) == 18 and rows.completed.all()
    for (_, agent), group in rows.groupby(["repeat", "agent"]):
        assert group.task_id.tolist() == [101, 102, 103]
        assert group.block.tolist() == list(train.CATEGORIES)
        programs = {"Object": ["package", "batch"], "Location": ["r1", "r2", "r3"]}.get(agent, [])
        for program in programs:
            before = group[f"q_{program}_before"].to_numpy()
            after = group[f"q_{program}_after"].to_numpy()
            assert before[0] == 0
            np.testing.assert_array_equal(before[1:], after[:-1])
    objects = rows.loc[rows.agent == "Object"]
    np.testing.assert_allclose(objects.p_package + objects.p_batch, 1)
    assert objects.program.equals(objects.pattern)
    np.testing.assert_allclose(rows.reward, 6 - rows.cost)

    with gzip.open(tmp_path / "training_traces.jsonl.gz", "rt", encoding="utf-8") as file:
        traces = [json.loads(line) for line in file]
    for row, trace in zip(rows.itertuples(), traces, strict=True):
        assert (row.repeat, row.agent, row.task_id) == (trace["repeat"], trace["agent"], trace["task_id"])
        assert sum(action[3] for action in trace["steps"]) == pytest.approx(row.cost)
        assert sum(action[4] for action in trace["steps"]) == pytest.approx(row.reward)
        events = [(step[0], step[1]) for step in trace["steps"] if step[0] in ("PICKUP", "DELIVER")]
        assert row.pattern == pattern(events)
        assert row.first_region == trace["events"][0]["region"]
        if row.agent == "Location":
            calls = trace["calls"]
            assert calls[0]["start_step"] == 0 and calls[-1]["end_step"] == len(trace["steps"])
            assert all(left["end_step"] == right["start_step"] for left, right in zip(calls, calls[1:]))
            for call in calls:
                assert call["q"] == trace["learning"]["q_before"]
            assert sum(trace["learning"]["returns"].values()) == pytest.approx(row.reward)

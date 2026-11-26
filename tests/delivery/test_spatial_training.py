"""检查空间序列共用题序、物理首取读出、可选集合和区域收益。"""

import gzip
import json

import numpy as np
import pandas as pd
import pytest

from cognitivemap.environment import RoomMap
from script.organization_experiment import train as organization
from script.spatial_experiment import step6_train as spatial


@pytest.mark.parametrize("beam_width", [1, None])
def test_region_sequence_and_attribution(tmp_path, monkeypatch, beam_width):
    layout = json.loads((spatial.ROOT / "data/maps/rooms_pddl_001/grid_layout.json").read_text())
    world = RoomMap(layout)
    start = world.cell_ids[tuple(layout["rooms"]["L0"])]
    monkeypatch.setattr(spatial, "load_world", lambda: (world, start))
    monkeypatch.setattr(organization, "load_world", lambda: (world, start))
    tasks = pd.DataFrame([
        [1, 1, 22, 30, 65, 56, 39, 24, "Matched", "R3", "R1"],
        [2, 2, 0, 2, 73, 81, 74, 87, "Double", "R1", "R1"],
        [3, 3, 21, 56, 65, 31, 39, 7, "Double", "R2", "R2"],
        [4, 4, 6, 31, 69, 7, 65, 30, "Matched", "R1", "R2"],
        [5, 5, 20, 52, 87, 80, 19, 88, "Matched", "R2", "R3"],
        [6, 6, 52, 67, 75, 11, 37, 17, "Double", "R3", "R3"],
    ], columns=["task_id", "layout_id", "A1", "A2", "A3", "B1", "B2", "B3", "template", "template_region", "outcome"])
    source = tmp_path / "tasks.csv"
    tasks.to_csv(source, index=False)
    spatial.train(source, tmp_path, repeats=2, workers=1, beam_width=beam_width)
    manifest = json.loads((tmp_path / "training_manifest.json").read_text())
    assert manifest["beam_width"] == beam_width
    assert manifest["blocks"] == ["R1", "R2", "R3"]

    rows = pd.read_csv(tmp_path / "training_trials.csv")
    assert len(rows) == 36 and rows.completed.all()
    for _, group in rows.groupby("repeat"):
        assert group.groupby("trial").task_id.nunique().eq(1).all()
        for agent, run in group.groupby("agent"):
            assert run.block.tolist() == ["R1", "R1", "R2", "R2", "R3", "R3"]
            assert set(run.task_id) == {1, 2, 3, 4, 5, 6}
            if agent == "Location":
                for r in ("r1", "r2", "r3"):
                    before, after = run[f"q_{r}_before"].to_numpy(), run[f"q_{r}_after"].to_numpy()
                    assert before[0] == 0
                    np.testing.assert_allclose(before[1:], after[:-1])
                    np.testing.assert_allclose(after, before + 0.1 * (run[f"return_{r}"] - before))
    with gzip.open(tmp_path / "training_traces.jsonl.gz", "rt") as traces:
        for row, line in zip(rows.itertuples(), traces, strict=True):
            trace = json.loads(line)
            assert trace["events"][0]["kind"] == "PICKUP" and trace["events"][0]["region"] == row.first_region
            positions = trace["initial"]["item_positions"].values()
            available = {world.room_regions[world.cell_rooms[cell]] for cell in positions}
            assert set(row.available_regions.split("|")) == available
            if row.agent == "Location":
                from_calls = dict.fromkeys(spatial.REGIONS, 0.0)
                for call in trace["calls"]:
                    interval = trace["steps"][call["start_step"]:call["end_step"]]
                    from_calls[call["selected"]] += sum(step[4] for step in interval)
                np.testing.assert_allclose(list(from_calls.values()), [row.return_r1, row.return_r2, row.return_r3])
                np.testing.assert_allclose(sum(from_calls.values()), row.reward)

"""同题、同图、同种子核对格子题库与原逐局训练流程，覆盖跨局参数延续。"""

import json

import pandas as pd
import pytest

from script.exp1_cell_learning.execution import prepare_execution, run_episodes
from script.exp1_task_selection.experiment_map import load_map
from script.world_executions import step9_train_object_sequence as old
from script.world_executions.worlds import CELL_FIELDS


# 各选一例 2–2–2 和 3–2–1 的正、负步差。所有点保留原始非中心格。
TASKS = [
    (5495528874, 63, 61, 15, 42, 74, 25),
    (2628965031, 21, 42, 54, 25, 87, 85),
    (10506629917, 13, 4, 87, 29, 21, 33),
    (30206776020, 45, 87, 21, 80, 63, 60),
]


def test_three_agents_match_existing_physical_runner_on_exp1_map(monkeypatch):
    bank = pd.DataFrame(TASKS, columns=["level0", *CELL_FIELDS]).assign(start_cell=40)
    cache = prepare_execution(bank)
    # 同一具体题多次出现，才能检测误把每个 trial 当作新 repeat 的重置错误。
    schedule = []
    for trial, index in enumerate((1, 3, 1, 0, 2, 0), 1):
        row = bank.iloc[index].to_dict()
        for field in CELL_FIELDS:
            row[field.removeprefix("cell_")] = cache.room_map.cell_rooms[row[field]]
        row.update(trial=trial, block="Package" if trial <= 3 else "Batch",
                   block_trial=(trial - 1) % 3 + 1, repeat=5, layout_id=index, world_id=row["level0"])
        schedule.append(row)
    monkeypatch.setattr(old, "load_map", load_map)
    kwargs = dict(seed=20261126, alpha=.2)
    reference = {(r["trial"], r["agent"]): r for r in old.run_repeat(schedule, **kwargs)}
    result = run_episodes(cache, [row["level0"] for row in schedule], repeat=5, **kwargs)
    assert len(result) == len(reference) == 18
    for row in result:
        other = reference[row["trial"], row["agent"]]
        assert row["level0"] == other["world_id"]
        for key in ("n_steps", "reward", "behavior", "p_package_after", "p_batch_after"):
            assert row[key] == other.get(key)
        for key in ("events", "programs", "region_returns", "q_before", "q_after"):
            if key in other:
                assert json.loads(row[key]) == json.loads(other[key])
            else:
                assert row[key] is None
        assert row["reward"] == pytest.approx(6 - .1 * row["n_steps"])

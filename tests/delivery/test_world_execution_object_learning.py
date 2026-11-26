"""用具体题数不等的两种占房布局检查顺序学习的两层抽样。"""

import pandas as pd
import pytest

from script.world_executions.step9_train_object_sequence import batch_first_schedule, sample_schedules
from script.world_executions.worlds import CELL_FIELDS


def test_sample_layouts_then_members(tmp_path):
    directory = tmp_path / "object_tasks"
    directory.mkdir()
    tasks = [(71, "L1", "L2", "L3", "L4", "L5", "L6"),
             (72, "L1", "L2", "L3", "L5", "L4", "L6"),
             (73, "L1", "L2", "L4", "L3", "L5", "L6")]
    bank = pd.DataFrame(tasks, columns="world_id p_a p_b p_c d_a d_b d_c".split())
    for pool in ("package", "batch"):
        bank.to_csv(directory / f"{pool}_tasks.csv", index=False)

    result = sample_schedules(tmp_path, repeats=10, per_block=2, seed=42)
    pd.testing.assert_frame_equal(result, sample_schedules(tmp_path, 10, 2, 42))
    for _, repeat in result.groupby("repeat"):
        assert list(repeat.trial) == [1, 2, 3, 4]
        assert list(repeat.block) == ["Package", "Package", "Batch", "Batch"]
        for _, block in repeat.groupby("block"):
            assert set(block.layout_id) == {1, 2}
            assert block.loc[block.layout_id == 2, "world_id"].item() == 73
    with pytest.raises(ValueError, match="无法不放回"):
        sample_schedules(tmp_path, repeats=1, per_block=3, seed=42)

    # 有放回时可以抽取多于布局数的 trial。同一布局的两个具体版本均可以出现。
    sampled = sample_schedules(tmp_path, 4, 60, 42, with_replacement=True)
    for _, block in sampled.groupby(["repeat", "block"]):
        assert len(block) == 60
        assert set(block.loc[block.layout_id == 1, "world_id"]) == {71, 72}
        assert set(block.loc[block.layout_id == 2, "world_id"]) == {73}
    pd.testing.assert_frame_equal(sampled, sample_schedules(tmp_path, 4, 60, 42, with_replacement=True))


def test_shared_room_schedule_uses_stored_cells(tmp_path):
    directory = tmp_path / "object_tasks"
    directory.mkdir()
    bank = pd.DataFrame([(0, "L1", "L1", "L4", "L5", "L7", "L8")],
                        columns="world_id p_a p_b p_c d_a d_b d_c".split())

    def write_bank():
        for pool in ("package", "batch"):
            bank.to_csv(directory / f"{pool}_tasks.csv", index=False)

    write_bank()
    with pytest.raises(ValueError, match="同房端点"):
        sample_schedules(tmp_path, 1, 1, 0)
    cells = (9, 10, 36, 45, 63, 72)
    for field, value in zip(CELL_FIELDS, cells, strict=True):
        bank[field] = value
    write_bank()
    sampled = sample_schedules(tmp_path, 1, 1, 0)
    assert list(sampled[list(CELL_FIELDS)].itertuples(index=False, name=None)) == [cells, cells]


def test_swap_blocks_keeps_members_and_order_within_each_repeat():
    schedule = pd.DataFrame([
        (r, t, block, i, 100 * r + t)
        for r in (1, 2)
        for t, (block, i) in enumerate(
            [("Package", 1), ("Package", 2), ("Batch", 1), ("Batch", 2)], start=1)
    ], columns=["repeat", "trial", "block", "block_trial", "world_id"])
    swapped = batch_first_schedule(schedule, 2)
    for repeat, group in swapped.groupby("repeat"):
        assert group.trial.tolist() == [1, 2, 3, 4]
        assert group.world_id.tolist() == [100 * repeat + t for t in (3, 4, 1, 2)]
        assert group.block_trial.tolist() == [1, 2, 1, 2]
    with pytest.raises(ValueError, match="原始排程"):
        batch_first_schedule(swapped, 2)

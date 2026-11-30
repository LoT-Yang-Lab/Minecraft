"""检查新实验的三层抽题，以及长度、训练顺序之间的配对。"""

import pandas as pd
import pytest

from script.exp1_cell_learning.train import sample_schedules


def balanced_bank():
    rows = []
    for group in ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "X", "XI"):
        for gap in (*range(-7, 0), *range(1, 8)):
            for rank in range(1, 6):
                number = len(rows)
                rows.append(dict(level0=number, level2=number + 900, structure_group=group,
                                 favored="Package" if gap > 0 else "Batch", step_gap=gap, selection_rank=rank))
    return pd.DataFrame(rows)


def test_same_concrete_trials_across_order_length_and_input_row_order():
    bank = balanced_bank()
    schedule = sample_schedules(bank, [30, 60], 3, seed=42)
    pd.testing.assert_frame_equal(schedule, sample_schedules(bank.sample(frac=1, random_state=4), [30, 60], 3, 42))
    assert (schedule.block.eq("Package") == schedule.step_gap.gt(0)).all()
    assert not schedule.duplicated(["block_length", "order", "repeat", "trial"]).any()
    for (_, block), group in schedule.groupby(["repeat", "block"]):
        runs = {k: g.sort_values("block_trial").level0.tolist() for k, g in group.groupby(["block_length", "order"])}
        assert runs[60, "P_then_B"] == runs[60, "B_then_P"]
        assert runs[30, "P_then_B"] == runs[30, "B_then_P"] == runs[60, "P_then_B"][:30]
        forward = group.loc[group.order.eq("P_then_B") & group.block_length.eq(60)]
        assert forward.trial.min() == (1 if block == "Package" else 61)
    # 真正按局有放回。同一题可再出现，并且两次重复抽到的次序不同。
    forward = schedule.loc[schedule.block_length.eq(60) & schedule.order.eq("P_then_B")]
    assert forward.duplicated(["repeat", "block", "level0"]).any()
    assert forward.loc[forward["repeat"].eq(1), "level0"].tolist() != forward.loc[forward["repeat"].eq(2), "level0"].tolist()


def test_cannot_silently_include_wrong_advantage_or_missing_cell():
    bank = balanced_bank()
    bank.loc[0, "step_gap"] = 0
    with pytest.raises(ValueError, match="不完整"):
        sample_schedules(bank, [30], 2, 1)

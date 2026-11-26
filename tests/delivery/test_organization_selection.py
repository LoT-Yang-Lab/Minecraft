"""核对实际执行筛选后的补题规则和外部六事件分类。"""

import numpy as np
import pandas as pd
import pytest

from script.organization_experiment.common import POSITIONS, pattern
from script.organization_experiment.prepare import fill_category


def test_replacements_keep_approved_originals_and_skip_failed_or_close_tasks(tmp_path):
    # 题 1 是原单中已达标题。0 未通过且不可再次入选，2 的房间过近，
    # 5 在格子空间最远但未通过。4 是距离最远的合格补题。
    ids = np.arange(6)
    def features(values):
        return np.tile(np.array(values)[:, None], (1, 21))

    positions = np.tile(np.arange(6), (6, 1))
    np.savez(tmp_path / "package.npz", task_ids=ids, positions=positions, layout_ids=ids,
             min_actions=np.tile([20, 30, 26], (6, 1)), room_hops=features([1, 0, 0, 1, 1, 1]),
             cell_steps=features([10, 0, 9, 1, 4, 7]))
    original = pd.DataFrame(positions[:2], columns=POSITIONS).assign(
        task_id=[0, 1], selection_order=[1, 2], category="Package", advantage_steps=6, passed=[False, True])

    def evaluate(rows):
        return rows.assign(passed=rows.task_id != 5)

    result, extra = fill_category("Package", original, tmp_path, 2, 0.5, evaluate)
    assert result.task_id.tolist() == [1, 4]
    assert result.source.tolist() == ["original", "replacement"]
    assert result.original_order.iloc[0] == 2 and pd.isna(result.original_order.iloc[1])
    assert result.nearest_room_distance.min() >= 0.5
    assert not {0, 1, 2}.intersection(extra.task_id)


def test_external_pattern_uses_executed_order_and_item_pairings():
    for sequence, expected in (
        (["Ca", "Da", "Cc", "Dc", "Cb", "Db"], "Package"),
        (["Cc", "Ca", "Cb", "Da", "Dc", "Db"], "Batch"),
        (["Ca", "Cb", "Da", "Cc", "Dc", "Db"], "Mixed"),
    ):
        assert pattern([("PICKUP" if code[0] == "C" else "DELIVER", code[1]) for code in sequence]) == expected
    with pytest.raises(ValueError):
        pattern([("PICKUP", "a"), ("DELIVER", "b")])

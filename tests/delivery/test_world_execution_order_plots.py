"""验证两种训练顺序的排程配对和面板阶段标注。"""

import json

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from script.world_executions.step10_plot_object_learning import check_paired_runs, format_axis, summarize


def test_reversed_block_pairing_rejects_reordered_trials(tmp_path):
    settings = dict(blocks=["Package", "Batch"], repeats=1, trials_per_block=2, seed=17,
                    step_cost=.1, item_cost=0, gamma=.9, arrival_reward=1, beta=1,
                    fixed_ties=True, beam_width=1, initial_q=0, alpha=.1)
    rows = pd.DataFrame({"repeat": [1]*4, "trial": [1, 2, 3, 4],
                         "block": ["Package", "Package", "Batch", "Batch"],
                         "block_trial": [1, 2, 1, 2], "world_id": [10, 11, 20, 21]})
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    rows.to_csv(tmp_path / "schedule.csv", index=False)
    reverse_dir = tmp_path / "batch_then_package"
    reverse_dir.mkdir()
    (reverse_dir / "settings.json").write_text(json.dumps(dict(settings, blocks=["Batch", "Package"])))
    other = rows.iloc[[2, 3, 0, 1]].assign(trial=[1, 2, 3, 4]).reset_index(drop=True)
    other.to_csv(reverse_dir / "schedule.csv", index=False)
    assert check_paired_runs(tmp_path, reverse_dir, reverse=True) == [.1, .1]
    other.loc[:1, "world_id"] = [21, 20]
    other.to_csv(reverse_dir / "schedule.csv", index=False)
    with pytest.raises(ValueError, match="阶段内题序"):
        check_paired_runs(tmp_path, reverse_dir, reverse=True)


def test_reverse_labels_follow_observed_order():
    blocks = ("Batch", "Package")
    trials = pd.DataFrame([
        dict(repeat=repeat, agent=agent, trial=t, block=block, behavior=block,
             p_package_after=.4, p_batch_after=.6)
        for repeat in [1, 2] for agent in ["Basic", "Object", "Location"]
        for t, block in enumerate(blocks, 1)
    ])
    curves, switch, end = summarize(trials, blocks)
    initial = curves.loc[curves.trial.eq(0)]
    assert set(initial["category"]) == {"Batch", "Package"} and initial["mean"].eq(.5).all()
    with pytest.raises(ValueError, match="顺序"):
        summarize(trials)
    fig, ax = plt.subplots()
    format_axis(ax, 0, end, switch, blocks)
    assert [t.get_text() for t in ax.texts] == ["Batch block", "Package block"]
    plt.close(fig)

"""核对逐trial固定测试的实际抽样、更新后参数及共同随机数。"""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from cognitivemap.agent import MetaController, PROGRAMS
from script.evaluate_normative_test import KINDS, PROGRAM_KEYS, evaluate_fixed_test


@pytest.fixture
def saved_results(tmp_path):
    directory = tmp_path / "results"
    directory.mkdir()
    settings = {"repeats": 2, "evaluation_repeats": 3,
                "parameters": {"beta_meta": 1.}, "agents": ["abstract", "grounded", "linear"],
                "schedules": {"example": [{"kind": kind, "count": 1} for kind in KINDS]}}
    (directory / "settings.json").write_text(json.dumps(settings))
    tasks = pd.DataFrame({"task_id": [10, 20, 30], "source_class": KINDS,
                          "d_PP": [.5, 2., 3.], "d_DD": [0., 0., 0.], "d_PD": [0., 0., 0.]})
    tasks.to_csv(directory / "test_tasks.csv", index=False)
    q = np.asarray([[0., 0., 0.], [80., -80., -80.], [-80., 80., -80.], [-80., -80., 80.]])
    weights = np.zeros((4, 3, 4))
    weights[1, :, 0] = [-80., -80., 80.]
    weights[2] = [[-30., 20., 0., 0.], [30., -20., 0., 0.], [-80., 0., 0., 0.]]
    weights[3] = weights[2]
    np.savez_compressed(directory / "model_states.npz",
                        example_abstract_q_values=np.repeat(q[None], 2, axis=0),
                        example_linear_weights=np.repeat(weights[None], 2, axis=0))
    events = ("A1 B1 A2 B2 A3 B3", "A1 A2 A3 B1 B2 B3", "A1 A2 B1 A3 B2 B3")
    rows = []
    for repeat in range(2):
        for task_index, task in tasks.iterrows():
            for sample in range(3):
                for program_index, program in enumerate(PROGRAMS):
                    pattern = program_index if program_index < 2 else (task_index + sample) % 3
                    steps = 10 + 100 * repeat + 20 * task_index + 5 * sample + program_index
                    rows.append({"rollout_id": f"heldout:{repeat}:{task.task_id}:{program_index}:{sample}",
                                 "repeat": repeat, "sample": sample, "task_id": task.task_id,
                                 "source_class": task.source_class, "program": program,
                                 "events": events[pattern], "pattern": KINDS[pattern],
                                 "steps": steps, "movement_steps": steps - 6, "reward": -.1 * steps})
    pd.DataFrame(rows).sample(frac=1, random_state=7).to_csv(directory / "heldout_rollouts.csv", index=False)
    return directory


def test_each_trial_uses_post_update_state_and_keeps_denominators(saved_results):
    result = evaluate_fixed_test(saved_results)
    assert len(result) == 2 * 3 * 4 * 4
    assert result.loc[result.group == "all", "evaluation_count"].eq(9).all()
    assert result.loc[result.group != "all", "evaluation_count"].eq(3).all()
    for prefix, labels in (("behavior", KINDS), ("program", PROGRAM_KEYS)):
        np.testing.assert_allclose(result[[f"{prefix}_{key}" for key in labels]].sum(axis=1), 1.)
        assert result[[f"{prefix}_{key}_count" for key in labels]].sum(axis=1).eq(result.evaluation_count).all()
    abstract = result.loc[(result.agent == "abstract") & (result.group == "all")]
    assert abstract.loc[abstract.trial == 1, "behavior_package"].eq(1.).all()
    assert abstract.loc[abstract.trial == 2, "behavior_batch"].eq(1.).all()
    assert abstract.loc[abstract.trial == 3, "program_unigram"].eq(1.).all()
    np.testing.assert_allclose(result.steps, result.movement_steps + 6)
    np.testing.assert_allclose(result.reward, -.1 * result.steps)


def test_actual_program_samples_reconstruct_from_common_uniforms_and_real_sequences(saved_results):
    result = evaluate_fixed_test(saved_results, seed=11)
    choices = np.load(saved_results / "fixed_test_choices.npz")
    uniforms = np.random.default_rng([11, 810]).random((2, 3, 3))
    expected = (uniforms[:, :, :, None] > np.asarray([1 / 3, 2 / 3])).sum(axis=-1)
    np.testing.assert_array_equal(choices["example_abstract"][:, 0], expected)
    np.testing.assert_array_equal(choices["example_linear"][:, 0], expected)
    rollouts = pd.read_csv(saved_results / "heldout_rollouts.csv").set_index(["repeat", "task_id", "sample", "program"])
    # 手动从所选真实序列重建比例；结果为有限样本计数，而不是ΣπK。
    for repeat in range(2):
        initial = result.loc[(result.agent == "abstract") & (result.trial == 0) &
                             (result.group == "all") & (result["repeat"] == repeat)].iloc[0]
        counts, costs = np.zeros(3, dtype=int), []
        for task_index, task_id in enumerate((10, 20, 30)):
            for sample in range(3):
                row = rollouts.loc[(repeat, task_id, sample, PROGRAMS[expected[repeat, task_index, sample]])]
                counts[KINDS.index(row.pattern)] += 1
                costs.append(row.steps)
        np.testing.assert_allclose(initial[[f"behavior_{key}" for key in KINDS]].to_numpy(dtype=float), counts / 9)
        assert initial.steps == pytest.approx(np.mean(costs))
    assert not np.allclose(initial[[f"behavior_{key}" for key in KINDS]].to_numpy(dtype=float), [4 / 9, 4 / 9, 1 / 9])


def test_unigram_can_generate_all_three_behaviors_and_baseline_is_flat(saved_results):
    result = evaluate_fixed_test(saved_results)
    baseline = result.loc[result.agent == "grounded"]
    assert baseline.program_unigram.eq(1.).all()
    for _, group in baseline.groupby(["repeat", "group"]):
        assert group[[f"behavior_{key}" for key in KINDS]].nunique().eq(1).all()
        np.testing.assert_allclose(group[[f"behavior_{key}" for key in KINDS]], 1 / 3)
        assert group.steps.nunique() == 1
    choices = np.load(saved_results / "fixed_test_choices.npz")
    assert choices["example_grounded"].dtype == np.uint8
    assert np.all(choices["example_grounded"] == 2)


def test_linear_uses_bias_raw_features_and_read_only_model_states(saved_results):
    sources = ("settings.json", "test_tasks.csv", "model_states.npz", "heldout_rollouts.csv")
    before = {name: hashlib.sha256((saved_results / name).read_bytes()).hexdigest() for name in sources}
    result = evaluate_fixed_test(saved_results, seed=3)
    choices = np.load(saved_results / "fixed_test_choices.npz")["example_linear"]
    assert np.all(choices[:, 1] == 2)  # 第一项bias决定全部任务选Unigram。
    assert np.all(choices[:, 2, 0] == 1)
    assert np.all(choices[:, 2, 1:] == 0)
    np.testing.assert_array_equal(choices[:, 2], choices[:, 3])  # 参数不变、共同随机数不变。
    parameters = np.load(saved_results / "model_states.npz")["example_linear_weights"][0, 2]
    meta = MetaController(value_model="linear", beta=1., weights=parameters)
    features = pd.read_csv(saved_results / "test_tasks.csv")[["d_PP", "d_DD", "d_PD"]].to_numpy()
    np.testing.assert_array_equal(meta.get_program_probs(features).argmax(axis=1), [1, 0, 0])
    after = {name: hashlib.sha256((saved_results / name).read_bytes()).hexdigest() for name in sources}
    assert before == after
    linear = result.loc[(result.agent == "linear") & (result.trial == 2) & (result.group == "all")]
    np.testing.assert_allclose(linear.program_package, 2 / 3)


def test_cache_checks_seed_inputs_outputs_and_can_refresh(saved_results):
    first = evaluate_fixed_test(saved_results, seed=0)
    pd.testing.assert_frame_equal(first, evaluate_fixed_test(saved_results, seed=0))
    with pytest.raises(ValueError, match="配置、来源或结果已变化"):
        evaluate_fixed_test(saved_results, seed=2)
    evaluate_fixed_test(saved_results, seed=2, force=True)
    output = saved_results / "fixed_test_by_trial.csv"
    output.write_text(output.read_text() + "\n")
    with pytest.raises(ValueError, match="配置、来源或结果已变化"):
        evaluate_fixed_test(saved_results, seed=2)
    evaluate_fixed_test(saved_results, seed=2, force=True)
    tasks = pd.read_csv(saved_results / "test_tasks.csv")
    tasks.loc[0, "d_PP"] = 1.
    tasks.to_csv(saved_results / "test_tasks.csv", index=False)
    with pytest.raises(ValueError, match="配置、来源或结果已变化"):
        evaluate_fixed_test(saved_results, seed=2)


def test_classification_uses_complete_events_and_checks_saved_pattern(saved_results):
    path = saved_results / "heldout_rollouts.csv"
    rollouts = pd.read_csv(path)
    rollouts.loc[0, "pattern"] = "mixed" if rollouts.loc[0, "pattern"] != "mixed" else "package"
    rollouts.to_csv(path, index=False)
    with pytest.raises(ValueError, match="真实事件序列不一致"):
        evaluate_fixed_test(saved_results)

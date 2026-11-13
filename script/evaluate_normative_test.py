"""逐trial在固定测试题上抽样程序，按已真实执行的事件序列统计行为。"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.agent import MetaController, PROGRAMS
from cognitivemap.task.optimal import sequence_type


FEATURES = ("d_PP", "d_DD", "d_PD")
KINDS = ("package", "batch", "mixed")
PROGRAM_KEYS = ("package", "batch", "unigram")
DEFAULT_RESULTS = ROOT / "data/normative_agent_max2_experiment"


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate_fixed_test(result_dir, seed=0, force=False):
    """使用更新后参数和共同随机数，返回固定测试集每trial的实际抽样比例。

    下层不依赖Meta参数，故同一repeat、题目、程序、sample对应的真实轨迹可
    跨时点复用。每题每sample实际抽取一个程序，不以概率混合代替序列计数。
    """
    directory = Path(result_dir)
    inputs = [directory / name for name in
              ("settings.json", "model_states.npz", "test_tasks.csv", "heldout_rollouts.csv")]
    inputs += [Path(__file__), ROOT / "src/cognitivemap/agent/meta_controller.py",
               ROOT / "src/cognitivemap/agent/programs.py", ROOT / "src/cognitivemap/task/optimal.py"]
    config = {"seed": seed, "source_hashes": {str(path.resolve()): _hash(path) for path in inputs}}
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    summary_path = directory / "fixed_test_summary.json"
    if summary_path.exists() and not force:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if (summary["config_hash"] != config_hash or
                any(_hash(directory / name) != expected for name, expected in summary["output_hashes"].items())):
            raise ValueError("固定测试的配置、来源或结果已变化；请用force=True重新计算")
        return pd.read_csv(directory / "fixed_test_by_trial.csv")

    settings = json.loads((directory / "settings.json").read_text(encoding="utf-8"))
    tasks = pd.read_csv(directory / "test_tasks.csv")
    rollouts = pd.read_csv(directory / "heldout_rollouts.csv")
    patterns = rollouts.events.map(lambda value: sequence_type(value.split())).replace({"free": "mixed"})
    if not patterns.eq(rollouts.pattern).all():
        raise ValueError("已保存的行为类别与真实事件序列不一致")
    rollouts["pattern_index"] = patterns.map(dict(zip(KINDS, range(3))))
    repeats, samples = settings["repeats"], settings["evaluation_repeats"]
    task_ids = tasks.task_id.tolist()
    index = pd.MultiIndex.from_product(
        [range(repeats), task_ids, range(samples), PROGRAMS],
        names=["repeat", "task_id", "sample", "program"])
    ordered = rollouts.set_index(index.names).loc[index]
    shape = (repeats, len(tasks), samples, len(PROGRAMS))
    outcomes = {name: ordered[name].to_numpy().reshape(shape) for name in
                ("pattern_index", "movement_steps", "steps", "reward")}
    uniforms = np.random.default_rng([seed, 810]).random((repeats, len(tasks), samples))
    groups = {"all": np.ones(len(tasks), dtype=bool),
              **{kind: tasks.source_class.eq(kind).to_numpy() for kind in KINDS}}
    task_index, sample_index = np.arange(len(tasks))[:, None], np.arange(samples)[None, :]
    features = tasks[list(FEATURES)].to_numpy(dtype=np.float64)
    rows, choices = [], {}
    with np.load(directory / "model_states.npz") as archive:
        states = {name: archive[name] for name in archive.files}
        for schedule, stages in settings["schedules"].items():
            trial_count = sum(stage["count"] for stage in stages)
            for name in settings["agents"]:
                selection = np.empty((repeats, trial_count + 1, len(tasks), samples), dtype=np.uint8)
                for repeat in range(repeats):
                    for trial in range(trial_count + 1):
                        if name == "grounded":
                            selected = np.full((len(tasks), samples), 2, dtype=np.uint8)
                        else:
                            if name == "linear":
                                meta = MetaController(value_model="linear", beta=settings["parameters"]["beta_meta"],
                                                      weights=states[f"{schedule}_{name}_weights"][repeat, trial])
                            else:
                                meta = MetaController(value_model="direct", beta=settings["parameters"]["beta_meta"],
                                                      q_values=states[f"{schedule}_{name}_q_values"][repeat, trial])
                            probabilities = meta.get_program_probs(features)
                            selected = (uniforms[repeat, :, :, None] >
                                        np.cumsum(probabilities, axis=1)[:, None, :-1]).sum(axis=-1).astype(np.uint8)
                        selection[repeat, trial] = selected
                        observed = {key: values[repeat, task_index, sample_index, selected]
                                    for key, values in outcomes.items()}
                        for group, mask in groups.items():
                            denominator = int(mask.sum()) * samples
                            counts = np.bincount(observed["pattern_index"][mask].ravel(), minlength=3)
                            program_counts = np.bincount(selected[mask].ravel(), minlength=3)
                            rows.append({"schedule": schedule, "repeat": repeat, "agent": name,
                                         "trial": trial, "group": group, "task_count": int(mask.sum()),
                                         "evaluation_count": denominator,
                                         **{f"behavior_{kind}_count": int(counts[i]) for i, kind in enumerate(KINDS)},
                                         **{f"behavior_{kind}": counts[i] / denominator for i, kind in enumerate(KINDS)},
                                         **{f"program_{key}_count": int(program_counts[i]) for i, key in enumerate(PROGRAM_KEYS)},
                                         **{f"program_{key}": program_counts[i] / denominator for i, key in enumerate(PROGRAM_KEYS)},
                                         **{key: float(observed[key][mask].mean()) for key in
                                            ("movement_steps", "steps", "reward")}})
                choices[f"{schedule}_{name}"] = selection
    result = pd.DataFrame(rows)
    result.to_csv(directory / "fixed_test_by_trial.csv", index=False)
    np.savez_compressed(directory / "fixed_test_choices.npz", **choices)
    summary = {**config, "config_hash": config_hash, "repeats": repeats,
               "samples_per_task": samples, "task_ids": task_ids, "program_order": list(PROGRAMS),
               "behavior_order": list(KINDS), "choices_axes": ["repeat", "trial", "task", "sample"],
               "uniform_rule": "default_rng([seed,810]).random((repeats,task_count,samples))；跨时点、Agent与结构共用",
               "state_rule": "trial=0为初始参数；trial=n为第n次训练反馈更新后的参数",
               "execution_rule": "每题每sample从当前softmax实际抽样一个程序；复用相同repeat/task_id/program/sample的真实执行轨迹",
               "classification_rule": "根据完整六事件序列分类；Unigram可能产生Package、Batch或Mixed",
               "trace_rule": "choices中的程序索引加repeat、task_ids与sample唯一定位heldout_rollouts.csv；其rollout_id关联trajectories.jsonl.gz",
               "evaluation_rule": "不更新参数，不调用训练随机数；所有点固定题目与分母，不作滑窗平滑",
               "rows": len(result), "output_hashes": {name: _hash(directory / name) for name in
                   ("fixed_test_by_trial.csv", "fixed_test_choices.npz")}}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    frame = evaluate_fixed_test(args.result_dir, seed=args.seed, force=args.force)
    print(f"固定测试完成：{frame.agent.nunique()}组Agent，{frame['repeat'].nunique()}次独立重复，{len(frame):,}行结果")

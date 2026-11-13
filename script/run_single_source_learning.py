"""分别只用一种来源任务，检查真实逐trial学习需要多少反馈。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.agent import SRController
from cognitivemap.task import DeliveryEnv
from cognitivemap.task.optimal import sequence_type
from script.agent_execution import run_episode
from script.run_normative_experiment import FEATURES, KINDS, PROGRAM_KEYS, _agent, _tasks, _trajectory


DEFAULT_REFERENCE = ROOT / "data/normative_agent_max2_schedules"
DEFAULT_RESULTS = ROOT / "data/normative_agent_single_source_learning"
AGENTS = ("abstract", "linear")


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _run_source(kind, schedule, data_dir, output_dir, parameters, trials, repeats, seed):
    """每种来源独立执行，两个模型共享题目顺序，导航和选择独立抽样。"""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    frame = pd.read_csv(data_dir / "train.csv")
    frame = frame.loc[frame.source_class == kind].reset_index(drop=True)
    env = DeliveryEnv(data_dir / "grid_layout.json", frame.iloc[0].to_dict(),
                      completion_bonus=0, step_cost=parameters["step_cost"])
    tasks = _tasks(frame, env)
    sr = SRController(gamma=parameters["gamma_object"], beta=parameters["beta_object"],
                      goal_reward=parameters["goal_reward"])
    sr.reset(env.neighbors)
    kind_index = KINDS.index(kind)
    rows, states = [], {}
    with gzip.open(output_dir / f"trajectories_{kind}.jsonl.gz", "wt", encoding="utf-8") as file:
        for repeat in range(repeats):
            order_rng = np.random.default_rng([seed, repeat, 720, kind_index])
            order = np.concatenate([order_rng.permutation(len(tasks))
                                    for _ in range((trials + len(tasks) - 1) // len(tasks))])[:trials]
            for agent_index, name in enumerate(AGENTS):
                agent = _agent(name, sr, parameters, [seed, repeat, 740, kind_index, agent_index])
                values = [agent.meta.weights.copy() if name == "linear" else agent.meta.q_values.copy()]
                counts = [agent.meta.counts.copy()]
                for trial, index in enumerate(order, 1):
                    task = tasks[int(index)]
                    features = task["features"]
                    pre_q = agent.meta.get_values(features)
                    pre = agent.meta.get_program_probs(features)
                    record = run_episode(agent, env, task, features=features)
                    post_q = agent.meta.get_values(features)
                    post = agent.meta.get_program_probs(features)
                    behavior = sequence_type(record["events"].split())
                    rollout_id = f"training:{schedule}:{repeat}:{name}:{trial}"
                    common = {"schedule": schedule, "repeat": repeat, "agent": name, "trial": trial}
                    rows.append({**common, "rollout_id": rollout_id, "phase": kind, "phase_trial": trial,
                                 "stage_index": 0, "cycle": (trial - 1) // len(tasks),
                                 "source_class": kind, "task_id": task["row"]["task_id"],
                                 "layout_id": task["row"]["layout_id"],
                                 **{key: record[key] for key in
                                    ("program", "events", "steps", "movement_steps", "reward", "predicted")},
                                 "pattern": "mixed" if behavior == "free" else behavior,
                                 "error": record["prediction_error"],
                                 **dict(zip((f"pre_Q_{key}" for key in PROGRAM_KEYS), pre_q)),
                                 **dict(zip((f"post_Q_{key}" for key in PROGRAM_KEYS), post_q)),
                                 **dict(zip((f"pre_{key}" for key in PROGRAM_KEYS), pre)),
                                 **dict(zip((f"post_{key}" for key in PROGRAM_KEYS), post))})
                    _trajectory(file, {**common, "rollout_id": rollout_id, "purpose": "training",
                                       "task_id": task["row"]["task_id"]}, record)
                    values.append(agent.meta.weights.copy() if name == "linear" else agent.meta.q_values.copy())
                    counts.append(agent.meta.counts.copy())
                label = "weights" if name == "linear" else "q_values"
                states.setdefault(f"{schedule}_{name}_{label}", []).append(values)
                states.setdefault(f"{schedule}_{name}_counts", []).append(counts)
            if (repeat + 1) % 5 == 0 or repeat + 1 == repeats:
                print(f"纯{kind}训练：{repeat + 1}/{repeats}次独立重复，每模型{trials}trial", flush=True)
    pd.DataFrame(rows).to_csv(output_dir / f"training_{kind}.csv", index=False)
    np.savez_compressed(output_dir / f"states_{kind}.npz", **states)


def run_single_source_learning(reference_dir=DEFAULT_REFERENCE, output_dir=DEFAULT_RESULTS,
                               trials=1000, repeats=20, seed=0, workers=3, force=False):
    """冻结参考分析的执行器和测试集；单来源训练池逐轮打乱，跨轮重复。"""
    reference_dir, output_dir = Path(reference_dir), Path(output_dir)
    reference = json.loads((reference_dir / "settings.json").read_text(encoding="utf-8"))
    if repeats > reference["repeats"]:
        raise ValueError("独立重复数不能超过参考固定SR轨迹的repeat数")
    data_dir = Path(reference["data_dir"])
    parameters = reference["parameters"]
    schedules = {f"{prefix}{trials}": [{"kind": kind, "count": trials}]
                 for prefix, kind in zip(("P", "B", "M"), KINDS)}
    sources = [reference_dir / name for name in
               ("settings.json", "test_tasks.csv", "heldout_rollouts.csv", "trajectories.jsonl.gz")]
    sources += [data_dir / "train.csv", data_dir / "grid_layout.json", Path(__file__),
                ROOT / "script/run_normative_experiment.py", ROOT / "script/agent_execution.py",
                *sorted((ROOT / "src/cognitivemap/agent").glob("*.py")),
                *sorted((ROOT / "src/cognitivemap/task").glob("*.py"))]
    settings = {"parameters": parameters, "repeats": repeats, "schedules": schedules,
                "agents": list(AGENTS), "trials": trials, "seed": seed,
                "data_dir": str(data_dir.resolve()), "reference_dir": str(reference_dir.resolve()),
                "test_per_class": reference["test_per_class"],
                "evaluation_repeats": reference["evaluation_repeats"],
                "feature_order": ["bias", *FEATURES],
                "source_hashes": {str(path.resolve()): _hash(path) for path in sources}}
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    summary_path = output_dir / "summary.json"
    if summary_path.exists() and not force:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary["config_hash"] != key:
            raise ValueError("配置或来源已变化；请用 force=True 重跑或选择新的结果目录")
        return summary
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.unlink(missing_ok=True)
    shutil.copyfile(data_dir / "train.csv", output_dir / "train_tasks.csv")
    shutil.copyfile(reference_dir / "test_tasks.csv", output_dir / "test_tasks.csv")
    heldout = pd.read_csv(reference_dir / "heldout_rollouts.csv")
    heldout = heldout.loc[heldout.repeat < repeats]
    if repeats == reference["repeats"]:
        shutil.copyfile(reference_dir / "heldout_rollouts.csv", output_dir / "heldout_rollouts.csv")
    else:
        heldout.to_csv(output_dir / "heldout_rollouts.csv", index=False)
    settings.update({"config_hash": key,
                     "reward_rule": "R=-step_cost×全部基本动作数，含交互；无认知罚分、终局奖金或bootstrap",
                     "training_rule": "每repeat从零初始化；单来源池逐轮独立打乱、每轮无放回遍历；跨轮重复题目，每trial真实执行后只更新所选程序一次",
                     "test_kernel_rule": "完整复用参考分析的固定测试题与对应repeat的真实SR程序轨迹；不重新抽题、不学习、不消耗训练随机数",
                     "trajectory_rule": "trajectories.jsonl.gz合并本次真实训练轨迹和参考heldout轨迹，rollout_id可定位完整外部过程",
                     "trial_rule": "trial为反馈次数，不等于不同任务数；每轮遍历完整训练池，末轮只执行尚需的trial数"})
    (output_dir / "settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    arguments = [(kind, schedule, data_dir, output_dir, parameters, trials, repeats, seed)
                 for kind, schedule in zip(KINDS, schedules)]
    if workers == 1:
        for args in arguments:
            _run_source(*args)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_run_source, *args) for args in arguments]
            for future in futures:
                future.result()
    training = pd.concat([pd.read_csv(output_dir / f"training_{kind}.csv") for kind in KINDS],
                         ignore_index=True)
    training.to_csv(output_dir / "training.csv", index=False)
    states = {}
    for kind in KINDS:
        with np.load(output_dir / f"states_{kind}.npz") as arrays:
            states.update({name: arrays[name] for name in arrays.files})
    np.savez_compressed(output_dir / "model_states.npz", **states)
    # gzip支持串接数据流，直接合并分来源的外部训练记录，避免重复压缩大轨迹。
    with (output_dir / "trajectories.jsonl.gz").open("wb") as file:
        for kind in KINDS:
            with (output_dir / f"trajectories_{kind}.jsonl.gz").open("rb") as part:
                shutil.copyfileobj(part, file)
    with gzip.open(output_dir / "trajectories.jsonl.gz", "at", encoding="utf-8") as target:
        with gzip.open(reference_dir / "trajectories.jsonl.gz", "rt", encoding="utf-8") as source:
            for line in source:
                record = json.loads(line)
                if record["purpose"] == "heldout" and record["repeat"] < repeats:
                    target.write(line)
    for kind in KINDS:
        for name in (f"training_{kind}.csv", f"states_{kind}.npz", f"trajectories_{kind}.jsonl.gz"):
            (output_dir / name).unlink()
    frame = pd.read_csv(output_dir / "train_tasks.csv")
    summary = {"config_hash": key, "repeats": repeats, "trials_per_model_and_source": trials,
               "training_episodes": len(training), "unique_training_tasks": int(training.task_id.nunique()),
               "unique_training_tasks_by_source": training.groupby("source_class").task_id.nunique().to_dict(),
               "available_training_tasks_by_source": frame.groupby("source_class").size().to_dict(),
               "new_heldout_episodes": 0, "reused_heldout_episodes": len(heldout),
               "elapsed_seconds": time.perf_counter() - started, "parameters": parameters,
               "trial_rule": "训练trial包含跨轮重复，不等于unique_training_tasks"}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_single_source_learning(**vars(args)), ensure_ascii=False, indent=2))

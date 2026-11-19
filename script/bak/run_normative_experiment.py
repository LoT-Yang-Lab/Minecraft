"""以真实逐步执行比较 Abstract、Grounded 与额外的线性 Meta 对照。"""

import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.agent import HRLAgent, MetaController, PROGRAMS, SRController
from cognitivemap.task import DeliveryEnv
from cognitivemap.task.optimal import sequence_type
from script.agent_execution import run_episode


DEFAULT_DATA = ROOT / "data/maps/rooms_normative_001"
DEFAULT_RESULTS = ROOT / "data/normative_agent_experiment"
FEATURES = ("d_PP", "d_DD", "d_PD")
KINDS = ("package", "batch", "mixed")
PROGRAM_KEYS = ("package", "batch", "unigram")
SCHEDULES = {"P30_B30_M30": [{"kind": "package", "count": 30},
                            {"kind": "batch", "count": 30},
                            {"kind": "mixed", "count": 30}]}


def _tasks(frame, env):
    cells = {tuple(cell): i for i, cell in enumerate(env.cells)}
    tasks = []
    for row in frame.to_dict("records"):
        positions = {event: cells[int(row[f"{event}_row"]), int(row[f"{event}_col"])]
                     for event in ("player", "A1", "A2", "A3", "B1", "B2", "B3")}
        tasks.append({"row": row, "start_pos": positions.pop("player"), "targets": positions,
                      "features": np.asarray([row[name] for name in FEATURES], dtype=np.float64)})
    return tasks


def _agent(name, sr, parameters, seed):
    navigator = copy.copy(sr)
    navigator.rng = np.random.default_rng([*seed, 2])
    model = "linear" if name == "linear" else "direct"
    meta = None if name == "grounded" else MetaController(
        value_model=model, alpha=parameters[f"alpha_{model}"], beta=parameters["beta_meta"],
        rng=np.random.default_rng([*seed, 1]))
    return HRLAgent(meta, navigator)


def _trajectory(file, context, record):
    """外部轨迹不包含内部程序或Q；用rollout_id关联内部诊断表。"""
    file.write(json.dumps({**context, **{key: record[key] for key in
                           ("actions", "positions", "progresses", "events", "steps", "movement_steps", "reward")}},
                          ensure_ascii=False) + "\n")


def calibrate(data_dir, output_dir=None, gamma_candidates=(.9, .97, .99),
              beta_candidates=(10., 30., 100., 300.), per_class=4, repeats=1, seed=0):
    """只用校准集最小化平均真实动作数；反馈尺度预先决定Meta逆温度。"""
    data_dir = Path(data_dir)
    frame = pd.read_csv(data_dir / "calibration.csv")
    selected = []
    for index, kind in enumerate(KINDS):
        pool = frame.loc[frame.source_class == kind]
        take = np.random.default_rng([seed, 101, index]).choice(len(pool), min(per_class, len(pool)), replace=False)
        selected.append(pool.iloc[take])
    selected = pd.concat(selected, ignore_index=True)
    env = DeliveryEnv(data_dir / "grid_layout.json", selected.iloc[0].to_dict(),
                      completion_bonus=0, step_cost=.1)
    tasks = _tasks(selected, env)
    records = []
    directory = None if output_dir is None else Path(output_dir)
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
        trajectory_file = gzip.open(directory / "calibration_trajectories.jsonl.gz", "wt", encoding="utf-8")
    else:
        trajectory_file = None
    try:
        for gamma_index, gamma in enumerate(gamma_candidates):
            sr = SRController(gamma=gamma)
            sr.reset(env.neighbors)
            for beta_index, beta in enumerate(beta_candidates):
                sr.beta = beta
                for repeat in range(repeats):
                    for task in tasks:
                        for program_index, program in enumerate(PROGRAMS):
                            agent = _agent("abstract", sr,
                                           {"alpha_direct": .1, "beta_meta": 1.},
                                           [seed, 102, gamma_index, beta_index, repeat,
                                            int(task["row"]["task_id"]), program_index])
                            record = run_episode(agent, env, task, learn=False, program=program)
                            row = {"rollout_id": len(records), "gamma_object": float(gamma),
                                   "beta_object": float(beta), "repeat": repeat,
                                   "task_id": task["row"]["task_id"], "source_class": task["row"]["source_class"],
                                   "program": program, **{key: record[key] for key in
                                   ("steps", "movement_steps", "reward", "events")}}
                            if trajectory_file is not None:
                                _trajectory(trajectory_file, {"rollout_id": len(records), "purpose": "calibration",
                                                             "task_id": row["task_id"]}, record)
                            records.append(row)
                print(f"独立校准：gamma={gamma:g}，beta={beta:g} 已完成", flush=True)
    finally:
        if trajectory_file is not None:
            trajectory_file.close()
    records = pd.DataFrame(records)
    summary = records.groupby(["gamma_object", "beta_object"], as_index=False).agg(
        mean_steps=("steps", "mean"), mean_reward=("reward", "mean"), episodes=("steps", "size"))
    best = summary.sort_values(["mean_steps", "gamma_object", "beta_object"]).iloc[0]
    matched = ((records.gamma_object == best.gamma_object) & (records.beta_object == best.beta_object))
    median_cost = float((-records.loc[matched, "reward"]).median())
    norm = 1 + np.square(selected[list(FEATURES)].to_numpy()).sum(axis=1)
    parameters = {"gamma_object": float(best.gamma_object), "beta_object": float(best.beta_object),
                  "goal_reward": 1., "step_cost": .1, "alpha_direct": .1,
                  "alpha_linear": float(.1 / norm.mean()), "beta_meta": 10 / median_cost,
                  "feature_squared_norm_mean": float(norm.mean()), "calibration_median_cost": median_cost}
    summary["selected"] = ((summary.gamma_object == best.gamma_object) & (summary.beta_object == best.beta_object))
    if directory is not None:
        records.to_csv(directory / "calibration.csv", index=False)
        summary.to_csv(directory / "calibration_summary.csv", index=False)
        selected.to_csv(directory / "calibration_tasks.csv", index=False)
        (directory / "parameters.json").write_text(json.dumps(parameters, ensure_ascii=False, indent=2) + "\n")
    return parameters, records


def _kernel(tasks, env, sr, parameters, repeats, seed, purpose, trajectory_file, records):
    """共同固定执行器的独立反事实诊断；不向任何训练Agent提供奖励。"""
    patterns = np.zeros((len(tasks), 3, 3))
    costs = {name: np.zeros((len(tasks), 3)) for name in ("movement_steps", "steps", "reward")}
    for task_index, task in enumerate(tasks):
        for program_index, program in enumerate(PROGRAMS):
            for sample in range(repeats):
                agent = _agent("abstract", sr, parameters,
                               [*seed, int(task["row"]["task_id"]), program_index, sample])
                record = run_episode(agent, env, task, program=program, learn=False)
                kind = sequence_type(record["events"].split())
                kind = "mixed" if kind == "free" else kind
                patterns[task_index, program_index, KINDS.index(kind)] += 1 / repeats
                for name in costs:
                    costs[name][task_index, program_index] += record[name] / repeats
                rollout_id = f"{purpose}:{seed[1]}:{task['row']['task_id']}:{program_index}:{sample}"
                records.append({"rollout_id": rollout_id, "repeat": seed[1], "sample": sample,
                                "task_id": task["row"]["task_id"], "source_class": task["row"]["source_class"],
                                "purpose": purpose, "program": program, "pattern": kind,
                                **{name: record[name] for name in (*costs, "events")}})
                _trajectory(trajectory_file, {"rollout_id": rollout_id, "purpose": purpose,
                                             "repeat": seed[1], "task_id": task["row"]["task_id"]}, record)
    return {"patterns": patterns, **costs}


def run_experiment(data_dir, output_dir, parameters, repeats=20, schedules=None, test_per_class=60,
                   window=10, evaluation_repeats=3, prediction_repeats=1, seed=0, force=False,
                   include_linear=True):
    """独立重复内连续学习；主要行为来自训练实际序列，固定测试只在检查点执行。"""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    schedules = SCHEDULES if schedules is None else schedules
    agents = ("abstract", "grounded", "linear") if include_linear else ("abstract", "grounded")
    sources = [data_dir / name for name in ("grid_layout.json", "train.csv", "calibration.csv", "test.csv", "conditions.csv")]
    sources += [Path(__file__), ROOT / "script/agent_execution.py",
                *sorted((ROOT / "src/cognitivemap/agent").glob("*.py")),
                *sorted((ROOT / "src/cognitivemap/task").glob("*.py"))]
    hashes = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    settings = {"parameters": parameters, "repeats": repeats, "schedules": schedules, "agents": agents,
                "test_per_class": test_per_class, "window": window, "evaluation_repeats": evaluation_repeats,
                "prediction_repeats": prediction_repeats, "seed": seed, "source_hashes": hashes}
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
    train_frame = pd.read_csv(data_dir / "train.csv")
    test_frame = pd.read_csv(data_dir / "test.csv")
    tests = []
    for index, kind in enumerate(KINDS):
        pool = test_frame.loc[test_frame.source_class == kind]
        take = np.random.default_rng([seed, 110, index]).choice(len(pool), test_per_class, replace=False)
        tests.append(pool.iloc[take])
    test_frame = pd.concat(tests, ignore_index=True)
    conditions = pd.read_csv(data_dir / "conditions.csv")
    env = DeliveryEnv(data_dir / "grid_layout.json", train_frame.iloc[0].to_dict(),
                      completion_bonus=0, step_cost=parameters["step_cost"])
    train, tests = _tasks(train_frame, env), _tasks(test_frame, env)
    test_features = np.asarray([task["features"] for task in tests])
    condition_features = conditions[list(FEATURES)].to_numpy()
    sr = SRController(gamma=parameters["gamma_object"], beta=parameters["beta_object"],
                      goal_reward=parameters["goal_reward"])
    sr.reset(env.neighbors)
    train_frame.to_csv(output_dir / "train_tasks.csv", index=False)
    test_frame.to_csv(output_dir / "test_tasks.csv", index=False)
    conditions.to_csv(output_dir / "condition_tasks.csv", index=False)
    settings.update({"config_hash": key, "data_dir": str(data_dir.resolve()), "feature_order": ["bias", *FEATURES],
                     "reward_rule": "R=-step_cost×全部基本动作数，含交互；无认知罚分、终局奖金或跨trial bootstrap",
                     "calibration_rule": "只用校准集最小化全部程序的平均真实T；beta_meta=10/所选执行器的校准median(-R)",
                     "prediction_rule": "训练任务上独立forced-program执行构成共同kernel，再按更新前pi混合；不参与学习",
                     "fixed_test_rule": "同repeat固定测试题和共同forced-program kernel，仅在0和各阶段末按当前pi计算期望行为；不参与学习",
                     "trajectory_rule": "trajectories.jsonl.gz只保存外部动作、位置、进度、事件与回报；内部program、Q另见CSV",
                     "linear_role": "额外三距离加bias的线性Meta对照，不属于文档的直接Q模型"})
    (output_dir / "settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n")
    training, predictions, checkpoints, evaluations, conditional, diagnostics = [], [], [], [], [], []
    state_arrays = {}
    maximum = {kind: max(sum(stage["count"] for stage in stages if stage["kind"] == kind)
                         for stages in schedules.values()) for kind in KINDS}
    with gzip.open(output_dir / "trajectories.jsonl.gz", "wt", encoding="utf-8") as trajectory_file:
        for repeat in range(repeats):
            pools = {}
            for index, kind in enumerate(KINDS):
                pool = [task for task in train if task["row"]["source_class"] == kind]
                take = np.random.default_rng([seed, repeat, 120, index]).choice(len(pool), maximum[kind], replace=False)
                pools[kind] = [pool[int(j)] for j in take]
            test_kernel = _kernel(tests, env, sr, parameters, evaluation_repeats,
                                  [seed, repeat, 200], "heldout", trajectory_file, diagnostics)
            # 三Agent及不同任务结构共用诊断kernel，训练仍逐局独立真实执行。
            probe_tasks = [task for kind in KINDS for task in pools[kind]]
            probe = (_kernel(probe_tasks, env, sr, parameters, prediction_repeats,
                             [seed, repeat, 300], "prediction", trajectory_file, diagnostics)
                     if prediction_repeats else None)
            probe_ids = {task["row"]["task_id"]: index for index, task in enumerate(probe_tasks)}
            for schedule, stages in schedules.items():
                plan, counts = [], dict.fromkeys(KINDS, 0)
                for stage_index, stage in enumerate(stages):
                    kind = stage["kind"]
                    for phase_trial in range(1, stage["count"] + 1):
                        plan.append((kind, phase_trial, stage_index, pools[kind][counts[kind]]))
                        counts[kind] += 1
                ends = {0, *np.cumsum([stage["count"] for stage in stages]).tolist()}
                for agent_index, name in enumerate(agents):
                    agent = _agent(name, sr, parameters, [seed, repeat, 400, agent_index])
                    states, update_counts = [], []
                    for trial in range(len(plan) + 1):
                        common = {"schedule": schedule, "repeat": repeat, "agent": name, "trial": trial}
                        phase = "initial"
                        if trial:
                            phase, phase_trial, stage_index, task = plan[trial - 1]
                            features = task["features"]
                            pre_q = np.full(3, np.nan) if agent.meta is None else agent.meta.get_values(features)
                            pre = np.array([0., 0., 1.]) if agent.meta is None else agent.meta.get_program_probs(features)
                            record = run_episode(agent, env, task, features=features)
                            post_q = np.full(3, np.nan) if agent.meta is None else agent.meta.get_values(features)
                            post = np.array([0., 0., 1.]) if agent.meta is None else agent.meta.get_program_probs(features)
                            kind = sequence_type(record["events"].split())
                            pattern = "mixed" if kind == "free" else kind
                            rollout_id = f"training:{schedule}:{repeat}:{name}:{trial}"
                            training.append({**common, "rollout_id": rollout_id, "phase": phase,
                                             "phase_trial": phase_trial, "stage_index": stage_index,
                                             "source_class": task["row"]["source_class"],
                                             "task_id": task["row"]["task_id"], "layout_id": task["row"]["layout_id"],
                                             **{key: record[key] for key in ("program", "events", "steps", "movement_steps", "reward", "predicted")},
                                             "pattern": pattern, "error": record["prediction_error"],
                                             **dict(zip((f"pre_Q_{key}" for key in PROGRAM_KEYS), pre_q)),
                                             **dict(zip((f"post_Q_{key}" for key in PROGRAM_KEYS), post_q)),
                                             **dict(zip((f"pre_{key}" for key in PROGRAM_KEYS), pre)),
                                             **dict(zip((f"post_{key}" for key in PROGRAM_KEYS), post))})
                            _trajectory(trajectory_file, {**common, "rollout_id": rollout_id, "purpose": "training",
                                                         "task_id": task["row"]["task_id"]}, record)
                            if probe is not None:
                                index = probe_ids[task["row"]["task_id"]]
                                predicted = pre @ probe["patterns"][index]
                                predictions.append({**common, "task_id": task["row"]["task_id"], "phase": phase,
                                                    "phase_trial": phase_trial, "stage_index": stage_index,
                                                    **dict(zip((f"predict_{key}" for key in KINDS), predicted))})
                        if agent.meta is not None:
                            states.append(agent.meta.weights.copy() if name == "linear" else agent.meta.q_values.copy())
                            update_counts.append(agent.meta.counts.copy())
                        if trial not in ends:
                            continue
                        probabilities = (np.tile([0., 0., 1.], (len(tests), 1)) if agent.meta is None
                                         else agent.meta.get_program_probs(test_features))
                        q = np.full((len(tests), 3), np.nan) if agent.meta is None else agent.meta.get_values(test_features)
                        checkpoints.append({**common, "phase": phase, "task_count": len(tests),
                                            **dict(zip((f"Q_{key}" for key in PROGRAM_KEYS), q.mean(axis=0))),
                                            **dict(zip(PROGRAM_KEYS, probabilities.mean(axis=0)))})
                        behavior = np.einsum("ij,ijk->ik", probabilities, test_kernel["patterns"])
                        for group in ("all", *KINDS):
                            mask = np.ones(len(tests), dtype=bool) if group == "all" else test_frame.source_class.eq(group).to_numpy()
                            evaluations.append({**common, "phase": phase, "group": group, "task_count": int(mask.sum()),
                                                **dict(zip((f"behavior_{key}" for key in KINDS), behavior[mask].mean(axis=0))),
                                                **dict(zip((f"program_{key}" for key in PROGRAM_KEYS), probabilities[mask].mean(axis=0))),
                                                **{key: float(np.sum(probabilities[mask] * test_kernel[key][mask], axis=1).mean())
                                                   for key in ("movement_steps", "steps", "reward")}})
                        if name == "linear":
                            p = agent.meta.get_program_probs(condition_features)
                            for condition in sorted(conditions.condition.unique()):
                                mask = conditions.condition.eq(condition).to_numpy()
                                conditional.append({**common, "condition": condition, "task_count": int(mask.sum()),
                                                    **dict(zip((f"program_{key}" for key in PROGRAM_KEYS), p[mask].mean(axis=0)))})
                    if agent.meta is not None:
                        label = "weights" if name == "linear" else "q_values"
                        state_arrays.setdefault(f"{schedule}_{name}_{label}", []).append(states)
                        state_arrays.setdefault(f"{schedule}_{name}_counts", []).append(update_counts)
            print(f"真实逐trial学习：{repeat + 1}/{repeats} 次独立重复完成", flush=True)
    empty_columns = {
        "prediction": ["schedule", "repeat", "agent", "trial", "task_id", "phase", "phase_trial", "stage_index",
                       *(f"predict_{key}" for key in KINDS)],
        "condition_probabilities": ["schedule", "repeat", "agent", "trial", "condition", "task_count",
                                    *(f"program_{key}" for key in PROGRAM_KEYS)],
    }
    for name, rows in (("training", training), ("prediction", predictions), ("checkpoints", checkpoints),
                       ("fixed_evaluation", evaluations), ("condition_probabilities", conditional)):
        pd.DataFrame(rows, columns=None if rows else empty_columns[name]).to_csv(output_dir / f"{name}.csv", index=False)
    records = pd.DataFrame(diagnostics)
    for purpose in ("heldout", "prediction"):
        records.loc[records.purpose == purpose].to_csv(output_dir / f"{purpose}_rollouts.csv", index=False)
    np.savez_compressed(output_dir / "model_states.npz", **state_arrays)
    summary = {"config_hash": key, "repeats": repeats, "training_episodes": len(training),
               "heldout_episodes": int(records.purpose.eq("heldout").sum()),
               "prediction_episodes": int(records.purpose.eq("prediction").sum()),
               "elapsed_seconds": time.perf_counter() - started, "parameters": parameters}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--test-per-class", type=int, default=60)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    parameters, _ = calibrate(args.data_dir, args.output_dir)
    print(json.dumps(run_experiment(args.data_dir, args.output_dir, parameters, repeats=args.repeats,
                                    test_per_class=args.test_per_class, force=args.force), ensure_ascii=False, indent=2))

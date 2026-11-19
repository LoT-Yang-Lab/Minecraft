"""比较 Direct-Q full、Linear full 与共同 Grounded 的连续学习。"""

import argparse
import copy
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


BASE = ROOT / "data/maps/rooms_center_001"
DEFAULT_RESULTS = ROOT / "data/agent_learning_comparison_multigoal"
DEFAULT_DATASETS = BASE / "top_gap_task_datasets"
KINDS = ("package", "batch", "mixed")
AGENTS = ("direct", "linear", "grounded")
FEATURES = ("d_PP", "d_DD", "d_PD")
SCHEDULES = {
    "P30_B30": [{"kind": "package", "count": 30}, {"kind": "batch", "count": 30}],
    "P30_B60": [{"kind": "package", "count": 30}, {"kind": "batch", "count": 60}],
    "P30_B30_M30": [{"kind": "package", "count": 30}, {"kind": "batch", "count": 30},
                    {"kind": "mixed", "count": 30}],
    "P30_B60_M90": [{"kind": "package", "count": 30}, {"kind": "batch", "count": 60},
                    {"kind": "mixed", "count": 90}],
}


def split_tasks(source_dir=DEFAULT_DATASETS, seed=0, test_per_class=200,
                condition_per_group=50):
    """读取已按占位布局冻结的三类任务；固定抽取测试题与八条件题。"""
    source_dir = Path(source_dir)
    frames = {part: pd.read_csv(source_dir / f"{part}.csv")
              for part in ("calibration", "train", "test")}
    pools = pd.concat(frames.values(), ignore_index=True)
    tests = []
    for i, kind in enumerate(KINDS):
        candidates = frames["test"].loc[frames["test"].source_class == kind]
        indices = np.random.default_rng([seed, 110, i]).choice(len(candidates), test_per_class, replace=False)
        tests.append(candidates.iloc[indices])
    conditions = []
    condition_pool = pd.read_csv(source_dir / "conditions.csv")
    for i, (condition, frame) in enumerate(condition_pool.groupby("condition", sort=True)):
        indices = np.random.default_rng([seed, 120, i]).choice(len(frame), condition_per_group, replace=False)
        conditions.append(frame.iloc[indices])
    return {"pools": pools, "train": frames["train"], "calibration": frames["calibration"],
            "test": pd.concat(tests, ignore_index=True),
            "conditions": pd.concat(conditions, ignore_index=True),
            "layout_split": pd.read_csv(source_dir / "layout_split.csv"),
            "all_features": np.unique(np.round(pd.read_csv(source_dir / "all_features.csv")[list(FEATURES)].to_numpy(), 12), axis=0)}


def make_agent(kind, sr, parameters, seed):
    """固定同一执行器，分开 Meta 与空间执行的随机数流。"""
    navigator = copy.copy(sr)
    navigator.rng = np.random.default_rng([*seed, 2])
    meta = None if kind == "grounded" else MetaController(
        value_model=kind, beta=parameters["beta_meta"], alpha=parameters[f"alpha_{kind}"],
        rng=np.random.default_rng([*seed, 1]),
    )
    return HRLAgent(meta, navigator)


def physical_tasks(frame, env):
    """一次把任务坐标转换成格子索引，任务类别不进入 Agent 输入。"""
    cells = {tuple(cell): i for i, cell in enumerate(env.cells)}
    tasks = []
    for row in frame.to_dict("records"):
        positions = {name: cells[int(row[f"{name}_row"]), int(row[f"{name}_col"]) ]
                     for name in ("player", "A1", "A2", "A3", "B1", "B2", "B3")}
        tasks.append({"row": row, "start_pos": positions.pop("player"), "targets": positions,
                      "features": np.asarray([row[name] for name in FEATURES], dtype=np.float64)})
    return tasks


def calibrate(tasks, seed):
    """只用独立校准任务匹配含偏置线性特征的更新幅度。"""
    selected = []
    for i, kind in enumerate(KINDS):
        pool = [task for task in tasks if task["row"]["source_class"] == kind]
        indices = np.random.default_rng([seed, 130, i]).choice(len(pool), min(60, len(pool)), replace=False)
        selected.extend(pool[int(j)] for j in indices)
    features = np.asarray([task["features"] for task in selected])
    norm = 1 + np.sum(features ** 2, axis=1)
    parameters = {"alpha_direct": 0.1, "alpha_linear": float(0.1 / norm.mean()),
                  "beta_meta": 0.1, "beta_object": 10.0, "gamma_object": 0.9,
                  "goal_reward": 1.0, "step_cost": 0.1}
    diagnostics = pd.DataFrame([
        {"task_id": task["row"]["task_id"], "source_class": task["row"]["source_class"],
         **dict(zip(FEATURES, task["features"])), "feature_squared_norm": float(value)}
        for task, value in zip(selected, norm)
    ])
    return parameters, diagnostics, {"feature_squared_norm_mean": float(norm.mean()),
                                      "feature_squared_norm_min": float(norm.min()),
                                      "feature_squared_norm_max": float(norm.max()),
                                      "calibration_feature_tasks": len(selected)}


def build_test_cache(tasks, env, sr, parameters, repeats, seed):
    """用独立真实执行缓存冻结测试噪声；不产生训练反馈。"""
    rows = []
    moves = np.empty((repeats, len(tasks), len(PROGRAMS)), dtype=np.int64)
    patterns = np.empty_like(moves)
    for repeat in range(repeats):
        for j, task in enumerate(tasks):
            for index, program in enumerate(PROGRAMS):
                agent = make_agent("linear", sr, parameters,
                                   [seed, 200, repeat, int(task["row"]["task_id"]), index])
                record = run_episode(agent, env, task, program=program, learn=False,
                                     features=task["features"])
                pattern = sequence_type(record["events"].split())
                pattern = "mixed" if pattern == "free" else pattern
                moves[repeat, j, index] = record["movement_steps"]
                patterns[repeat, j, index] = KINDS.index(pattern)
                rows.append({"repeat": repeat, "task_id": task["row"]["task_id"], "program": program,
                             "pattern": pattern, "events": record["events"],
                             "movement_steps": record["movement_steps"], "steps": record["steps"],
                             "reward": record["reward"]})
        if (repeat + 1) % 5 == 0 or repeat + 1 == repeats:
            print(f"测试真实执行缓存：{repeat + 1}/{repeats} 次独立重复", flush=True)
    return moves, patterns, pd.DataFrame(rows)


def evaluate(agent, features, moves, patterns, uniforms, groups):
    """按当前 policy 选择已真实执行的测试序列；仅分类外部序列。"""
    unique, inverse = np.unique(features, axis=0, return_inverse=True)
    if agent.meta is None:
        probabilities = np.tile([0., 0., 1.], (len(features), 1))
    else:
        probabilities = agent.meta.get_program_probs(unique)[inverse]
    selected = np.minimum((uniforms[:, None] >= probabilities.cumsum(axis=1)).sum(axis=1), 2)
    actual_pattern = patterns[np.arange(len(features)), selected]
    actual_moves = moves[np.arange(len(features)), selected]
    rows = []
    for group in ("all", *KINDS):
        mask = np.ones(len(features), dtype=bool) if group == "all" else groups == group
        program = probabilities[mask].mean(axis=0)
        behavior = np.bincount(actual_pattern[mask], minlength=3) / mask.sum()
        rows.append({"group": group, "task_count": int(mask.sum()),
                     **dict(zip(("program_package", "program_batch", "program_unigram"), program)),
                     **dict(zip(("behavior_package", "behavior_batch", "behavior_mixed"), behavior)),
                     "movement_steps": float(actual_moves[mask].mean())})
    return rows


def run_analysis(output_dir=DEFAULT_RESULTS, repeats=20, test_per_class=200, seed=0, window=10,
                 schedules=None, force=False, condition_per_group=50, source_dir=DEFAULT_DATASETS):
    """独立重复内连续学习；保存每次更新后的固定测试结果与原始训练记录。"""
    output_dir, source_dir = Path(output_dir), Path(source_dir)
    schedules = SCHEDULES if schedules is None else schedules
    source_names = [source_dir / name for name in
                    ("train.csv", "calibration.csv", "test.csv", "conditions.csv", "all_features.csv",
                     "layout_split.csv", "grid_layout.json", "summary.json")]
    source_names += [Path(__file__), ROOT / "script/agent_execution.py",
                     *sorted((ROOT / "src/cognitivemap/agent").glob("*.py")),
                     *sorted((ROOT / "src/cognitivemap/task").glob("*.py"))]
    hashes = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_names}
    config = {"repeats": repeats, "test_per_class": test_per_class, "seed": seed,
              "window": window, "schedules": schedules, "condition_per_group": condition_per_group,
              "source_dir": str(source_dir.resolve()), "source_hashes": hashes}
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    summary_path = output_dir / "summary.json"
    if summary_path.exists() and not force:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary["config_hash"] != key:
            raise ValueError("配置或输入已变化；请使用新结果目录或 force=True 重新运行")
        return summary

    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.unlink(missing_ok=True)
    data = split_tasks(source_dir, seed=seed, test_per_class=test_per_class,
                       condition_per_group=condition_per_group)
    for name, frame in data.items():
        if isinstance(frame, pd.DataFrame):
            frame.to_csv(output_dir / f"{name}_tasks.csv", index=False)
    env = DeliveryEnv(source_dir / "grid_layout.json", data["train"].iloc[0].to_dict(),
                      completion_bonus=0, step_cost=0.1)
    train = physical_tasks(data["train"], env)
    calibration = physical_tasks(data["calibration"], env)
    tests = physical_tasks(data["test"], env)
    parameters, diagnostics, calibration_info = calibrate(calibration, seed)
    sr = SRController(gamma=parameters["gamma_object"], beta=parameters["beta_object"],
                      goal_reward=parameters["goal_reward"])
    sr.reset(env.neighbors)
    diagnostics.to_csv(output_dir / "calibration.csv", index=False)
    settings = {**config, "config_hash": key, "parameters": parameters, **calibration_info,
                "test_count": len(tests), "feature_order": ["bias", *FEATURES], "initial_value": 0,
                "reward_rule": "R=-0.1×全部基本动作数；移动与交互均计费，终局奖金为零",
                "split_rule": f"沿用数据生成时冻结的layout_id全局20/40/40划分；主测试每类固定{test_per_class}题，八条件测试仅使用test布局",
                "evaluation_rule": "每repeat/task/program独立真实执行一次；每时刻按当前softmax和固定独立均匀数选择缓存序列；训练不使用缓存反馈",
                "calibration_rule": "alpha_direct=.1；alpha_linear=.1/校准三类均衡样本的平均||[1,f]||²；beta_meta=.1；beta_object=10为显式初始设置，运动尺度需另行校准；不使用最终测试选择参数",
                "uncertainty_rule": "逐点95% t区间，以独立训练repeat为单位；full-Grounded先配对再汇总",
                "window_rule": f"尾随{window}局，阶段边界截断；不足窗口按实际数统计，不跨阶段混合",
                "failure_rule": "当前固定SR所有目标可达，无deadline；每次执行直到六事件完成",
                "elapsed_seconds": None}
    (output_dir / "settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n")
    moves, patterns, cache = build_test_cache(tests, env, sr, parameters, repeats, seed)
    cache.to_csv(output_dir / "test_rollouts.csv", index=False)
    test_features = np.asarray([task["features"] for task in tests])
    test_groups = data["test"].source_class.to_numpy()
    condition_features = data["conditions"][list(FEATURES)].to_numpy()
    condition_labels = data["conditions"].condition.to_numpy()
    tuples = data["all_features"]
    history, training, checkpoints, sequences, state_arrays = [], [], [], [], {"feature_tuples": tuples}
    maximum = {kind: max(sum(stage["count"] for stage in stages if stage["kind"] == kind)
                         for stages in schedules.values()) for kind in KINDS}
    for repeat in range(repeats):
        pools = {}
        for i, kind in enumerate(KINDS):
            candidates = [task for task in train if task["row"]["source_class"] == kind]
            indices = np.random.default_rng([seed, repeat, 300, i]).choice(len(candidates), maximum[kind], replace=False)
            pools[kind] = [candidates[int(index)] for index in indices]
        uniforms = np.random.default_rng([seed, repeat, 400]).random(len(tests))
        for schedule, stages in schedules.items():
            plan, counts = [], dict.fromkeys(KINDS, 0)
            for stage in stages:
                for phase_trial in range(1, stage["count"] + 1):
                    kind = stage["kind"]
                    plan.append((kind, phase_trial, pools[kind][counts[kind]]))
                    counts[kind] += 1
            for trial, (kind, phase_trial, task) in enumerate(plan, 1):
                sequences.append({"schedule": schedule, "repeat": repeat, "trial": trial,
                                  "phase": kind, "phase_trial": phase_trial, "task_id": task["row"]["task_id"]})
            ends = {0, *np.cumsum([stage["count"] for stage in stages]).tolist()}
            for agent_index, name in enumerate(AGENTS):
                agent = make_agent(name, sr, parameters, [seed, repeat, 500, agent_index])
                weights, q_values, update_counts = [], [], []
                for trial in range(len(plan) + 1):
                    common = {"schedule": schedule, "repeat": repeat, "agent": name, "trial": trial}
                    if trial:
                        kind, phase_trial, task = plan[trial - 1]
                        x = task["features"]
                        pre = np.array([0., 0., 1.]) if agent.meta is None else agent.meta.get_program_probs(x)
                        record = run_episode(agent, env, task, features=x)
                        pattern = sequence_type(record["events"].split())
                        pattern = "mixed" if pattern == "free" else pattern
                        training.append({**common, "phase": kind, "phase_trial": phase_trial,
                                         "source_class": kind, "task_id": task["row"]["task_id"],
                                         "layout_id": task["row"]["layout_id"], "program": record["program"],
                                         "events": record["events"], "pattern": pattern, "completed": 1,
                                         "reward": record["reward"], "movement_steps": record["movement_steps"],
                                         "steps": record["steps"], "error": record["prediction_error"],
                                         "predicted": record["predicted"],
                                         **dict(zip(("pre_package", "pre_batch", "pre_unigram"), pre))})
                    rows = evaluate(agent, test_features, moves[repeat], patterns[repeat], uniforms, test_groups)
                    history.extend({**common, **row} for row in rows)
                    if agent.meta is not None:
                        update_counts.append(agent.meta.counts.copy())
                        if name == "linear":
                            weights.append(agent.meta.weights.copy())
                        else:
                            q_values.append(agent.meta.q_values.copy())
                    if trial in ends:
                        probs = (np.tile([0., 0., 1.], (len(condition_features), 1)) if agent.meta is None
                                 else agent.meta.get_program_probs(condition_features))
                        for condition in sorted(set(condition_labels)):
                            mask = condition_labels == condition
                            checkpoints.append({**common, "condition": condition, "task_count": int(mask.sum()),
                                                **dict(zip(("program_package", "program_batch", "program_unigram"), probs[mask].mean(axis=0)))})
                if agent.meta is not None:
                    for label, array in (("q_values", q_values), ("counts", update_counts), ("weights", weights)):
                        if len(array):
                            state_arrays.setdefault(f"{schedule}_{name}_{label}", []).append(np.asarray(array))
        print(f"三组连续学习：{repeat + 1}/{repeats} 次独立重复完成", flush=True)
    for name, rows in (("history", history), ("training", training), ("checkpoints", checkpoints), ("sequences", sequences)):
        pd.DataFrame(rows).to_csv(output_dir / f"{name}.csv", index=False)
    np.savez_compressed(output_dir / "model_states.npz", **state_arrays)
    settings["elapsed_seconds"] = time.perf_counter() - started
    (output_dir / "settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n")
    summary = {"config_hash": key, "repeats": repeats, "training_episodes": len(training),
               "test_cached_episodes": len(cache), "history_rows": len(history),
               "parameters": parameters, "elapsed_seconds": settings["elapsed_seconds"],
               "split_counts": data["pools"].groupby(["split", "source_class"]).size().unstack().to_dict(),
               "test_counts": data["test"].source_class.value_counts().to_dict()}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_DATASETS)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--test-per-class", type=int, default=200)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_analysis(args.output_dir, repeats=args.repeats, test_per_class=args.test_per_class,
                                   force=args.force, source_dir=args.source_dir), ensure_ascii=False, indent=2))

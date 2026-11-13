"""分析4：先20个Package任务、后20个Batch任务，逐局在线更新线性Meta。"""

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cognitivemap.legacy_agent import HRLAgent, MetaController, SCHEMAS, SRController
from cognitivemap.legacy_agent.normative import build_navigation_steps
from cognitivemap.legacy_agent.task_filter import classify_execution
from cognitivemap.task import DeliveryEnv
from script.legacy_agent_execution import build_navigation_routes, load_tasks, run_episode
from script.legacy_agent_execution import (
    _write_csv, _write_json, check_sources, choice_probs, prepare_features, select_balanced_tasks,
)


DEFAULT_DATA = ROOT / "data/maps/rooms_center_001/task_classification/sequential_dataset"
DEFAULT_OUTPUT = DEFAULT_DATA.parent / "sequential_agent"
DEFAULT_SELECTION = DEFAULT_DATA.parent / "sequential_selection"


def run_training(data_dir=DEFAULT_DATA, output_dir=DEFAULT_OUTPUT, per_phase=20, seed=0,
                 cognitive_cost=0.10, step_cost=0.5, epsilon=0.5, alpha=0.01, completion_bonus=100,
                 selection_dir=DEFAULT_SELECTION):
    """真实执行每个训练任务一次，用整局收益在线更新所选模式，测试仅计算入口策略。"""
    data_dir, output_dir, selection_dir = Path(data_dir), Path(output_dir), Path(selection_dir)
    rows, source, hashes, checks = check_sources(data_dir, cognitive_cost, step_cost)
    selection = json.loads((selection_dir / "summary.json").read_text(encoding="utf-8"))
    assert np.isclose(cognitive_cost, source["cognitive_cost"], rtol=0, atol=1e-12)
    assert (step_cost, cognitive_cost, completion_bonus) == tuple(
        selection[key] for key in ("step_cost", "cognitive_cost", "completion_bonus"))
    env = DeliveryEnv(data_dir / "grid_layout.json", rows["train"][0],
                      completion_bonus=completion_bonus, step_cost=step_cost)
    train = load_tasks(selection_dir / "train.csv", env)
    assert [int(task["row"]["task_id"]) for task in train] == selection["selected_task_ids"]
    assert [task["row"]["class"] for task in train] == ["package"] * per_phase + ["batch"] * per_phase
    assert all(task["row"]["split"] == "train" for task in train)
    test = select_balanced_tasks(load_tasks(data_dir / "test.csv", env),
                                 seed=[seed, 71, 2], classes=("package", "batch", "free"))
    assert not ({task["row"]["layout_id"] for task in train}
                & {task["row"]["layout_id"] for task in test})
    meta = MetaController(library="all", feature_set="spatial3",
                          selection_policy="epsilon_greedy", epsilon=epsilon,
                          alpha=alpha,
                          rng=np.random.default_rng([seed, 1]))
    sr = SRController(action_cost=step_cost, rng=np.random.default_rng([seed, 2]))
    sr.reset(env.neighbors)
    assert sr.gamma == source["gamma_sr"] and sr.goal_reward == source["navigation_goal_reward"]
    navigation_steps = build_navigation_steps(sr)
    returns = []
    for trial, task in enumerate(train, 1):
        env.start_pos, env.targets = task["start_pos"], task["targets"]
        result = classify_execution(env, sr, navigation_steps, task["row"]["class"], cognitive_cost)
        assert result["accepted"]
        best_reward = result[f"greedy_reward_{result['greedy_best_mode']}"]
        relative_gain = (best_reward - result["greedy_reward_free"]) / best_reward
        assert relative_gain >= selection["min_relative_gain"]
        returns.append({"trial": trial, "task_id": task["row"]["task_id"],
                        "source_class": task["row"]["class"],
                        "relative_gain": relative_gain,
                        **{name: value for name, value in result.items()
                           if name.startswith(("greedy_steps_", "greedy_reward_")) or
                           name in ("greedy_best_mode", "greedy_margin")}})
    routes = build_navigation_routes(sr)
    agent = HRLAgent(meta, sr, cognitive_cost=cognitive_cost)
    features = prepare_features(test, env, cognitive_cost, feature_set="spatial3")
    settings = {
        "training_script": "script/train_sequential_agent.py",
        "data_dir": str(data_dir.resolve()), "output_dir": str(output_dir.resolve()),
        "selection_dir": str(selection_dir.resolve()),
        "min_relative_gain": selection["min_relative_gain"], "selection_seed": selection["seed"],
        "selection_files_sha256": {
            name: hashlib.sha256((selection_dir / name).read_bytes()).hexdigest()
            for name in ("train.csv", "summary.json", "task_returns.csv")
        },
        "library": "all", "schemas": list(SCHEMAS), "value_model": "linear",
        "feature_set": "spatial3", "features": list(meta.feature_names),
        "per_phase": per_phase, "seed": seed, "selection_policy": "epsilon_greedy",
        "epsilon": epsilon, "alpha": alpha, "update_rule": "online", "cognitive_cost": cognitive_cost,
        "step_cost": step_cost, "completion_bonus": env.completion_bonus,
        "train_count": len(train), "test_count": len(test),
        "train_class_counts": dict(Counter(task["row"]["class"] for task in train)),
        "test_class_counts": dict(Counter(task["row"]["class"] for task in test)),
        "selected_task_ids": {part: [int(task["row"]["task_id"]) for task in tasks]
                              for part, tasks in (("train", train), ("test", test))},
        "input_files_sha256": hashes, "split_checks": checks,
        "source_cost_range": source["cost_range"],
        "source_completion_bonus": source["completion_bonus"],
        "source_label_rule": source["label_rule"], "source_execution_rule": source["execution_rule"],
        "source_cognitive_cost": source["cognitive_cost"],
        "gamma_sr": sr.gamma, "navigation_goal_reward": sr.goal_reward,
        "tie_rtol": 0, "tie_atol": 1e-10,
        "rng_seeds": {"test_tasks": [seed, 71, 2],
                      "meta": [seed, 1], "navigation": [seed, 2]},
        "source_files_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__), ROOT / "script/select_sequential_tasks.py", ROOT / "script/legacy_agent_execution.py",
                ROOT / "src/cognitivemap/legacy_agent/features.py",
                ROOT / "src/cognitivemap/agent/features.py",
                ROOT / "src/cognitivemap/legacy_agent/meta_controller.py",
                ROOT / "src/cognitivemap/legacy_agent/hrl_agent.py",
                ROOT / "src/cognitivemap/legacy_agent/sr_controller.py",
                ROOT / "src/cognitivemap/legacy_agent/schemas.py",
                ROOT / "src/cognitivemap/legacy_agent/task_filter.py",
                ROOT / "src/cognitivemap/legacy_agent/normative.py",
                ROOT / "src/cognitivemap/task/env.py", ROOT / "src/cognitivemap/task/grid.py",
            )
        },
        "training_rule": "Package阶段后接Batch阶段；每个任务执行一次，每局只用所选模式的真实整局收益做一次w += alpha * (R - w@f) * f",
        "evaluation_rule": "初态及每局更新后评估同一测试集；直接计算最大Q选择概率，并列均分；不执行测试导航，不更新参数或消耗RNG",
        "initialization": "三模式权重全部为零，无预热经历，未执行模式保持零预测",
        "selection_rule": "严格读取预选40局清单及其顺序；只从基础池训练侧按相对Free期望收益优势门槛选题；保留最后检查点，测试结果不参与筛选或调参",
        "task_returns_rule": "三模式精确期望收益只复核任务筛选，不参与训练；训练仅用实际选中模式的一次执行反馈",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "train.csv", [{"trial": i, **task["row"]}
                                          for i, task in enumerate(train, 1)])
    _write_csv(output_dir / "test.csv", [task["row"] for task in test])
    _write_csv(output_dir / "task_returns.csv", returns)
    _write_json(output_dir / "settings.json", settings)

    history, predictions, weights, samples, snapshots = [], [], [], [], []
    started = time.perf_counter()
    for trial in range(len(train) + 1):
        task, record = None, None
        if trial:
            task = train[trial - 1]
            record = run_episode(agent, env, task, routes, learn=True)
            samples.append({
                "trial": trial, "task_id": task["row"]["task_id"],
                "layout_id": task["row"]["layout_id"], "source_class": task["row"]["class"],
                **dict(zip(meta.feature_names, map(float, agent.features))),
                **{name: record[name] for name in ("schema", "reward", "steps", "cognitive_penalty",
                                                  "predicted", "prediction_error", "events")},
            })
        values, probs = choice_probs(meta, features)
        mean_probs = probs.mean(axis=0)
        history.append({
            "trial": trial, "phase": task["row"]["class"] if task else "initial",
            "training_task_id": task["row"]["task_id"] if task else None,
            "training_schema": record["schema"] if record else None,
            "training_reward": record["reward"] if record else None,
            "training_steps": record["steps"] if record else None,
            "prediction_error": record["prediction_error"] if record else None,
            **{f"{schema}_fraction": float(mean_probs[j]) for j, schema in enumerate(SCHEMAS)},
            **{f"{schema}_count": int(meta.counts[j]) for j, schema in enumerate(SCHEMAS)},
        })
        for index, test_task in enumerate(test):
            predictions.append({
                "trial": trial, "task_id": test_task["row"]["task_id"],
                "layout_id": test_task["row"]["layout_id"], "source_class": test_task["row"]["class"],
                **{f"{schema}_value": float(values[index, j]) for j, schema in enumerate(SCHEMAS)},
                **{f"{schema}_probability": float(probs[index, j]) for j, schema in enumerate(SCHEMAS)},
            })
        snapshots.append(meta.weights.copy())
        weights.extend({"trial": trial, "schema": schema,
                        **dict(zip(meta.feature_names, map(float, meta.weights[j])))}
                       for j, schema in enumerate(SCHEMAS))
        print(f"trial {trial:2d}/{len(train)} | {history[-1]['phase']:7s} | "
              + " / ".join(f"{schema}={prob:.1%}" for schema, prob in zip(SCHEMAS, mean_probs)), flush=True)

    for name, data in (("history", history), ("predictions", predictions),
                       ("weights", weights), ("training_samples", samples)):
        _write_csv(output_dir / f"{name}.csv", data)
    np.savez(output_dir / "checkpoints.npz", weights=np.asarray(snapshots),
             test_features=features, test_task_ids=settings["selected_task_ids"]["test"])
    joblib.dump(meta, output_dir / "model.joblib")
    summary = {
        "status": "trained", "train_count": len(train), "test_count": len(test),
        "checkpoints": len(history), "elapsed_seconds": time.perf_counter() - started,
        "checkpoint_policy": [{key: history[t][key] for key in
                               ("trial", *(f"{schema}_fraction" for schema in SCHEMAS))}
                              for t in (0, per_phase, len(train))],
        "schema_counts": dict(zip(SCHEMAS, map(int, meta.counts))),
        "phase_schema_counts": {
            kind: dict(Counter(sample["schema"] for sample in samples if sample["source_class"] == kind))
            for kind in ("package", "batch")
        },
        "final_weights": meta.weights.tolist(), "final_prediction_error": history[-1]["prediction_error"],
    }
    _write_json(output_dir / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--selection-dir", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--per-phase", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cognitive-cost", type=float, default=0.10)
    parser.add_argument("--step-cost", type=float, default=0.5)
    parser.add_argument("--epsilon", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--completion-bonus", type=float, default=100)
    run_training(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()

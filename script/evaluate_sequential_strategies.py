"""分析4：对原40个训练任务分别固定三种策略，逐步执行并比较实际收益。"""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cognitivemap.legacy_agent import HRLAgent, SCHEMAS, SCHEMA_UNITS, SRController
from cognitivemap.legacy_agent.normative import build_initial_values, build_navigation_steps
from cognitivemap.task import DeliveryEnv
from script.legacy_agent_execution import load_tasks
from script.legacy_agent_execution import _write_csv, _write_json


DEFAULT_RESULTS = ROOT / "data/maps/rooms_center_001/task_classification/sequential_agent"
KINDS = ("package", "batch", "free")


def run_evaluation(result_dir=DEFAULT_RESULTS, repeats=10, seed=0):
    """加载已训练Agent；固定模式、关闭学习，保留全部随机并列执行行为。"""
    result_dir = Path(result_dir)
    settings = json.loads((result_dir / "settings.json").read_text(encoding="utf-8"))
    map_path = Path(settings["data_dir"]) / "grid_layout.json"
    with (result_dir / "train.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [int(row["task_id"]) for row in rows] == settings["selected_task_ids"]["train"]
    env = DeliveryEnv(map_path, rows[0], completion_bonus=settings["completion_bonus"],
                      step_cost=settings["step_cost"])
    tasks = load_tasks(result_dir / "train.csv", env)
    meta = joblib.load(result_dir / "model.joblib")
    weights, counts = meta.weights.copy(), meta.counts.copy()
    sr = SRController(gamma=settings["gamma_sr"], action_cost=env.step_cost,
                      goal_reward=settings["navigation_goal_reward"])
    sr.reset(env.neighbors)
    agent = HRLAgent(meta, sr, cognitive_cost=settings["cognitive_cost"])
    navigation_steps = build_navigation_steps(sr)
    episodes, comparisons = [], []

    for task in tasks:
        row = task["row"]
        task_id, trial = int(row["task_id"]), int(row["trial"])
        env.start_pos, env.targets = task["start_pos"], task["targets"]
        expected = build_initial_values(env, sr, navigation_steps, agent.cognitive_cost)
        comparison = {"trial": trial, "task_id": task_id, "source_class": row["class"]}
        means = []
        for index, (schema, kind) in enumerate(zip(SCHEMAS, KINDS)):
            rewards = []
            for repeat in range(repeats):
                sr.rng = np.random.default_rng([seed, 91, task_id, index, repeat])
                obs, _ = env.reset()
                agent.reset(env, schema=schema)
                events = []
                while True:
                    action = agent.get_action(obs)
                    obs, reward, done, _, info = env.step(action)
                    record = agent.update(reward, obs, done, learn=False)
                    if info["event"]:
                        events.append(info["event"])
                    if done:
                        break
                assert len(events) == 6 and env.progress == (2, 2, 2)
                assert record["schema"] == schema and record["steps"] == env.step_count
                assert record["prediction_error"] is None
                np.testing.assert_allclose(record["reward"], env.completion_bonus - env.step_cost * env.step_count
                                           - agent.cognitive_cost * SCHEMA_UNITS[schema], rtol=0, atol=1e-10)
                rewards.append(record["reward"])
                episodes.append({"trial": trial, "task_id": task_id, "source_class": row["class"],
                                 "schema": schema, "repeat": repeat + 1, "reward": record["reward"],
                                 "steps": record["steps"], "cognitive_penalty": record["cognitive_penalty"],
                                 "events": " ".join(events)})
            means.append(float(np.mean(rewards)))
            comparison.update({f"{kind}_mean": means[-1], f"{kind}_min": min(rewards),
                               f"{kind}_max": max(rewards), f"{kind}_std": float(np.std(rewards)),
                               f"{kind}_expected": float(expected[index])})
        for name, values in (("mean", np.asarray(means)), ("expected", expected)):
            best = np.isclose(values, values.max(), rtol=0, atol=1e-10)
            comparison[f"best_{name}"] = "+".join(kind for kind, selected in zip(KINDS, best) if selected)
            comparison[f"{name}_margin"] = float(np.sort(values)[-1] - np.sort(values)[-2])
        comparisons.append(comparison)
        print(f"{trial:2d} | task {task_id:6d} | "
              + " / ".join(f"{kind}={value:.3f}" for kind, value in zip(KINDS, means))
              + f" | 样本赢家={comparison['best_mean']} | 期望赢家={comparison['best_expected']}", flush=True)

    np.testing.assert_array_equal(meta.weights, weights)
    np.testing.assert_array_equal(meta.counts, counts)
    summary = {
        "task_count": len(tasks), "repeats": repeats, "episode_count": len(episodes), "seed": seed,
        "rng_rule": "[seed, 91, task_id, mode_index, repeat_index]，索引从0开始",
        "step_cost": env.step_cost, "cognitive_cost": agent.cognitive_cost,
        "completion_bonus": env.completion_bonus, "weights_unchanged": True,
        "rule": "加载分析4最终Agent，每次强制一种schema；逐动作env.step，learn=False；固定SR目标选择与导航",
        "expected_rule": "相同SR执行器的精确期望，包含所有目标与动作并列分支；不等于Meta的预测Q",
        "phase_results": {
            kind: {
                "task_count": sum(row["source_class"] == kind for row in comparisons),
                "sample_winners": dict(Counter(row["best_mean"] for row in comparisons if row["source_class"] == kind)),
                "expected_winners": dict(Counter(row["best_expected"] for row in comparisons if row["source_class"] == kind)),
                "mean_rewards": {mode: float(np.mean([row[f"{mode}_mean"] for row in comparisons
                                                      if row["source_class"] == kind])) for mode in KINDS},
            }
            for kind in ("package", "batch")
        },
        "input_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in (map_path, result_dir / "train.csv", result_dir / "model.joblib",
                                      result_dir / "settings.json")},
    }
    _write_csv(result_dir / "fixed_strategy_episodes.csv", episodes)
    _write_csv(result_dir / "fixed_strategy_returns.csv", comparisons)
    _write_json(result_dir / "fixed_strategy_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    print(json.dumps(run_evaluation(**vars(parser.parse_args())), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

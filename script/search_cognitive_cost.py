"""固定三套训练经历，搜索使训练与混合验证策略比例接近目标的共同认知成本。"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cognitivemap.agent import SCHEMAS, SRController, build_schema_features
from cognitivemap.task import DeliveryEnv
from script.build_training_datasets import _sample_rows
from script.train_distribution_agents import DATASETS, build_navigation_routes, evaluate, load_tasks


TARGETS = {
    "free_package": np.array([0.5, 0.0, 0.5]),
    "free_batch": np.array([0.0, 0.5, 0.5]),
    "all": np.full(3, 1 / 3),
}


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare_evaluation_sets(data_dir, output_dir, seed=0, per_class=100):
    """原训练任务不动，将保留布局按类别可用性分层切成验证与最终测试。"""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    split = json.loads((data_dir / "split.json").read_text())
    source = Path(json.loads((data_dir / "summary.json").read_text())["source_dir"])
    holdout = set(split["test_layout_ids"])
    pools, kinds_by_layout = {}, defaultdict(set)
    for kind in ("free", "package", "batch"):
        with (source / f"{kind}.csv").open(newline="", encoding="utf-8") as file:
            pools[kind] = [row for row in csv.DictReader(file) if int(row["layout_id"]) in holdout]
        for row in pools[kind]:
            kinds_by_layout[int(row["layout_id"])].add(kind)
    groups = defaultdict(list)
    for layout in sorted(holdout):
        groups[tuple(sorted(kinds_by_layout[layout]))].append(layout)
    rng = np.random.default_rng([seed, 47])
    validation, test = [], []
    for group in sorted(groups):
        ids = np.array(groups[group])
        rng.shuffle(ids)
        cut = len(ids) // 2
        validation.extend(map(int, ids[:cut]))
        test.extend(map(int, ids[cut:]))
    rng.shuffle(test)
    extra = len(holdout) // 2 - len(validation)
    validation.extend(test[:extra])
    test = test[extra:]
    parts = {"validation": set(validation), "test": set(test)}
    available = {}
    for i, (part, layouts) in enumerate(parts.items()):
        rows, available[part] = [], {}
        for j, (kind, pool) in enumerate(pools.items()):
            eligible = [row for row in pool if int(row["layout_id"]) in layouts]
            available[part][kind] = len(eligible)
            rows.extend(_sample_rows(eligible, per_class, np.random.default_rng([seed, i, j, 48])))
        rng.shuffle(rows)
        write_csv(output_dir / f"{part}.csv", rows)
    result = {
        "seed": seed, "per_class": per_class, "source_dir": str(source.resolve()),
        "train_layout_ids": split["train_layout_ids"],
        "validation_layout_ids": sorted(validation), "test_layout_ids": sorted(test),
        "available": available,
        "rule": "保持训练CSV不变；原保留布局按类别可用性分层再切，验证与最终测试布局互斥",
        "history_note": "旧common_test曾用于先前实验；本次重新划分，最终测试不参与此次cost选择",
    }
    (output_dir / "evaluation_split.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def policy_fractions(weights, features):
    """入口argmax并列均匀的精确期望比例；不需要重复执行导航。"""
    values = features @ weights.T
    best = np.isclose(values, values.max(axis=1, keepdims=True), rtol=0, atol=1e-10)
    return (best / best.sum(axis=1, keepdims=True)).mean(axis=0)


def feature_matrix(tasks, distances, cost):
    return np.array([build_schema_features(distances, task["targets"], (0, 0, 0), cost) for task in tasks])


def measure(folder, cost, stage, epochs, features):
    rows = []
    for name in DATASETS:
        weights = np.load(folder / name / "weights.npy")
        for part in ("train", "validation"):
            x = features[name] if part == "train" else features["validation"]
            x = x.copy()
            x[:, 4] = cost
            fractions = policy_fractions(weights, x)
            difference = abs(fractions - TARGETS[name])
            rows.append({
                "stage": stage, "cost": cost, "epochs": epochs, "dataset": name, "split": part,
                **{f"{schema}_fraction": float(value) for schema, value in zip(SCHEMAS, fractions)},
                "tv": float(difference.sum() / 2), "max_abs_error": float(difference.max()),
            })
    return rows


def cost_score(rows):
    return max(row["tv"] for row in rows), float(np.mean([row["tv"] for row in rows]))


def run_search(data_dir, output_dir, costs, pilot_epochs=5, full_epochs=50, finalists=3, jobs=6, seed=0, tolerance=0.05):
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    started = time.perf_counter()
    prepare_evaluation_sets(data_dir, output_dir, seed)
    validation_path = output_dir / "validation.csv"
    with validation_path.open() as file:
        first = next(csv.DictReader(file))
    env = DeliveryEnv(data_dir.parent / "grid_layout.json", first, step_cost=0.1)
    tasks = {name: load_tasks(data_dir / f"{name}.csv", env) for name in DATASETS}
    tasks["validation"] = load_tasks(validation_path, env)
    features = {name: feature_matrix(values, env.distances, 0.0) for name, values in tasks.items()}
    rows, scores, folders = [], [], {}
    thread_env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

    def run_one(cost, stage, epochs):
        folder = output_dir / stage / f"cost_{cost:g}"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "run.log").open("w") as log:
            subprocess.run([
                sys.executable, str(ROOT / "script/train_distribution_agents.py"), "--legacy",
                "--data-dir", str(data_dir), "--output-dir", str(folder),
                "--epochs", str(epochs), "--seed", str(seed),
                "--eval-repeats", "10" if stage == "full" else "1",
                "--cognitive-cost", str(cost), "--eval-path", str(validation_path),
            ], env=thread_env, stdout=log, stderr=subprocess.STDOUT, check=True)
        return folder

    def run_stage(values, stage, epochs):
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(run_one, cost, stage, epochs): cost for cost in values}
            for future in as_completed(futures):
                cost = futures[future]
                folder = future.result()
                current = measure(folder, cost, stage, epochs, features)
                worst, mean = cost_score(current)
                rows.extend(current)
                scores.append({"stage": stage, "cost": cost, "epochs": epochs, "worst_tv": worst, "mean_tv": mean})
                folders[stage, cost] = folder
                write_csv(output_dir / "proportions.csv", rows)
                write_csv(output_dir / "scores.csv", scores)
                print(f"{stage} cost={cost:g}: worst TV={worst:.2%}, mean TV={mean:.2%}, elapsed={time.perf_counter()-started:.1f}s", flush=True)

    costs = sorted(set(costs))
    run_stage(costs, "pilot", pilot_epochs)
    ranked = sorted(scores, key=lambda row: (row["worst_tv"], row["mean_tv"], row["cost"]))
    best_index = costs.index(ranked[0]["cost"])
    neighbors = costs[max(0, best_index - 1):min(len(costs), best_index + 2)]
    refined = sorted({(a + b) / 2 for a, b in zip(neighbors, neighbors[1:])} - set(costs))
    if refined:
        run_stage(refined, "pilot", pilot_epochs)
    ranked = sorted(scores, key=lambda row: (row["worst_tv"], row["mean_tv"], row["cost"]))
    full_costs = [row["cost"] for row in ranked[:finalists]]
    run_stage(full_costs, "full", full_epochs)
    full_scores = sorted((row for row in scores if row["stage"] == "full"), key=lambda row: (row["worst_tv"], row["mean_tv"], row["cost"]))
    best = full_scores[0]
    cost, folder = best["cost"], folders["full", best["cost"]]
    decision = {
        "selected_cost": cost, "selected_model_dir": str(folder),
        "step_cost": 0.1, "seed": seed, "pilot_epochs": pilot_epochs, "full_epochs": full_epochs,
        "initial_costs": costs, "refined_costs": refined, "full_costs": full_costs,
        "tolerance": tolerance, "target_met": best["worst_tv"] <= tolerance,
        "selection_rule": "六项train/validation约束先最小化worst TV，再最小化mean TV；最终测试不参与选择",
        "targets": {name: dict(zip(SCHEMAS, map(float, values))) for name, values in TARGETS.items()},
        "best_score": best, "data_dir": str(data_dir),
        "input_sha256": {f"{name}.csv": hashlib.sha256((data_dir / f"{name}.csv").read_bytes()).hexdigest() for name in DATASETS},
        "evaluation_sha256": {f"{part}.csv": hashlib.sha256((output_dir / f"{part}.csv").read_bytes()).hexdigest() for part in ("validation", "test")},
        "status": "cost_locked_before_test",
    }
    selection_path = output_dir / "selection.json"
    selection_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n")
    print(f"成本已锁定为 {cost:g}，开始独立最终测试", flush=True)
    sr = SRController(action_cost=0.1)
    sr.reset(env.neighbors)
    routes = build_navigation_routes(sr)
    test_tasks = load_tasks(output_dir / "test.csv", env)
    x = feature_matrix(test_tasks, env.distances, cost)
    episodes, test_metrics = [], []
    for name in DATASETS:
        weights = np.load(folder / name / "weights.npy")
        current = evaluate(weights, env, test_tasks, routes, sr, 10, seed, cost)
        episodes.extend({"dataset": name, **row} for row in current)
        fractions = policy_fractions(weights, x)
        difference = abs(fractions - TARGETS[name])
        test_metrics.append({
            "stage": "full", "cost": cost, "epochs": full_epochs, "dataset": name, "split": "test",
            **{f"{schema}_fraction": float(value) for schema, value in zip(SCHEMAS, fractions)},
            "tv": float(difference.sum() / 2), "max_abs_error": float(difference.max()),
        })
    write_csv(output_dir / "test_episodes.csv", episodes)
    write_csv(output_dir / "proportions.csv", rows + test_metrics)
    decision.update(status="complete", test_metrics=test_metrics, elapsed_seconds=time.perf_counter() - started)
    selection_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n")
    print(f"完成：cost={cost:g}，六项最大偏差={best['worst_tv']:.2%}，是否达标={decision['target_met']}", flush=True)
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/maps/rooms_center_001/training_datasets")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/maps/rooms_center_001/cost_search")
    parser.add_argument("--costs", type=float, nargs="+", default=[0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28])
    parser.add_argument("--pilot-epochs", type=int, default=5)
    parser.add_argument("--full-epochs", type=int, default=50)
    parser.add_argument("--finalists", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args()
    run_search(args.data_dir, args.output_dir, args.costs, args.pilot_epochs, args.full_epochs, args.finalists, args.jobs, args.seed, args.tolerance)


if __name__ == "__main__":
    main()

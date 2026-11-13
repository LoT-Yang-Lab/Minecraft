"""分析4：固定同一线性Agent，比较四种连续任务阶段下的策略变化。"""

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cognitivemap.legacy_agent import HRLAgent, MetaController, SCHEMAS, SRController
from cognitivemap.legacy_agent.normative import build_navigation_steps
from cognitivemap.legacy_agent.task_filter import classify_execution
from cognitivemap.task import DeliveryEnv
from cognitivemap.task.optimal import EVENTS, classify_cost_interval
from script.build_classification_dataset import sample_layouts
from script.legacy_agent_execution import build_navigation_routes, run_episode
from script.legacy_agent_execution import _write_csv, _write_json, prepare_features


BASE = ROOT / "data/maps/rooms_center_001"
DEFAULT_OUTPUT = BASE / "task_classification/sequential_schedules"
KINDS = ("package", "batch", "free")
SCHEDULES = {
    "p30_b30": (("package", 30), ("batch", 30)),
    "p30_b60": (("package", 30), ("batch", 60)),
    "p30_b30_f30": (("package", 30), ("batch", 30), ("free", 30)),
    "p30_b60_f90": (("package", 30), ("batch", 60), ("free", 90)),
}


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def build_inputs(output_dir):
    """共享P30、B60、F90前缀；只从训练侧抽题，沿用旧标准化和测试集。"""
    frozen = BASE / "task_classification/sequential_repair"
    previous = BASE / "task_classification/sequential_repair_80"
    pool_dir = BASE / "grid_tasks"
    settings = json.loads((frozen / "settings.json").read_text())
    selection = json.loads((frozen / "selection.json").read_text())
    frozen_arrays = np.load(frozen / "inputs.npz")
    rows80 = read_rows(previous / "original80.csv")
    pools = {"package": [row for row in rows80 if row["class"] == "package"][:30],
             "batch": [row for row in rows80 if row["class"] == "batch"]}
    used = {row["layout_id"] for rows in pools.values() for row in rows}
    candidates = [row for row in read_rows(pool_dir / "batch.csv") if row["split"] == "train"]
    rewards = np.asarray([[float(row[f"greedy_reward_{kind}"]) for kind in KINDS] for row in candidates])
    gain = (rewards.max(axis=1) - rewards[:, 2]) / rewards.max(axis=1)
    eligible = [row for row, value in zip(candidates, gain) if value >= .2 and row["layout_id"] not in used]
    pools["batch"] += sample_layouts(eligible, 20, np.random.default_rng([42, 4, 1]))
    used.update(row["layout_id"] for row in pools["batch"])
    free_candidates = [row for row in read_rows(pool_dir / "free.csv")
                       if row["split"] == "train" and row["layout_id"] not in used]
    pools["free"] = sample_layouts(free_candidates, 90, np.random.default_rng([42, 4, 2]))
    pool_rows = [row for kind in KINDS for row in pools[kind]]
    assert len({row["task_id"] for row in pool_rows}) == 180
    assert len({row["layout_id"] for row in pool_rows}) == 180
    assert all(row["split"] == "train" for row in pool_rows)

    source_test = BASE / "task_classification/sequential_agent/test.csv"
    lookup = {int(row["task_id"]): row for row in read_rows(source_test)}
    test_rows = [lookup[int(task_id)] for task_id in frozen_arrays["test_task_ids"]]
    assert not {row["layout_id"] for row in pool_rows} & {row["layout_id"] for row in test_rows}
    env = DeliveryEnv(pool_dir / "grid_layout.json", pool_rows[0], completion_bonus=100, step_cost=.5)
    cells = {tuple(cell): index for index, cell in enumerate(env.cells)}

    def encode(rows):
        tasks = [{"row": row,
                  "start_pos": cells[int(row["player_row"]), int(row["player_col"])],
                  "targets": {event: cells[int(row[f"{event}_row"]), int(row[f"{event}_col"])]
                              for event in EVENTS}} for row in rows]
        return {"rows": rows, "tasks": tasks,
                "features": prepare_features(tasks, env, .1, "spatial3"),
                "returns": np.asarray([[float(row[f"greedy_reward_{kind}"]) for kind in KINDS] for row in rows]),
                "labels": np.asarray([KINDS.index(row["class"]) for row in rows])}

    sr = SRController(action_cost=.5)
    sr.reset(env.neighbors)
    navigation_steps = build_navigation_steps(sr)
    encoded_pool = encode(pool_rows)
    for task in encoded_pool["tasks"]:
        env.start_pos, env.targets = task["start_pos"], task["targets"]
        kind = task["row"]["class"]
        planned = classify_cost_interval(env.distances, env.start_pos, env.targets, .5, (0., .1))
        executed = classify_execution(env, sr, navigation_steps, kind, .1)
        assert planned["accepted"] and planned["class"] == kind and executed["accepted"]
        values = np.asarray([executed[f"greedy_reward_{mode}"] for mode in KINDS])
        np.testing.assert_allclose(values, [float(task["row"][f"greedy_reward_{mode}"]) for mode in KINDS],
                                   rtol=0, atol=1e-10)
        if kind != "free":
            assert (values.max() - values[2]) / values.max() >= .2

    schedules, info, train_rows = {}, {}, []
    for name, phases in SCHEDULES.items():
        rows, boundaries = [], [0]
        for phase, (kind, count) in enumerate(phases, 1):
            rows.extend({**row, "schedule": name, "trial": boundaries[-1] + index, "phase": phase}
                        for index, row in enumerate(pools[kind][:count], 1))
            boundaries.append(len(rows))
        schedules[name] = encode(rows)
        info[name] = {"total_trials": len(rows), "phase_boundaries": boundaries,
                      "guide_trials": [start + index for start in boundaries[:-1] for index in range(1, 7)],
                      "task_ids": [int(row["task_id"]) for row in rows]}
        train_rows.extend(rows)
    mean, std = frozen_arrays["mean"].copy(), frozen_arrays["std"].copy()
    test = {key: frozen_arrays[f"test_{key}"].copy() for key in ("features", "returns", "labels")}
    arrays = {"mean": mean, "std": std, **{f"test_{key}": value for key, value in test.items()},
              "test_task_ids": frozen_arrays["test_task_ids"], "test_layout_ids": frozen_arrays["test_layout_ids"]}
    for name, dataset in schedules.items():
        arrays.update({f"{name}_{key}": dataset[key] for key in ("features", "returns", "labels")})
        for key in ("task_id", "layout_id"):
            arrays[f"{name}_{key}s"] = np.asarray([int(row[key]) for row in dataset["rows"]])
    np.savez(output_dir / "inputs.npz", **arrays)
    _write_csv(output_dir / "train.csv", train_rows)
    _write_csv(output_dir / "test.csv", test_rows)
    files = [frozen / name for name in ("settings.json", "selection.json", "inputs.npz")]
    files += [previous / "original80.csv", pool_dir / "grid_layout.json", pool_dir / "batch.csv",
              pool_dir / "free.csv", source_test]
    metadata = {"selected_config": selection["selected"], "frozen_source": str(frozen.relative_to(ROOT)),
                "normalization_count": settings["normalization_count"], "normalization_mean": mean.tolist(),
                "normalization_std": std.tolist(), "schedule_info": info,
                "test_count": len(test_rows), "test_task_ids": list(map(int, arrays["test_task_ids"])),
                "pool_task_ids": {kind: [int(row["task_id"]) for row in rows] for kind, rows in pools.items()},
                "sampling_capacity": {
                    "new_batch": {"count": len(eligible), "layouts": len({row["layout_id"] for row in eligible})},
                    "free": {"count": len(free_candidates), "layouts": len({row["layout_id"] for row in free_candidates})}},
                "sampling_seeds": {"new_batch": [42, 4, 1], "free": [42, 4, 2]},
                "input_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in files}}
    return env, sr, schedules, test, mean, std, metadata


def evaluate(meta, test_features, test, schedule, seed, trial):
    """同一个600题测试集上计算入口策略；测试不执行学习或探索。"""
    values = meta.get_values(test_features)
    best = np.isclose(values, values.max(axis=1, keepdims=True), rtol=0, atol=1e-10)
    probs = best / best.sum(axis=1, keepdims=True)
    rewards, labels = test["returns"], test["labels"]
    hit = probs[np.arange(len(labels)), labels]
    row = {"schedule": schedule, "seed": seed, "trial": trial,
           "accuracy": float(hit.mean()),
           "regret": float(np.mean(rewards.max(axis=1) - (rewards * probs).sum(axis=1)))}
    for index, kind in enumerate(KINDS):
        row.update({f"{kind}_pi": float(probs[:, index].mean()),
                    f"{kind}_hit": float(hit[labels == index].mean()),
                    f"{kind}_count": int(meta.counts[index])})
    return row


def run_training(output_dir=DEFAULT_OUTPUT, alpha=None):
    """四个顺序分别重置同一模型；每trial仅根据一次真实收益更新选中行。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env, sr, schedules, test, mean, std, metadata = build_inputs(output_dir)
    config = metadata["selected_config"].copy()
    if alpha is not None:
        config["alpha"] = float(alpha)
    metadata["selected_config"] = config
    metadata["alpha_override"] = alpha
    routes = build_navigation_routes(sr)
    seeds = list(range(20, 40))
    source_files = [Path(__file__), ROOT / "script/legacy_agent_execution.py", ROOT / "script/build_classification_dataset.py",
                    *sorted((ROOT / "src/cognitivemap/legacy_agent").glob("*.py")),
                    ROOT / "src/cognitivemap/agent/features.py",
                    *sorted((ROOT / "src/cognitivemap/task").glob("*.py"))]
    settings = {**metadata, "confirmation_seeds": seeds, "epsilon": .5, "step_cost": .5,
                "cognitive_cost": .1, "completion_bonus": 100, "feature_set": "spatial3",
                "features": ["bias", "CA", "CB", "CP"], "schemas": list(SCHEMAS),
                "schedules": {name: [{"kind": kind, "count": count} for kind, count in phases]
                              for name, phases in SCHEDULES.items()},
                "normalization_rule": "完全沿用40局确定的4628题坐标均值/标准差；没有回报预训练，bias不变",
                "sampling_rule": "共享P30/B60/F90前缀；P/B相对Free期望收益优势>=20%；Free仅按训练侧布局随机抽样；共180不同布局",
                "guide_rule": "每个声明阶段前6局，独立两轮permutation(3)使每模式体验两次；其余epsilon=0.5",
                "update_rule": "每局真实执行一个schema，只对其做一次w += alpha * (R - w@f) * f；未选择模式不更新",
                "initialization_rule": "每顺序、每种子重新初始化共同Q=30；不继承其他顺序的权重或经验",
                "evaluation_rule": "每次更新后在同一600题计算最大Q选择概率，并列均分；三模式比例和为1；不学习、不探索、不消耗训练RNG",
                "test_rule": "旧固定测试集此前已查看，结果为描述性比较；不据本次测试调参或挑题",
                "summary_rule": "跨20个种子的均值与样本标准差；不是任务内标准误",
                "rng_seeds": {"meta": "[seed,1]", "navigation": "[seed,2]", "guide": "[seed,8]"},
                "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in source_files}}
    _write_json(output_dir / "settings.json", settings)
    test_features = (test["features"] - mean) / std
    history, samples, weights, models = [], [], {}, {}
    for name, dataset in schedules.items():
        features = (dataset["features"] - mean) / std
        total = len(dataset["tasks"])
        weights[name], models[name] = [], {}
        for seed in seeds:
            navigator = copy.copy(sr)
            navigator.rng = np.random.default_rng([seed, 2])
            initial = np.zeros((3, 4))
            initial[:, 0] = config["prior"]
            meta = MetaController(weights=initial, library="all", feature_set="spatial3",
                                  selection_policy="epsilon_greedy", epsilon=.5,
                                  alpha=config["alpha"], rng=np.random.default_rng([seed, 1]))
            agent = HRLAgent(meta, navigator, cognitive_cost=.1)
            rng, forced = np.random.default_rng([seed, 8]), {}
            for start in metadata["schedule_info"][name]["phase_boundaries"][:-1]:
                order = np.concatenate([rng.permutation(3), rng.permutation(3)])
                forced.update({start + index: int(value) for index, value in enumerate(order)})
            trace = [meta.weights.copy()]
            history.append(evaluate(meta, test_features, test, name, seed, 0))
            for index, task in enumerate(dataset["tasks"]):
                schema = SCHEMAS[forced[index]] if index in forced else meta.select_schema(features[index])
                predicted = float(meta.get_values(features[index])[meta.schemas.index(schema)])
                record = run_episode(agent, env, task, routes, learn=False, schema=schema)
                error = meta.update(schema, features[index], record["reward"])
                samples.append({"schedule": name, "seed": seed, "trial": index + 1,
                                "phase": task["row"]["phase"], "class": task["row"]["class"],
                                "task_id": int(task["row"]["task_id"]), "layout_id": int(task["row"]["layout_id"]),
                                "schema": schema, "forced": index in forced,
                                "reward": record["reward"], "steps": record["steps"], "predicted": predicted,
                                "error": error, "events": record["events"],
                                **dict(zip(("bias", "CA", "CB", "CP"), map(float, features[index])))})
                trace.append(meta.weights.copy())
                history.append(evaluate(meta, test_features, test, name, seed, index + 1))
            weights[name].append(trace)
            models[name][seed] = {"meta": meta, "mean": mean, "std": std, "config": config}
        weights[name] = np.asarray(weights[name])
        final = pd.DataFrame([row for row in history if row["schedule"] == name and row["trial"] == total])
        print(f"{name} ({total}局)\n" + final.drop(columns=["schedule"]).mean().to_string(), flush=True)
    # 共享训练前缀必须得到逐元素相同的权重轨迹。
    np.testing.assert_array_equal(weights["p30_b30"], weights["p30_b60"][:, :61])
    np.testing.assert_array_equal(weights["p30_b30"], weights["p30_b30_f30"][:, :61])
    np.testing.assert_array_equal(weights["p30_b60"], weights["p30_b60_f90"][:, :91])
    _write_csv(output_dir / "history.csv", history)
    _write_csv(output_dir / "samples.csv", samples)
    np.savez(output_dir / "weights.npz", **weights, mean=mean, std=std, seeds=seeds,
             test_ids=metadata["test_task_ids"])
    joblib.dump(models, output_dir / "models.joblib")
    frame, checkpoints = pd.DataFrame(history), []
    for name, info in metadata["schedule_info"].items():
        for trial in info["phase_boundaries"]:
            part = frame[(frame.schedule == name) & (frame.trial == trial)]
            row = {"schedule": name, "trial": trial, "seeds": len(part)}
            for key in ("accuracy", "regret", *(f"{kind}_{metric}" for kind in KINDS for metric in ("pi", "hit", "count"))):
                row[f"{key}_mean"] = float(part[key].mean())
                row[f"{key}_sd"] = float(part[key].std(ddof=1))
            checkpoints.append(row)
    summary = {"history_rows": len(history), "sample_rows": len(samples),
               "unique_tasks": 180, "unique_layouts": 180, "prefix_weights_identical": True,
               "checkpoint_results": checkpoints}
    _write_json(output_dir / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--alpha", type=float)
    run_training(**vars(parser.parse_args()))

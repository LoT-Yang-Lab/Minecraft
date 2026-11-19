"""分析4：比较逐局线性学习，支持沿用冻结参数扩展为40+40局。"""

import argparse
from collections import Counter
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
DEFAULT_OUTPUT = BASE / "task_classification/sequential_repair"
KINDS = ("package", "batch", "free")
CONFIGS = (
    dict(name="baseline", normalize=False, prior=0, alpha=.01, cover=False),
    dict(name="standardized", normalize=True, prior=0, alpha=.01, cover=False),
    dict(name="prior40", normalize=True, prior=40, alpha=.01, cover=False),
    dict(name="prior40_cover", normalize=True, prior=40, alpha=.01, cover=True),
    dict(name="prior40_cover_alpha05", normalize=True, prior=40, alpha=.05, cover=True),
    dict(name="prior30_cover", normalize=True, prior=30, alpha=.01, cover=True),
    dict(name="prior50_cover", normalize=True, prior=50, alpha=.01, cover=True),
    dict(name="prior30_no_cover", normalize=True, prior=30, alpha=.01, cover=False),
)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def build_inputs(output_dir):
    """冻结原训练、公共测试、训练侧坐标统计与独立验证探针，不根据测试筛选。"""
    source = BASE / "task_classification/sequential_agent"
    data = BASE / "task_classification/sequential_dataset"
    pool = BASE / "grid_tasks"
    original = read_rows(source / "train.csv")
    training = read_rows(data / "train.csv")
    validation = read_rows(data / "validation.csv")
    test = read_rows(source / "test.csv")
    layouts = {row["layout_id"] for row in original}
    calibration = [row for row in training if row["layout_id"] not in layouts]
    env = DeliveryEnv(data / "grid_layout.json", original[0], completion_bonus=100, step_cost=.5)
    cells = {tuple(cell): i for i, cell in enumerate(env.cells)}

    def to_tasks(rows):
        return [{"row": row,
                 "start_pos": cells[int(row["player_row"]), int(row["player_col"])],
                 "targets": {event: cells[int(row[f"{event}_row"]), int(row[f"{event}_col"])]
                             for event in EVENTS}} for row in rows]

    def encode(rows):
        tasks = to_tasks(rows)
        return {"rows": rows, "tasks": tasks,
                "features": prepare_features(tasks, env, .1, "spatial3"),
                "returns": np.asarray([[float(row[f"greedy_reward_{kind}"]) for kind in KINDS]
                                       for row in rows]),
                "labels": np.asarray([KINDS.index(row["class"]) for row in rows])}

    # 标准化只读取校准任务的坐标特征，不使用其标签和回报。
    calibration_features = prepare_features(to_tasks(calibration), env, .1, "spatial3")
    mean = np.r_[0., calibration_features[:, 1:].mean(axis=0)]
    std = np.r_[1., calibration_features[:, 1:].std(axis=0)]
    probe, capacity = [], {}
    for index, kind in enumerate(KINDS[:2]):
        rows = [row for row in read_rows(pool / f"{kind}.csv") if row["split"] == "validation"]
        returns = np.asarray([[float(row[f"greedy_reward_{mode}"]) for mode in KINDS] for row in rows])
        ratios = (returns.max(axis=1) - returns[:, 2]) / returns.max(axis=1)
        eligible = [row for row, ratio in zip(rows, ratios) if ratio >= .2]
        capacity[kind] = {"count": len(eligible), "layouts": len({row["layout_id"] for row in eligible})}
        used = {row["layout_id"] for row in probe}
        probe.extend(sample_layouts([row for row in eligible if row["layout_id"] not in used],
                                    10, np.random.default_rng([42, index])))
    free_pool = [row for row in training if row["class"] == "free" and row["layout_id"] not in layouts]
    free = sample_layouts(free_pool, 8, np.random.default_rng(42))
    mixed = original.copy()
    replacements = list(range(4, 40, 5))
    for index, row in zip(replacements, free):
        mixed[index] = row

    sets = {name: encode(rows) for name, rows in (("original", original), ("mixed", mixed),
            ("strong_probe", probe), ("validation", validation), ("test", test))}
    assert len({row["layout_id"] for row in probe}) == 20
    assert len({row["layout_id"] for row in free}) == 8
    assert not layouts & {row["layout_id"] for row in validation + test}
    assert not {row["layout_id"] for row in probe} & {row["layout_id"] for row in test}
    sr = SRController(action_cost=.5)
    sr.reset(env.neighbors)
    navigation_steps = build_navigation_steps(sr)
    for task in sets["strong_probe"]["tasks"]:
        env.start_pos, env.targets = task["start_pos"], task["targets"]
        kind = task["row"]["class"]
        planned = classify_cost_interval(env.distances, env.start_pos, env.targets, .5, (0., .1))
        actual = classify_execution(env, sr, navigation_steps, kind, .1)
        assert planned["accepted"] and planned["class"] == kind and actual["accepted"]
        np.testing.assert_allclose([actual[f"greedy_reward_{mode}"] for mode in KINDS],
                                   [float(task["row"][f"greedy_reward_{mode}"]) for mode in KINDS],
                                   rtol=0, atol=1e-10)

    arrays = {"mean": mean, "std": std,
              "calibration_ids": np.asarray([int(row["task_id"]) for row in calibration])}
    for name, dataset in sets.items():
        for key in ("features", "returns", "labels"):
            arrays[f"{name}_{key}"] = dataset[key]
        for key in ("task_id", "layout_id"):
            arrays[f"{name}_{key}s"] = np.asarray([int(row[key]) for row in dataset["rows"]])
    np.savez(output_dir / "inputs.npz", **arrays)
    for name, rows in (("original40", original), ("mixed40", mixed), ("strong_probe", probe), ("free8", free)):
        _write_csv(output_dir / f"{name}.csv", rows)
    files = [source / "train.csv", source / "test.csv", source / "settings.json",
             data / "train.csv", data / "validation.csv", data / "grid_layout.json",
             pool / "package.csv", pool / "batch.csv", pool / "summary.json", pool / "split.json"]
    info = {"normalization_count": len(calibration), "normalization_mean": mean.tolist(),
            "normalization_std": std.tolist(), "probe_capacity": capacity,
            "probe_rule": "验证侧相对Free期望收益优势至少20%；各取10个不同布局，seed=[42,类别索引]",
            "probe_limit": "Package验证侧仅10个合格布局，因此探针为10+10，不是20+20",
            "free_rule": "训练侧Free排除原40全部布局后，seed=42按布局轮转取8题；不按收益或模型筛选",
            "free_pool_count": len(free_pool), "free_ids": [int(row["task_id"]) for row in free],
            "replacement_trials": [index + 1 for index in replacements],
            "dataset_ids": {name: [int(row["task_id"]) for row in dataset["rows"]]
                            for name, dataset in sets.items()},
            "input_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in files}}
    return env, sr, sets, mean, std, info


def evaluate(meta, dataset, mean, std, condition, seed, trial, group):
    """入口argmax并列均分；精确期望收益仅用于评估，不更新或消耗随机数。"""
    values = meta.get_values((dataset["features"] - mean) / std)
    best = np.isclose(values, values.max(axis=1, keepdims=True), rtol=0, atol=1e-10)
    probs = best / best.sum(axis=1, keepdims=True)
    rewards, labels = dataset["returns"], dataset["labels"]
    hit = probs[np.arange(len(labels)), labels]
    row = {"condition": condition, "seed": seed, "trial": trial, "group": group,
           "accuracy": float(hit.mean()),
           "regret": float(np.mean(rewards.max(axis=1) - (rewards * probs).sum(axis=1)))}
    for index, kind in enumerate(KINDS):
        mask = labels == index
        row.update({f"{kind}_hit": float(hit[mask].mean()) if mask.any() else np.nan,
                    f"{kind}_pi": float(probs[:, index].mean()), f"{kind}_count": int(meta.counts[index])})
    return row


def run_condition(config, condition, seeds, training, evaluations, env, sr, routes,
                  mean, std, checkpoints):
    """每局选一种模式真实执行，只把该次反馈用于一次经典线性更新。"""
    center = mean if config["normalize"] else np.zeros(4)
    scale = std if config["normalize"] else np.ones(4)
    features = (training["features"] - center) / scale
    trial_count = len(training["tasks"])
    phase_length = trial_count // 2
    metrics, samples, snapshots, models = [], [], [], {}
    for seed in seeds:
        navigator = copy.copy(sr)
        navigator.rng = np.random.default_rng([seed, 2])
        weights = np.zeros((3, 4))
        weights[:, 0] = config["prior"]
        meta = MetaController(weights=weights, library="all", feature_set="spatial3",
                              selection_policy="epsilon_greedy", epsilon=.5,
                              alpha=config["alpha"], rng=np.random.default_rng([seed, 1]))
        agent = HRLAgent(meta, navigator, cognitive_cost=.1)
        rng, forced = np.random.default_rng([seed, 8]), {}
        if config["cover"]:
            for start in (0, phase_length):
                order = np.concatenate([rng.permutation(3), rng.permutation(3)])
                forced.update({start + index: int(value) for index, value in enumerate(order)})
        trace = [meta.weights.copy()]
        for trial in range(trial_count + 1):
            if trial:
                index = trial - 1
                task = training["tasks"][index]
                schema = SCHEMAS[forced[index]] if index in forced else meta.select_schema(features[index])
                predicted = float(meta.get_values(features[index])[meta.schemas.index(schema)])
                record = run_episode(agent, env, task, routes, learn=False, schema=schema)
                error = meta.update(schema, features[index], record["reward"])
                samples.append({"condition": condition, "seed": seed, "trial": trial,
                                "task_id": int(task["row"]["task_id"]), "class": task["row"]["class"],
                                "schema": schema, "forced": index in forced,
                                "reward": record["reward"], "steps": record["steps"],
                                "predicted": predicted, "error": error, "events": record["events"],
                                **dict(zip(("bias", "CA", "CB", "CP"), map(float, features[index])))})
                trace.append(meta.weights.copy())
            if trial in checkpoints:
                metrics.extend(evaluate(meta, dataset, center, scale, condition, seed, trial, name)
                               for name, dataset in evaluations.items())
        snapshots.append(trace)
        models[seed] = {"meta": meta, "mean": center, "std": scale, "config": config}
    return metrics, samples, np.asarray(snapshots), models


def run_confirmation(output_dir, env, sr, datasets, mean, std, inputs, config,
                     selection_score=None, pilot_rows=0):
    """固定设置与任务清单后，运行独立种子并保存完整检查点。"""
    total = len(datasets["original"]["tasks"])
    phase = total // 2
    routes = build_navigation_routes(sr)
    conditions = {"baseline": CONFIGS[0], "repair": config, "repair_with_free": config}
    history, samples, weights, models = [], [], {}, {}
    seeds = list(range(20, 40))
    for name, setting in conditions.items():
        training = datasets["mixed" if name == "repair_with_free" else "original"]
        rows, records, snapshots, bundles = run_condition(
            setting, name, seeds, training,
            {group: datasets[group] for group in ("strong_probe", "validation", "test")},
            env, sr, routes, mean, std, set(range(total + 1)))
        history.extend(rows)
        samples.extend(records)
        weights[name], models[name] = snapshots, bundles
        final = pd.DataFrame(rows)
        final = final[final.trial == total].groupby("group").mean(numeric_only=True)
        print(f"confirmation {name}\n" + final[["package_hit", "batch_hit", "free_hit", "accuracy", "regret"]].to_string(), flush=True)
    _write_csv(output_dir / "history.csv", history)
    _write_csv(output_dir / "samples.csv", samples)
    np.savez(output_dir / "weights.npz", **weights, mean=mean, std=std, seeds=seeds,
             test_ids=[int(row["task_id"]) for row in datasets["test"]["rows"]])
    joblib.dump(models, output_dir / "models.joblib")
    files = [Path(__file__), ROOT / "script/legacy_agent_execution.py", ROOT / "script/build_classification_dataset.py",
             *sorted((ROOT / "src/cognitivemap/legacy_agent").glob("*.py")),
                    ROOT / "src/cognitivemap/agent/features.py",
             *sorted((ROOT / "src/cognitivemap/task").glob("*.py"))]
    settings = {"step_cost": .5, "cognitive_cost": .1, "completion_bonus": 100,
                "epsilon": .5, "feature_set": "spatial3", "features": ["bias", "CA", "CB", "CP"],
                "schemas": list(SCHEMAS), "configs": list(CONFIGS), "selected_config": config,
                "confirmation_seeds": seeds, "conditions": conditions, **inputs,
                "phase_trials": phase, "total_trials": total,
                "training_counts": {name: dict(Counter(row["class"] for row in datasets["mixed" if name == "repair_with_free" else "original"]["rows"])) for name in conditions},
                "condition_schedules": {name: {"guided_trials": list(range(1, 7)) + list(range(phase + 1, phase + 7)) if setting["cover"] else [],
                                               "phase_trials": phase, "total_trials": total} for name, setting in conditions.items()},
                "update_rule": "每局只对实际选择的模式做一次w += alpha * (实际R - w@f) * f；没有oracle学习",
                "initialization_rule": "所选prior是验证选择的三模式相同初始Q；没有模式特定先验或额外奖励",
                "normalization_rule": inputs.get("normalization_rule", "原train4800排除原40全部layout后的坐标特征统计，bias保持1，不使用回报"),
                "cover_rule": "若cover=True，每阶段前6局按两轮独立permutation(3)各模式执行两次；其余epsilon=0.5",
                "rng_seeds": {"meta": "[seed,1]", "navigation": "[seed,2]", "cover": "[seed,8]", "sampling": 42},
                "training_conditions": {"baseline": f"{phase}Package+{phase}Batch", "repair": f"{phase}Package+{phase}Batch",
                                        "repair_with_free": f"{phase - phase // 5}Package+{phase - phase // 5}Batch+{total // 5}Free，每5局一次Free"},
                "evaluation_rule": f"每个0..{total}检查点固定任务入口argmax，并列均分；强优势探针与validation可能重叠",
                "test_rule": "配置冻结后才用于确认报告；旧测试集此前已经查看，不宣称盲测，也不据其再调参",
                "summary_rule": "跨20个确认种子的均值及样本标准差，不是任务内或试次内标准误",
                "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in files}}
    _write_json(output_dir / "settings.json", settings)
    frame = pd.DataFrame(history)
    numeric = [column for column in frame.columns if column not in ("condition", "seed", "trial", "group")]
    checkpoints = frame[frame.trial.isin((0, phase, total))]
    averages = []
    for (condition, group, trial), part in checkpoints.groupby(["condition", "group", "trial"]):
        row = {"condition": condition, "group": group, "trial": int(trial), "seeds": len(part)}
        for key in numeric:
            for suffix, value in (("mean", part[key].mean()), ("sd", part[key].std(ddof=1))):
                row[f"{key}_{suffix}"] = float(value) if np.isfinite(value) else None
        averages.append(row)
    summary = {"selected": config, "selection_score": selection_score, "checkpoint_results": averages,
               "history_rows": len(history), "sample_rows": len(samples), "pilot_rows": pilot_rows}
    _write_json(output_dir / "summary.json", summary)
    return summary


def run_comparison(output_dir=DEFAULT_OUTPUT):
    """验证阶段选择配置并落盘冻结，再执行20个新种子的三组确认比较。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env, sr, datasets, mean, std, inputs = build_inputs(output_dir)
    routes = build_navigation_routes(sr)
    pilot, scores = [], []
    for config in CONFIGS:
        rows, _, _, _ = run_condition(config, config["name"], range(10), datasets["original"],
                                      {name: datasets[name] for name in ("strong_probe", "validation")},
                                      env, sr, routes, mean, std, {0, 20, 40})
        pilot.extend(rows)
        frame = pd.DataFrame(rows)
        probe = frame[frame.group == "strong_probe"].groupby("trial").mean(numeric_only=True)
        regret = float(frame[(frame.group == "validation") & (frame.trial == 40)].regret.mean())
        p20, p40, b40 = float(probe.loc[20, "package_hit"]), float(probe.loc[40, "package_hit"]), float(probe.loc[40, "batch_hit"])
        scores.append({"condition": config["name"], "score": min(p20, p40, b40),
                       "package20": p20, "package40": p40, "batch40": b40,
                       "validation_regret": regret, "cover": config["cover"]})
        print(f"pilot {config['name']:24s} | score={scores[-1]['score']:.3f} | "
              f"P20/P40/B40={p20:.3f}/{p40:.3f}/{b40:.3f} | validation regret={regret:.3f}", flush=True)
    selected = max(scores, key=lambda row: (row["score"], -row["validation_regret"], not row["cover"]))
    config = next(value for value in CONFIGS if value["name"] == selected["condition"])
    selection = {"selected": config, "scores": scores, "pilot_seeds": list(range(10)),
                 "primary_rule": "max min(mean强优势探针Package@20, Package@40, Batch@40)",
                 "tie_rule": "依次选择较低validation600平均期望regret、无强制覆盖的简单方案",
                 "added_ablation": "确认测试前增加prior30_no_cover，验证强制覆盖是否必要；仍使用相同选择准则",
                 "test_used_for_selection": False}
    _write_csv(output_dir / "pilot.csv", pilot)
    _write_json(output_dir / "selection.json", selection)

    # 配置先落盘冻结，再计算确认测试；测试不反馈至配置选择。
    return run_confirmation(output_dir, env, sr, datasets, mean, std, inputs, config,
                            selected, len(pilot))

def run_extension(output_dir=DEFAULT_OUTPUT.parent / "sequential_repair_80"):
    """保留原每类20题并各追加20题；沿用40局的设置、标准化与评估清单。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frozen = DEFAULT_OUTPUT
    old_settings = json.loads((frozen / "settings.json").read_text())
    old_selection = json.loads((frozen / "selection.json").read_text())
    old_inputs = np.load(frozen / "inputs.npz")
    config = old_selection["selected"]
    mean, std = old_inputs["mean"].copy(), old_inputs["std"].copy()
    original40 = read_rows(frozen / "original40.csv")
    free8 = read_rows(frozen / "free8.csv")
    original_layouts = {row["layout_id"] for row in original40}
    reserved = original_layouts | {row["layout_id"] for row in free8}
    added, capacity = {}, {}
    pool = BASE / "grid_tasks"
    for index, kind in enumerate(KINDS[:2]):
        rows = [row for row in read_rows(pool / f"{kind}.csv") if row["split"] == "train"]
        rewards = np.asarray([[float(row[f"greedy_reward_{mode}"]) for mode in KINDS] for row in rows])
        ratio = (rewards.max(axis=1) - rewards[:, 2]) / rewards.max(axis=1)
        eligible = [row for row, gain in zip(rows, ratio) if gain >= .2 and row["layout_id"] not in reserved]
        capacity[kind] = {"count": len(eligible), "layouts": len({row["layout_id"] for row in eligible})}
        added[kind] = sample_layouts(eligible, 20, np.random.default_rng([42, 80, index]))
        reserved.update(row["layout_id"] for row in added[kind])
    original = original40[:20] + added["package"] + original40[20:] + added["batch"]
    original = [{**row, "trial": index} for index, row in enumerate(original, 1)]
    layouts = {row["layout_id"] for row in original}
    assert len({row["task_id"] for row in original}) == len(layouts) == 80

    data = BASE / "task_classification/sequential_dataset"
    free_pool = [row for row in read_rows(data / "train.csv") if row["class"] == "free"
                 and row["layout_id"] not in layouts | {row["layout_id"] for row in free8}]
    new_free = sample_layouts(free_pool, 8, np.random.default_rng([42, 80, 2]))
    # 每阶段原20题的Free替换保持原样，新增20题使用新增Free。
    free = free8[:4] + new_free[:4] + free8[4:] + new_free[4:]
    assert len({row["layout_id"] for row in free}) == 16
    mixed = original.copy()
    replacements = list(range(4, 80, 5))
    for index, row in zip(replacements, free):
        mixed[index] = {**row, "trial": index + 1}
    env = DeliveryEnv(data / "grid_layout.json", original[0], completion_bonus=100, step_cost=.5)
    cells = {tuple(cell): index for index, cell in enumerate(env.cells)}

    def encode(rows):
        tasks = [{"row": row,
                  "start_pos": cells[int(row["player_row"]), int(row["player_col"])],
                  "targets": {event: cells[int(row[f"{event}_row"]), int(row[f"{event}_col"])]
                              for event in EVENTS}} for row in rows]
        return {"rows": rows, "tasks": tasks,
                "features": prepare_features(tasks, env, .1, "spatial3"),
                "returns": np.asarray([[float(row[f"greedy_reward_{kind}"]) for kind in KINDS]
                                       for row in rows]),
                "labels": np.asarray([KINDS.index(row["class"]) for row in rows])}

    datasets = {name: encode(rows) for name, rows in (("original", original), ("mixed", mixed))}
    for name, path in (("strong_probe", frozen / "strong_probe.csv"),
                       ("validation", data / "validation.csv"),
                       ("test", BASE / "task_classification/sequential_agent/test.csv")):
        lookup = {int(row["task_id"]): row for row in read_rows(path)}
        ids = old_inputs[f"{name}_task_ids"]
        rows = [lookup[int(task_id)] for task_id in ids]
        datasets[name] = {"rows": rows, **{key: old_inputs[f"{name}_{key}"].copy()
                                         for key in ("features", "returns", "labels")}}
        assert not layouts & {row["layout_id"] for row in rows}
    sr = SRController(action_cost=.5)
    sr.reset(env.neighbors)
    navigation_steps = build_navigation_steps(sr)
    for task in datasets["original"]["tasks"]:
        env.start_pos, env.targets = task["start_pos"], task["targets"]
        kind = task["row"]["class"]
        planned = classify_cost_interval(env.distances, env.start_pos, env.targets, .5, (0., .1))
        actual = classify_execution(env, sr, navigation_steps, kind, .1)
        assert planned["accepted"] and planned["class"] == kind and actual["accepted"]
        rewards = np.asarray([actual[f"greedy_reward_{mode}"] for mode in KINDS])
        np.testing.assert_allclose(rewards, [float(task["row"][f"greedy_reward_{mode}"]) for mode in KINDS],
                                   rtol=0, atol=1e-10)
        assert (rewards.max() - rewards[2]) / rewards.max() >= .2

    arrays = {"mean": mean, "std": std, "calibration_ids": old_inputs["calibration_ids"]}
    for name, dataset in datasets.items():
        for key in ("features", "returns", "labels"):
            arrays[f"{name}_{key}"] = dataset[key]
        for key in ("task_id", "layout_id"):
            arrays[f"{name}_{key}s"] = np.asarray([int(row[key]) for row in dataset["rows"]])
    np.savez(output_dir / "inputs.npz", **arrays)
    for name, rows in (("original80", original), ("mixed80", mixed), ("free16", free),
                       ("strong_probe", datasets["strong_probe"]["rows"])):
        _write_csv(output_dir / f"{name}.csv", rows)
    source_files = [frozen / name for name in ("selection.json", "settings.json", "inputs.npz", "original40.csv", "free8.csv")]
    source_files += [pool / "package.csv", pool / "batch.csv", data / "train.csv", data / "grid_layout.json",
                     data / "validation.csv", BASE / "task_classification/sequential_agent/test.csv"]
    calibration_ids = set(map(int, old_inputs["calibration_ids"]))
    added_ids = {int(row["task_id"]) for rows in added.values() for row in rows}
    calibration_rows = [row for row in read_rows(data / "train.csv") if int(row["task_id"]) in calibration_ids]
    info = {key: old_settings[key] for key in ("normalization_count", "probe_capacity", "probe_rule", "probe_limit")}
    info.update(normalization_mean=mean.tolist(), normalization_std=std.tolist(),
                normalization_rule="完全沿用40局的4628题坐标统计；新增题或布局可在该坐标池中，没有回报预训练",
                normalization_added_task_overlap=len(added_ids & calibration_ids),
                normalization_added_layout_overlap=len({row["layout_id"] for rows in added.values() for row in rows}
                                                       & {row["layout_id"] for row in calibration_rows}),
                frozen_source=str(frozen.relative_to(ROOT)),
                added_capacity=capacity,
                added_rule="每类保留原20题顺序后追加20；只从基础池train按相对Free优势>=20%筛选，排除原40和旧Free8布局；新增跨类布局不重复",
                sampling_seeds={"package": [42, 80, 0], "batch": [42, 80, 1], "free": [42, 80, 2]},
                free_rule="保留旧Free8，训练侧排除新80和旧Free8布局后随机追加8题；未按收益或模型筛选。顺序旧前4、新前4、旧后4、新后4",
                free_pool_count=len(free_pool), free_ids=[int(row["task_id"]) for row in free],
                replacement_trials=[index + 1 for index in replacements],
                dataset_ids={name: [int(row["task_id"]) for row in dataset["rows"]] for name, dataset in datasets.items()},
                input_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files})
    selection = {"selected": config, "source": str((frozen / "selection.json").relative_to(ROOT)),
                 "source_sha256": hashlib.sha256((frozen / "selection.json").read_bytes()).hexdigest(),
                 "rule": "完全沿用40局验证阶段的选择；80局不重跑pilot、不重新选参", "pilot_rerun": False,
                 "test_used_for_selection": False}
    _write_json(output_dir / "selection.json", selection)
    print("扩展输入：" + json.dumps({"added_capacity": capacity, "tasks": 80, "layouts": len(layouts),
                                     "selected": config}, ensure_ascii=False), flush=True)
    summary = run_confirmation(output_dir, env, sr, datasets, mean, std, info, config)
    with np.load(output_dir / "weights.npz") as new_weights, np.load(frozen / "weights.npz") as old_weights:
        for name in ("baseline", "repair", "repair_with_free"):
            np.testing.assert_array_equal(new_weights[name][:, :21], old_weights[name][:, :21])
    summary["first20_weights_match_original40"] = True
    _write_json(output_dir / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--per-class", type=int, choices=(20, 40), default=40)
    args = parser.parse_args()
    if args.per_class == 40:
        run_extension(args.output_dir or DEFAULT_OUTPUT.parent / "sequential_repair_80")
    else:
        run_comparison(args.output_dir or DEFAULT_OUTPUT)

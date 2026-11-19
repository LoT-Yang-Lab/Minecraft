"""分析2：各block独立初始化线性Meta，比较共享前缀的四种真实训练课程。"""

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
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cognitivemap.legacy_agent import HRLAgent, MetaController, SCHEMAS, SRController
from cognitivemap.legacy_agent.features import RELATION_FEATURE_NAMES
from cognitivemap.task import DeliveryEnv
from script.legacy_agent_execution import build_navigation_routes, load_tasks, prepare_features, run_episode

BASE = ROOT / "data/maps/rooms_center_001"
DEFAULT_DATA = BASE / "task_datasets/blocks"
DEFAULT_OUTPUT = BASE / "task_datasets/block_learning"
KINDS = ("package", "batch", "free")
FEATURES = ("bias", "CA", "CB", "CP")
METRICS = ("accuracy", "regret", "update_count", *(f"{kind}_{metric}" for kind in KINDS
                                               for metric in ("pi", "hit", "count")))


def _read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_meta(alpha=0.01, epsilon=0.5, initial_value=30.0, seed=0, block=1,
              feature_set="spatial3", rbf_centers=None, rbf_width=1.0):
    """每个条件均以相同三行截距初始化；block之间使用独立随机流。"""
    size = len(RELATION_FEATURE_NAMES) if feature_set == "relations9" else len(FEATURES)
    initial = np.zeros((3, size + (len(rbf_centers) if rbf_centers is not None else 0)))
    initial[:, 0] = initial_value
    extra = {} if rbf_centers is None else {"rbf_centers": rbf_centers, "rbf_width": rbf_width}
    return MetaController(weights=initial, library="all", feature_set=feature_set,
                          selection_policy="epsilon_greedy", epsilon=epsilon,
                          alpha=alpha, rng=np.random.default_rng([seed, block, 1]), **extra)


def evaluate(meta, features, validation, schedule, block, seed, trial):
    """验证只读预测；并列最大Q均分，不学习、探索或消耗随机数。"""
    values = meta.get_values(features)
    best = np.isclose(values, values.max(axis=1, keepdims=True), rtol=0, atol=1e-10)
    probs = best / best.sum(axis=1, keepdims=True)
    labels, rewards = validation["labels"], validation["returns"]
    hit = probs[np.arange(len(labels)), labels]
    row = {"schedule": schedule, "block": block, "seed": seed, "trial": trial,
           "accuracy": float(hit.mean()),
           "regret": float(np.mean(rewards.max(axis=1) - (rewards * probs).sum(axis=1))),
           "update_count": int(meta.counts.sum())}
    for index, kind in enumerate(KINDS):
        row.update({f"{kind}_pi": float(probs[:, index].mean()),
                    f"{kind}_hit": float(hit[labels == index].mean()),
                    f"{kind}_count": int(meta.counts[index])})
    return row


def summarize_history(frame):
    """逐课程、逐trial对独立block计算均值、样本SD、SE与t分布95%区间。"""
    frame = pd.DataFrame(frame)
    if frame.duplicated(["schedule", "block", "trial"]).any():
        raise ValueError("history存在重复的schedule/block/trial")
    rows = []
    metrics = [name for name in METRICS if name in frame]
    for (schedule, trial), part in frame.groupby(["schedule", "trial"], sort=False):
        n = part["block"].nunique()
        row = {"schedule": schedule, "trial": int(trial), "blocks": n}
        critical = float(t.ppf(.975, n - 1)) if n > 1 else float("nan")
        for metric in metrics:
            mean, sd = float(part[metric].mean()), float(part[metric].std(ddof=1))
            se = sd / np.sqrt(n)
            row.update({f"{metric}_mean": mean, f"{metric}_sd": sd, f"{metric}_se": float(se),
                        f"{metric}_ci_low": float(mean - critical * se),
                        f"{metric}_ci_high": float(mean + critical * se)})
        rows.append(row)
    return pd.DataFrame(rows)


def build_inputs(data_dir, feature_set="spatial3"):
    """从完整master坐标去重拟合标准化；validation和收益不参与拟合。"""
    data_dir = Path(data_dir)
    source = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    names = ("master.csv", "blocks.csv", "validation.csv", "grid_layout.json", "summary.json")
    hashes = {name: _sha256(data_dir / name) for name in names}
    for name, expected in source.get("output_sha256", {}).items():
        if name in hashes and hashes[name] != expected:
            raise ValueError(f"{name}与源summary的校验和不一致")
    master_rows = _read_csv(data_dir / "master.csv")
    block_rows = _read_csv(data_dir / "blocks.csv")
    validation_rows = _read_csv(data_dir / "validation.csv")
    if not master_rows or not block_rows or not validation_rows:
        raise ValueError("master、blocks和validation均须非空")
    block_ids = sorted({int(row["block"]) for row in master_rows})
    if len(block_ids) != source["n_blocks"] or len(block_rows) != source["schedule_row_count"]:
        raise ValueError("block数量或课程行数与源summary不一致")
    if len(validation_rows) != source["validation_task_count"]:
        raise ValueError("validation数量与源summary不一致")
    for field in ("task_id", "layout_id"):
        if {row[field] for row in master_rows} & {row[field] for row in validation_rows}:
            raise ValueError(f"训练与validation存在{field}重叠")
    if len({row["task_id"] for row in validation_rows}) != len(validation_rows):
        raise ValueError("validation有重复task_id")
    if set(row["class"] for row in validation_rows) != set(KINDS):
        raise ValueError("validation必须包含三类任务")
    step_cost = float(source["step_cost"])
    cognitive_cost = float(source["cognitive_cost"])
    env = DeliveryEnv(data_dir / "grid_layout.json", master_rows[0],
                      completion_bonus=source["completion_bonus"], step_cost=step_cost)
    master_tasks = load_tasks(data_dir / "master.csv", env)
    validation_tasks = load_tasks(data_dir / "validation.csv", env)
    master_features = prepare_features(master_tasks, env, cognitive_cost, feature_set)
    unique = {}
    lookup = {}
    for index, task in enumerate(master_tasks):
        row = task["row"]
        task_id, block = int(row["task_id"]), int(row["block"])
        if task_id in unique:
            original = master_tasks[unique[task_id]]["row"]
            if any(row[name] != original[name] for name in row if name not in ("block", "kind_index")):
                raise ValueError(f"同一task_id={task_id}的源记录不一致")
        else:
            unique[task_id] = index
        if (block, task_id) in lookup:
            raise ValueError("同block的master存在重复task_id")
        lookup[block, task_id] = index
    unique_indices = list(unique.values())
    norm_features = master_features[unique_indices]
    mean, std = norm_features.mean(axis=0), norm_features.std(axis=0)
    mean[0], std[0] = 0., 1.
    std[std == 0] = 1.
    validation = {
        "features": prepare_features(validation_tasks, env, cognitive_cost, feature_set),
        "returns": np.asarray([[float(row[f"greedy_reward_{kind}"]) for kind in KINDS]
                               for row in validation_rows]),
        "labels": np.asarray([KINDS.index(row["class"]) for row in validation_rows]),
    }
    schedules = {name: [{"kind": kind, "count": int(count)} for kind, count in info["phase_counts"].items()]
                 for name, info in source["schedules"].items()}
    datasets = {}
    for block in block_ids:
        for name, phases in schedules.items():
            rows = sorted((row for row in block_rows if int(row["block"]) == block and row["schedule"] == name),
                          key=lambda row: int(row["trial"]))
            expected = [(phase["kind"], j) for phase in phases for j in range(1, phase["count"] + 1)]
            if [int(row["trial"]) for row in rows] != list(range(1, len(expected) + 1)):
                raise ValueError(f"block={block}/{name}的trial不连续或数量不符")
            tasks, indices = [], []
            for row, (kind, phase_trial) in zip(rows, expected):
                index = lookup[block, int(row["task_id"])]
                original = master_tasks[index]
                if (row["phase"] != kind or int(row["phase_trial"]) != phase_trial
                        or row["class"] != kind or original["row"]["class"] != kind
                        or row["layout_id"] != original["row"]["layout_id"]):
                    raise ValueError(f"block={block}/{name}的阶段或master对应不一致")
                if int(original["row"]["kind_index"]) != phase_trial:
                    raise ValueError("课程未使用master中对应类别的固定前缀")
                tasks.append({**original, "row": {**original["row"], **row}})
                indices.append(index)
            datasets[block, name] = {"tasks": tasks, "features": (master_features[indices] - mean) / std}
    if sum(len(item["tasks"]) for item in datasets.values()) != len(block_rows):
        raise ValueError("blocks.csv包含未声明的block或课程")
    sr = SRController(gamma=source["gamma_sr"], action_cost=step_cost,
                      goal_reward=source["navigation_goal_reward"])
    sr.reset(env.neighbors)
    arrays = {"mean": mean, "std": std, "master_features": master_features,
              "master_task_ids": np.asarray([int(row["task_id"]) for row in master_rows]),
              "master_layout_ids": np.asarray([int(row["layout_id"]) for row in master_rows]),
              "master_blocks": np.asarray([int(row["block"]) for row in master_rows]),
              "normalization_features": norm_features, "normalization_task_ids": np.asarray(list(unique)),
              "validation_task_ids": np.asarray([int(row["task_id"]) for row in validation_rows]),
              "validation_layout_ids": np.asarray([int(row["layout_id"]) for row in validation_rows]),
              **{f"validation_{key}": value for key, value in validation.items()},
              "validation_standardized_features": (validation["features"] - mean) / std}
    return env, sr, datasets, validation, block_ids, schedules, arrays, source, hashes


def train_condition(env, sr, routes, dataset, validation, validation_features, schedule, block, seed,
                    alpha=.01, epsilon=.5, initial_value=30., cognitive_cost=.1,
                    meta=None, feature_names=FEATURES):
    """单个block/课程：真实执行一次，再以同一标准化特征更新所选行一次。"""
    if meta is None:
        meta = make_meta(alpha, epsilon, initial_value, seed, block)
    navigator = copy.copy(sr)
    navigator.rng = np.random.default_rng([seed, block, 2])
    agent = HRLAgent(meta, navigator, cognitive_cost=cognitive_cost)
    guide_rng = np.random.default_rng([seed, block, 8])
    forced = {}
    for index, task in enumerate(dataset["tasks"]):
        if int(task["row"]["phase_trial"]) == 1:
            order = np.concatenate([guide_rng.permutation(3), guide_rng.permutation(3)])
            forced.update({index + j: int(value) for j, value in enumerate(order)})
    trace, samples = [meta.weights.copy()], []
    history = [evaluate(meta, validation_features, validation, schedule, block, seed, 0)]
    for index, (task, features) in enumerate(zip(dataset["tasks"], dataset["features"])):
        schema = SCHEMAS[forced[index]] if index in forced else meta.select_schema(features)
        predicted = float(meta.get_values(features)[meta.schemas.index(schema)])
        record = run_episode(agent, env, task, routes, learn=False, schema=schema)
        error = meta.update(schema, features, record["reward"])
        row = task["row"]
        samples.append({"schedule": schedule, "block": block, "seed": seed, "trial": index + 1,
                        "phase": row["phase"], "phase_trial": int(row["phase_trial"]), "class": row["class"],
                        "task_id": int(row["task_id"]), "layout_id": int(row["layout_id"]),
                        "schema": schema, "forced": index in forced, "reward": record["reward"],
                        "steps": record["steps"], "cognitive_penalty": record["cognitive_penalty"],
                        "predicted": predicted, "error": error, "events": record["events"],
                        **dict(zip(feature_names, map(float, features)))})
        trace.append(meta.weights.copy())
        history.append(evaluate(meta, validation_features, validation, schedule, block, seed, index + 1))
    return history, samples, np.asarray(trace), meta


def check_prefixes(weights, datasets, block_ids, schedules):
    """所有共同任务与声明阶段前缀必须有逐元素相同的权重轨迹。"""
    checks = []
    names = list(schedules)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            common_lengths = []
            for block_index, block in enumerate(block_ids):
                first_tasks, second_tasks = datasets[block, first]["tasks"], datasets[block, second]["tasks"]
                common = 0
                for a, b in zip(first_tasks, second_tasks):
                    if any(a["row"][key] != b["row"][key] for key in ("task_id", "phase", "phase_trial")):
                        break
                    common += 1
                np.testing.assert_array_equal(weights[first][block_index, :common + 1],
                                              weights[second][block_index, :common + 1])
                common_lengths.append(common)
            checks.append({"first": first, "second": second, "common_trials_per_block": common_lengths,
                           "weights_identical": True})
    return checks


def run_training(data_dir=DEFAULT_DATA, output_dir=DEFAULT_OUTPUT, alpha=.01, epsilon=.5,
                 initial_value=30., seed=0, *, feature_set="spatial3", rbf_centers=None,
                 rbf_width=1., inputs=None, source_files_extra=()):
    """默认20个block、四课程共8400次真实反馈；验证只用于描述轨迹。"""
    if not np.isfinite(alpha) or alpha <= 0 or not 0 <= epsilon <= 1 or not np.isfinite(initial_value) or seed < 0:
        raise ValueError("alpha须为有限正数，epsilon须在[0,1]，initial_value须有限，seed须非负")
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    env, sr, datasets, validation, block_ids, schedules, arrays, source, hashes = (
        build_inputs(data_dir, feature_set) if inputs is None else inputs)
    feature_names = RELATION_FEATURE_NAMES if feature_set == "relations9" else FEATURES
    routes = build_navigation_routes(sr)
    source_files = [Path(__file__), ROOT / "script/legacy_agent_execution.py",
                    *sorted((ROOT / "src/cognitivemap/legacy_agent").glob("*.py")),
                    ROOT / "src/cognitivemap/agent/features.py",
                    *sorted((ROOT / "src/cognitivemap/task").glob("*.py")), *source_files_extra]
    settings = {"data_dir": str(data_dir.resolve()), "output_dir": str(output_dir.resolve()),
                "alpha": alpha, "epsilon": epsilon, "initial_value": initial_value, "seed": seed,
                "n_blocks": len(block_ids), "block_ids": block_ids, "schedules": schedules,
                "normalization_count": len(arrays["normalization_task_ids"]),
                "normalization_mean": arrays["mean"].tolist(), "normalization_std": arrays["std"].tolist(),
                "validation_count": len(validation["labels"]), "feature_set": feature_set,
                "features": list(feature_names), "schemas": list(SCHEMAS), "library": "all",
                "value_model": "linear" if rbf_centers is None else "fixed_rbf",
                "rbf_centers": None if rbf_centers is None else np.asarray(rbf_centers).tolist(),
                "rbf_width": float(rbf_width),
                "step_cost": env.step_cost, "cognitive_cost": source["cognitive_cost"],
                "completion_bonus": source["completion_bonus"], "gamma_sr": sr.gamma,
                "navigation_goal_reward": sr.goal_reward, "selection_policy": "epsilon_greedy",
                "input_sha256": hashes,
                "source_sha256": {str(path.relative_to(ROOT)): _sha256(path) for path in source_files},
                "normalization_rule": "完整master按task_id去重，仅从实际坐标构造输入特征拟合总体均值/标准差(ddof=0)；bias均值0标准差1；不用validation或收益",
                "initialization_rule": "每block每课程独立初始化；三行截距均为initial_value，其余参数为0；不继承任何其他课程经验",
                "guide_rule": "每个声明阶段前6局为两轮独立permutation(3)，每模式恰好两次；其后epsilon探索",
                "update_rule": "每局HRLAgent真实执行一个schema；只用实际收益对该行一次Meta.update：w += alpha*(R-w@phi)*phi；phi为标准化输入及可选固定RBF展开",
                "navigation_rule": "run_episode+build_navigation_routes压缩唯一动作链，实际采样随机分支且保留每步随机数消耗；不使用期望收益代替反馈",
                "evaluation_rule": "固定同一validation在t=0及每次更新后只读Q；argmax并列按np.isclose(rtol=0,atol=1e-10)均分；不学习、探索或消耗训练RNG",
                "rng_seeds": {"meta": "[seed,block,1]", "navigation": "[seed,block,2]", "guide": "[seed,block,8]"},
                "ci_rule": "各(schedule,trial)跨独立block：mean ± t.ppf(.975,n-1)*SD(ddof=1)/sqrt(n)；原始区间不截断；不是任务内标准误",
                "selection_rule": "alpha为外部固定参数；validation不用于选参数、选checkpoint或重新抽题"}
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "settings.json", settings)
    np.savez(output_dir / "inputs.npz", **arrays)
    history, samples, weights, models = [], [], {}, {}
    for name in schedules:
        traces, models[name] = [], {}
        for block in block_ids:
            meta = make_meta(alpha, epsilon, initial_value, seed, block, feature_set, rbf_centers, rbf_width)
            current, records, trace, meta = train_condition(
                env, sr, routes, datasets[block, name], validation, arrays["validation_standardized_features"],
                name, block, seed, alpha, epsilon, initial_value, source["cognitive_cost"],
                meta=meta, feature_names=feature_names)
            history.extend(current)
            samples.extend(records)
            traces.append(trace)
            models[name][block] = {"meta": meta, "mean": arrays["mean"], "std": arrays["std"]}
        weights[name] = np.asarray(traces)
        print(f"{name}：{len(block_ids)}个block完成，每block {len(traces[0]) - 1}次真实反馈", flush=True)
    prefix_checks = check_prefixes(weights, datasets, block_ids, schedules)
    frame = pd.DataFrame(history)
    frame.to_csv(output_dir / "history.csv", index=False)
    pd.DataFrame(samples).to_csv(output_dir / "samples.csv", index=False)
    summarized = summarize_history(frame)
    summarized.to_csv(output_dir / "summary.csv", index=False)
    np.savez(output_dir / "weights.npz", **weights, block_ids=block_ids,
             mean=arrays["mean"], std=arrays["std"], feature_names=meta.feature_names)
    joblib.dump(models, output_dir / "models.joblib")
    summary = {"n_blocks": len(block_ids), "block_ids": block_ids, "history_rows": len(history),
               "sample_rows": len(samples), "normalization_count": settings["normalization_count"],
               "validation_count": settings["validation_count"], "prefix_weights_identical": True,
               "prefix_checks": prefix_checks, "schedule_trials": {
                   name: weights[name].shape[1] - 1 for name in schedules},
               "final_results": [row for row in summarized.to_dict("records")
                                 if row["trial"] == weights[row["schedule"]].shape[1] - 1]}
    _write_json(output_dir / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--alpha", type=float, default=.01)
    parser.add_argument("--epsilon", type=float, default=.5)
    parser.add_argument("--initial-value", type=float, default=30.)
    parser.add_argument("--seed", type=int, default=0)
    run_training(**vars(parser.parse_args()))

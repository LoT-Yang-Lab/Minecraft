"""分析4：九维线性模型与小型神经网络的逐 trial 真实收益学习对照。"""

import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cognitivemap.legacy_agent import SCHEMAS
from cognitivemap.legacy_agent.features import RELATION_FEATURE_NAMES
from cognitivemap.legacy_agent.neural_meta_controller import NeuralMetaController
from script import train_block_learning as training

DEFAULT_DATA = training.DEFAULT_DATA
DEFAULT_OUTPUT = training.BASE / "task_datasets/neural_block_learning"
RATES = (.01, .03, .05, .1, .2)
HIDDEN_SIZE = 4


def make_meta(alpha=.01, epsilon=.5, initial_value=30., seed=0, block=1):
    """初始化随机流与策略探索独立，不因网络初始化改变探索的随机数序列。"""
    return NeuralMetaController(alpha=alpha, epsilon=epsilon, initial_value=initial_value,
                                hidden_size=HIDDEN_SIZE,
                                rng=np.random.default_rng([seed, block, 1]),
                                init_rng=np.random.default_rng([seed, block, 4]))


def cached_run(path, data_dir, alpha, epsilon, initial_value, seed, model, hashes):
    """仅复用参数、输入、源码及所有输出均匹配的完整运行。"""
    files = ("settings.json", "summary.json", "history.csv", "samples.csv", "summary.csv",
             "inputs.npz", "weights.npz", "models.joblib")
    if not all((path / name).exists() for name in files):
        return False
    settings = json.loads((path / "settings.json").read_text(encoding="utf-8"))
    expected = {"data_dir": str(Path(data_dir).resolve()), "alpha": alpha, "epsilon": epsilon,
                "initial_value": initial_value, "seed": seed, "feature_set": "relations9",
                "value_model": "neural" if model == "neural9" else "linear", "input_sha256": hashes}
    if model == "neural9":
        expected["hidden_size"] = HIDDEN_SIZE
    if any(settings.get(key) != value for key, value in expected.items()):
        return False
    return all(training._sha256(ROOT / name) == digest
               for name, digest in settings["source_sha256"].items())


def train_neural(inputs, data_dir, output_dir, alpha=.01, epsilon=.5, initial_value=30., seed=0):
    """复用原有逐 trial 实际执行循环，只补充网络参数和结果保存。"""
    env, sr, datasets, validation, block_ids, schedules, arrays, source, hashes = inputs
    output_dir = Path(output_dir)
    routes = training.build_navigation_routes(sr)
    example = make_meta(alpha, epsilon, initial_value, seed, block_ids[0])
    source_files = [Path(__file__), ROOT / "script/train_block_learning.py",
                    ROOT / "script/legacy_agent_execution.py",
                    *sorted((ROOT / "src/cognitivemap/legacy_agent").glob("*.py")),
                    ROOT / "src/cognitivemap/agent/features.py",
                    *sorted((ROOT / "src/cognitivemap/task").glob("*.py"))]
    settings = {"data_dir": str(Path(data_dir).resolve()), "output_dir": str(output_dir.resolve()),
                "alpha": alpha, "epsilon": epsilon, "initial_value": initial_value, "seed": seed,
                "n_blocks": len(block_ids), "block_ids": block_ids, "schedules": schedules,
                "normalization_count": len(arrays["normalization_task_ids"]),
                "normalization_mean": arrays["mean"].tolist(), "normalization_std": arrays["std"].tolist(),
                "validation_count": len(validation["labels"]), "feature_set": "relations9",
                "features": list(RELATION_FEATURE_NAMES), "parameter_names": list(example.feature_names),
                "parameter_count": int(example.weights.size), "schemas": list(SCHEMAS),
                "library": "all", "value_model": "neural", "hidden_size": HIDDEN_SIZE,
                "network": "每模式独立9→4(tanh)→1(线性)，三模式不共享参数",
                "step_cost": env.step_cost, "cognitive_cost": source["cognitive_cost"],
                "completion_bonus": source["completion_bonus"], "gamma_sr": sr.gamma,
                "navigation_goal_reward": sr.goal_reward, "selection_policy": "epsilon_greedy",
                "input_sha256": hashes,
                "source_sha256": {str(path.relative_to(ROOT)): training._sha256(path) for path in source_files},
                "normalization_rule": "完整master按task_id去重，仅从实际坐标构造九项输入并拟合总体均值/标准差(ddof=0)；bias均值0标准差1；不用validation或收益",
                "initialization_rule": "每block每课程独立重置；隐藏权重Xavier均匀U[-sqrt(6/13),sqrt(6/13)]；隐藏偏置与输出权重0，输出偏置initial_value，初始三Q均相等",
                "guide_rule": "每个声明阶段前6局为两轮独立permutation(3)，每模式恰好两次；其后epsilon探索",
                "update_rule": "每局真实执行一个schema，仅用实际整局收益对所选网络做一次普通SGD：theta += alpha*(R-Q)*grad(Q)，梯度使用全部更新前参数；不回放、不裁剪、不用未执行模式收益",
                "navigation_rule": "run_episode+build_navigation_routes压缩唯一动作链，实际采样随机分支且保留每步随机数消耗；不使用期望收益代替反馈",
                "evaluation_rule": "固定同一validation在t=0及每次更新后只读Q；argmax并列按np.isclose(rtol=0,atol=1e-10)均分；不学习、探索或消耗训练RNG",
                "rng_seeds": {"meta": "[seed,block,1]", "network_initialization": "[seed,block,4]",
                              "navigation": "[seed,block,2]", "guide": "[seed,block,8]"},
                "ci_rule": "各(schedule,trial)跨独立block：mean ± t.ppf(.975,n-1)*SD(ddof=1)/sqrt(n)；原始区间不截断；不是任务内标准误",
                "selection_rule": "所有预设学习率均报告；不用validation选学习率、checkpoint、初始化或抽题"}
    output_dir.mkdir(parents=True, exist_ok=True)
    training._write_json(output_dir / "settings.json", settings)
    np.savez(output_dir / "inputs.npz", **arrays)
    history, samples, weights, models = [], [], {}, {}
    for name in schedules:
        traces, models[name] = [], {}
        for block in block_ids:
            meta = make_meta(alpha, epsilon, initial_value, seed, block)
            current, records, trace, meta = training.train_condition(
                env, sr, routes, datasets[block, name], validation,
                arrays["validation_standardized_features"], name, block, seed,
                alpha, epsilon, initial_value, source["cognitive_cost"],
                meta=meta, feature_names=RELATION_FEATURE_NAMES)
            history.extend(current)
            samples.extend(records)
            traces.append(trace)
            models[name][block] = {"meta": meta, "mean": arrays["mean"], "std": arrays["std"]}
        weights[name] = np.asarray(traces)
        print(f"{name}：{len(block_ids)}个block完成，每block {len(traces[0]) - 1}次真实反馈", flush=True)
    prefix_checks = training.check_prefixes(weights, datasets, block_ids, schedules)
    frame = pd.DataFrame(history)
    frame.to_csv(output_dir / "history.csv", index=False)
    pd.DataFrame(samples).to_csv(output_dir / "samples.csv", index=False)
    summarized = training.summarize_history(frame)
    summarized.to_csv(output_dir / "summary.csv", index=False)
    np.savez(output_dir / "weights.npz", **weights, block_ids=block_ids,
             mean=arrays["mean"], std=arrays["std"], feature_names=RELATION_FEATURE_NAMES,
             parameter_names=example.feature_names)
    joblib.dump(models, output_dir / "models.joblib")
    summary = {"n_blocks": len(block_ids), "block_ids": block_ids, "history_rows": len(history),
               "sample_rows": len(samples), "normalization_count": settings["normalization_count"],
               "validation_count": settings["validation_count"], "prefix_weights_identical": True,
               "prefix_checks": prefix_checks, "schedule_trials": {
                   name: weights[name].shape[1] - 1 for name in schedules},
               "final_results": [row for row in summarized.to_dict("records")
                                 if row["trial"] == weights[row["schedule"]].shape[1] - 1]}
    training._write_json(output_dir / "summary.json", summary)
    return summary


def run_comparison(rates=RATES, data_dir=DEFAULT_DATA, output_dir=DEFAULT_OUTPUT,
                   retrain=False, epsilon=.5, initial_value=30., seed=0):
    """相同九维输入、任务与随机流；所有预设学习率均展示。"""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    inputs = training.build_inputs(data_dir, feature_set="relations9")
    arrays, hashes = inputs[6], inputs[8]
    output_dir.mkdir(parents=True, exist_ok=True)
    normalized = (arrays["normalization_features"] - arrays["mean"]) / arrays["std"]
    np.savez(output_dir / "common_inputs.npz", **arrays, normalization_standardized_features=normalized)
    results, runs = {}, []
    for model in ("linear9", "neural9"):
        results[model] = {}
        for rate in rates:
            rate = float(rate)
            path = output_dir / model / f"alpha_{rate:g}"
            if retrain or not cached_run(path, data_dir, rate, epsilon, initial_value, seed, model, hashes):
                print(f"{model}，alpha={rate:g}：开始真实反馈训练", flush=True)
                if model == "linear9":
                    training.run_training(data_dir, path, rate, epsilon, initial_value, seed,
                                          feature_set="relations9", inputs=inputs,
                                          source_files_extra=(Path(__file__),))
                else:
                    train_neural(inputs, data_dir, path, rate, epsilon, initial_value, seed)
            else:
                print(f"{model}，alpha={rate:g}：复用匹配来源的完整结果", flush=True)
            results[model][rate] = path
            info = json.loads((path / "summary.json").read_text(encoding="utf-8"))
            runs.append({"model": model, "alpha": rate, "path": str(path.relative_to(output_dir)),
                         "final_results": info["final_results"]})
    manifest = {"data_dir": str(data_dir.resolve()), "rates": list(map(float, rates)),
                "epsilon": epsilon, "initial_value": initial_value, "seed": seed,
                "feature_set": "relations9", "input_dimensions": 9, "hidden_size": HIDDEN_SIZE,
                "linear_parameter_count": 30, "neural_parameter_count": 135,
                "normalization_count": len(normalized), "input_sha256": hashes,
                "network_rule": "三个独立9→4(tanh)→1网络；仅所选模式实际reward的一次普通SGD；独立初始化rng=[seed,block,4]，不回放、不裁剪",
                "comparison_rule": "相同任务、标准化、引导与策略/导航随机种子；所有预设学习率均报告，不用validation选参",
                "runs": runs}
    training._write_json(output_dir / "comparison.json", manifest)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--rates", type=float, nargs="+", default=RATES)
    parser.add_argument("--epsilon", type=float, default=.5)
    parser.add_argument("--initial-value", type=float, default=30.)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--retrain", action="store_true")
    run_comparison(**vars(parser.parse_args()))

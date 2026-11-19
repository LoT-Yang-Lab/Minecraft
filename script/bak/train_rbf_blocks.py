"""分析3：相同九维输入下比较线性价值与固定RBF展开的逐trial收益学习。"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script import train_block_learning as training

DEFAULT_DATA = training.DEFAULT_DATA
DEFAULT_OUTPUT = training.BASE / "task_datasets/rbf_block_learning"
RATES = (.01, .03, .05, .1, .2)


def fit_basis(features, n_centers=8, seed=0):
    """只用去重训练坐标建立固定中心与宽度；输入不含偏置列。"""
    centers = KMeans(n_clusters=n_centers, n_init=10, random_state=seed).fit(features).cluster_centers_
    distances = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    width = float(np.median(distances.min(axis=1)))
    return centers, width


def cached_run(path, data_dir, alpha, epsilon, initial_value, seed, centers, width, hashes):
    """仅复用参数、来源及完整输出均相同的运行；验证集不参与选参。"""
    files = ("settings.json", "summary.json", "history.csv", "samples.csv", "summary.csv",
             "inputs.npz", "weights.npz", "models.joblib")
    if not all((path / name).exists() for name in files):
        return False
    settings = json.loads((path / "settings.json").read_text(encoding="utf-8"))
    expected = {"data_dir": str(Path(data_dir).resolve()), "alpha": alpha, "epsilon": epsilon,
                "initial_value": initial_value, "seed": seed, "feature_set": "relations9",
                "rbf_centers": None if centers is None else centers.tolist(), "rbf_width": width,
                "input_sha256": hashes}
    if any(settings.get(key) != value for key, value in expected.items()):
        return False
    return all(training._sha256(ROOT / name) == digest
               for name, digest in settings["source_sha256"].items())


def run_comparison(rates=RATES, data_dir=DEFAULT_DATA, output_dir=DEFAULT_OUTPUT,
                   retrain=False, epsilon=.5, initial_value=30., seed=0):
    """共享任务、标准化、固定基函数及随机流；每模型每学习率单独重置训练。"""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    inputs = training.build_inputs(data_dir, feature_set="relations9")
    arrays, hashes = inputs[6], inputs[8]
    normalized = (arrays["normalization_features"] - arrays["mean"]) / arrays["std"]
    centers, width = fit_basis(normalized[:, 1:], seed=seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / "common_inputs.npz", **arrays, rbf_centers=centers, rbf_width=width,
             normalization_standardized_features=normalized)
    results, runs = {}, []
    for model in ("linear9", "rbf9"):
        results[model] = {}
        basis = centers if model == "rbf9" else None
        for rate in rates:
            rate = float(rate)
            path = output_dir / model / f"alpha_{rate:g}"
            if retrain or not cached_run(path, data_dir, rate, epsilon, initial_value, seed,
                                        basis, width, hashes):
                print(f"{model}，alpha={rate:g}：开始真实反馈训练", flush=True)
                training.run_training(data_dir, path, rate, epsilon, initial_value, seed,
                                      feature_set="relations9", rbf_centers=basis, rbf_width=width,
                                      inputs=inputs, source_files_extra=(Path(__file__),))
            else:
                print(f"{model}，alpha={rate:g}：复用匹配来源的完整结果", flush=True)
            results[model][rate] = path
            info = json.loads((path / "summary.json").read_text(encoding="utf-8"))
            runs.append({"model": model, "alpha": rate, "path": str(path.relative_to(output_dir)),
                         "final_results": info["final_results"]})
    manifest = {"data_dir": str(data_dir.resolve()), "rates": list(map(float, rates)),
                "epsilon": epsilon, "initial_value": initial_value, "seed": seed,
                "feature_set": "relations9", "input_dimensions": 9, "rbf_count": len(centers),
                "linear_parameter_count": 30, "rbf_parameter_count": 54,
                "normalization_count": len(normalized), "rbf_width": width,
                "rbf_centers": centers.tolist(), "input_sha256": hashes,
                "basis_rule": "去重master标准化九维坐标，KMeans(8,n_init=10,random_state=seed)；宽度为各中心最近其他中心距离的中位数；仅用训练坐标，固定不学习",
                "comparison_rule": "所有预设学习率均报告，不使用验证集选择中心、宽度、学习率或checkpoint",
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

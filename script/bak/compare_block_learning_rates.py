"""分析2：使用相同任务和随机种子比较线性Meta的学习率。"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.train_block_learning import DEFAULT_DATA, DEFAULT_OUTPUT, run_training

DEFAULT_RATES = (.01, .03, .05, .1, .2)
DEFAULT_RESULTS = DEFAULT_OUTPUT.parent / "block_learning_rates"


def run_comparison(rates=DEFAULT_RATES, data_dir=DEFAULT_DATA, output_dir=DEFAULT_RESULTS,
                   epsilon=.5, initial_value=30., seed=0, retrain=False):
    """逐学习率训练；来源和参数一致时复用结果，0.01沿用已有基线。"""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    paths = {}
    required = ("history.csv", "summary.csv", "samples.csv", "weights.npz", "inputs.npz",
                "models.joblib", "summary.json")
    for alpha in rates:
        path = DEFAULT_OUTPUT if alpha == .01 and output_dir == DEFAULT_RESULTS else output_dir / f"alpha_{alpha:g}"
        settings_path = path / "settings.json"
        settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
        expected = {"alpha": alpha, "epsilon": epsilon, "initial_value": initial_value,
                    "seed": seed, "data_dir": str(data_dir.resolve())}
        matching = all(settings.get(key) == value for key, value in expected.items())
        for key, base in (("input_sha256", data_dir), ("source_sha256", ROOT)):
            hashes = settings.get(key, {})
            matching = matching and bool(hashes) and all(
                (base / name).exists() and hashlib.sha256((base / name).read_bytes()).hexdigest() == digest
                for name, digest in hashes.items())
        if retrain or not matching or not all((path / name).exists() for name in required):
            print(f"开始 α={alpha:g}：20个独立block，四种训练结构", flush=True)
            run_training(data_dir, path, alpha=alpha, epsilon=epsilon, initial_value=initial_value, seed=seed)
        else:
            print(f"复用 α={alpha:g}：{path}", flush=True)
        paths[alpha] = path
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "comparison.json").write_text(json.dumps({
        "rates": list(paths), "result_dirs": {str(alpha): str(path.resolve()) for alpha, path in paths.items()},
        "epsilon": epsilon, "initial_value": initial_value, "seed": seed,
        "comparison_rule": "仅改变学习率；共享任务、验证集、标准化、初值和各block随机种子；不按验证结果选择学习率",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rates", type=float, nargs="+", default=DEFAULT_RATES)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--epsilon", type=float, default=.5)
    parser.add_argument("--initial-value", type=float, default=30.)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--retrain", action="store_true")
    run_comparison(**vars(parser.parse_args()))

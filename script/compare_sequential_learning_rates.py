"""分析4学习率比较：相同任务、种子和模型，仅改变每局线性更新的alpha。"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.legacy_agent_execution import _write_json
from script.train_sequential_schedules import DEFAULT_OUTPUT as BASELINE, run_training


DEFAULT_OUTPUT = BASELINE.parent / "sequential_learning_rates"
RUNS = {"0.01": "alpha_0p01", "0.03": "alpha_0p03", "0.05": "alpha_0p05", "0.1": "alpha_0p1",
        "0.2": "alpha_0p2", "0.3": "alpha_0p3", "0.5": "alpha_0p5"}


def compare_learning_rates(output_dir=DEFAULT_OUTPUT, rates=None):
    """只运行指定学习率，再汇总全部已完成实验；默认从头运行七个学习率。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    requested = list(RUNS) if rates is None else [str(float(rate)) for rate in rates]
    original_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sorted(BASELINE.iterdir()) if path.is_file()}
    preserved_hashes = {str(path.relative_to(output_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for rate, directory in RUNS.items() if rate not in requested
                        for path in sorted((output_dir / directory).glob("**/*")) if path.is_file()}
    previous_checks = (json.loads((output_dir / "checks.json").read_text())
                       if (output_dir / "checks.json").exists() else {})
    timings = previous_checks.get("elapsed_seconds", {}).copy()
    source = json.loads((BASELINE / "settings.json").read_text())
    settings = {
        "learning_rates": list(map(float, RUNS)), "runs": RUNS,
        "baseline_dir": str(BASELINE.resolve()), "baseline_sha256": original_hashes,
        "confirmation_seeds": source["confirmation_seeds"], "schedules": source["schedules"],
        "rule": "只改变alpha；任务、标准化、初Q30、引导体验、epsilon、奖励、SR与种子保持一致；不重新选参",
        "evaluation_scope": "同一个已查看测试集上的描述性学习率对照，不宣称新的独立验证或无偏最佳学习率",
        "expected_episodes_per_rate": 8400, "expected_total_episodes": 8400 * len(RUNS),
        "latest_run_rates": list(map(float, requested)), "latest_run_episodes": 8400 * len(requested),
        "preserved_run_sha256": preserved_hashes,
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (Path(__file__), ROOT / "script/train_sequential_schedules.py")},
    }
    _write_json(output_dir / "settings.json", settings)
    summaries, histories = [], []
    checks = {"baseline_reproduced": {}, "inputs_identical": {}, "finite_results": {},
              "baseline_files_unchanged": False, "preserved_runs_unchanged": False}
    for rate in requested:
        alpha, path = float(rate), output_dir / RUNS[rate]
        started = time.perf_counter()
        print(f"开始alpha={alpha:g}：8400局真实反馈", flush=True)
        run_training(path, alpha=alpha)
        timings[rate] = time.perf_counter() - started
        print(f"alpha={alpha:g} 完成，耗时{timings[rate]:.2f}秒", flush=True)

    with np.load(BASELINE / "inputs.npz") as original_inputs:
        for rate, directory in RUNS.items():
            alpha, path = float(rate), output_dir / directory
            if not (path / "summary.json").exists():
                continue
            summary = json.loads((path / "summary.json").read_text())
            with np.load(path / "inputs.npz") as current:
                assert current.files == original_inputs.files
                for key in current.files:
                    np.testing.assert_array_equal(current[key], original_inputs[key])
            checks["inputs_identical"][rate] = True
            history = pd.read_csv(path / "history.csv")
            assert np.isfinite(history.select_dtypes(include="number").to_numpy()).all()
            with np.load(path / "weights.npz") as current_weights:
                assert all(np.isfinite(current_weights[key]).all() for key in current_weights.files)
            checks["finite_results"][rate] = True
            histories.append(history.assign(alpha=alpha))
            summaries.extend({"alpha": alpha, **row} for row in summary["checkpoint_results"])
            if alpha == .01:
                for name in ("history.csv", "samples.csv"):
                    pd.testing.assert_frame_equal(pd.read_csv(BASELINE / name), pd.read_csv(path / name), check_exact=True)
                    checks["baseline_reproduced"][name] = True
                with np.load(BASELINE / "weights.npz") as old_weights, np.load(path / "weights.npz") as new_weights:
                    assert old_weights.files == new_weights.files
                    for key in old_weights.files:
                        np.testing.assert_array_equal(old_weights[key], new_weights[key])
                checks["baseline_reproduced"]["weights.npz"] = True
            final = history[history.trial == history.groupby("schedule").trial.transform("max")]
            print(f"汇总alpha={alpha:g}\n"
                  + final.groupby("schedule")[["package_pi", "batch_pi", "free_pi", "accuracy", "regret"]].mean().to_string(),
                  flush=True)
    for name, digest in original_hashes.items():
        assert hashlib.sha256((BASELINE / name).read_bytes()).hexdigest() == digest
    checks["baseline_files_unchanged"] = True
    for name, digest in preserved_hashes.items():
        assert hashlib.sha256((output_dir / name).read_bytes()).hexdigest() == digest
    checks["preserved_runs_unchanged"] = True
    settings["completed_rates"] = list(map(float, checks["inputs_identical"]))
    _write_json(output_dir / "settings.json", settings)
    pd.concat(histories, ignore_index=True).to_csv(output_dir / "history.csv", index=False)
    pd.DataFrame(summaries).to_csv(output_dir / "summary.csv", index=False)
    _write_json(output_dir / "checks.json", {**checks, "elapsed_seconds": timings,
                                            "latest_run_rates": list(map(float, requested))})
    print("完成：已完成组输入一致、数值有限，未重跑的学习率目录与原基线文件均未改变。", flush=True)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--rates", type=float, nargs="+")
    compare_learning_rates(**vars(parser.parse_args()))

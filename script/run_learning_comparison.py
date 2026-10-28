"""分别比较任务抽样、真实执行覆盖与价值函数，再用验证集冻结完整实验方案。"""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from build_training_datasets import build_regret_datasets
from train_distribution_agents import DATASETS, run_experiment, run_learning


BASE = Path(__file__).resolve().parents[1] / "data/maps/rooms_center_001"


def write_rows(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_pilot(output_dir, seeds=(0, 1), epochs=5, jobs=5):
    """所有方案使用相同预算和公共验证任务；只用验证收益损失选方案。"""
    output_dir = Path(output_dir)
    original = BASE / "learning_datasets"
    balanced = BASE / "learning_datasets_balanced"
    if not (balanced / "summary.json").exists():
        build_regret_datasets(BASE / "base_tasks", balanced, original)
    variants = {
        "baseline": (original, "linear", 0),
        "data": (balanced, "linear", 0),
        "coverage": (original, "linear", 3),
        "value": (original, "rbf", 0),
        "combined": (balanced, "rbf", 3),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "pilot_seeds": list(seeds), "pilot_epochs": epochs, "fit_every": 100,
        "selection_rule": "共同验证集上，三个训练经历的最终平均regret最小；并列依次比较正确率和较简单方案；不读测试成绩",
        "variants": {name: {"data_dir": str(data.resolve()), "value_model": model,
                             "coverage_every": coverage,
                             "data_summary_sha256": hashlib.sha256((data / "summary.json").read_bytes()).hexdigest()}
                     for name, (data, model, coverage) in variants.items()},
        "common_validation_sha256": hashlib.sha256((original / "validation.csv").read_bytes()).hexdigest(),
        "common_test_sha256": hashlib.sha256((original / "test.csv").read_bytes()).hexdigest(),
        "status": "pilot_protocol_locked",
    }
    (output_dir / "summary.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    for filename in ("validation.csv", "test.csv"):
        assert (original / filename).read_bytes() == (balanced / filename).read_bytes()
    results = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pending = [(name, seed, pool.submit(run_learning, data, output_dir / "pilot" / name / f"seed_{seed}",
                                           epochs, seed, 100, model, coverage))
                   for name, (data, model, coverage) in variants.items() for seed in seeds]
        for name, seed, future in pending:
            result = future.result()
            for cohort in DATASETS:
                run = result["datasets"][cohort]
                for metric in run["final_validation"]:
                    results.append({"variant": name, "seed": seed, "cohort": cohort,
                                    "value_model": variants[name][1], "coverage_every": variants[name][2],
                                    "unseen_task_modes": run["unseen_task_modes"],
                                    "min_task_mode_count": run["min_task_mode_count"], **metric})
    write_rows(output_dir / "pilot_summary.csv", results)
    ranking = []
    for order, name in enumerate(variants):
        rows = [row for row in results if row["variant"] == name and row["source_class"] == "all"]
        ranking.append({"variant": name, "regret": float(np.mean([row["regret"] for row in rows])),
                        "correct": float(np.mean([row["correct"] for row in rows])), "order": order})
    winner = min(ranking, key=lambda row: (row["regret"], -row["correct"], row["order"]))
    protocol.update(status="pilot_complete", selected_variant=winner["variant"], validation_ranking=ranking)
    (output_dir / "summary.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    print("验证集冻结方案：", winner, flush=True)
    return protocol


def run_final(output_dir, seeds=(0, 1, 2, 3, 4), epochs=50, jobs=5, repeats=10):
    """方案固定后执行正式训练与共同测试；旧完整实验作为原设置对照。"""
    output_dir = Path(output_dir)
    protocol = json.loads((output_dir / "summary.json").read_text())
    selected = protocol["variants"][protocol["selected_variant"]]
    data_dir = Path(selected["data_dir"])
    assert hashlib.sha256((data_dir / "summary.json").read_bytes()).hexdigest() == selected["data_summary_sha256"]
    assert hashlib.sha256((data_dir / "test.csv").read_bytes()).hexdigest() == protocol["common_test_sha256"]
    protocol.update(status="final_protocol_locked", final_seeds=list(seeds), final_epochs=epochs,
                    final_eval_repeats=repeats)
    (output_dir / "summary.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    summary = run_experiment(data_dir, output_dir / "selected", seeds=seeds, epochs=epochs,
                             fit_every=100, repeats=repeats, jobs=jobs,
                             value_model=selected["value_model"], coverage_every=selected["coverage_every"])
    rows = []
    for variant, folder in (("baseline", BASE / "learning_models"), ("selected", output_dir / "selected")):
        for seed in seeds:
            for cohort in DATASETS:
                run = folder / f"seed_{seed}" / cohort
                metadata = json.loads((run / "metadata.json").read_text())
                assert metadata["input_sha256"]["test.csv"] == protocol["common_test_sha256"]
                with (run / "test_metrics.csv").open(newline="", encoding="utf-8") as file:
                    metrics = list(csv.DictReader(file))
                final_trial = max(int(row["trial"]) for row in metrics)
                rows.extend({"variant": variant, "seed": seed, "cohort": cohort, **row}
                            for row in metrics if int(row["trial"]) == final_trial)
    write_rows(output_dir / "final_comparison.csv", rows)
    protocol.update(status="complete", selected_summary=summary)
    (output_dir / "summary.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=BASE / "learning_comparison")
    parser.add_argument("--phase", choices=["pilot", "final", "all"], default="all")
    parser.add_argument("--pilot-seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--pilot-epochs", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--eval-repeats", type=int, default=10)
    args = parser.parse_args()
    if args.phase in ("pilot", "all"):
        run_pilot(args.output_dir, args.pilot_seeds, args.pilot_epochs, args.jobs)
    if args.phase in ("final", "all"):
        run_final(args.output_dir, args.seeds, args.epochs, args.jobs, args.eval_repeats)


if __name__ == "__main__":
    main()

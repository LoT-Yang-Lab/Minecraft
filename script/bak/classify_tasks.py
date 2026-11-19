"""计算完整候选的三模式期望步数，冻结认知成本后重新分类。"""

import argparse
import csv
import hashlib
import json
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import islice
from pathlib import Path

import numpy as np

from cognitivemap.legacy_agent import normative
from cognitivemap.legacy_agent.features import build_schema_features
from cognitivemap.legacy_agent.schemas import SCHEMAS, SCHEMA_UNITS
from cognitivemap.legacy_agent.sr_controller import SRController
from cognitivemap.task import DeliveryEnv
from cognitivemap.task.optimal import EVENTS


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAP = ROOT / "data/maps/rooms_center_001"
KINDS = ("package", "batch", "free")


def make_split(layout_ids, seed=0):
    """成本审计前按占位布局固定80/10/10边界。"""
    ids = np.random.default_rng(seed).permutation(sorted(set(map(int, layout_ids))))
    train, validation = int(len(ids) * 0.8), int(len(ids) * 0.9)
    return {
        "seed": seed,
        "train_layout_ids": sorted(map(int, ids[:train])),
        "validation_layout_ids": sorted(map(int, ids[train:validation])),
        "test_layout_ids": sorted(map(int, ids[validation:])),
        "rule": "成本选择前按占位布局固定80%训练、10%验证、10%测试；同一布局的配对与格子变体不跨侧",
    }


def _init_execution(env, sr, navigation_steps):
    global _execution
    cells = {tuple(cell): index for index, cell in enumerate(env.cells)}
    _execution = env, sr, navigation_steps, cells


def _evaluate_batch(positions):
    env, sr, navigation_steps, cells = _execution
    result = []
    for points in positions:
        env.start_pos = cells[points[:2]]
        env.targets = {event: cells[points[2 + 2*i:4 + 2*i]] for i, event in enumerate(EVENTS)}
        steps = normative.build_initial_steps(env, sr, navigation_steps)
        features = build_schema_features(env.distances, env.targets, (0, 0, 0), 0)[1:4]
        result.append(np.r_[steps, features])
    return np.asarray(result)


def _position_batches(path):
    fields = [f"{event}_{axis}" for event in ("player", *EVENTS) for axis in ("row", "col")]
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        while rows := list(islice(reader, 500)):
            yield [tuple(int(row[field]) for field in fields) for row in rows]


def compute_steps(source_path, output_dir, layout_path, step_cost=0.1, workers=1):
    """每个候选只计算一次执行步数；输出行顺序与candidates.csv相同。"""
    with source_path.open(encoding="utf-8", newline="") as file:
        first = next(csv.DictReader(file))
    env = DeliveryEnv(layout_path, first, step_cost=step_cost)
    sr = SRController(action_cost=step_cost)
    sr.reset(env.neighbors)
    navigation_steps = normative.build_navigation_steps(sr)
    np.save(output_dir / "navigation_steps.npy", navigation_steps)
    start, completed, results = time.perf_counter(), 0, []
    with ExitStack() as stack:
        if workers == 1:
            _init_execution(env, sr, navigation_steps)
            batches = map(_evaluate_batch, _position_batches(source_path))
        else:
            pool = stack.enter_context(ProcessPoolExecutor(
                max_workers=workers, initializer=_init_execution, initargs=(env, sr, navigation_steps)))
            batches = pool.map(_evaluate_batch, _position_batches(source_path))
        for batch in batches:
            results.append(batch)
            completed += len(batch)
            if completed % 10000 == 0:
                print(f"已计算 {completed} 个候选的执行步数，用时 {time.perf_counter()-start:.1f}s", flush=True)
    data = np.concatenate(results)
    np.save(output_dir / "execution_steps.npy", data[:, :3])
    np.save(output_dir / "features.npy", data[:, 3:])
    return data[:, :3], data[:, 3:]


def audit_costs(steps, layout_ids, split, costs, step_cost=0.1, margin=0.2,
                train_per_class=1500, eval_per_class=100):
    """只用训练和验证侧选择成本：最弱类布局覆盖、优势中位数、小成本依次优先。"""
    units = np.asarray([SCHEMA_UNITS[name] for name in SCHEMAS])
    layout_ids = np.asarray(layout_ids)
    records, eligible = [], []
    for cost in costs:
        values = step_cost * steps + cost * units
        winner = values.argmin(axis=1)
        unique = np.isclose(values, values.min(axis=1, keepdims=True), rtol=0, atol=1e-10).sum(axis=1) == 1
        margins = np.sort(values, axis=1)[:, 1] - values.min(axis=1)
        train_stats = []
        qualified = cost > 0
        for part in ("train", "validation"):
            side = np.isin(layout_ids, split[f"{part}_layout_ids"])
            for i, kind in enumerate(KINDS):
                mask = side & unique & (winner == i)
                strong = mask & (margins >= margin - 1e-10)
                record = {
                    "cognitive_cost": float(cost), "split": part, "class": kind,
                    "task_count": int(mask.sum()), "layout_count": len(set(layout_ids[mask])),
                    "strong_task_count": int(strong.sum()), "strong_layout_count": len(set(layout_ids[strong])),
                    "margin_median": float(np.median(margins[mask])) if mask.any() else 0.0,
                    "strong_margin_median": float(np.median(margins[strong])) if strong.any() else 0.0,
                }
                records.append(record)
                qualified &= record["strong_task_count"] >= (train_per_class if part == "train" else eval_per_class)
                if part == "train":
                    train_stats.append(record)
        if qualified:
            eligible.append((min(row["strong_layout_count"] for row in train_stats),
                             min(row["strong_margin_median"] for row in train_stats), -cost))
    selected = float(-max(eligible)[2]) if eligible else None
    return selected, records


def classify_tasks(source_dir, output_dir, layout_path, step_cost=0.1,
                   costs=(0, 0.02, 0.04, 0.08, 0.16), seed=0, margin=0.2,
                   train_per_class=1500, eval_per_class=100, workers=1, reuse_steps=False):
    source_dir, output_dir, layout_path = Path(source_dir), Path(output_dir), Path(layout_path)
    source_path = source_dir / "candidates.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    with source_path.open(encoding="utf-8", newline="") as file:
        layout_ids = np.asarray([int(row["layout_id"]) for row in csv.DictReader(file)])
    split = make_split(layout_ids, seed)
    (output_dir / "split.json").write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    hashes = {
        "candidates.csv": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "grid_layout.json": hashlib.sha256(layout_path.read_bytes()).hexdigest(),
    }
    execution_meta = {
        "source_files_sha256": hashes, "step_cost": step_cost,
        "normative_sha256": hashlib.sha256(Path(normative.__file__).read_bytes()).hexdigest(),
        "sr_sha256": hashlib.sha256((ROOT / "src/cognitivemap/legacy_agent/sr_controller.py").read_bytes()).hexdigest(),
    }
    if reuse_steps:
        if json.loads((output_dir / "execution.json").read_text(encoding="utf-8")) != execution_meta:
            raise ValueError("已保存期望步数的来源、执行代码或参数发生变化，请重新计算")
        steps, features = np.load(output_dir / "execution_steps.npy"), np.load(output_dir / "features.npy")
    else:
        steps, features = compute_steps(source_path, output_dir, layout_path, step_cost, workers)
        (output_dir / "execution.json").write_text(json.dumps(execution_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    cost, audit = audit_costs(steps, layout_ids, split, costs, step_cost, margin, train_per_class, eval_per_class)
    with (output_dir / "cost_audit.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    selection = {
        "cognitive_cost": cost, "cost_candidates": list(costs), "step_cost": step_cost,
        "minimum_margin": margin, "train_minimum_per_class": train_per_class,
        "validation_minimum_per_class": eval_per_class, "uses_test_for_selection": False,
        "selection_rule": "正成本中每类强优势任务训练>=门槛且验证>=门槛；最大化最弱训练类的独立布局数，再最大化最弱类强优势中位数，再取较小成本",
        "source_files_sha256": hashes,
        "split_sha256": hashlib.sha256((output_dir / "split.json").read_bytes()).hexdigest(),
    }
    (output_dir / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if cost is None:
        print("候选成本均不满足预设数据量门槛；成本审计已保存，尚未冻结成本或构造三类。", flush=True)
        return selection
    # 成本选择已落盘；此后才统计和写出测试侧的分类。
    values = step_cost * steps + cost * np.asarray([SCHEMA_UNITS[name] for name in SCHEMAS])
    best = np.isclose(values, values.min(axis=1, keepdims=True), rtol=0, atol=1e-10)
    margins = np.sort(values, axis=1)[:, 1] - values.min(axis=1)
    parts = {layout: part for part in ("train", "validation", "test") for layout in split[f"{part}_layout_ids"]}
    counts = {name: Counter() for name in (*KINDS, "ties")}
    layouts = {name: {part: set() for part in parts.values()} for name in counts}
    transitions = Counter()
    with ExitStack() as stack:
        source = stack.enter_context(source_path.open(encoding="utf-8", newline=""))
        reader = csv.DictReader(source)
        fields = [*reader.fieldnames, "class", "split", "best_schemas", "margin", "CA", "CB", "CP",
                  *[f"{kind}_{metric}" for kind in KINDS for metric in ("steps", "cost", "return")]]
        writers = {}
        for name in counts:
            file = stack.enter_context((output_dir / f"{name}.csv").open("w", encoding="utf-8", newline=""))
            writers[name] = csv.DictWriter(file, fieldnames=fields)
            writers[name].writeheader()
        for i, row in enumerate(reader):
            kind = KINDS[int(values[i].argmin())] if best[i].sum() == 1 else "ties"
            part = parts[int(row["layout_id"])]
            row.update({"class": kind, "split": part, "margin": float(margins[i]),
                        "best_schemas": "+".join(schema for schema, selected in zip(SCHEMAS, best[i]) if selected),
                        **dict(zip(("CA", "CB", "CP"), map(float, features[i])))})
            for j, name in enumerate(KINDS):
                row.update({f"{name}_steps": float(steps[i, j]), f"{name}_cost": float(values[i, j]),
                            f"{name}_return": float(100-values[i, j])})
            writers[kind].writerow(row)
            counts[kind][part] += 1
            layouts[kind][part].add(int(row["layout_id"]))
            transitions[row["structure_class"], kind] += 1
    shutil.copyfile(layout_path, output_dir / "grid_layout.json")
    summary = {
        **selection, "candidate_count": len(layout_ids), "completion_bonus": 100,
        "source_dir": str(source_dir.resolve()), "schemas": list(SCHEMAS), "cognitive_units": SCHEMA_UNITS,
        "classes": {kind: {"task_count": sum(counts[kind].values()),
                           "splits": {part: {"task_count": counts[kind][part], "layout_count": len(layouts[kind][part])}
                                      for part in ("train", "validation", "test")}}
                    for kind in counts},
        "structure_to_execution": {f"{source}->{target}": count for (source, target), count in sorted(transitions.items())},
        "classification_rule": "按固定SR实际执行总成本唯一argmin分类；全部旧类别允许改类；并列单独保存；不删除弱优势任务",
        "tie_rule": "np.isclose(rtol=0,atol=1e-10)",
        "execution_steps_sha256": hashlib.sha256((output_dir / "execution_steps.npy").read_bytes()).hexdigest(),
        "classifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    table = "\n".join(f"| {kind} | {sum(counts[kind].values())} | {counts[kind]['train']} | {counts[kind]['validation']} | {counts[kind]['test']} |" for kind in counts)
    (output_dir / "README.md").write_text(f"""# 固定成本的基础任务集

执行/交互成本 `{step_cost}`，认知单位成本 `{cost}`，Package/Batch/Free 分别有3/2/6个认知单元。
每个候选分别计算三模式当前真实执行期望步数，再按总成本唯一最小者重分类。
旧 `structure_class` 只作辅助字段；旧 mixed 与改类任务都保留。并列保存到 ties.csv。

| 类别 | 总任务 | 训练侧 | 验证侧 | 测试侧 |
|---|---:|---:|---:|---:|
{table}

`split.json` 在成本选择前固定占位布局80/10/10边界；`cost_audit.csv` 仅含训练与验证侧。
`selection.json` 在测试分类前写出冻结成本与选择规则。成本仅使用强优势任务数量、布局覆盖及收益优势选择，不使用训练结果。
基础数据保存全部唯一占优任务；`margin >= {margin}` 仅用于后续抽取训练、验证和主要测试任务。
`execution_steps.npy` 和 `features.npy` 行顺序与源 candidates.csv 完全一致，分别保存三模式期望步数和CA/CB/CP。
三模式步数包含六次交互；固定认知成本在整局仅扣一次。训练仍只获得实际执行的收益，不读取类别作为监督标签。
""", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_MAP / "candidate_tasks")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MAP / "base_tasks")
    parser.add_argument("--layout-path", type=Path, default=DEFAULT_MAP / "grid_layout.json")
    parser.add_argument("--costs", type=float, nargs="+", default=[0, 0.02, 0.04, 0.08, 0.16])
    parser.add_argument("--step-cost", type=float, default=0.1)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--train-per-class", type=int, default=1500)
    parser.add_argument("--eval-per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reuse-steps", action="store_true")
    args = parser.parse_args()
    summary = classify_tasks(args.source_dir, args.output_dir, args.layout_path, args.step_cost, args.costs,
                             args.seed, args.margin, args.train_per_class, args.eval_per_class, args.workers,
                             args.reuse_steps)
    print(f"冻结认知成本：{summary['cognitive_cost']}；输出：{args.output_dir}")


if __name__ == "__main__":
    main()

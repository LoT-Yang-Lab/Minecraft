"""由三个基础任务集构建等量、来源均衡的训练集和公共测试集。"""

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data/maps/rooms_center_001/base_tasks"


def _sample_rows(rows, count, rng):
    """先打乱布局及布局内任务，再轮流抽取各布局，避免格子变体支配样本。"""
    if count == 0:
        return []
    groups = defaultdict(list)
    for row in rows:
        groups[int(row["layout_id"])].append(row)
    ids = sorted(groups)
    rng.shuffle(ids)
    for key in ids:
        rng.shuffle(groups[key])
    order = [groups[key][i] for i in range(max(map(len, groups.values()))) for key in ids if i < len(groups[key])]
    return [order[i] for i in range(count)]


def build_datasets(source_dir, output_dir, total=6000, test_per_class=100, seed=0):
    """三个训练集总量相同，集内各来源等量；公共测试与训练按占位布局隔离。"""
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    kinds = ("free", "package", "batch")
    paths = {kind: source_dir / f"{kind}.csv" for kind in kinds}
    layout_ids = set()
    hashes = {}
    for kind, path in paths.items():
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8", newline="") as file:
            layout_ids.update(int(row["layout_id"]) for row in csv.DictReader(file))
    split_path = output_dir / "split.json"
    if split_path.exists():
        split = json.loads(split_path.read_text(encoding="utf-8"))
        train_ids, test_ids = set(split["train_layout_ids"]), set(split["test_layout_ids"])
    else:
        ids = np.random.default_rng(seed).permutation(sorted(layout_ids))
        cut = int(0.8 * len(ids))
        train_ids = set(map(int, ids[:cut]))
        test_ids = set(map(int, ids[cut:]))
        split = {
            "seed": seed,
            "train_fraction": 0.8,
            "train_layout_ids": sorted(train_ids),
            "test_layout_ids": sorted(test_ids),
        }
    train, test, available = {}, [], {}
    for i, (kind, path) in enumerate(paths.items()):
        with path.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            fields = reader.fieldnames
            rows = {"train": [], "test": []}
            for row in reader:
                part = "train" if int(row["layout_id"]) in train_ids else "test"
                rows[part].append(row)
        available[kind] = {
            part: {"task_count": len(data), "layout_count": len({row["layout_id"] for row in data})}
            for part, data in rows.items()
        }
        train[kind] = _sample_rows(rows["train"], total // 2, np.random.default_rng([seed, i, 1]))
        test.extend(_sample_rows(rows["test"], test_per_class, np.random.default_rng([seed, i, 2])))
    datasets = {
        "free_package": train["free"] + train["package"],
        "free_batch": train["free"] + train["batch"],
        "all": [row for kind in kinds for row in train[kind][:total // 3]],
        "common_test": test,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for i, (name, rows) in enumerate(datasets.items()):
        np.random.default_rng([seed, i, 3]).shuffle(rows)
        with (output_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        counts[name] = {
            "task_count": len(rows),
            "class_counts": dict(sorted(Counter(row["class"] for row in rows).items())),
            "layout_count": len({row["layout_id"] for row in rows}),
            "trial_count": len({row["trial_id"] for row in rows}),
        }
    summary = {
        "seed": seed,
        "split_seed": split["seed"],
        "total_per_dataset": total,
        "test_per_class": test_per_class,
        "layout_count": len(train_ids | test_ids),
        "available_layout_count": len(layout_ids),
        "train_layout_count": len(train_ids),
        "test_layout_count": len(test_ids),
        "source_dir": str(source_dir.resolve()),
        "source_files_sha256": hashes,
        "available": available,
        "datasets": counts,
        "split_rule": "优先沿用输出目录的split.json；首次按seed划分80%训练布局，20%测试布局；同一布局不跨侧",
        "sampling_rule": "各来源独立打乱占位布局及布局内任务，按布局轮转无放回抽样；共用来源复用同一序列前缀",
        "agent_library": "三个训练集均用于具有 Free、Package、Batch 全部能力的独立 Agent",
    }
    for name, data in (("split", split), ("summary", summary)):
        (output_dir / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    table = "\n".join(
        f"| {name} | {stats['class_counts'].get('free', 0)} | {stats['class_counts'].get('package', 0)} | "
        f"{stats['class_counts'].get('batch', 0)} | {stats['task_count']} |"
        for name, stats in counts.items()
    )
    text = f"""# 均衡训练任务集

三个训练集对应不同的训练经历，训练时 Agent 均可选择 Free、Package、Batch 三种模式。

| 数据集 | Free | Package | Batch | 合计 |
|---|---:|---:|---:|---:|
{table}

## 划分与抽样

- 抽样种子为 `{seed}`，布局划分种子为 `{split['seed']}`；划分包含 `{len(train_ids | test_ids)}` 个占位布局：训练侧 `{len(train_ids)}` 个、测试侧 `{len(test_ids)}` 个。当前来源仍有任务的布局为 `{len(layout_ids)}` 个。
- 重建时沿用同目录的 `split.json`，筛选不会使布局跨训练／测试边界。使用新的输出目录会重新生成划分。
- 同一个 `layout_id` 的配对和格子变体不会跨训练／测试边界。公共测试集用于三个模型的共同评估。
- 每个基础来源先独立打乱布局及布局内任务，再按布局轮转无放回抽样；最终每份 CSV 再单独混排。
- 两来源训练集中各取 `{total // 2}` 个；三来源训练集中各取 `{total // 3}` 个。共享来源复用同一抽样前缀，三来源的相关任务均为两来源训练集的子集。
- 各基础 CSV 保持原样。输出保留全部原始列，包括 `task_id`、`layout_id`、`trial_id` 和 `class`。

## 文件与复现

`free_package.csv`、`free_batch.csv`、`all.csv` 为训练集；`common_test.csv` 为独立公共测试集。
`split.json` 记录全局布局划分；`summary.json` 记录来源校验和、各侧可用数量和最终样本量。

在项目根目录运行：

```bash
/home/zzh/anaconda3/envs/CogMap/bin/python script/build_training_datasets.py
```

类别来自精确最优事件顺序的结构，只用于构建训练经历；训练时不把类别作为正确模式标签输入 Agent。
当前默认来源为 `execution_tasks/`：仅保留原结构类别对应模式在当前SR执行下期望净收益唯一最高的任务。
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")
    return summary



def _quota(proportions, count):
    """最大余数取整，使分箱配额合计严格等于样本数。"""
    expected = np.asarray(proportions) * count
    quota = np.floor(expected).astype(int)
    order = np.argsort(-(expected - quota), kind="stable")
    quota[order[:count - int(quota.sum())]] += 1
    return quota


def _eval_quota(proportions, requested, capacity):
    """使用冻结比例；容量不足时仅缩小本侧每类的共同样本数。"""
    for count in range(min(requested, int(capacity.sum())), -1, -1):
        quota = _quota(proportions, count)
        if np.all(quota <= capacity):
            return count, quota


def build_learning_datasets(source_dir, output_dir, total=3000, eval_per_class=100, seed=0,
                            margin=1.0, max_margin=1.5):
    """固定成本和布局划分，按共同收益优势分箱构造等量训练经历。"""
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    base = json.loads((source_dir / "summary.json").read_text(encoding="utf-8"))
    split = json.loads((source_dir / "split.json").read_text(encoding="utf-8"))
    kinds = ("free", "package", "batch")
    parts = {layout: part for part in ("train", "validation", "test") for layout in split[f"{part}_layout_ids"]}
    pools, available, hashes = {}, {}, {}
    for kind in kinds:
        path = source_dir / f"{kind}.csv"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        pools[kind] = {part: [] for part in ("train", "validation", "test")}
        with path.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            fields = reader.fieldnames
            for row in reader:
                value = float(row["margin"])
                if value >= margin - 1e-10 and value < max_margin - 1e-10:
                    pools[kind][parts[int(row["layout_id"])]].append(row)
        available[kind] = {
            part: {"task_count": len(rows), "layout_count": len({row["layout_id"] for row in rows})}
            for part, rows in pools[kind].items()
        }
    # 只用训练与验证容量选择分箱和比例；测试侧随后按冻结规则独立抽样。
    for width in (0.1, 0.25):
        bins = np.r_[np.arange(margin, max_margin - 1e-10, width), max_margin]
        bins = np.round(bins, 12)
        groups = {
            kind: {part: [[] for _ in range(len(bins) - 1)] for part in pools[kind]}
            for kind in kinds
        }
        for kind in kinds:
            for part, rows in pools[kind].items():
                for row in rows:
                    index = int(np.searchsorted(bins, float(row["margin"]) + 1e-10, side="right") - 1)
                    groups[kind][part][index].append(row)
        capacity = {
            part: np.min([[len(rows) for rows in groups[kind][part]] for kind in kinds], axis=0)
            for part in ("train", "validation")
        }
        units = min(total // 6, int((capacity["train"] // 3).sum()))
        quota_units = _quota((capacity["train"] // 3) / (capacity["train"] // 3).sum(), units)
        proportions = quota_units / units
        validation_count, validation_quota = _eval_quota(proportions, eval_per_class, capacity["validation"])
        if units == total // 6 and validation_count == eval_per_class:
            break
    actual_total = 6 * units
    train = {}
    for i, kind in enumerate(kinds):
        rng = np.random.default_rng([seed, i, 1])
        prefix, suffix = [], []
        for rows, quota in zip(groups[kind]["train"], quota_units):
            selected = _sample_rows(rows, int(3 * quota), rng)
            prefix.extend(selected[:2 * quota])
            suffix.extend(selected[2 * quota:])
        rng.shuffle(prefix)
        rng.shuffle(suffix)
        train[kind] = prefix + suffix
    datasets = {
        "free_package": train["free"] + train["package"],
        "free_batch": train["free"] + train["batch"],
        "all": [row for kind in kinds for row in train[kind][:actual_total // 3]],
    }
    test_capacity = np.min([[len(rows) for rows in groups[kind]["test"]] for kind in kinds], axis=0)
    test_count, test_quota = _eval_quota(proportions, eval_per_class, test_capacity)
    eval_counts = {"validation": validation_count, "test": test_count}
    eval_quotas = {"validation": validation_quota, "test": test_quota}
    for j, part in enumerate(("validation", "test"), 2):
        datasets[part] = [
            row for i, kind in enumerate(kinds)
            for bin_id, (rows, quota) in enumerate(zip(groups[kind][part], eval_quotas[part]))
            for row in _sample_rows(rows, int(quota), np.random.default_rng([seed, i, j, bin_id]))
        ]
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_dir / "split.json", output_dir / "split.json")
    shutil.copyfile(source_dir / "grid_layout.json", output_dir / "grid_layout.json")
    counts, output_hashes = {}, {}
    for i, (name, rows) in enumerate(datasets.items()):
        np.random.default_rng([seed, i, 4]).shuffle(rows)
        path = output_dir / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        output_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        counts[name] = {
            "task_count": len(rows), "class_counts": dict(sorted(Counter(row["class"] for row in rows).items())),
            "layout_count": len({row["layout_id"] for row in rows}),
            "trial_count": len({row["trial_id"] for row in rows}),
        }
    summary = {
        "seed": seed, "split_seed": split["seed"], "requested_total_per_dataset": total,
        "total_per_dataset": actual_total, "requested_eval_per_class": eval_per_class,
        "eval_per_class": eval_counts, "margin": margin, "max_margin": max_margin,
        "cognitive_cost": base["cognitive_cost"], "step_cost": base["step_cost"],
        "completion_bonus": base["completion_bonus"], "source_dir": str(source_dir.resolve()),
        "layout_path": str((source_dir / "grid_layout.json").resolve()),
        "source_files_sha256": hashes, "output_files_sha256": output_hashes,
        "source_summary_sha256": hashlib.sha256((source_dir / "summary.json").read_bytes()).hexdigest(),
        "split_sha256": hashlib.sha256((source_dir / "split.json").read_bytes()).hexdigest(),
        "layout_sha256": hashlib.sha256((source_dir / "grid_layout.json").read_bytes()).hexdigest(),
        "datasets": counts, "available": available,
        "train_layout_count": len(split["train_layout_ids"]),
        "validation_layout_count": len(split["validation_layout_ids"]),
        "test_layout_count": len(split["test_layout_ids"]),
        "sampling_rule": "固定优势区间内，三类使用相同分箱配额，箱内按布局轮转无放回抽样；All先构造匹配比例的前缀，再附加专门组样本",
        "composition_rule": "free_package和free_batch两类各半；all三类各1/3；All各类是专门经历对应类别子集",
        "size_rule": "不足时三份训练集统一缩至6的倍数；验证和测试按冻结分箱比例分别等量缩小；不补采、不重复",
        "class_use": "类别与精确期望只用于构建和评估，Agent学习仍只使用实际执行收益",
    }
    stats = {}
    for name, rows in datasets.items():
        stats[name] = {}
        for kind in kinds:
            values = np.array([float(row["margin"]) for row in rows if row["class"] == kind])
            if len(values):
                indices = np.searchsorted(bins, values + 1e-10, side="right") - 1
                stats[name][kind] = {
                    "count": len(values), "mean": float(values.mean()), "median": float(np.median(values)),
                    "q1": float(np.quantile(values, 0.25)), "q3": float(np.quantile(values, 0.75)),
                    "min": float(values.min()), "max": float(values.max()),
                    "bin_counts": np.bincount(indices, minlength=len(bins)-1).tolist(),
                }
    requested_units = _quota(proportions, total // 6)
    requested_eval = _quota(proportions, eval_per_class).tolist()
    summary["margin_matching"] = {
        "min": margin, "max": max_margin, "bins": bins.tolist(),
        "reference": "train_and_validation", "target_proportions": proportions.tolist(),
        "quota_units": quota_units.tolist(),
        "requested_quotas": {"train_per_class": (3 * requested_units).tolist(),
                             "all_per_class": (2 * requested_units).tolist(),
                             "validation_per_class": requested_eval, "test_per_class": requested_eval},
        "actual_quotas": {"train_per_class": (3 * quota_units).tolist(),
                          "all_per_class": (2 * quota_units).tolist(),
                          "validation_per_class": validation_quota.tolist(), "test_per_class": test_quota.tolist()},
        "stats": stats,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    table = "\n".join(
        f"| {name} | {stats['class_counts'].get('free',0)} | {stats['class_counts'].get('package',0)} | "
        f"{stats['class_counts'].get('batch',0)} | {stats['task_count']} |"
        for name, stats in counts.items()
    )
    (output_dir / "README.md").write_text(f"""# 三种训练经历与公共验证、测试任务

冻结执行成本 `{base['step_cost']}`、认知单位成本 `{base['cognitive_cost']}`，成功奖金 `{base['completion_bonus']}`。
任务按当前固定执行器的真实期望总成本分类，仅抽取优势 `{margin} <= margin < {max_margin}` 的任务。

| 数据集 | Free | Package | Batch | 合计 |
|---|---:|---:|---:|---:|
{table}

三组Agent均有全部三种模式。两种经历组（all）三类严格等量，各类来自专门组相同来源的前缀。
布局划分原样读取基础数据的 split.json，不根据分类或训练表现重新划分。
同一个占位布局的配对及格子变体始终位于同一侧。validation.csv用于开发期观察，test.csv仅用于方案冻结后统一评估。
三类使用同一组优势分箱 `{bins.tolist()}`，分箱配额只根据训练与验证侧确定，之后冻结应用于测试侧。
专门组每类分箱配额为 `{(3 * quota_units).tolist()}`，All每类为 `{(2 * quota_units).tolist()}`；All的匹配前缀先构造，再附加专门组余下样本。
每个箱内按布局轮转无放回抽样，先打乱布局和布局内任务，最后混排各训练CSV。
相同分箱数量保证优势分布接近，箱内具体数值不要求完全相同。测试侧不足时按冻结比例独立缩小，不修改训练抽样规则。
若数量不足，统一缩小而不重复样本；实际数量与所有源/输出指纹保存在summary.json。
""", encoding="utf-8")
    return summary


def _regret_coordinates(row, kinds):
    """由完整收益表得到最近／最远对手及收益损失，边界容差与分类器一致。"""
    winner = row["class"]
    returns = {kind: float(row[f"{kind}_return"]) for kind in kinds}
    opponents = sorted((kind for kind in kinds if kind != winner),
                       key=lambda kind: (-returns[kind], kind))
    gaps = [returns[winner] - returns[kind] for kind in opponents]
    return opponents[0], gaps[0], gaps[1]


def _regret_dataset_stats(rows, kinds):
    """记录各真实赢家到全部所选模式的损失矩阵，以及占位布局覆盖。"""
    result = {
        "task_count": len(rows),
        "class_counts": dict(sorted(Counter(row["class"] for row in rows).items())),
        "layout_count": len({row["layout_id"] for row in rows}),
        "trial_count": len({row["trial_id"] for row in rows}),
        "class_layout_counts": {}, "mean_return_matrix": {}, "mean_regret_matrix": {},
    }
    for winner in kinds:
        selected = [row for row in rows if row["class"] == winner]
        if not selected:
            continue
        values = np.array([[float(row[f"{kind}_return"]) for kind in kinds] for row in selected])
        regrets = values[:, kinds.index(winner), None] - values
        result["class_layout_counts"][winner] = len({row["layout_id"] for row in selected})
        result["mean_return_matrix"][winner] = dict(zip(kinds, values.mean(axis=0).tolist()))
        result["mean_regret_matrix"][winner] = dict(zip(kinds, regrets.mean(axis=0).tolist()))
    result["mean_regret_by_mode"] = {
        kind: float(np.mean([result["mean_regret_matrix"][winner][kind]
                             for winner in result["mean_regret_matrix"]]))
        for kind in kinds
    }
    return result


def build_regret_datasets(source_dir, output_dir, reference_dir, total=3000, seed=0):
    """用训练侧完整收益差匹配六向错误代价，公共验证／测试保持逐字节相同。"""
    source_dir, output_dir, reference_dir = map(Path, (source_dir, output_dir, reference_dir))
    if total <= 0 or total % 12:
        raise ValueError("六向对称及3:2嵌套要求total为正的12倍数")
    if output_dir.resolve() in (source_dir.resolve(), reference_dir.resolve()):
        raise ValueError("regret输出必须使用独立目录，不能覆盖来源或公共评估目录")
    for name in ("split.json", "grid_layout.json"):
        if (source_dir / name).read_bytes() != (reference_dir / name).read_bytes():
            raise ValueError(f"基础来源与公共评估的{name}不一致")
    kinds = ("free", "package", "batch")
    base = json.loads((source_dir / "summary.json").read_text(encoding="utf-8"))
    split = json.loads((reference_dir / "split.json").read_text(encoding="utf-8"))
    train_ids = set(split["train_layout_ids"])
    groups, available, hashes = defaultdict(lambda: defaultdict(list)), {}, {}
    for kind in kinds:
        path = source_dir / f"{kind}.csv"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        count, layouts = 0, set()
        with path.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            fields = reader.fieldnames
            for row in reader:
                if int(row["layout_id"]) not in train_ids:
                    continue
                runner, margin, worst_gap = _regret_coordinates(row, kinds)
                if margin < 0.2 - 1e-10:
                    continue
                key = (int(np.floor((margin - 0.2 + 1e-10) / 0.1)),
                       int(np.floor((worst_gap + 1e-10) / 0.25)))
                groups[key][kind, runner].append(row)
                count += 1
                layouts.add(row["layout_id"])
        available[kind] = {"task_count": count, "layout_count": len(layouts)}
    keys = sorted(groups)
    cells = [(winner, runner) for winner in kinds for runner in kinds if winner != runner]
    capacity = np.array([min(len(groups[key][cell]) for cell in cells) for key in keys])
    capacity_units = capacity // 3
    units = min(total // 12, int(capacity_units.sum()))
    if not units:
        raise ValueError("训练侧没有可满足六向对称及3:2嵌套的共同收益差箱")
    quota = _quota(capacity_units / capacity_units.sum(), units)
    actual_total = 12 * units
    train = {}
    for index, kind in enumerate(kinds):
        rng = np.random.default_rng([seed, index, 1])
        prefix, suffix = [], []
        for key, amount in zip(keys, quota):
            if not amount:
                continue
            for runner in kinds:
                if runner == kind:
                    continue
                rows = _sample_rows(groups[key][kind, runner], int(3 * amount), rng)
                prefix.extend(rows[:2 * amount])
                suffix.extend(rows[2 * amount:])
        rng.shuffle(prefix)
        rng.shuffle(suffix)
        train[kind] = prefix + suffix
    datasets = {
        "free_package": train["free"] + train["package"],
        "free_batch": train["free"] + train["batch"],
        "all": [row for kind in kinds for row in train[kind][:actual_total // 3]],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    output_hashes = {}
    for index, (name, rows) in enumerate(datasets.items()):
        np.random.default_rng([seed, index, 4]).shuffle(rows)
        path = output_dir / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        output_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    reference_hashes = {}
    # 配额及训练样本在读取公共评估输入前已冻结；只复制它们，不重挑任务。
    for name in ("validation.csv", "test.csv", "split.json", "grid_layout.json"):
        source = reference_dir / name
        shutil.copyfile(source, output_dir / name)
        reference_hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
        output_hashes[name] = hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
        if name.endswith(".csv"):
            with source.open(encoding="utf-8", newline="") as file:
                datasets[source.stem] = list(csv.DictReader(file))
    counts = {name: _regret_dataset_stats(rows, kinds) for name, rows in datasets.items()}
    summary = {
        "sampling": "regret", "seed": seed, "split_seed": split["seed"],
        "requested_total_per_dataset": total, "total_per_dataset": actual_total,
        "minimum_margin": 0.2, "cognitive_cost": base["cognitive_cost"],
        "step_cost": base["step_cost"], "completion_bonus": base["completion_bonus"],
        "source_dir": str(source_dir.resolve()), "reference_dir": str(reference_dir.resolve()),
        "source_files_sha256": hashes, "output_files_sha256": output_hashes,
        "reference_files_sha256": reference_hashes,
        "source_summary_sha256": hashlib.sha256((source_dir / "summary.json").read_bytes()).hexdigest(),
        "split_sha256": reference_hashes["split.json"],
        "layout_sha256": reference_hashes["grid_layout.json"],
        "available_train": available, "datasets": counts,
        "regret_matching": {
            "reference": "train_only", "margin_origin": 0.2, "margin_bin_width": 0.1,
            "worst_gap_origin": 0.0, "worst_gap_bin_width": 0.25,
            "capacity_total_per_dataset": int(12 * capacity_units.sum()),
            "bins": [{"margin_bin": key[0], "worst_gap_bin": key[1],
                      "capacity_per_cell": int(cap), "quota_units": int(amount),
                      "specialist_per_cell": int(3 * amount), "all_per_cell": int(2 * amount)}
                     for key, cap, amount in zip(keys, capacity, quota) if cap],
        },
        "sampling_rule": "仅训练侧margin>=0.2；最近收益差0.1、最远收益差0.25分箱；每箱三类赢家×两种第二名六格使用相同配额；箱内按布局轮转无放回抽样",
        "composition_rule": "每格专门组3q、All前缀2q；All各类是对应专门组的子集；free在两个专门组完全相同",
        "size_rule": "容量不足时统一缩至12的倍数，不重复、不补采；公共验证与测试保持参考目录原始文件",
        "layout_rule": "严格共同收益箱会舍去无共同支持的布局；报告实际覆盖，不保证最大布局数",
        "class_use": "完整收益和赢家类别只用于离线采样与审计，Agent学习使用实际执行反馈",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    table = "\n".join(
        f"| {name} | {stats['task_count']} | {stats['class_counts']} | {stats['layout_count']} |"
        for name, stats in counts.items()
    )
    (output_dir / "README.md").write_text(f"""# 完整收益差对称训练任务集

固定动作成本 `{base['step_cost']}`、认知单位成本 `{base['cognitive_cost']}`、完成奖金 `{base['completion_bonus']}`。
仅训练侧选择 `margin >= 0.2`，最近收益差按0.1、最远收益差按0.25分箱。
每箱三类赢家与两种第二名身份共六格使用共同配额；专门组每格3q，All每格2q。
箱内按占位布局轮转无放回抽样，All保留为专门组对应类别的子集。
请求每组 `{total}` 条，实际 `{actual_total}` 条；共同容量最多支持每组 `{12 * int(capacity_units.sum())}` 条。

| 数据集 | 任务数 | 类别数量 | 占位布局数 |
|---|---:|---|---:|
{table}

严格共同收益箱会限制布局覆盖；本采样不保证最大布局数。
公共validation.csv、test.csv、split.json与grid_layout.json逐字节复制自 `{reference_dir.resolve()}`。
训练配额只由训练候选决定；不使用验证、测试结果挑选采样规则。
summary.json记录完整平均收益／损失矩阵、各类占位布局覆盖及来源和公共评估输入SHA256。
类别和精确收益只用于离线构造与审计，不能作为Agent训练时的正确模式标签或反事实反馈。
""", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--total", type=int, default=3000, help="每份训练集任务数，取6的倍数")
    parser.add_argument("--eval-per-class", type=int, default=100)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--max-margin", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sampling", choices=("margin", "regret"), default="margin")
    parser.add_argument("--reference-dir", type=Path, help="regret模式复用的公共验证、测试目录")
    args = parser.parse_args()
    default_name = "learning_datasets_balanced" if args.sampling == "regret" else "learning_datasets"
    output_dir = args.output_dir or args.source_dir.parent / default_name
    if args.sampling == "regret":
        reference_dir = args.reference_dir or args.source_dir.parent / "learning_datasets"
        summary = build_regret_datasets(args.source_dir, output_dir, reference_dir, args.total, args.seed)
    else:
        summary = build_learning_datasets(args.source_dir, output_dir, args.total, args.eval_per_class,
                                          args.seed, args.margin, args.max_margin)
    print(f"冻结成本：动作 {summary['step_cost']}，认知 {summary['cognitive_cost']}")
    for name, stats in summary["datasets"].items():
        print(f"{name}: {stats['task_count']} 个任务，{stats['class_counts']}")
    print(f"保存到 {output_dir}")


if __name__ == "__main__":
    main()

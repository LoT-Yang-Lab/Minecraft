"""生成真实格子任务，保留全局最优与固定 SR 贪心执行类别一致的任务。"""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import hashlib
from itertools import combinations, permutations
import json
from multiprocessing import Pool
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np

from cognitivemap.legacy_agent import SRController, build_navigation_steps
from cognitivemap.legacy_agent.task_filter import classify_execution
from cognitivemap.task.grid import build_grid, build_grid_distances
from cognitivemap.task.optimal import (
    CLASSES, EVENTS, EVENT_SEQUENCES, SEQUENCE_TYPES, classify_cost_interval,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LAYOUT = ROOT / "data/maps/rooms_center_001/grid_layout.json"


def _init_generation(context):
    global _generation
    _generation = context


def _generate_trial(trial):
    """计算一个房间布局的格子候选；主进程统一按布局顺序写文件。"""
    distances, start, room_cells, sr, navigation_steps, seed, count, step_cost, cost_range, cognitive_cost = _generation
    rng = np.random.default_rng([seed, trial["trial_id"]])
    codes = rng.choice(9**len(EVENTS), size=count, replace=False)
    env = SimpleNamespace(start_pos=start, targets={}, completion_bonus=100, step_cost=step_cost)
    rows = []
    for variant, code in enumerate(codes, 1):
        code = int(code)
        targets = {event: room_cells[trial[event]][code // 9**i % 9]
                   for i, event in enumerate(EVENTS)}
        result = classify_cost_interval(distances, start, targets, step_cost, cost_range)
        if result["accepted"]:
            env.targets = targets
            execution = classify_execution(env, sr, navigation_steps, result["robust_class"], cognitive_cost)
            best = execution["greedy_best_mode"]
            if best in CLASSES:
                minimum = result["min_moves"] if best == "free" else result[f"min_{best}"]
                execution["planning_gap"] = execution[f"greedy_steps_{best}"] - (minimum + 6)
            result.update(execution)
        rows.append((variant, targets, result))
    return trial, rows


def enumerate_trials():
    """枚举全部占位和配对，不计算或筛选房间中心类别。"""
    layout_id = 0
    rooms = tuple(range(1, 10))
    for a_rooms in combinations(rooms, 3):
        remaining = tuple(room for room in rooms if room not in a_rooms)
        for b_rooms in combinations(remaining, 3):
            layout_id += 1
            for pairing_id, delivery in enumerate(permutations(b_rooms), 1):
                yield {
                    "layout_id": layout_id,
                    "pairing_id": pairing_id,
                    "trial_id": (layout_id - 1) * 6 + pairing_id,
                    **dict(zip(EVENTS, (f"L{room}" for room in (*a_rooms, *delivery)))),
                }


def generate_tasks(layout_path=DEFAULT_LAYOUT, output_dir=None, candidates_per_layout=20,
                   seed=42, step_cost=0.5, cost_range=(0.0, 0.1), split_seed=0,
                   cognitive_cost=0.10, workers=1):
    """先检查全局类别在区间内稳定，再比较单点成本下三模式实际执行。"""
    layout_path = Path(layout_path)
    output_dir = Path(output_dir) if output_dir is not None else layout_path.parent / "grid_tasks"
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    grid = build_grid(layout)
    cells, distances = build_grid_distances(grid)
    indices = {tuple(pos): i for i, pos in enumerate(cells)}
    room_cells = {
        f"L{room}": [indices[tuple(pos)] for pos in np.argwhere(grid == room)]
        for room in range(1, 10)
    }
    player = layout["rooms"][layout["player_room"]]
    start = indices[tuple(player)]
    sr = SRController(action_cost=step_cost)
    sr.reset(tuple(tuple(np.flatnonzero(row == 1)) for row in distances))
    navigation_steps = build_navigation_steps(sr)
    env = SimpleNamespace(start_pos=start, targets={}, completion_bonus=100, step_cost=step_cost)
    ids = np.random.default_rng(split_seed).permutation(np.arange(1, 1681))
    split = {
        "seed": split_seed,
        "train_layout_ids": sorted(map(int, ids[:1344])),
        "validation_layout_ids": sorted(map(int, ids[1344:1512])),
        "test_layout_ids": sorted(map(int, ids[1512:])),
        "rule": "先按全部1680个占位布局固定80/10/10划分；配对和格子变体不跨集合",
    }
    parts = {layout_id: part for part in ("train", "validation", "test")
             for layout_id in split[f"{part}_layout_ids"]}
    fields = [
        "task_id", "layout_id", "pairing_id", "trial_id", "variant", "split",
        "class", "robust_class", "structure_class", "accepted", "exclusion_reason",
        "player_row", "player_col",
        *[field for event in EVENTS for field in (event, f"{event}_row", f"{event}_col")],
        "min_moves", "total_steps", "min_package", "min_batch", "min_free", "optimal_count", "optimal_types",
        "optimal_sequence_ids", "interval_lower_class", "interval_upper_class", "interval_min_margin",
        *[f"{endpoint}_cost_{name}" for endpoint in ("lower", "upper") for name in CLASSES],
        "greedy_best_mode", "greedy_sequence_ids", "greedy_sequence_count", "greedy_types",
        "greedy_margin", "planning_gap",
        *[f"greedy_{metric}_{name}" for metric in ("steps", "reward") for name in CLASSES],
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "mixed.csv").unlink(missing_ok=True)
    shutil.copyfile(layout_path, output_dir / "grid_layout.json")
    (output_dir / "split.json").write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    counts, structure_counts, reasons = Counter(), Counter(), Counter()
    robust_counts = Counter()
    execution_counts = {kind: Counter() for kind in CLASSES}
    split_counts = {part: Counter() for part in ("train", "validation", "test")}
    layout_ids, trial_count, task_count, sequence_count = set(), 0, 0, 0
    with ExitStack() as stack:
        context = (distances, start, room_cells, sr, navigation_steps, seed, candidates_per_layout,
                   step_cost, cost_range, cognitive_cost)
        if workers == 1:
            _init_generation(context)
            generated = map(_generate_trial, enumerate_trials())
        else:
            pool = stack.enter_context(Pool(workers, initializer=_init_generation, initargs=(context,)))
            generated = pool.imap(_generate_trial, enumerate_trials(), chunksize=1)
        writers = {}
        for name in ("candidates", *CLASSES, "excluded"):
            file = stack.enter_context((output_dir / f"{name}.csv").open("w", encoding="utf-8", newline=""))
            writers[name] = csv.DictWriter(file, fieldnames=fields)
            writers[name].writeheader()
        file = stack.enter_context((output_dir / "optimal_sequences.csv").open("w", encoding="utf-8", newline=""))
        sequence_writer = csv.DictWriter(file, fieldnames=["task_id", "sequence_id"])
        sequence_writer.writeheader()
        for trial, generated_rows in generated:
            trial_count += 1
            layout_ids.add(trial["layout_id"])
            for variant, targets, result in generated_rows:
                kind = result["robust_class"]
                robust_counts[kind] += 1
                if kind in CLASSES:
                    execution_counts[kind][result["exclusion_reason"] or "accepted"] += 1
                task_id = (trial["trial_id"] - 1) * candidates_per_layout + variant
                row = {
                    "task_id": task_id, **trial, "variant": variant, "split": parts[trial["layout_id"]],
                    "player_row": player[0], "player_col": player[1], **result,
                }
                for event in EVENTS:
                    r, c = cells[targets[event]]
                    row.update({f"{event}_row": int(r), f"{event}_col": int(c)})
                for name, value in row.items():
                    if isinstance(value, tuple):
                        row[name] = "+".join(map(str, value))
                writers["candidates"].writerow(row)
                writers[result["class"]].writerow(row)
                sequence_writer.writerows({"task_id": task_id, "sequence_id": i}
                                          for i in result["optimal_sequence_ids"])
                sequence_count += len(result["optimal_sequence_ids"])
                task_count += 1
                counts[result["class"]] += 1
                structure_counts[result["structure_class"]] += 1
                if not result["accepted"]:
                    reasons[result["exclusion_reason"]] += 1
                split_counts[row["split"]][result["class"]] += 1
            if trial_count % 500 == 0:
                print(f"已生成 {task_count}/{10080 * candidates_per_layout} 个候选，"
                      f"通过 {sum(counts[name] for name in CLASSES)} 个", flush=True)
    with (output_dir / "sequences.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["sequence_id", "event_order", "type"])
        writer.writeheader()
        writer.writerows({"sequence_id": i, "event_order": " ".join(events), "type": kind}
                         for i, (events, kind) in enumerate(zip(EVENT_SEQUENCES, SEQUENCE_TYPES), 1))
    kinds = (*CLASSES, "excluded")
    summary = {
        "seed": seed, "split_seed": split_seed, "candidates_per_layout": candidates_per_layout,
        "workers": workers,
        "occupancy_layout_count": len(layout_ids), "concrete_layout_count": trial_count,
        "candidate_count": task_count, "class_counts": {name: counts[name] for name in kinds},
        "structure_counts": {name: structure_counts[name] for name in (*CLASSES, "mixed")},
        "robust_class_counts": {name: robust_counts[name] for name in kinds},
        "execution_counts": {kind: dict(counts) for kind, counts in execution_counts.items()},
        "accepted_count": sum(counts[name] for name in CLASSES),
        "excluded_count": counts["excluded"], "exclusion_reasons": dict(sorted(reasons.items())),
        "optimal_sequence_records": sequence_count,
        "split_class_counts": {part: {name: count[name] for name in kinds}
                               for part, count in split_counts.items()},
        "step_cost": step_cost, "cost_range": list(cost_range), "cognitive_cost": cognitive_cost,
        "completion_bonus": env.completion_bonus,
        "gamma_sr": sr.gamma, "navigation_goal_reward": sr.goal_reward,
        "tie_rtol": 0, "tie_atol": 1e-10,
        "cognitive_units": {"package": 3, "batch": 2, "free": 6},
        "sequence_type_counts": dict(Counter(SEQUENCE_TYPES)),
        "layout_path": str(layout_path.resolve()),
        "layout_sha256": hashlib.sha256(layout_path.read_bytes()).hexdigest(),
        "generator": "script/generate_grid_tasks.py",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "classifier_sha256": hashlib.sha256((ROOT / "src/cognitivemap/task/optimal.py").read_bytes()).hexdigest(),
        "execution_code_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ("src/cognitivemap/legacy_agent/task_filter.py", "src/cognitivemap/legacy_agent/normative.py",
                         "src/cognitivemap/legacy_agent/sr_controller.py", "src/cognitivemap/legacy_agent/schemas.py")
        },
        "sampling_rule": "完整枚举外围九房间的A/B/空占位与配对，每个具体布局无放回采样六目标的9^6种格子组合；无房间中心类别筛选",
        "player_rule": "player固定L10中心；六目标各占外围一个不同房间，房内位置随机",
        "structure_rule": "structure_class按真实格子90条合法顺序的全部物理最短路线类型确定；跨结构并列记mixed",
        "cost_rule": "对互斥结构Package6/Batch36/Free48分别求最短步数；总成本=step_cost×(移动+6次交互)+认知单位cost×认知单元数",
        "class_rule": "全局最优结构在cost_range内稳定；固定三模式SR执行在cognitive_cost下有唯一最高期望收益模式且与全局类别一致；该最佳模式的全部目标并列分支事件顺序同属此类",
        "robust_rule": "同一结构在cost_range两端点均严格胜出；同类最优并列允许，跨类最优并列排除",
        "execution_rule": "SR单目标价值选目标、argmax导航；目标与动作并列均匀；计移动和六次交互；认知成本按模式3/2/6单元扣一次；比较精确期望收益，不要求每条随机执行都胜过其他模式或达到全局最少步数",
        "free_rule": "这里Free为其余48条互斥路线结构，不是可执行全部90条顺序的正式Free模式",
        "id_rule": "task_id=(trial_id-1)×candidates_per_layout+variant；仅在同一候选采样版本内唯一",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    table = "\n".join(f"| {name} | {structure_counts[name]} | {robust_counts[name]} | {counts[name]} |"
                      for name in CLASSES)
    readme = f"""# 全局最优与 SR 贪心执行一致的三类真实格子任务

运行 `python script/generate_grid_tasks.py`，无需房间中心分类文件。
枚举外围九房间的1680个A/B/空占位布局，每个有6种取送配对，共10080个具体布局。
每个具体布局随机无放回生成{candidates_per_layout}个具体格子任务，种子{seed}，本次共{task_count}个。
player固定L10中心；每个外围房间最多一个A或B，目标随机位于所属3×3房间的任一格。

## 三类规则与成本

全部90条合法事件顺序均要求每个Ai先于对应Bi，分为互斥三类：

- Package：完整顺序由三个相邻的`Ai Bi`块组成；包裹次序任意，共6条。
- Batch：前三项都是A，后三项都是B；A、B内部顺序任意，共36条。
- Free：其余48条合法顺序，不符合上述两种完整结构。

对每类C，先用真实格子BFS距离求该类全部顺序的最少移动数，再加6次交互得到T_C。
成本为`J_C(c) = {step_cost} × T_C + N_C × c`，Package/Batch/Free的N_C分别为3/2/6。
认知单位cost遍历闭区间`[{cost_range[0]}, {cost_range[1]}]`。
只有同一类在整个区间内均严格优于另外两类，任务才归入该类。
成本差对c为一次函数，因此精确比较两个端点就能保证整个区间；允许同类多条顺序并列，排除跨类并列。
这里Free指互斥的48条路线结构，不能混成正式Agent中允许全部90条顺序的Free模式。
以上为第一阶段全局判定，保存在robust_class。

## SR 执行一致性

全局判定通过后，固定Package-all、Batch、Free分别按当前SR选目标并导航。
对全部目标/动作并列选择求精确期望，收益为`100 - {step_cost} × 期望动作步数 - {cognitive_cost} × 模式认知单元数`。
唯一最高收益模式必须与robust_class相同，且该模式所有可能的完整事件顺序都属于该类。
Free执行模式允许全部90条合法顺序，因此即使Free收益最高，也必须检查其事件结构确实属于其余48条。
收益并列、最佳模式错配、最佳模式出现异类事件分支均排除，不转投其他类别。
全局稳定性覆盖认知费区间；贪心收益一致性仅针对固定认知费{cognitive_cost}。修改该单点成本需重新筛选。
贪心与最优规划可采用不同顺序和路线，不额外要求同样的最少步数；全部计算不使用学习参数。

| 类别 | 物理纯类数 | 区间稳定最优数 | 同时通过SR执行检查 |
|---|---:|---:|---:|
{table}

物理跨类并列数为{structure_counts['mixed']}；双重筛选共保留{summary['accepted_count']}个、排除{summary['excluded_count']}个。
排除原因数量：`{dict(sorted(reasons.items()))}`。

## 标签与文件

- `structure_class`：未加认知成本的全部物理最短顺序类型，跨类并列为mixed。
- `robust_class`：全局区间稳定类别；只因贪心不一致被排除时仍保留原类别。
- `class`、`accepted`：最终类别与是否通过；`exclusion_reason`记录全局端点并列、类别切换或贪心检查失败。
- `candidates.csv`：全部候选，保留物理最优信息、区间端点各类成本与区间最小领先差。
- `package.csv`、`batch.csv`、`free.csv`：仅通过定义的三类基础任务；`excluded.csv`保留全部未通过任务。
- `optimal_sequences.csv`：全部候选的物理最短顺序引用；`sequences.csv`定义90条顺序及结构。
- `grid_layout.json`：固定地图快照；`split.json`：独立种子{split_seed}固定80/10/10占位布局边界。
- `summary.json`：物理类别、区间类别、排除原因、各划分容量、参数及输入/代码指纹。

`min_package/min_batch/min_free`为三种互斥结构的最少移动数，不含6次交互。
`lower_cost_*`与`upper_cost_*`含交互与相应端点认知成本。
`interval_min_margin`为区间下端点胜出结构相对其他结构的全区间最小领先；通过任务严格大于0。
`greedy_steps_*`、`greedy_reward_*`为三模式实际期望动作步数与净收益。
`greedy_best_mode`与`greedy_margin`为最佳模式和领先第二名的收益差；跨模式并列记mixed。
`greedy_sequence_ids`和`greedy_types`覆盖唯一最佳模式的全部可能事件顺序及其结构，引用sequences.csv。
`planning_gap`为最佳模式的SR期望步数减该模式内精确规划最少步数（Free模式允许全部90条）。
未通过全局判定的任务不运行SR检查，贪心字段为空；这些空值不代表零收益或零步数。
CSV中A1等字段记录所属房间，`*_row/*_col`记录从零开始的真实格子坐标。
同一占位布局的全部配对和格子变体始终属于同一数据划分；三类均衡抽样由下游步骤进行。
旧版按物理mixed拆分的`mixed.csv`已移除。本步骤不执行Agent训练。
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-path", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--candidates-per-layout", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--step-cost", type=float, default=0.5)
    parser.add_argument("--cost-range", type=float, nargs=2, default=(0.0, 0.1), metavar=("LOWER", "UPPER"))
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--cognitive-cost", type=float, default=0.10)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    summary = generate_tasks(args.layout_path, args.output_dir, args.candidates_per_layout,
                             args.seed, args.step_cost, args.cost_range, args.split_seed, args.cognitive_cost,
                             args.workers)
    print(f"已从{summary['concrete_layout_count']}个完整具体布局生成{summary['candidate_count']}个真实格子任务")
    print(f"物理结构：{summary['structure_counts']}")
    print(f"认知cost范围{summary['cost_range']}内稳定最优：{summary['robust_class_counts']}")
    print(f"同时通过SR贪心执行（认知cost={summary['cognitive_cost']}）：{summary['class_counts']}")
    print(f"结果目录：{args.output_dir or args.layout_path.parent / 'grid_tasks'}")


if __name__ == "__main__":
    main()

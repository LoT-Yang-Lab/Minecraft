"""合并实验一第二、三步结果，分别保存符合理论、行为和收益条件的 Package、Batch 候选题。"""

import argparse
import csv
import hashlib
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from script.exp1_task_selection.experiment_map import MAP_PATH
from script.exp1_task_selection.step2_classify_shortest_patterns import DEFAULT_OUTPUT as THEORY_TABLE
from script.exp1_task_selection.step3_execute_agents import CONDITIONS, DEFAULT_OUTPUT as EXECUTION_TABLE


def select_candidates(directory: Path):
    """以 level1 匹配每题的三次执行，保留原布局标签、理论结果及用于复核的实际序列和收益。"""
    executions = defaultdict(dict)
    map_hash = hashlib.sha256(MAP_PATH.read_bytes()).hexdigest()
    with (directory / EXECUTION_TABLE.name).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            task, condition = row["level1"], row["condition"]
            if row["map_sha256"] != map_hash:
                raise ValueError(f"任务 {task} 使用的地图与实验一不符")
            if condition not in CONDITIONS or condition in executions[task]:
                raise ValueError(f"任务 {task} 的执行配置未知或重复：{condition}")
            executions[task][condition] = row

    candidates = {"Package": [], "Batch": []}
    with (directory / THEORY_TABLE.name).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = [*reader.fieldnames, "basic_pattern", "basic_sequence", "package_sequence",
                  "batch_sequence", "V_basic", "V_package", "V_batch", "advantage", "reserved_for_probe"]
        for layout in reader:
            task = layout["level1"]
            runs = executions.pop(task, {})
            if runs.keys() != set(CONDITIONS):
                raise ValueError(f"任务 {task} 缺少执行记录或在理论表中重复")

            # 第二步用 | 连接并列类别，完整标签等于 Package 或 Batch 才是目标类唯一最短。
            target = layout["shortest_pattern"]
            if target not in candidates or runs["Basic"]["pattern"] != "Mixed":
                continue
            rewards = {name: Decimal(run["V"]) for name, run in runs.items()}
            best_other = max(value for name, value in rewards.items() if name != target)
            advantage = rewards[target] - best_other
            if advantage <= 0:
                continue

            # 文档预留 Type IV 作探测题。保留符合三个条件的原始候选，另列标出预留用途。
            candidates[target].append({
                **layout, "basic_pattern": runs["Basic"]["pattern"],
                **{f"{name.lower()}_sequence": runs[name]["sequence"] for name in CONDITIONS},
                **{f"V_{name.lower()}": rewards[name] for name in CONDITIONS},
                "advantage": advantage, "reserved_for_probe": layout["layout_type"] == "Cyclic delivery",
            })
    if executions:
        raise ValueError("执行表包含理论表中缺失的任务")

    with TemporaryDirectory(dir=directory) as tmp:
        for target, rows in candidates.items():
            filename = f"{target.lower()}_candidates.csv"
            with (Path(tmp) / filename).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        for path in Path(tmp).iterdir():
            path.replace(directory / path.name)
    return candidates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=THEORY_TABLE.parent, help="第二、三步输入表与候选集所在目录")
    for name, rows in select_candidates(parser.parse_args().data_dir).items():
        level2_count = len({row["level2"] for row in rows})
        level3_count = len({row["level3"] for row in rows})
        print(f"{name}：{len(rows):,} 个任务，{level2_count:,} 种 level2，{level3_count:,} 种 level3")

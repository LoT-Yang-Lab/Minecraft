"""按实际行为与收益筛选候选题，分别保存两个负载成本的题库和各结构的优势范围。"""

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from script.exp1_task_selection.layout_groups import GROUP_NAMES

DATA_DIR = ROOT / "data/exp1_cell_task_selection"
REPORT_DIR = ROOT / "figures/exp1_cell_task_selection"
COST_DIRS = {"0": "item_cost_0", "0.02": "item_cost_0p02"}
TARGETS = ("Package", "Batch")
CONDITIONS = frozenset(("Basic", *TARGETS))
OCCUPANCIES = {"2-2-2": tuple(GROUP_NAMES)[:5], "3-2-1": tuple(GROUP_NAMES)[5:]}
EVIDENCE = ("item_cost", "basic_pattern", "basic_sequence", "package_sequence", "batch_sequence",
            "basic_steps", "package_steps", "batch_steps", "V_basic", "V_package", "V_batch",
            "advantage", "reserved_for_probe")


@dataclass
class CandidateStats:
    """level0 每题只计一次；三个更粗层级在各自统计范围内按全局编号取并集。"""

    n_tasks: int = 0
    room_ids: set = field(default_factory=set)
    pair_ids: set = field(default_factory=set)
    site_ids: set = field(default_factory=set)
    minimum: Decimal | None = None
    maximum: Decimal | None = None

    def add(self, ids, advantage):
        room_id, pair_id, site_id = ids
        self.n_tasks += 1
        self.room_ids.add(room_id)
        self.pair_ids.add(pair_id)
        self.site_ids.add(site_id)
        if self.minimum is None or advantage < self.minimum:
            self.minimum = advantage
        if self.maximum is None or advantage > self.maximum:
            self.maximum = advantage


def select_cost(data_dir: Path, staging: Path, cost: str, sample: dict):
    """逐题同步读取理论任务与三次执行；核对编号、条件和两份输入的结束位置。"""
    condition_dir = COST_DIRS[cost]
    run_info = json.loads((data_dir / condition_dir / "execution_manifest.json").read_text(encoding="utf-8"))
    if (run_info["theoretical_pool_sha256"] != sample["pool_sha256"]
            or run_info["map_sha256"] != sample["map_sha256"]
            or Decimal(str(run_info["item_cost"])) != Decimal(cost)
            or Decimal(str(run_info["step_cost"])) != Decimal("0.1")
            or set(run_info["conditions"]) != CONDITIONS
            or run_info["task_count"] != sample["retained_tasks"]
            or run_info["executions"] != len(CONDITIONS) * sample["retained_tasks"]):
        raise ValueError(f"{condition_dir} 的执行配置、题数、地图或题库校验值与实验不符")
    executions_path = data_dir / condition_dir / "task_executions.csv"
    output_dir = staging / condition_dir
    output_dir.mkdir()
    stats = defaultdict(CandidateStats)
    seen = set()
    with ExitStack() as files:
        theory = csv.DictReader(files.enter_context((data_dir / "theoretical_pool.csv").open(encoding="utf-8", newline="")))
        executions = csv.DictReader(files.enter_context(executions_path.open(encoding="utf-8", newline="")))
        writers = {}
        for target in TARGETS:
            output = output_dir / f"{target.lower()}_candidates.csv"
            stream = files.enter_context(output.open("w", encoding="utf-8", newline=""))
            writers[target] = csv.DictWriter(stream, fieldnames=[*theory.fieldnames, *EVIDENCE])
            writers[target].writeheader()

        for task in theory:
            level0 = int(task["level0"])
            if level0 in seen:
                raise ValueError(f"理论池重复的 level0：{level0}")
            seen.add(level0)
            target = task["shortest_pattern"]
            region = task["region_occupancy"]
            group = task["structure_group"]
            if target not in TARGETS or group not in OCCUPANCIES[region]:
                raise ValueError(f"任务 {level0} 的理论类别或结构分组与题库不符")

            runs = {}
            for row in islice(executions, len(CONDITIONS)):
                if row["level0"] != task["level0"]:
                    raise ValueError(f"执行表与理论池在 level0={level0} 处错位")
                runs[row["condition"]] = row
            if runs.keys() != CONDITIONS:
                raise ValueError(f"level0={level0} 的三种执行条件不完整或重复")
            if runs["Basic"]["pattern"] != "Mixed":
                continue

            # Decimal 严格比较可避免浮点尾差将并列误判为正优势。
            rewards = {name: Decimal(row["V"]) for name, row in runs.items()}
            advantage = rewards[target] - max(value for name, value in rewards.items() if name != target)
            if advantage <= 0:
                continue
            evidence = {"item_cost": cost, "basic_pattern": "Mixed", "advantage": advantage,
                        "reserved_for_probe": group == "IV"}
            for name, run in runs.items():
                evidence[f"{name.lower()}_sequence"] = run["sequence"]
                evidence[f"{name.lower()}_steps"] = run["n_steps"]
                evidence[f"V_{name.lower()}"] = run["V"]
            writers[target].writerow({**task, **evidence})

            ids = (int(task["level1"]), int(task["level2"]), int(task["level3"]))
            # level3 可以跨结构。各总计在对应范围独立去重，避免把子组的布局数相加。
            for key in ((region, group, target), (region, "ALL", target), ("ALL", "ALL", target)):
                stats[key].add(ids, advantage)
        if next(executions, None) is not None:
            raise ValueError("执行表在理论池末尾之后仍有多余记录")
        if len(seen) != sample["retained_tasks"]:
            raise ValueError(f"理论池实际读到 {len(seen)} 题，与采样记录不一致")

    summary = []
    for region, groups in (*OCCUPANCIES.items(), ("ALL", ())):
        for group in (*groups, "ALL"):
            for target in TARGETS:
                values = stats[region, group, target]
                summary.append({
                    "item_cost": cost, "region_occupancy": region, "structure_group": group,
                    "shortest_pattern": target, "n_level0": values.n_tasks, "n_level1": len(values.room_ids),
                    "n_level2": len(values.pair_ids), "n_level3": len(values.site_ids),
                    "advantage_min": values.minimum, "advantage_max": values.maximum,
                })
    return summary


def markdown_report(rows):
    lookup = {(r["item_cost"], r["region_occupancy"], r["structure_group"], r["shortest_pattern"]): r for r in rows}
    lines = [
        "# 格子任务的候选数与收益优势",
        "",
        "单元格为具体任务数，括号内为最小至最大收益优势。优势等于目标策略收益减去另外两种执行方式的最高收益。",
        "两种负载成本共用理论池，均要求 Basic 走出 Mixed 且目标策略优势严格为正。IV 组包含预留探测题。",
    ]
    for region, groups in OCCUPANCIES.items():
        lines.extend(["", f"## {region.replace('-', '–')}", "",
                      "| 配送结构 | Package，成本 0 | Batch，成本 0 | Package，成本 0.02 | Batch，成本 0.02 |",
                      "|---|---:|---:|---:|---:|"])
        for group in (*groups, "ALL"):
            label = "合计" if group == "ALL" else f"{group} · {GROUP_NAMES[group]}"
            cells = [label]
            for cost in COST_DIRS:
                for target in TARGETS:
                    r = lookup[cost, region, group, target]
                    cell = f"{r['n_level0']:,}"
                    if r["n_level0"]:
                        cell += f"（{r['advantage_min']:.2f}–{r['advantage_max']:.2f}）"
                    cells.append(cell)
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "逐组和分区的 level1、格子级 level2、格子级 level3 去重计数见同次运行的 structure_summary.csv。"])
    return "\n".join(lines) + "\n"


def select_and_summarize(data_dir: Path, report_dir: Path):
    """两种成本输入全部通过核验后发布结果，使输入不完整的重跑不会破坏已有候选。"""
    sample = json.loads((data_dir / "sampling_manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256()
    with (data_dir / "theoretical_pool.csv").open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != sample["pool_sha256"]:
        raise ValueError("理论任务表与采样记录的校验值不一致")
    report_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data_dir) as tmp_data, TemporaryDirectory(dir=report_dir) as tmp_report:
        staging = Path(tmp_data)
        rows = []
        for cost in COST_DIRS:
            rows.extend(select_cost(data_dir, staging, cost, sample))
        table = staging / "structure_summary.csv"
        with table.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        report = Path(tmp_report) / "structure_summary.md"
        report.write_text(markdown_report(rows), encoding="utf-8")
        for folder in COST_DIRS.values():
            for target in TARGETS:
                name = f"{target.lower()}_candidates.csv"
                (staging / folder / name).replace(data_dir / folder / name)
        table.replace(data_dir / table.name)
        report.replace(report_dir / report.name)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()
    for row in select_and_summarize(args.data_dir, args.report_dir):
        if row["region_occupancy"] == "ALL":
            print(f'负载成本 {row["item_cost"]}，{row["shortest_pattern"]} 候选 {row["n_level0"]:,} 题')
    print(args.data_dir / "structure_summary.csv")
    print(args.report_dir / "structure_summary.md")

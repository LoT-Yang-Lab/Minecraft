"""第五步：生成联合题库的十一组结构统计和候选任务的收益优势分布。"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.exp1_task_selection.layout_groups import GROUP_NAMES

DATA_DIR = ROOT / "data/exp1_task_selection/combined"
OUTPUT_DIR = ROOT / "figures/exp1_task_selection/combined"


def subtable(headings, rows, caption=""):
    """子表把名称和计数分列，单位只在表头出现。"""
    header = "".join(f'<th scope="col">{name}</th>' for name in headings)
    title = f"<caption>{caption}</caption>" if caption else ""
    return f'<table class="sub">{title}<thead><tr>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def pool_row(pool, records, level):
    """每个单元格按指定编号去重。上层取编号并集，避免同一布局跨 κ 时重复计入总数。"""
    unit = "题数" if level == "level1" else "布局数"
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    for row in records:
        matrix = "/".join("".join(map(str, line)) for line in json.loads(row["delivery_matrix"]))
        kappa = tuple(json.loads(row["kappa"]))
        groups[row["structure_group"]][matrix][kappa].add(row[level])

    type_lines, matrix_lines, detail_lines = [], [], []
    memberships = Counter()
    matrix_count = group_count = 0
    if groups.keys() - GROUP_NAMES.keys():
        raise ValueError("任务表中出现未知的配送结构组")
    for name, description in GROUP_NAMES.items():
        type_code = escape(name)
        label = f"{type_code} · {escape(description)}"
        type_ids = set()
        for matrix, configurations in sorted(groups[name].items()):
            matrix_count += 1
            group_count += len(configurations)
            matrix_ids = set().union(*configurations.values())
            type_ids.update(matrix_ids)
            code = escape(matrix)
            matrix_lines.append(
                f'<tr><td>{type_code}</td><td><code>{code}</code></td><td>{len(matrix_ids):,}</td></tr>'
            )
            kappa_rows = []
            for kappa, ids in sorted(configurations.items()):
                memberships.update(ids)
                key = escape(",".join(kappa))
                display = escape(", ".join(kappa))
                kappa_rows.append(
                    f'<tr class="leaf" data-t="{escape(name)}" data-m="{code}" data-k="{key}" data-n="{len(ids)}">'
                    f'<td><code>{display}</code></td><td>{len(ids):,}</td></tr>'
                )
            detail = subtable(("κ（R1, R2, R3）", unit), kappa_rows)
            detail_lines.append(f'<tr><td><details><summary><code>{code}</code></summary>{detail}</details></td>'
                                f'<td>{len(configurations)}</td></tr>')
        type_lines.append(f"<tr><td>{label}</td><td>{len(type_ids):,}</td></tr>")

    note = ""
    if level == "level2":
        overlap = sum(n > 1 for n in memberships.values())
        if overlap:
            note = f'<small>{overlap:,} 个布局跨组合，分组计数合计 {sum(memberships.values()):,}。</small>'
    types = subtable(("类型", unit), type_lines)
    matrices = subtable(("型", "M", unit), matrix_lines, f"{matrix_count} 个矩阵")
    details = subtable(("M（展开 κ）", "κ 数"), detail_lines, f"{group_count} 种组合")
    return (f'<tr data-pool="{pool}"><th scope="row">{pool}</th><td class="num">{len(memberships):,}</td>'
            f'<td>{types}</td><td>{matrices}</td><td>{details}{note}</td></tr>')


def count_tables(pools, section_prefix):
    """在一个分类口径下展示两张表，两表分别按具体任务和配送关系布局去重。"""
    sections = []
    for level, title, unit in (("level1", "具体任务", "题数"), ("level2", "level2 配送关系布局", "布局数")):
        rows = "".join(pool_row(pool, records, level) for pool, records in pools.items())
        headings = ("类别", "总数", f"各配送结构的{unit}", f"各矩阵 M 的{unit}", f"各 (M, κ) 的{unit}")
        header = "".join(f'<th scope="col">{heading}</th>' for heading in headings)
        anchor = f"{section_prefix}-{level}"
        sections.append(f'<section id="{anchor}"><h3>按{title}统计</h3><div class="wrap"><table>'
                        f'<thead><tr>{header}</tr></thead><tbody>{rows}</tbody></table></div></section>')
    return "\n".join(sections)


def advantage_tables(candidates):
    """每道候选题计一次，两个区域条件共用相同的精确优势值列。"""
    counts = Counter()
    for pool, records in candidates.items():
        for row in records:
            counts[row["structure_group"], Decimal(row["advantage"]), pool] += 1
    advantages = sorted({advantage for _, advantage, _ in counts})
    lines = [
        "# 候选任务的收益优势",
        "",
        "每格为 Package / Batch 的具体任务数。优势等于目标策略收益减去另两种执行中较高的收益。",
    ]
    for occupancy, groups in (("2–2–2", ("I", "II", "III", "IV", "V")),
                              ("3–2–1", ("VI", "VII", "VIII", "IX", "X", "XI"))):
        header = ["配送结构", *map(str, advantages), "合计"]
        lines.extend(["", f"## {occupancy}", "", "| " + " | ".join(header) + " |",
                      "|" + ":---|" + "---:|" * (len(header) - 1)])
        # 最后一行汇总同一占用条件下的全部结构。
        rows = [(f"{group} · {GROUP_NAMES[group]}", [group]) for group in groups]
        rows.append(("合计", groups))
        for label, members in rows:
            cells = []
            sums = Counter()
            for advantage in advantages:
                package = sum(counts[group, advantage, "Package"] for group in members)
                batch = sum(counts[group, advantage, "Batch"] for group in members)
                sums["Package"] += package
                sums["Batch"] += batch
                cells.append(f"{package:,} / {batch:,}")
            cells.append(f"{sums['Package']:,} / {sums['Batch']:,}")
            lines.append("| " + " | ".join([label, *cells]) + " |")
    return "\n".join(lines) + "\n"


def html_page(title: str, body: str):
    page = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>""" + title + """结构统计</title><style>
* {box-sizing:border-box}
body {margin:0; padding:clamp(16px,3vw,48px); color:#18282c; background:#fafaf8; font:16px/1.5 system-ui,sans-serif}
main {max-width:1450px; margin:auto} h1 {font-size:1.6rem} h2 {font-size:1.25rem} section {margin:2rem 0}
nav a {margin-right:1.5rem; color:#155253} .wrap {overflow-x:auto}
.wrap > table {min-width:820px} table {width:100%; border-collapse:collapse; background:white}
th,td {padding:12px 16px; border-bottom:1px solid #c6d2d1; text-align:left; vertical-align:top}
thead {background:#edf3f2} th[scope=row] {color:#155253} .num {text-align:right}
.sub {font-size:.89rem} .sub th,.sub td {padding:.3rem .5rem; border-color:#dce5e4}
.sub thead {background:#f5f7f7; color:#405657} .sub caption {text-align:left; font-weight:600; margin-bottom:.3rem}
.sub td:last-child,.sub th:last-child {text-align:right; font-variant-numeric:tabular-nums}
code {white-space:nowrap} summary {cursor:pointer} .sub details .sub {margin:.4rem 0}
small {display:block; margin-top:.5rem; color:#405657}
</style></head><body><main><h1>""" + title + """</h1>
""" + body + "\n</main></body></html>\n"
    return page


def write_reports(data_dir: Path, output_dir: Path):
    """两份报告共用第四步候选集；另从第二步读取理论唯一最短的任务。"""
    candidates = {}
    theory = {"Package": [], "Batch": []}
    for pool in theory:
        with (data_dir / f"{pool.lower()}_candidates.csv").open(encoding="utf-8", newline="") as stream:
            candidates[pool] = list(csv.DictReader(stream))
    with (data_dir / "task_shortest_patterns.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            winner = row["shortest_pattern"]
            if winner in theory:
                theory[winner].append(row)
    parts = [
        "<p>I–V 为 2–2–2，VI–XI 为 3–2–1。M 的行是取件区，列是投放区，均按 R1、R2、R3 排列。</p>",
        '<nav aria-label="统计口径"><a href="#candidates-level1">候选 · 任务</a>'
        '<a href="#candidates-level2">候选 · level2</a><a href="#theory-level1">理论 · 任务</a>'
        '<a href="#theory-level2">理论 · level2</a></nav>',
    ]
    for key, pools, title, note in (
        ("candidates", candidates, "执行筛选后的候选集", "目标类别理论唯一最短，Basic 走出 Mixed，且目标策略收益严格最高。IV 组含预留探测题。"),
        ("theory", theory, "理论唯一最短的任务", "按最少房间跳数判定，允许同一类别内有多条最短序列。"),
    ):
        parts.append(f'<section id="{key}"><h2>{title}</h2><p>{note}</p>')
        parts.append(count_tables(pools, key))
        parts.append("</section>")
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = {
        "structure_groups.html": html_page("十一组配送结构的任务与布局", "\n".join(parts)),
        "candidate_advantage.md": advantage_tables(candidates),
    }
    with TemporaryDirectory(dir=output_dir) as tmp:
        for name, content in reports.items():
            (Path(tmp) / name).write_text(content, encoding="utf-8")
        for name in reports:
            (Path(tmp) / name).replace(output_dir / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="联合题库的数据目录")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="结构报告和优势表的输出目录")
    args = parser.parse_args()
    write_reports(args.data_dir, args.output_dir)
    print(args.output_dir / "structure_groups.html")
    print(args.output_dir / "candidate_advantage.md")

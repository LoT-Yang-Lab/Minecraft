"""验证实验一地图、联合题库编号及有向拓扑与展示分组的对应关系。"""

import csv
import hashlib
from collections import Counter, defaultdict

from script.exp1_task_selection.experiment_map import MAP_PATH
from script.exp1_task_selection.step1_generate_layouts import generate_layouts
from script.exp1_task_selection.step2_classify_shortest_patterns import classify_tasks
from script.exp1_task_selection.step3_execute_agents import execute_tasks


def test_combined_layout_ids_and_groups(tmp_path):
    table = tmp_path / "layouts.csv"
    assert generate_layouts(table) == (58_320, 9_720, 1_620)
    tasks = Counter()
    relations = {}
    ids = set()
    types = defaultdict(set)
    with table.open() as stream:
        for row in csv.DictReader(stream):
            ids.add(row["level1"])
            tasks[row["region_occupancy"]] += 1
            pairs = tuple(sorted((row[f"p_{item}"], row[f"d_{item}"]) for item in "abc"))
            assert relations.setdefault(row["level2"], pairs) == pairs
            types[row["structure_group"]].add(row["layout_type"])
    assert len(ids) == 58_320
    assert len(relations) == len(set(relations.values())) == 9_720
    assert tasks == {"2-2-2": 19_440, "3-2-1": 38_880}
    assert types == {
        "I": {"Fully matched"}, "II": {"Reciprocal delivery"}, "III": {"Parallel delivery"},
        "IV": {"Cyclic delivery"}, "V": {"Acyclic delivery"}, "VI": {"S05", "S11"},
        "VII": {"S07", "S12"}, "VIII": {"S06", "S08"}, "IX": {"S01", "S09"},
        "X": {"S03", "S04"}, "XI": {"S02", "S10"},
    }


def test_exp1_theory_and_execution_use_the_same_doors(tmp_path):
    # level1=0 的 Batch 路线会使用指定地图的跨区门。旧图算出 8 跳，这张图为 6 跳。
    tasks = tmp_path / "tasks.csv"
    tasks.write_text("level1,p_a,p_b,p_c,d_a,d_b,d_c\n0,L1,L2,L4,L5,L7,L8\n", encoding="utf-8")
    theory = tmp_path / "theory.csv"
    classify_tasks(tasks, theory)
    with theory.open() as stream:
        row, = csv.DictReader(stream)
    assert tuple(row[k] for k in ("h_package", "h_batch", "h_mixed", "shortest_pattern")) == ("13", "6", "8", "Batch")

    actual = tmp_path / "executions.csv"
    execute_tasks(tasks, actual, workers=1)
    with actual.open() as stream:
        rows = list(csv.DictReader(stream))
    assert {r["map_sha256"] for r in rows} == {hashlib.sha256(MAP_PATH.read_bytes()).hexdigest()}
    assert [(r["condition"], r["sequence"], r["pattern"], r["n_steps"], r["V"]) for r in rows] == [
        ("Basic", "A B C a b c", "Batch", "24", "3.6"),
        ("Package", "A a C c B b", "Package", "45", "1.5"),
        ("Batch", "A B C a b c", "Batch", "24", "3.6"),
    ]

    # 这道题按 Batch 顺序共 24 个动作，动作前累计在手 36 件次。
    # 总收益 6 − 0.1×24 − 0.02×36 = 2.88，写 CSV 时必须保留第二位小数。
    execute_tasks(tasks, actual, workers=1, item_cost=0.02)
    with actual.open() as stream:
        batch = next(r for r in csv.DictReader(stream) if r["condition"] == "Batch")
    assert batch["V"] == "2.88"

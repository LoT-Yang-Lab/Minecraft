"""核对入口房间留空的 λ 题库、最高成本和分档边界。"""

import csv
from pathlib import Path

from threadpoolctl import threadpool_limits

from script.exp1_non_entry_centers import step4_build_lambda_datasets as bank
from script.exp1_non_entry_centers import step3_screen_basic_mixed as screening


PUBLISHED = Path(__file__).resolve().parents[2] / "data/exp1_non_entry_centers/lambda_task_dataset"


def read_table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_rebuild_published_bank_from_an_empty_directory(monkeypatch, tmp_path):
    output = tmp_path / "lambda_task_dataset"
    monkeypatch.setattr(screening, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(screening, "FIGURE", tmp_path / "basic_mixed.html")
    monkeypatch.setattr(bank, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(bank, "DATASET_DIR", output)
    with threadpool_limits(limits=1):
        screening.screen(workers=1)
        bank.main()

    assert len(read_table(tmp_path / "tasks.csv")) == 720
    layouts = read_table(tmp_path / screening.BASIC_TABLE)
    assert len(layouts) == 120
    assert sum(row["basic_pattern"] == "Mixed" for row in layouts) == 78
    for tick in range(11):
        name = f"lambda_{tick / 10:.1f}.csv"
        rows = read_table(output / name)
        assert len({row["delivery_pair_layout_id"] for row in rows}) == len(rows) == 78
        assert rows == read_table(PUBLISHED / name), name
    assert read_table(output / "band_summary.csv") == read_table(PUBLISHED / "band_summary.csv")


def test_equal_width_boundaries_ties_and_worst_package_batch_route(monkeypatch, tmp_path):
    # λ=0 时六题的成本差依次为 -0.20、-0.10、0、0.10、0.20、0.30。
    # 每条候选路径用（动作数，负载步数，顺序）表示。Mixed 有一条极贵的路径。
    selected = [
        ({"delivery_pair_layout_id": i}, [
            [(25, 15, "AaBbCc"), (32, 20, "BbAaCc")],
            [(23 + i, 31, "ABCabc"), (30, 72, "BACabc")],
            [(25, 30, "ABabCc"), (99, 120, "ABaCbc")],
        ])
        for i in range(6)
    ]
    monkeypatch.setattr(bank, "select_tasks", lambda: selected)
    monkeypatch.setattr(bank, "DATASET_DIR", tmp_path)
    bank.main()

    zero = read_table(tmp_path / "lambda_0.0.csv")
    assert [int(row["advantage_band"]) for row in zero] == [-2, -1, 0, 1, 2, 2]
    assert zero[2]["best_of_package_batch"] == "Package|Batch"
    assert zero[2]["best_of_package_batch_mixed"] == "Package|Batch|Mixed"
    assert zero[2]["max_package_batch_cost"] == "3.20"
    one = read_table(tmp_path / "lambda_1.0.csv")
    assert one[2]["max_package_batch_cost"] == "10.20"

"""用小题单核验四库独立排序、成对换名、空库和距离门槛。"""

import csv

import numpy as np

from script.world_executions.step6_rank_task_structures import process_pools


def test_all_pools_keep_tasks_and_group_pair_relabelings(tmp_path):
    # 两个布局的取送配对不同；对第一题的 A、B 同时改名应保留为同一布局。
    layout = ("L1", "L3", "L6", "L4", "L8", "L7")
    renamed = ("L3", "L1", "L6", "L8", "L4", "L7")
    other = ("L1", "L4", "L7", "L2", "L5", "L8")
    cases = {
        "object_tasks/package_tasks.csv": [(3, renamed), (2, other), (1, layout)],
        "object_tasks/batch_tasks.csv": [],
        "region_tasks/r1_tasks.csv": [(5, layout)],
        "region_tasks/r2_tasks.csv": [(6, layout)],
    }
    for name, tasks in cases.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("world_id", "p_a", "p_b", "p_c", "d_a", "d_b", "d_c"))
            for world_id, rooms in tasks:
                writer.writerow((world_id, *rooms))

    # 故意让两种结构无法同时达到门槛，仍应给全部候选分配结构和次序。
    output = tmp_path / "diversity"
    process_pools(tmp_path, output, min_room_distance=10.0)
    with (output / "tasks.csv").open() as stream:
        rows = {int(row["world_id"]): row for row in csv.DictReader(stream)}
    assert set(rows) == {1, 2, 3, 5, 6}
    assert rows[1]["pool"] == rows[2]["pool"] == rows[3]["pool"] == "Package"
    for column in ("layout_id", "structure_id", "structure_rank", "representative_world_id"):
        assert rows[1][column] == rows[3][column]
    assert rows[1]["representative_world_id"] == "1"
    assert rows[1]["structure_id"] != rows[2]["structure_id"]
    assert {int(rows[i]["structure_rank"]) for i in (1, 2)} == {1, 2}
    assert {int(rows[i]["within_room_threshold"]) for i in (1, 2)} == {0, 1}

    # 两个区域题库的几何结构相同，归属、代表和排序仍应在各自题库中确定。
    for world_id, pool in ((5, "R1"), (6, "R2")):
        row = rows[world_id]
        assert row["pool"] == pool
        assert row["representative_world_id"] == str(world_id)
        assert int(row["structure_rank"]) == int(row["within_room_threshold"]) == 1
    with np.load(output / "features.npz", allow_pickle=False) as features:
        assert sum(features[key].shape == (5, 21) for key in features.files) >= 2


def test_distinct_cells_in_same_room_preserved(tmp_path):
    from script.world_executions.step6_rank_task_structures import POOLS, ROOMS
    from script.world_executions.worlds import CELL_FIELDS, load_map

    room_map = load_map()
    rooms = ("L1", "L1", "L4", "L5", "L7", "L8")
    centers = [room_map.cell_ids[tuple(room_map.layout["rooms"][r])] for r in rooms]
    row, col = room_map.layout["rooms"]["L1"]
    # 房号完全相同，格子相邻与隔一格两种设置的距离向量应不同。
    near = [*centers]
    far = [*centers]
    near[1] = room_map.cell_ids[(row, col + 1)]
    far[0] = room_map.cell_ids[(row, col - 1)]
    far[1] = near[1]
    for pool, relative in POOLS.items():
        path = tmp_path / relative
        path.parent.mkdir(exist_ok=True)
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("world_id", *ROOMS, *CELL_FIELDS))
            if pool == "Package":
                writer.writerow((0, *rooms, *near))
                writer.writerow((1, *rooms, *far))
    out = tmp_path / "ranking"
    process_pools(tmp_path, out)
    with (out / "tasks.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["cell_p_a"]) for r in rows] == [near[0], far[0]]
    assert rows[0]["layout_id"] == rows[1]["layout_id"]
    assert rows[0]["structure_id"] != rows[1]["structure_id"]
    with np.load(out / "features.npz", allow_pickle=False) as features:
        pair = list(features["columns"]).index("A1-A2")
        assert list(features["room_hops"][:, pair]) == [0, 0]
        assert list(features["cell_steps"][:, pair]) == [1, 2]

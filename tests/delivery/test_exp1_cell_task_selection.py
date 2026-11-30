"""格子任务的编号等价关系，以及采样、理论分类与实际执行之间的位置传递。"""

import csv
from itertools import permutations

from script.exp1_cell_task_selection.step1_sample_and_screen import cell_layout_ids, sample_and_screen
from script.exp1_cell_task_selection.step2_execute_agents import world_batches
from script.exp1_task_selection.experiment_map import load_map
from script.exp1_task_selection.step3_execute_agents import execute_batch


def test_grid_level_ids_distinguish_pairing_and_preserve_relabeling():
    pickups = (1, 12, 73)
    deliveries = (18, 54, 89)
    # 36 个带编号任务共用一套取送点位，存在 6 种配对，每种配对有 6 种换名。
    tasks = [(p, d) for p in permutations(pickups) for d in permutations(deliveries)]
    level2, level3 = cell_layout_ids([p + d for p, d in tasks], 90)
    by_pairing = {}
    for (p, d), identifier in zip(tasks, level2):
        pairs = tuple(sorted(zip(p, d)))
        assert by_pairing.setdefault(pairs, identifier) == identifier
    assert len(by_pairing) == len(set(by_pairing.values())) == 6
    assert len(set(level3)) == 1

    # 对换全部取送角色或移动一个点都会改变两种格子布局。
    l2, l3 = cell_layout_ids([deliveries + pickups, (2,) + pickups[1:] + deliveries], 90)
    assert set(l2).isdisjoint(level2)
    assert set(l3).isdisjoint(level3)


def test_noncentral_cells_reach_theory_and_execution(tmp_path):
    layouts = tmp_path / "layouts.csv"
    layouts.write_text(
        "level1,p_a,p_b,p_c,d_a,d_b,d_c,region_occupancy,structure_group\n"
        "0,L1,L2,L4,L5,L7,L8,2-2-2,V\n",
        encoding="utf-8",
    )
    sample_and_screen(layouts, tmp_path)
    table = tmp_path / "theoretical_pool.csv"
    with table.open(encoding="utf-8", newline="") as stream:
        row = next(r for r in csv.DictReader(stream) if int(r["level0"]) == 120912)
    # 按真实地图逐格 BFS，三类的理论最短移动步数分别是 41、28、33。
    assert row["shortest_pattern"] == "Batch"
    assert tuple(int(row[k]) for k in ("h_package", "h_batch", "h_mixed")) == (41, 28, 33)

    room_map = load_map()
    world = next(w for batch in world_batches(table, room_map.cell_rooms) for w in batch if w.world_id == 120912)
    assert world.cells == (24, 6, 52, 63, 72, 56)
    assert world.rooms == ("L1", "L2", "L4", "L5", "L7", "L8")
    # 同一房间布局的中心格 Batch 只需 24 个动作，这道实际格子任务需要 34 个动作。
    batch_run = next(r for r in execute_batch([world], item_cost=0.02) if r[1] == "Batch")
    assert batch_run[2:] == ("A B C a b c", "Batch", 34, "1.52")

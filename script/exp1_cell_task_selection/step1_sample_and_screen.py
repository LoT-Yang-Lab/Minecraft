"""按 level1 均匀抽取格子任务；用实际地图最短距离预筛 Package、Batch。"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from script.exp1_task_selection.experiment_map import MAP_PATH, load_map
from script.exp1_task_selection.step1_generate_layouts import DEFAULT_OUTPUT as LEVEL1_TABLE
from script.exp1_task_selection.step1_generate_layouts import generate_layouts
from script.exp1_task_selection.step2_classify_shortest_patterns import ROOM_FIELDS
from script.task_screening.step1_generate_tasks import NAMES, classify_tasks, minimum_actions
from script.world_executions.worlds import CELL_FIELDS


DATA_DIR = ROOT / "data" / "exp1_cell_task_selection"
CONFIGS_PER_LAYOUT = 9**6
FIELDS = (
    "level0", "level1", "level2", "level3", *CELL_FIELDS, "region_occupancy", "structure_group",
    "h_package", "h_batch", "h_mixed", "shortest_pattern",
)


def cell_layout_ids(cells, cell_count):
    """用固定进位编码规范格子序列；编号既可比较又可还原，不依赖其他抽样任务。"""
    cells = np.asarray(cells, dtype=np.int64)
    pickups, deliveries = cells[:, :3], cells[:, 3:]
    # level2 先将每对编码为“取件格 × 格子数 + 投放格”，再按整对排序。
    # 同步交换一对货物的名字不会改编号；只交换投放点会改变配对。
    pairs = np.sort(pickups * cell_count + deliveries, axis=1)
    level2 = pairs @ np.array([cell_count**4, cell_count**2, 1], dtype=np.int64)

    # level3 只保留两组点位，取件格与投放格分别排序，但始终保留取、送角色。
    sites = np.concatenate((np.sort(pickups, axis=1), np.sort(deliveries, axis=1)), axis=1)
    level3 = sites @ (np.int64(cell_count) ** np.arange(5, -1, -1))
    return level2, level3


def sample_and_screen(input_path, data_dir, samples_per_layout=50, seed=20261129):
    if not 1 <= samples_per_layout <= CONFIGS_PER_LAYOUT:
        raise ValueError("每个 level1 的采样数必须在 1 至 9⁶ 之间")
    room_map = load_map()
    # 默认的原始联合表若尚未生成，用相同的中心房间布局枚举器临时生成。
    # 全程保留来源编号；每个 level1 在本实验中再次独立抽取格子位置。
    with TemporaryDirectory() as tmp:
        source = input_path
        if input_path.resolve() == LEVEL1_TABLE.resolve() and not input_path.exists():
            source = Path(tmp) / LEVEL1_TABLE.name
            generate_layouts(source)
        layout_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        with source.open(encoding="utf-8", newline="") as stream:
            layouts = sorted(csv.DictReader(stream), key=lambda row: int(row["level1"]))
    if not layouts or len({row["level1"] for row in layouts}) != len(layouts):
        raise ValueError("输入应包含有唯一 level1 编号的房间布局")

    room_numbers = np.array([[int(row[k][1:]) for k in ROOM_FIELDS] for row in layouts])
    if np.any(np.diff(np.sort(room_numbers, axis=1), axis=1) == 0):
        raise ValueError("同一个 level1 的六个取送点必须位于不同房间")
    room_cells = np.zeros((10, 9), dtype=np.uint8)
    for i in range(1, 10):
        room_cells[i] = sorted(room_map.room_cells[f"L{i}"])
    if not np.all((1 <= room_numbers) & (room_numbers <= 9)):
        raise ValueError("取送点须位于 L1 至 L9")

    # 在每个房间布局的 9⁶ 种编号中无放回抽样。局部格的六位数字从 A 开始取低位。
    # 排序仅控制输出顺序，筛选、执行和两套成本始终基于同一个有编号的具体任务。
    rng = np.random.default_rng(seed)
    ranks = np.stack([rng.choice(CONFIGS_PER_LAYOUT, samples_per_layout, replace=False) for _ in layouts])
    ranks.sort(axis=1)
    ranks = ranks.ravel()
    layout_index = np.repeat(np.arange(len(layouts)), samples_per_layout)
    cells = np.column_stack([
        room_cells[room_numbers[layout_index, j], (ranks // 9**j) % 9] for j in range(6)
    ])
    level1 = np.array([int(row["level1"]) for row in layouts], dtype=np.int64)[layout_index]
    level0 = level1 * CONFIGS_PER_LAYOUT + ranks
    level2, level3 = cell_layout_ids(cells, len(room_map.cells))

    # 三类分别有 6、36、48 条合法事件序列。minimum_actions 含 6 次公共取送动作，
    # 此处扣除公共项后保存移动步数。classify_tasks 将跨类别并列显式标为 -1。
    distances = minimum_actions(room_map, cells) - 6
    labels, _ = classify_tasks(distances)
    keep = (labels == 0) | (labels == 1)
    occupancies = np.array([row["region_occupancy"] for row in layouts])
    outcome_names = (*NAMES, "Tie")
    counts = {}
    for occupancy in sorted(set(occupancies)):
        outcomes = labels[occupancies[layout_index] == occupancy]
        counts[occupancy] = {name: int(np.count_nonzero(outcomes == label))
                             for name, label in zip(outcome_names, (0, 1, 2, -1))}

    manifest = {
        "seed": seed, "samples_per_level1": samples_per_layout, "numpy_version": np.__version__,
        "rng": type(rng.bit_generator).__name__, "map": MAP_PATH.relative_to(ROOT).as_posix(),
        "map_sha256": hashlib.sha256(MAP_PATH.read_bytes()).hexdigest(),
        "level1_table": str(input_path), "level1_sha256": layout_hash,
        "start_cell": room_map.cell_ids[tuple(room_map.layout["rooms"]["L0"])],
        "cell_count": len(room_map.cells), "cell_order": list(CELL_FIELDS),
        "level0": "level1 × 9⁶ + 局部六格编号。依次取六个九进制位，最低位对应 A；每房按实际格子编号升序。",
        "level1": "原联合房间布局编号，保留 A、B、C、a、b、c 的标签。",
        "level2": "将三对格子 (p,d) 按整对升序排列，逐对展开，依次按地图格子数为基数编码。",
        "level3": "三个取件格升序，再接三个投放格升序，按与 level2 相同的基数编码。",
        "screen": "从 L0 中心出发，比较三类合法路线的实际格子移动步数；唯一最短类别为 Package 或 Batch 时保留。",
        "sampled_tasks": len(cells), "room_layouts": len(layouts),
        "sampled_level2": int(np.unique(level2).size), "sampled_level3": int(np.unique(level3).size),
        "retained_tasks": int(np.count_nonzero(keep)),
        "retained_level2": int(np.unique(level2[keep]).size), "retained_level3": int(np.unique(level3[keep]).size),
        "outcomes_by_occupancy": counts,
    }

    data_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data_dir) as tmp:
        table = Path(tmp) / "theoretical_pool.csv"
        with table.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            for i in np.flatnonzero(keep):
                layout = layouts[layout_index[i]]
                writer.writerow((
                    level0[i], level1[i], level2[i], level3[i], *cells[i],
                    layout["region_occupancy"], layout["structure_group"], *distances[i], NAMES[labels[i]],
                ))
        manifest["pool_sha256"] = hashlib.sha256(table.read_bytes()).hexdigest()
        metadata = Path(tmp) / "sampling_manifest.json"
        metadata.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        table.replace(data_dir / table.name)
        metadata.replace(data_dir / metadata.name)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=LEVEL1_TABLE, help="完整 level1 房间布局表")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="独立格子实验的数据目录")
    parser.add_argument("--samples-per-layout", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    stats = sample_and_screen(args.input, args.data_dir, args.samples_per_layout, args.seed)
    print(f"抽样 {stats['sampled_tasks']:,} 题，通过理论筛选 {stats['retained_tasks']:,} 题")
    print(json.dumps(stats["outcomes_by_occupancy"], ensure_ascii=False))

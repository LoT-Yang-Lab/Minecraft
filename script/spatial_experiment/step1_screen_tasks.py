"""第一步：从完整任务库筛选两种空间模板，按全局最短路线首先清理的区域分类。"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.organization_experiment.common import POSITIONS, SCREENING_DIR, load_world
from script.task_screening.step1_generate_tasks import cell_distances, grouped_orders


DATA_DIR = ROOT / "data/spatial_experiment"
REGIONS = ("R1", "R2", "R3")
ROUTE_CLASSES = (*REGIONS, "Other")
TEMPLATES = ("Matched", "Double")


def template_for_regions(regions):
    """输入 A1–A3、B1–B3 所在区（1–3）。两个模板均允许整对货物和物理区域轮换。"""
    if sorted(regions) != [1, 1, 2, 2, 3, 3]:
        return None
    pickups, deliveries = list(regions[:3]), list(regions[3:])
    counts = [pickups.count(region) for region in (1, 2, 3)]

    # 每区一取一送，仅模板目标区拥有完整匹配对；另两区的配送目标交叉。
    if counts == [1, 1, 1]:
        matches = [a for a, b in zip(pickups, deliveries) if a == b]
        if len(matches) == 1:
            return "Matched", f"R{matches[0]}"
        return None

    # 余下可能的取件数分布为 2、1、0。单取区内的送达点必须属于双取区
    # 的一件货。如果单取区自己带完整匹配对，则不属于文档的双取件模板。
    single_region = counts.index(1) + 1
    if deliveries[pickups.index(single_region)] == single_region:
        return None
    return "Double", f"R{counts.index(2) + 1}"


def first_visit_class(order, regions):
    """只检查首段交互。离区时仍有合法本区工作记为 Other，此后回访不影响分类。"""
    first_region = regions[order[0]]
    progress = [0, 0, 0]
    for event in order:
        if regions[event] != first_region:
            for item, stage in enumerate(progress):
                if stage == 0 and regions[item] == first_region:
                    return "Other"
                if stage == 1 and regions[item + 3] == first_region:
                    return "Other"
            break
        # 取件会立刻解锁对应送件。尚未取到的货不产生可执行的送件工作。
        progress[event % 3] += 1
    return f"R{first_region}"


def minimum_actions_by_first_visit(positions, regions, distance, start, orders):
    """返回四种首段行为的最少动作数，以及逐题达到全局最短的事件顺序数。"""
    best = np.full((len(positions), len(ROUTE_CLASSES)), np.inf)
    global_best = np.full(len(positions), np.inf)
    optimal_sequence_count = np.zeros(len(positions), dtype=int)
    first = distance[start, positions.T]
    legs = distance[positions.T[:, None, :], positions.T[None, :, :]]
    for order in orders:
        column = ROUTE_CLASSES.index(first_visit_class(order, regions))
        # 每条合法顺序都有六次取送交互。其余动作由格子图的真实最短距离决定。
        actions = first[order[0]] + 6
        for previous, following in zip(order, order[1:]):
            actions += legs[previous, following]
        np.minimum(best[:, column], actions, out=best[:, column])
        # 每次循环只评估一条事件顺序。路段内的等长格子走法不增加计数。
        optimal_sequence_count[actions == global_best] += 1
        optimal_sequence_count[actions < global_best] = 1
        np.minimum(global_best, actions, out=global_best)
    return best, optimal_sequence_count


def classify_minima(minima):
    """同一区域可与 Other 并列，此时保留区域标签且优势为 0；多区域并列单列。"""
    best = minima.min(axis=1)
    optimal_regions = minima[:, :3] == best[:, None]
    count = optimal_regions.sum(axis=1)
    outcome = np.full(len(best), "Other_only", dtype=object)
    outcome[count > 1] = "Region_tie"
    unique_region = count == 1
    outcome[unique_region] = np.asarray(REGIONS)[optimal_regions[unique_region].argmax(axis=1)]

    # 区域标签已确定时，四类中第二低的值就是“不先清该区”的最优成本，
    # 即使 Other 与该区并列也适用。未归入单一区域的任务不定义此优势。
    advantage = np.full(len(best), np.nan)
    runner_up = np.sort(minima[unique_region], axis=1)[:, 1]
    advantage[unique_region] = runner_up - best[unique_region]
    return outcome, advantage


def screen_tasks():
    """从现有全库读取任务；返回全部符合模板的题（包含并列、交错）和筛选计数。"""
    world, start = load_world()
    with np.load(SCREENING_DIR / "tasks.npz") as bank:
        positions = bank["positions"]
        layouts = bank["layout_ids"]
        original_best = bank["min_actions"].min(axis=1)

    # 先筛每区恰有两个点。把相同区域配置放在一起，只需判定一次模板和
    # 每个顺序的首次离区条件；组内各题的真实格子位置和步数仍独立处理。
    cell_region = np.zeros(len(world.cells), dtype=np.int8)
    for cell, room in world.cell_rooms.items():
        region = world.room_regions.get(room)
        if region in REGIONS:
            cell_region[cell] = REGIONS.index(region) + 1
    regions = cell_region[positions]
    balanced = np.ones(len(positions), dtype=bool)
    for region in (1, 2, 3):
        balanced &= (regions == region).sum(axis=1) == 2
    balanced_ids = np.flatnonzero(balanced)
    configurations, group_ids = np.unique(regions[balanced], axis=0, return_inverse=True)
    group_ids = group_ids.ravel()
    orders = [order for group in grouped_orders() for order in group]
    distance = cell_distances(world)
    frames = []
    for index, region_config in enumerate(configurations):
        template = template_for_regions(region_config)
        if template is None:
            continue
        ids = balanced_ids[group_ids == index]
        minima, sequence_counts = minimum_actions_by_first_visit(
            positions[ids], region_config, distance, start, orders
        )
        # 同样的 90 条序列仅更换了分组方法，全局最优必须与原始题库逐题一致。
        np.testing.assert_array_equal(minima.min(axis=1), original_best[ids])
        outcome, advantage = classify_minima(minima)

        rows = pd.DataFrame(positions[ids], columns=POSITIONS)
        rows.insert(0, "layout_id", layouts[ids])
        rows.insert(0, "task_id", ids)
        rows["template"], rows["template_region"] = template
        rows["outcome"] = outcome
        rows["optimal_sequence_count"] = sequence_counts
        rows["advantage_steps"] = pd.array(advantage, dtype="Int32")
        for column, label in enumerate(ROUTE_CLASSES):
            values = minima[:, column]
            rows[f"min_{label}"] = pd.array(np.where(np.isfinite(values), values, np.nan), dtype="Int32")
        frames.append(rows)

    results = pd.concat(frames, ignore_index=True).sort_values("task_id", ignore_index=True)
    stats = dict(total_tasks=len(positions), balanced_tasks=len(balanced_ids),
                 candidate_tasks=len(results), scope="symmetric")
    return results, stats


def write_screening(data_dir):
    """保存所有符合模板的任务及区域类内的优势频数，供后续选题和可视化共用。"""
    trials, stats = screen_tasks()
    if not trials.task_id.is_unique:
        raise ValueError("分类结果中同一个任务出现多次")

    # 母表保留并列题用于核查；各区域分布的分母为该区域中顺序唯一的题数。
    unique = trials.optimal_sequence_count.eq(1)
    classified = trials.loc[unique & trials.outcome.isin(REGIONS), ["outcome", "advantage_steps"]]
    stats["unique_sequence_tasks"] = int(unique.sum())
    stats["eligible_region_tasks"] = len(classified)
    largest = int(classified.advantage_steps.max())
    support = pd.MultiIndex.from_product([REGIONS, range(largest + 1)],
                                         names=["outcome", "advantage_steps"])
    counts = (classified.groupby(["outcome", "advantage_steps"]).size()
              .reindex(support, fill_value=0).rename("tasks").reset_index())
    counts["class_fraction"] = counts.tasks / counts.groupby("outcome").tasks.transform("sum")

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    trials.to_csv(data_dir / "region_trials.csv.gz", index=False)
    counts.to_csv(data_dir / "advantage_frequencies.csv", index=False)
    (data_dir / "screening_summary.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"全库 {stats['total_tasks']:,} 题，每区恰有两点 {stats['balanced_tasks']:,} 题，"
          f"符合模板 {len(trials):,} 题。")
    print(f"符合模板且全局最优顺序唯一 {unique.sum():,} 题，其中可按区域入选 {len(classified):,} 题。")
    print(classified.outcome.value_counts().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="区域分析结果的输出目录")
    write_screening(parser.parse_args().data_dir)

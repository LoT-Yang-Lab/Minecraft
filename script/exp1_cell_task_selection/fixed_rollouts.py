"""为实验一的三件货物、固定并列、束宽 1 的 Agent 批量执行六次取送。"""

from typing import NamedTuple

import numpy as np

from script.exp1_task_selection.step3_execute_agents import CONDITIONS
from script.world_executions.conditions import make_agents
from script.world_executions.worlds import World, make_problem


# 三件物品的进度各为 0、1 或 2，以三进制编码为 0..26。
PROGRESS_WEIGHTS = np.array([1, 3, 9], dtype=np.int8)


class NavigationTables(NamedTuple):
    start_cell: int
    movement_steps: np.ndarray  # [起点格, 目标格]，不含交互
    legal_events: np.ndarray  # [条件, 进度编码, 候选顺位]，事件编号依次为 ABCabc


def navigation_tables(room_map):
    """从正式 Agent 的确定性 SR 导航与三个搜索图生成跨任务共用的查表数据。"""
    agents = make_agents(room_map)
    mdp = agents["Basic"].representation.mdp

    # 固定导航并列后，每个起终点只有一个实际步数。生产代码的 expected_steps
    # 基于该导航策略求解，因此可直接还原为整数，其中也保留了 SR 偶尔走的绕路。
    expected = np.column_stack([mdp.expected_steps(target) for target in range(len(room_map.cells))])
    integer_steps = np.rint(expected)
    if not np.allclose(expected, integer_steps, rtol=1e-12, atol=0):
        raise ValueError("固定导航策略的到达步数应为整数")
    movement_steps = integer_steps.astype(np.int32)

    # 本实验中，格子决定导航成本；可选的取送只由三件物品的进度和程序决定。
    # 借用一个合法任务建图一次，直接读取真实出边及其并列顺序。
    example = make_problem(World(0, ("L1", "L2", "L4", "L5", "L7", "L8")), room_map)
    initial = example.initial_state
    items = sorted(initial["progress"])
    legal_events = np.full((len(CONDITIONS), 27, len(items)), -1, dtype=np.int8)
    for condition_index, condition in enumerate(CONDITIONS):
        agent = agents[condition]
        if agent.beam_width != 1 or not agent.representation.mdp.fixed_ties:
            raise ValueError("事件级计算要求束宽为 1，并固定搜索和导航的并列选择")
        agent.reset(example)
        if condition == "Basic":
            graph = agent.build_cognitive_map(initial)
        else:
            graph = agent.build_cognitive_map(initial, schema=condition)
        for (progress, _), edges in graph.items():
            if not edges:
                continue
            events = []
            for program, item, _, _ in edges:
                if program == "CollectItem":
                    events.append(items.index(item))
                elif program == "DeliverItem":
                    events.append(len(items) + items.index(item))
                else:
                    raise ValueError(f"搜索图包含未识别的取送操作：{program}")
            # 用最后一项补足三列。重复已有候选不改变 argmin 的结果或并列顺序。
            events += [events[-1]] * (len(items) - len(events))
            progress_id = int(np.dot(progress, PROGRESS_WEIGHTS))
            row = legal_events[condition_index, progress_id]
            if row[0] >= 0 and not np.array_equal(row, events):
                raise ValueError(f"{condition} 在进度 {progress} 的可选动作依赖位置")
            row[:] = events

    return NavigationTables(initial["player_pos"], movement_steps, legal_events)


def rollout_batch(cells, navigation):
    """返回所有题目的取送事件、总动作数、按每一步动作前负载累加的件数。

    cells 每行依次为 A、B、C、a、b、c 实际所在格。三个输出的前两维均为
    （题目，Basic/Package/Batch），事件数组的第三维是六次成功交互。
    """
    cells = np.asarray(cells)
    if cells.ndim != 2 or cells.shape[1] != 6 or not np.issubdtype(cells.dtype, np.integer):
        raise ValueError("每个任务应给出六个整数格子编号，顺序为 A、B、C、a、b、c")
    if np.any(cells < 0) or np.any(cells >= len(navigation.movement_steps)):
        raise ValueError("取送点超出地图格子范围")
    if np.any(np.diff(np.sort(cells, axis=1), axis=1) == 0):
        raise ValueError("一题的六个取送点必须位于不同的格子")

    rows = np.arange(len(cells))
    shape = (len(cells), len(CONDITIONS))
    sequences = np.empty((*shape, 6), dtype=np.int8)
    n_steps = np.zeros(shape, dtype=np.int32)
    load_steps = np.zeros(shape, dtype=np.int32)
    for condition_index, rules in enumerate(navigation.legal_events):
        position = np.full(len(cells), navigation.start_cell, dtype=np.intp)
        progress = np.zeros(len(cells), dtype=np.int8)
        load = np.zeros(len(cells), dtype=np.int8)
        for event_number in range(6):
            # 束宽 1 首层只保留最低成本边，之后的路径没有死端，无法改变首边。
            # (移动步数+1) × (0.1+负载成本×当前件数) 中，正乘数和交互步对本次
            # 所有候选相同。比较整数移动步数，并列取出边首项，两种成本共用序列。
            candidates = rules[progress]
            if np.any(candidates[:, 0] < 0):
                raise ValueError("尚未完成的任务在搜索图中没有合法取送动作")
            targets = cells[rows[:, None], candidates]
            movement = navigation.movement_steps[position[:, None], targets]
            choice = movement.argmin(axis=1)
            selected = candidates[rows, choice]
            sequences[:, condition_index, event_number] = selected

            # 先按源负载计算本段每步（包括最后一次取/送），再更新位置、进度和背包。
            duration = movement[rows, choice] + 1
            n_steps[:, condition_index] += duration
            load_steps[:, condition_index] += duration * load
            position = targets[rows, choice]
            progress += PROGRESS_WEIGHTS[selected % 3]
            load += np.where(selected < 3, 1, -1).astype(np.int8)
    return sequences, n_steps, load_steps

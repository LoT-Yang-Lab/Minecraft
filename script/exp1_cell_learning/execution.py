"""在实验一格子题库中逐局运行三个正式 Agent，保存真实的取送与学习记录。"""

from dataclasses import dataclass
import json

import numpy as np

from cognitivemap.agents import BasicAgent, LocationAgent, ObjectAgent
from cognitivemap.environment import DeliveryEnv, Problem, RoomMap
from script.exp1_task_selection.experiment_map import load_map
from script.organization_experiment.common import pattern
from script.world_executions.step1_run import PARAMS
from script.world_executions.worlds import CELL_FIELDS, World, make_problem


@dataclass
class ExecutionBank:
    room_map: RoomMap
    problems: dict[int, Problem]


def prepare_execution(bank):
    """按六个实际格子还原具体题；同一批 Problem 在重复间复用，reset 会复制初态。"""
    room_map = load_map()
    start = room_map.cell_ids[tuple(room_map.layout["rooms"]["L0"])]
    problems = {}
    for row in bank.itertuples(index=False):
        level0 = int(row.level0)
        if level0 in problems or int(row.start_cell) != start:
            raise ValueError(f"题号重复或玩家未处于 L0 中心格：{level0}")
        cells = tuple(int(getattr(row, field)) for field in CELL_FIELDS)
        rooms = tuple(room_map.cell_rooms[cell] for cell in cells)
        problems[level0] = make_problem(World(level0, rooms, cells), room_map)
    return ExecutionBank(room_map, problems)


def _json(value):
    return json.dumps(value, separators=(",", ":"))


def run_episodes(cache, level0_sequence, *, alpha, seed, repeat):
    """执行一个独立 repeat，包含两个连续的 block，每一行对应一个 Agent 的一局。"""
    # 每个 Agent 都获得同一题序、独立的随机流及全新初值。固定并列仅决定
    # 下层搜索和导航如何破同分，Object 与 Location 的顶层仍按 softmax 抽样。
    settings = dict(**PARAMS, beam_width=1, fixed_ties=True)
    agents = {}
    for stream, (name, cls) in enumerate(
        (("Basic", BasicAgent), ("Object", ObjectAgent), ("Location", LocationAgent)), 1
    ):
        learning = {} if name == "Basic" else dict(alpha=alpha, beta=1.0)
        agent_seed = np.random.SeedSequence([seed, repeat, stream])
        agents[name] = cls(cache.room_map, seed=agent_seed, **settings, **learning)
    env = DeliveryEnv(cache.room_map, step_cost=PARAMS["step_cost"], item_cost=PARAMS["item_cost"])

    results = []
    for trial, level0 in enumerate(level0_sequence, 1):
        problem = cache.problems[level0]
        for name, agent in agents.items():
            # 每局复位盘面与执行日志；程序 Q 属于 Agent，跨 trial 和 block 延续。
            env.reset(problem)
            agent.reset(problem)
            while not env.terminated:
                if len(env.history) >= 512:
                    raise RuntimeError(f"repeat {repeat}，trial {trial}，{name} 未在 512 步内完成题 {level0}")
                action = agent.act(env.state)
                _, _, _, info = env.step(action)
                agent.observe(info["record"])
            settlement = agent.finish_trial(learn=True)

            # 顶层程序与最终行为分别记录，后者只读环境实际收到的六次取送。
            events = [(r.action.kind, r.action.item) for r in env.history if r.action.item is not None]
            row = dict(trial=trial, level0=int(level0), agent=name, behavior=pattern(events),
                       n_steps=len(env.history), reward=env.total_reward, events=_json(events),
                       programs=None, q_before=None, q_after=None, p_package_after=None,
                       p_batch_after=None, region_returns=None)
            if name != "Basic":
                row["q_before"] = _json(settlement["q_before"])
                row["q_after"] = _json(settlement["q_after"])
            if name == "Object":
                row["programs"] = _json([agent.schema])
                row["p_package_after"], row["p_batch_after"] = agent.program_probabilities()
            elif name == "Location":
                row["programs"] = _json([call["region"] for call in agent.region_calls])
                row["region_returns"] = _json(settlement["returns"])
            results.append(row)
    return results

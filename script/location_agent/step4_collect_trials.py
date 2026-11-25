"""第4步：读取已有任务与参数，真实执行 LocationAgent 并逐步保存日志。

输入为第3步的 configuration.json 和 tasks.jsonl；输出为 trials.jsonl.gz。
每行是一局独立执行，包含逐步环境事实以及辅助解释用的 Agent 决策记录。
理论图不参与执行；第5步用环境 steps 恢复交互，用实际区域调用日志标注归属与边界。
"""

import argparse
from dataclasses import asdict
import gzip
import json
import numpy as np

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.agents import LocationAgent
from cognitivemap.environment import DeliveryEnv, Problem, RoomMap
from script.location_agent.step3_generate_tasks import parse_beam_width


def collect_trials(data_dir, beam_width=...):
    """按任务逐一重复执行并保存完整物理日志，不在采集中改变 Agent 的区域价值。

    同一任务的 repeats 局共享初始位置与目标布局，但有独立的可复现随机种子。
    复用 Agent/SR 仅为了复用固定导航计算；每局 reset 清空执行上下文，环境也独立复位。
    默认使用保存的束宽；显式传入 None 表示不剪枝。实际配置另存，不改写任务配置。
    """
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    settings = dict(shared["configuration"])
    settings.setdefault("beam_width", 1)
    if beam_width is not ...:
        settings["beam_width"] = beam_width
    settings["search_algorithm"] = "layer_synchronous_beam"
    room_map = RoomMap(shared["layout"])
    with (data_dir / "tasks.jsonl").open(encoding="utf-8") as source:
        tasks = [
            Problem(**{**row, "matches": row.get("matches", shared["matches"])}) for row in map(json.loads, source)
        ]
    agent = LocationAgent(
        room_map,
        gamma=settings["gamma"],
        arrival_reward=settings["arrival_reward"],
        alpha=settings["alpha"],
        beta=settings["beta"],
        seed=settings["agent_seed"],
        step_cost=settings["step_cost"],
        item_cost=settings["item_cost"],
        beam_width=settings["beam_width"],
    )
    (data_dir / "execution_configuration.json").write_text(
        json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # 区域 Q 在整批采集中保持配置值，观察到的图差异来自位置和真实随机选择。
    agent.q[:] = settings["initial_q"]
    with gzip.open(data_dir / "trials.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as logs:
        for task_index, problem in enumerate(tasks):
            env = DeliveryEnv(room_map, step_cost=settings["step_cost"], item_cost=settings["item_cost"])
            for repeat in range(settings["repeats"]):
                # 任务索引与重复索引直接进入种子，改变某局步数不会消耗后续局的随机序列。
                # 中间的 1 是本分析的种子分支编号，与第3步记录的规则一致。
                seed = int(np.random.SeedSequence([settings["agent_seed"], 1, task_index, repeat]).generate_state(1)[0])
                agent.rng = np.random.default_rng(seed)
                agent.reset(problem)
                env.reset(problem)
                searches = []
                # Agent 负责提出动作，环境负责实际移动、交互、状态转移和每步奖励。
                while not env.terminated:
                    previous_decisions = len(agent.decisions)
                    action = agent.act(env.state)
                    if len(agent.decisions) != previous_decisions:
                        searches.append(
                            dict(step=len(env.history), region=agent.region, room=agent.room, **agent.planning)
                        )
                    _, _, _, info = env.step(action)
                    agent.observe(info["record"])
                # 显式关闭最后一个区域调用，但 learn=False 不把本局反馈写回 Q。
                settlement = agent.finish_trial(learn=False)
                assert np.array_equal(agent.q, settings["initial_q"])
                # 环境步骤只保存物理事实；实际程序身份与半开步骤区间由 Agent 单独记录。
                steps = [asdict(record) for record in env.history]
                # 候选和选择只作诊断，不在重建时补充没有真实发生的节点或边。
                logs.write(
                    json.dumps(
                        {
                            "trial_id": f"{problem.name}_repeat_{repeat + 1:02d}",
                            "task_id": problem.name,
                            "repeat": repeat,
                            "seed": seed,
                            "beam_width": settings["beam_width"],
                            "terminated": env.terminated,
                            "total_steps": len(steps),
                            "total_cost": env.total_cost,
                            "total_reward": env.total_reward,
                            "steps": steps,
                            "selections": agent.selections,
                            "decisions": agent.decisions,
                            "searches": searches,
                            "region_calls": agent.region_calls,
                            "action_schemas": agent.action_schemas,
                            "settlement": settlement,
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            if (task_index + 1) % 20 == 0 or task_index + 1 == len(tasks):
                print(
                    f"Location真实执行：{task_index + 1}/{len(tasks)}个任务，"
                    f"{(task_index + 1) * settings['repeats']}局",
                    flush=True,
                )


def main():
    """从同一分析数据目录读取固定配置并采集真实执行；不重采样任务、不重算理论图。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/location_cognitive_map/cyclic")
    parser.add_argument(
        "--beam-width",
        type=parse_beam_width,
        default=...,
        help="覆盖配置中的搜索束宽（配置默认1）；none表示不剪枝",
    )
    args = parser.parse_args()
    collect_trials(args.data_dir, beam_width=args.beam_width)
    print("真实执行日志已保存：", args.data_dir)


if __name__ == "__main__":
    main()

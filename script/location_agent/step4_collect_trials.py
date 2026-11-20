"""第4步：读取已有任务与参数，真实执行 LocationAgent 并逐步保存日志。

输入为第3步的 configuration.json 和 tasks.jsonl；输出为 trials.jsonl.gz。
每行是一局独立执行，包含逐步环境事实以及辅助解释用的 Agent 决策记录。
理论图不参与执行；第5步重建认知地图时只依靠环境 steps，不拿内部选择代替事实。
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

from cognitivemap.delivery import DeliveryEnv, Domain, LocationAgent, Problem, RoomMap


def collect_trials(data_dir):
    """按任务逐一重复执行并保存完整物理日志，不在采集中改变 Agent 的区域价值。

    同一任务的 repeats 局共享初始位置与目标布局，但有独立的可复现随机种子。
    复用 Agent/SR 仅为了复用固定导航计算；每局 reset 清空执行上下文，环境也独立复位。
    """
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    settings = shared["configuration"]
    room_map, domain = RoomMap(shared["layout"]), Domain(shared["matches"])
    with (data_dir / "tasks.jsonl").open(encoding="utf-8") as source:
        tasks = [Problem(**row) for row in map(json.loads, source)]
    agent = LocationAgent(
        room_map,
        gamma=settings["gamma"],
        arrival_reward=settings["arrival_reward"],
        alpha=settings["alpha"],
        beta=settings["beta"],
        seed=settings["agent_seed"],
    )
    # 区域 Q 在整批采集中保持配置值，观察到的图差异来自位置和真实随机选择。
    agent.q[:] = settings["initial_q"]
    with gzip.open(data_dir / "trials.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as logs:
        for task_index, problem in enumerate(tasks):
            env = DeliveryEnv(
                room_map, domain, problem, step_cost=settings["step_cost"], item_cost=settings["item_cost"]
            )
            for repeat in range(settings["repeats"]):
                # 任务索引与重复索引直接进入种子，改变某局步数不会消耗后续局的随机序列。
                # 中间的 1 是本分析的种子分支编号，与第3步记录的规则一致。
                seed = int(np.random.SeedSequence([settings["agent_seed"], 1, task_index, repeat]).generate_state(1)[0])
                agent.rng = np.random.default_rng(seed)
                agent.reset()
                env.reset()
                # Agent 负责提出动作，环境负责实际移动、交互、状态转移和每步奖励。
                while not env.terminated:
                    env.step(agent.act(env))
                # 显式关闭最后一个区域调用，但 learn=False 不把本局反馈写回 Q。
                settlement = agent.finish_trial(env, learn=False)
                assert np.array_equal(agent.q, settings["initial_q"])
                # StepRecord 是后续经验重建的事实来源：含前后状态、所属区域、物理动作和反馈。
                # execution_inputs 额外标明指定区域与实际移动域：尚在区域外时会先用全图接近。
                steps = []
                for record in env.history:
                    payload = asdict(record)
                    payload["action"] = record.action.name
                    payload["execution_inputs"] = {
                        "navigation_domain": record.region,
                        "active_domain": record.movement_region,
                        "carried_items": sorted(
                            item for item, progress in record.state["progress"].items() if progress == 1
                        ),
                    }
                    steps.append(payload)
                # 每局一行便于流式读取。selections/decisions/region_calls 只作后验诊断，
                # 不在重建时用来补充日志没有真实出现的节点或边。
                logs.write(
                    json.dumps(
                        {
                            "trial_id": f"{problem.name}_repeat_{repeat + 1:02d}",
                            "task_id": problem.name,
                            "repeat": repeat,
                            "seed": seed,
                            "terminated": env.terminated,
                            "total_steps": len(steps),
                            "total_cost": env.total_cost,
                            "total_reward": env.total_reward,
                            "steps": steps,
                            "selections": agent.selections,
                            "decisions": agent.decisions,
                            "region_calls": agent.region_calls,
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
    args = parser.parse_args()
    collect_trials(args.data_dir)
    print("真实执行日志已保存：", args.data_dir)


if __name__ == "__main__":
    main()

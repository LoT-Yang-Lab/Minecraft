"""步骤4：按步骤3的任务与参数真实执行 ObjectAgent，保存原始轨迹。

仅读取 configuration.json、tasks.jsonl，写入 trials.jsonl.gz；不读取理论图。
默认每题重复3次，局内按固定程序执行，整个采集过程保持两个共享 Q 不变。
两种程序均在每次真实取送交互后重新搜索剩余C/D路径，候选只记录单段cost。
本步骤产生步骤5经验重建的外部证据；首次完整流程为3→2→4→5→6。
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

from cognitivemap.agents import ObjectAgent
from cognitivemap.environment import DeliveryEnv, Problem, RoomMap


def collect_trials(data_dir):
    """逐题逐次复位环境并执行到成功，将每个物理步骤和终局反馈写为一行记录。

    reset 只清理本局执行状态，不会清除共享 Q 或 SR 缓存；finish_trial 的
    learn=False 则保证即使完成成功也不学习。采集记录含内部选择以便核对，
    但步骤5的经验边必须独立从 steps 重建，不可直接读取内部 schema 来建图。
    """
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    settings = shared["configuration"]
    room_map = RoomMap(shared["layout"])
    agent = ObjectAgent(
        room_map,
        gamma=settings["gamma"],
        arrival_reward=settings["arrival_reward"],
        step_cost=settings["step_cost"],
        item_cost=settings["item_cost"],
        alpha=settings["alpha"],
        beta=settings["beta"],
        beam_width=settings["beam_width"],
    )
    agent.q[:] = settings["initial_q"]
    with (
        (data_dir / "tasks.jsonl").open(encoding="utf-8") as task_file,
        gzip.open(data_dir / "trials.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as output,
    ):
        for task_index, payload in enumerate(map(json.loads, task_file)):
            problem = Problem(**payload)
            env = DeliveryEnv(room_map, step_cost=settings["step_cost"], item_cost=settings["item_cost"])
            for repeat in range(settings["repeats"]):
                # 为“基础种子、任务序号、重复序号”确定独立随机流，保证同配置可复现。
                # 随机性用于开局 softmax 和并列候选；不会按先前覆盖情况重抽种子。
                seed = int(np.random.SeedSequence([settings["agent_seed"], task_index, repeat]).generate_state(1)[0])
                agent.rng = np.random.default_rng(seed)
                agent.reset(problem)
                env.reset(problem)
                while not env.terminated:
                    # act 提供一个物理动作，step 执行并保存真实前后状态、成本和 reward。
                    _, _, _, info = env.step(agent.act(env.state))
                    agent.observe(info["record"])
                settlement = agent.finish_trial(learn=False)
                assert np.array_equal(agent.q, settings["initial_q"])
                # 每条记录仅保留实际状态、动作与反馈；Agent 的规划另存。
                steps = [asdict(record) for record in env.history]
                trial = {
                    "trial_id": f"{problem.name}_repeat_{repeat + 1:02d}",
                    "task_id": problem.name,
                    "repeat": repeat,
                    "seed": seed,
                    "beam_width": settings["beam_width"],
                    "terminated": env.terminated,
                    "total_steps": len(steps),
                    "total_cost": env.total_cost,
                    "total_reward": env.total_reward,
                    # 内部选择仅供独立核对，步骤5只按steps推断经验图。
                    "recorded_schema": agent.schema,
                    "selection": agent.selection,
                    "settlement": settlement,
                    "steps": steps,
                    "action_schemas": agent.action_schemas,
                    "decisions": agent.decisions,
                }
                output.write(json.dumps(trial, ensure_ascii=False, separators=(",", ":")) + "\n")
            if (task_index + 1) % 100 == 0 or task_index + 1 == settings["tasks"]:
                print(
                    f"Object真实执行：{task_index + 1}/{settings['tasks']}个任务，{(task_index + 1) * settings['repeats']}局",
                    flush=True,
                )


def main():
    """定位已准备好的数据目录，运行采集；不会重生成任务或覆盖理论文件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/object_agent/cognitive_map")
    args = parser.parse_args()
    collect_trials(args.data_dir)


if __name__ == "__main__":
    main()

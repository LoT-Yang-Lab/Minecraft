"""步骤4：按步骤3的任务与参数真实执行 ObjectAgent，保存原始轨迹。

仅读取 configuration.json、tasks.jsonl，写入 trials.jsonl.gz；不读取理论图。
默认每题重复3次，局内按固定程序执行，整个采集过程保持两个共享 Q 不变。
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

from cognitivemap.delivery import DeliveryEnv, Domain, ObjectAgent, Problem, RoomMap


def collect_trials(data_dir):
    """逐题逐次复位环境并执行到成功，将每个物理步骤和终局反馈写为一行记录。

    reset 只清理本局执行状态，不会清除共享 Q 或 SR 缓存；finish_trial 的
    learn=False 则保证即使完成成功也不学习。采集记录含内部选择以便核对，
    但步骤5的经验边必须独立从 steps 重建，不可直接读取内部 schema 来建图。
    """
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    settings = shared["configuration"]
    room_map, domain = RoomMap(shared["layout"]), Domain(shared["matches"])
    agent = ObjectAgent(
        room_map,
        gamma=settings["gamma"],
        arrival_reward=settings["arrival_reward"],
        alpha=settings["alpha"],
        beta=settings["beta"],
    )
    agent.q[:] = settings["initial_q"]
    with (
        (data_dir / "tasks.jsonl").open(encoding="utf-8") as task_file,
        gzip.open(data_dir / "trials.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as output,
    ):
        for task_index, payload in enumerate(map(json.loads, task_file)):
            problem = Problem(**payload)
            env = DeliveryEnv(
                room_map, domain, problem, step_cost=settings["step_cost"], item_cost=settings["item_cost"]
            )
            for repeat in range(settings["repeats"]):
                # 为“基础种子、任务序号、重复序号”确定独立随机流，保证同配置可复现。
                # 随机性用于开局 softmax 和并列候选；不会按先前覆盖情况重抽种子。
                seed = int(np.random.SeedSequence([settings["agent_seed"], task_index, repeat]).generate_state(1)[0])
                agent.rng = np.random.default_rng(seed)
                agent.reset()
                env.reset()
                while not env.terminated:
                    # act 提供一个物理动作，step 执行并保存真实前后状态、成本和 reward。
                    env.step(agent.act(env))
                settlement = agent.finish_trial(env, learn=False)
                assert np.array_equal(agent.q, settings["initial_q"])
                # 原始状态和动作足以重建经验转移；附加执行域/负载只供独立核对。
                # action 枚举转为名称后才写 JSON，步骤6读回时会恢复为枚举对象。
                steps = []
                for record in env.history:
                    step = asdict(record)
                    step["action"] = record.action.name
                    step["execution_inputs"] = {
                        "navigation_domain": record.region,
                        "active_domain": record.movement_region,
                        "carried_items": sorted(
                            item for item, progress in record.state["progress"].items() if progress == 1
                        ),
                    }
                    steps.append(step)
                # 每行是一局完整的自包含记录；同一题的重复局连续写入，供步骤5分组读取。
                trial = {
                    "trial_id": f"{problem.name}_repeat_{repeat + 1:02d}",
                    "task_id": problem.name,
                    "repeat": repeat,
                    "seed": seed,
                    "terminated": env.terminated,
                    "total_steps": len(steps),
                    "total_cost": env.total_cost,
                    "total_reward": env.total_reward,
                    # 内部选择仅供独立核对，步骤5只按steps推断经验图。
                    "recorded_schema": agent.schema,
                    "selection": agent.selection,
                    "settlement": settlement,
                    "steps": steps,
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
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/object_cognitive_map")
    args = parser.parse_args()
    collect_trials(args.data_dir)


if __name__ == "__main__":
    main()

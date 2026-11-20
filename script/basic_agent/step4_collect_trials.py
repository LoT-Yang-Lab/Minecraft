"""步骤4：只读取既有任务与参数，真实执行 Basic 并保存逐步日志。

输入为步骤3的 configuration.json 和 tasks.jsonl；输出为一行一局的
trials.jsonl.gz。每题执行配置的repeats次，行为来自真实act/step循环，
不读取理论图、不用理论边补全记录。Basic没有程序 Q 或学习更新。
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from dataclasses import asdict
import gzip

import numpy as np

from cognitivemap.delivery import BasicAgent, DeliveryEnv, Domain, Problem, RoomMap


def collect_trials(data_dir):
    """执行 data_dir 中的全部任务，写出逐步日志并返回实际执行局数。

    地图、规则和导航缓存跨局复用；每次重复均重置环境、Agent执行上下文
    和随机数发生器。每局日志包含原始前后状态、操作完成标记、动作、成本
    与奖励，步骤5可直接依据这些外部记录重建宏边，而不必读取Agent决策。
    """
    shared = json.loads((data_dir / "configuration.json").read_text(encoding="utf-8"))
    settings = shared["configuration"]
    room_map, domain = RoomMap(shared["layout"]), Domain(shared["matches"])
    agent = BasicAgent(room_map, gamma=settings["gamma"], arrival_reward=settings["arrival_reward"])
    with (
        (data_dir / "tasks.jsonl").open(encoding="utf-8") as task_file,
        gzip.open(data_dir / "trials.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as output,
    ):
        count = 0
        for task_index, payload in enumerate(map(json.loads, task_file)):
            problem = Problem(**payload)
            env = DeliveryEnv(
                room_map, domain, problem, step_cost=settings["step_cost"], item_cost=settings["item_cost"]
            )
            for repeat in range(settings["repeats"]):
                # 总种子、任务序号、重复序号共同决定本局随机流：每局可复现，
                # 同一任务的多次执行可在成本并列或导航方向并列时走不同分支。
                seed = int(np.random.SeedSequence([settings["agent_seed"], task_index, repeat]).generate_state(1)[0])
                agent.rng = np.random.default_rng(seed)
                agent.reset()
                env.reset()
                while not env.terminated:
                    # act负责选目标/方向；只有step推进物理盘面和真实reward。
                    env.step(agent.act(env))
                steps = []
                for record in env.history:
                    # dataclass转字典后将动作枚举写成名称，便于直接阅读JSON。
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
                # execution_inputs明确本步导航域和交互前负载，保留核对成本
                # 所需的上下文；它们是执行记录，不是额外的理论路径或标签。
                trial = {
                    "trial_id": f"{problem.name}_repeat_{repeat + 1:02d}",
                    "task_id": problem.name,
                    "repeat": repeat,
                    "seed": seed,
                    "terminated": env.terminated,
                    "total_steps": len(steps),
                    "total_cost": env.total_cost,
                    "total_reward": env.total_reward,
                    "steps": steps,
                }
                output.write(json.dumps(trial, ensure_ascii=False, separators=(",", ":")) + "\n")
                count += 1
            # 进度中的“题”是不同任务数，“局”还包含每题的重复执行。
            if (task_index + 1) % 100 == 0 or task_index + 1 == settings["tasks"]:
                print(f"真实执行：{task_index + 1}/{settings['tasks']}题，{count}局", flush=True)
    return count


def main():
    """读取统一数据目录的固定配置，采集真实日志；不在此处重新设定参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/basic_cognitive_map")
    args = parser.parse_args()
    count = collect_trials(args.data_dir)
    print(f"已保存{count}局真实日志：{args.data_dir / 'trials.jsonl.gz'}")


if __name__ == "__main__":
    main()

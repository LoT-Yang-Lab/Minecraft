"""步骤4：只读取既有任务与参数，真实执行 Basic 并保存逐步日志。"""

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
    """按配置独立重复执行任务，保存物理步骤；不读取或生成理论图。"""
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
                seed = int(np.random.SeedSequence([settings["agent_seed"], task_index, repeat]).generate_state(1)[0])
                agent.rng = np.random.default_rng(seed)
                agent.reset()
                env.reset()
                while not env.terminated:
                    env.step(agent.act(env))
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
            if (task_index + 1) % 100 == 0 or task_index + 1 == settings["tasks"]:
                print(f"真实执行：{task_index + 1}/{settings['tasks']}题，{count}局", flush=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/basic_cognitive_map")
    args = parser.parse_args()
    count = collect_trials(args.data_dir)
    print(f"已保存{count}局真实日志：{args.data_dir / 'trials.jsonl.gz'}")


if __name__ == "__main__":
    main()

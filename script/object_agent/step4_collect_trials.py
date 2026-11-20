"""步骤4：读取固定任务与参数，执行ObjectAgent并保存完整物理日志。"""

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
    """按已保存配置真实执行，冻结Q，不读取理论图。"""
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
                seed = int(np.random.SeedSequence([settings["agent_seed"], task_index, repeat]).generate_state(1)[0])
                agent.rng = np.random.default_rng(seed)
                agent.reset()
                env.reset()
                while not env.terminated:
                    env.step(agent.act(env))
                settlement = agent.finish_trial(env, learn=False)
                assert np.array_equal(agent.q, settings["initial_q"])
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/object_cognitive_map")
    args = parser.parse_args()
    collect_trials(args.data_dir)


if __name__ == "__main__":
    main()

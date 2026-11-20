"""第四步：读取已有任务与参数，真实执行 LocationAgent 并逐步保存日志。"""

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
    """只执行已保存的任务；关闭学习，所有 trial 的区域 Q 保持初始值。"""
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
    agent.q[:] = settings["initial_q"]
    with gzip.open(data_dir / "trials.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as logs:
        for task_index, problem in enumerate(tasks):
            env = DeliveryEnv(
                room_map, domain, problem, step_cost=settings["step_cost"], item_cost=settings["item_cost"]
            )
            for repeat in range(settings["repeats"]):
                seed = int(np.random.SeedSequence([settings["agent_seed"], 1, task_index, repeat]).generate_state(1)[0])
                agent.rng = np.random.default_rng(seed)
                agent.reset()
                env.reset()
                while not env.terminated:
                    env.step(agent.act(env))
                settlement = agent.finish_trial(env, learn=False)
                assert np.array_equal(agent.q, settings["initial_q"])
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/location_cognitive_map/cyclic")
    args = parser.parse_args()
    collect_trials(args.data_dir)
    print("真实执行日志已保存：", args.data_dir)


if __name__ == "__main__":
    main()

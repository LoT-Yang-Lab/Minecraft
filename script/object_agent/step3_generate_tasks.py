"""步骤3：直接生成Object专用任务及整次分析的固定参数，不读取Basic的结果。"""

import argparse
import hashlib
import json

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.delivery import Domain, RoomMap
from script.basic_agent.step3_generate_tasks import generate_tasks


def prepare_tasks(args):
    """生成任务和全程固定参数；同seed与Basic生成完全相同的任务。"""
    layout = json.loads(args.layout.read_text(encoding="utf-8"))
    tasks = generate_tasks(RoomMap(layout), args.tasks, args.task_seed)
    task_bytes = "".join(json.dumps(task.to_dict(), ensure_ascii=False) + "\n" for task in tasks).encode("utf-8")
    configuration = {
        "agent": "Object-oriented",
        "tasks": len(tasks),
        "repeats": args.repeats,
        "task_seed": args.task_seed,
        "tasks_sha256": hashlib.sha256(task_bytes).hexdigest(),
        "agent_seed": args.seed,
        "alpha": args.alpha,
        "beta": args.beta,
        "gamma": args.gamma,
        "arrival_reward": args.arrival_reward,
        "initial_q": [0.0, 0.0],
        "learning": False,
        "step_cost": args.step_cost,
        "item_cost": args.item_cost,
        "beam_width": 1,
        "schema_probabilities": [0.5, 0.5],
        "sampling": "与Basic共用直接随机生成规则；固定L0中心，外围六对象格子互异，允许同房间；独立保存Object任务和日志",
        "graph_scale": "程序约束下的单次取件/送件边界；Package和Batch分别保存完整上下文",
        "schema_inference": "经验图仅按完整6事件序列辨认程序；不读取内部schema或候选补边",
    }
    args.data_dir.mkdir(parents=True, exist_ok=True)
    (args.data_dir / "tasks.jsonl").write_bytes(task_bytes)
    (args.data_dir / "configuration.json").write_text(
        json.dumps(
            {"configuration": configuration, "layout": layout, "matches": Domain().matches},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Object任务已生成：{len(tasks)}个，每题{args.repeats}次；数据：{args.data_dir}")
    return configuration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, default=ROOT / "data/maps/rooms_pddl_001/grid_layout.json")
    parser.add_argument("--tasks", type=int, default=1000)
    parser.add_argument("--task-seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--arrival-reward", type=float, default=1.0)
    parser.add_argument("--step-cost", type=float, default=0.1)
    parser.add_argument("--item-cost", type=float, default=0.0)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/object_cognitive_map")
    args = parser.parse_args()
    prepare_tasks(args)


if __name__ == "__main__":
    main()

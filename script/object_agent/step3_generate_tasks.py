"""步骤3：先生成 Object 专用任务与固定参数，作为批量分析的共同输入。

读取地图 grid_layout.json，写入 data/object_cognitive_map/configuration.json
与 tasks.jsonl。此步骤不执行 Agent、不计算理论图、不按认知图覆盖率筛选任务。
复用 Basic 的随机采样函数，因此同地图、同种子得到相同任务，但不读取 Basic
的任务文件或执行日志。后续顺序为2生成理论→4真实执行→5重建比较→6画图。
"""

import argparse
import hashlib
import json

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.environment import RoomMap
from script.basic_agent.step3_generate_tasks import generate_tasks


def prepare_tasks(args):
    """生成独立保存的任务，固定所有执行参数，并记录任务文件的校验摘要。

    采样时玩家固定在中心 L0，六个对象从外围格子无放回放置，可在同一房间
    占不同格子；仅排除六对象位置完全重复的任务，不施加收益或程序偏好条件。
    """
    layout = json.loads(args.layout.read_text(encoding="utf-8"))
    tasks = generate_tasks(RoomMap(layout), args.tasks, args.task_seed)
    # 对即将实际写盘的字节做 SHA256；可据此核实理论和真实执行使用的是同一批题。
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
        # 两个 Q 跨任务共享，但本认知地图实验全程冻结为零，因此开局概率各为1/2。
        # alpha 一并保存用于记录模型设置；learning=False 时不会据奖励更新参数。
        "initial_q": [0.0, 0.0],
        "learning": False,
        "step_cost": args.step_cost,
        "item_cost": args.item_cost,
        "beam_width": args.beam_width,
        "schema_probabilities": [0.5, 0.5],
        "sampling": "与Basic共用直接随机生成规则；固定L0中心，外围六对象格子互异，允许同房间；独立保存Object任务和日志",
        "graph_scale": "程序约束下的单次取件/送件边界；Package和Batch分别保存完整上下文",
        "planning": "两程序均以单次取件/送件为搜索边，每次交互后重搜；Package有携带件先送；Batch先全取再全送",
        "cost_fields": "仅cost：源状态负载下，导航到目标并执行一次取件或送件的SR期望成本",
        "policy_support_applicable": args.beam_width == 1,
        "schema_inference": "经验图仅按完整6事件序列辨认程序；不读取内部schema或候选补边",
    }
    # 只写本 Agent 的输入数据；步骤2和步骤4随后都从这里读取同一份配置与任务。
    args.data_dir.mkdir(parents=True, exist_ok=True)
    (args.data_dir / "tasks.jsonl").write_bytes(task_bytes)
    (args.data_dir / "configuration.json").write_text(
        json.dumps(
            {"configuration": configuration, "layout": layout, "matches": tasks[0].matches},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Object任务已生成：{len(tasks)}个，每题{args.repeats}次；数据：{args.data_dir}")
    return configuration


def main():
    """集中指定采样数量、两种随机种子及执行参数；默认生成1000题，每题3次。"""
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
    parser.add_argument("--beam-width", default="1", help="每层保留的候选路径数；all表示逐层不剪枝")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/object_cognitive_map")
    args = parser.parse_args()
    try:
        args.beam_width = None if args.beam_width.lower() == "all" else int(args.beam_width)
    except ValueError:
        parser.error("--beam-width必须为正整数或all")
    if args.beam_width is not None and args.beam_width < 1:
        parser.error("--beam-width必须为正整数或all")
    prepare_tasks(args)


if __name__ == "__main__":
    main()

"""历史分析专用：单目标锁定 SR 的快速执行与数据工具。"""

import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from cognitivemap.legacy_agent import HRLAgent, MetaController, build_schema_features
from cognitivemap.task import DeliveryEnv

SPLITS = ("train", "validation", "test")
CLASSES = ("package", "free")



def build_navigation_routes(sr):
    """压缩固定 SR 的唯一动作链；遇到随机分支立即停止。"""
    count = len(sr.neighbors)
    ends = np.empty((count, count), dtype=np.int64)
    lengths = np.zeros((count, count), dtype=np.int64)
    choices = [[sr.neighbors[x][sr.action_probs[x][g] > 0] for g in range(count)] for x in range(count)]
    for x in range(count):
        for g in range(count):
            current = x
            while current != g and len(choices[current][g]) == 1:
                current = int(choices[current][g][0])
                lengths[x, g] += 1
            ends[x, g] = current
    return ends, lengths


def sample_navigation(sr, routes, player_pos, target_pos):
    """执行相同 SR 策略并返回实际移动步数，保留逐步执行的随机数消耗。"""
    ends, lengths = routes
    steps, current = 0, player_pos
    while current != target_pos:
        length = int(lengths[current, target_pos])
        if length:
            # Generator.choice(..., p=...) 每步消耗一个均匀随机数，即使只有一个合法动作。
            sr.rng.random(length)
            steps += length
            current = int(ends[current, target_pos])
        if current != target_pos:
            current = sr.get_action({"player_pos": current}, target_pos)
            steps += 1
    return steps


def run_episode(agent, env, task, routes, learn=True, schema=None, features=None):
    """用真实 Agent 选择目标和交互；仅省去唯一动作链中的重复 Python 调用。"""
    env.start_pos, env.targets = task["start_pos"], task["targets"]
    obs, _ = env.reset()
    agent.reset(env, schema=schema, features=features)
    events = []
    while True:
        action = agent.get_action(obs)
        if action != DeliveryEnv.Action.INTERACT:
            obs, reward, done, _, _ = env.step(action)
            agent.update(reward, obs, done, learn=learn)
            target = env.targets[agent.goal]
            steps = sample_navigation(agent.sr, routes, env.player_pos, target)
            env.player_pos = target
            env.step_count += steps
            agent.reward -= steps * (1 if agent.reward_mode == "movement" else env.step_cost)
            agent.steps += steps
            agent.movement_steps += steps
            obs = env._get_obs()
            action = agent.get_action(obs)
        obs, reward, done, _, info = env.step(action)
        record = agent.update(reward, obs, done, learn=learn)
        events.append(info["event"])
        if done:
            return {**record, "events": " ".join(events)}


def load_tasks(path, env):
    cells = {tuple(cell): i for i, cell in enumerate(env.cells)}
    with Path(path).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    tasks = []
    for row in rows:
        positions = {
            name: cells[int(row[f"{name}_row"]), int(row[f"{name}_col"])]
            for name in ("player", "A1", "A2", "A3", "B1", "B2", "B3")
        }
        tasks.append({
            "row": row,
            "start_pos": positions.pop("player"),
            "targets": positions,
        })
    return tasks


def evaluate(weights, env, tasks, routes, sr, repeats, seed, cognitive_cost=0.02):
    """独立随机数、固定公共任务、关闭学习，不触碰训练 Agent 的状态。"""
    meta = MetaController(weights=weights, library="all", selection_policy="argmax",
                          rng=np.random.default_rng([seed, 11]))
    test_sr = copy.copy(sr)
    test_sr.rng = np.random.default_rng([seed, 12])
    agent = HRLAgent(meta, test_sr, cognitive_cost=cognitive_cost)
    rows = []
    for task in tasks:
        for repeat in range(repeats):
            task_id = int(task["row"]["task_id"])
            meta.rng = np.random.default_rng([seed, 11, task_id, repeat])
            test_sr.rng = np.random.default_rng([seed, 12, task_id, repeat])
            record = run_episode(agent, env, task, routes, learn=False)
            rows.append({
                "task_id": task_id,
                "source_class": task["row"]["class"],
                "repeat": repeat + 1,
                "schema": record["schema"],
                "reward": record["reward"],
                "steps": record["steps"],
                "cognitive_penalty": record["cognitive_penalty"],
                "events": record["events"],
            })
    return rows


def _read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_sources(data_dir, cognitive_cost, step_cost):
    """检查成本定义和冻结任务的布局隔离，并记录原始文件校验和。"""
    data_dir = Path(data_dir)
    source = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    lower, upper = source["cost_range"]
    if not lower <= cognitive_cost <= upper:
        raise ValueError(f"cognitive_cost 必须位于源数据 cost_range [{lower}, {upper}] 内")
    if not np.isclose(step_cost, source["step_cost"], rtol=0, atol=1e-12):
        raise ValueError("step_cost 必须等于源数据 summary.json 的 step_cost")
    split = json.loads((data_dir / "split.json").read_text(encoding="utf-8"))
    rows = {part: _read_csv(data_dir / f"{part}.csv") for part in SPLITS}
    layouts, task_ids = {}, {}
    for part, current in rows.items():
        if not current:
            raise ValueError(f"{part}.csv 为空")
        layouts[part] = {int(row["layout_id"]) for row in current}
        task_ids[part] = {row["task_id"] for row in current}
        if len(task_ids[part]) != len(current):
            raise ValueError(f"{part}.csv 有重复 task_id")
        if not layouts[part] <= set(split[f"{part}_layout_ids"]):
            raise ValueError(f"{part}.csv 的 layout_id 与 split.json 不一致")
        if any(row.get("split", part) != part for row in current):
            raise ValueError(f"{part}.csv 的 split 字段不一致")
    checks = {}
    for i, first in enumerate(SPLITS):
        for second in SPLITS[i + 1:]:
            key = f"{first}_{second}"
            checks[key] = {
                "layout_overlap_count": len(layouts[first] & layouts[second]),
                "task_overlap_count": len(task_ids[first] & task_ids[second]),
            }
            if any(checks[key].values()):
                raise ValueError(f"{key} 存在跨集合的 layout_id 或 task_id")
    names = ("train.csv", "validation.csv", "test.csv", "grid_layout.json", "split.json", "summary.json")
    hashes = {name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest() for name in names}
    for name, expected in source.get("output_sha256", {}).items():
        if name in hashes and hashes[name] != expected:
            raise ValueError(f"{name} 与源 summary.json 的冻结校验和不一致")
    return rows, source, hashes, checks


def select_balanced_tasks(tasks, per_class=None, seed=0, classes=CLASSES):
    """从指定来源类别均衡、无放回取样；默认只选 Package/Free。"""
    pools = {kind: [task for task in tasks if task["row"]["class"] == kind] for kind in classes}
    sizes = [len(pool) for pool in pools.values()]
    if per_class is None:
        if not sizes[0] or len(set(sizes)) != 1:
            raise ValueError("冻结任务的指定类别数量必须相等且非零，或指定 per_class")
        per_class = sizes[0]
    if per_class <= 0 or any(size < per_class for size in sizes):
        raise ValueError(f"每类取样数 {per_class} 超出可用数量 {dict(zip(classes, sizes))}")
    rng = np.random.default_rng(seed)
    selected = []
    for kind in classes:
        pool = pools[kind]
        selected.extend(pool[int(index)] for index in rng.permutation(len(pool))[:per_class])
    return selected


def prepare_features(tasks, env, cognitive_cost, feature_set="relations9"):
    """按指定特征组从任务坐标构造入口特征。"""
    return np.asarray([build_schema_features(env.distances, task["targets"], (0, 0, 0),
                                            cognitive_cost, feature_set=feature_set) for task in tasks])


def choice_probs(meta, features):
    """最大预测收益的并列模式均分概率，不消耗任何随机数。"""
    values = meta.get_values(features)
    best = np.isclose(values, values.max(axis=1, keepdims=True), rtol=0, atol=1e-10)
    return values, best / best.sum(axis=1, keepdims=True)

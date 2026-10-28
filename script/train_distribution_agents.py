"""相同三模式 Agent 在三种均衡训练经历上学习，并在公共测试集比较。"""

import argparse
import copy
import csv
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cognitivemap.agent import (HRLAgent, MetaController, SCHEMAS, SCHEMA_UNITS,
                                SRController, build_schema_features, build_value_features)
from cognitivemap.task import DeliveryEnv


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/maps/rooms_center_001/training_datasets"
DATASETS = ("free_package", "free_batch", "all")
FEATURES = ("bias", "CA", "CB", "CP", "cognitive_cost")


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


def run_episode(agent, env, task, routes, learn=True, schema=None):
    """用真实 Agent 选择目标和交互；仅省去唯一动作链中的重复 Python 调用。"""
    env.start_pos, env.targets = task["start_pos"], task["targets"]
    obs, _ = env.reset()
    agent.reset(env, schema=schema)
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
            agent.reward -= steps * env.step_cost
            agent.steps += steps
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


def evaluate(weights, env, tasks, routes, sr, repeats, seed, cognitive_cost=0.02, value_model="linear"):
    """独立随机数、固定公共任务、关闭学习，不触碰训练 Agent 的状态。"""
    meta = MetaController(weights=weights, library="all", selection_policy="argmax", value_model=value_model,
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


def _write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_training(data_dir, output_dir, epochs=50, seed=0, eval_repeats=10, cognitive_cost=0.02, eval_path=None):
    """三个全能力 Agent 独立零初始化；只根据自身实际执行的整局收益拟合。"""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    evaluation_path = Path(eval_path) if eval_path is not None else Path("common_test.csv")
    if not evaluation_path.is_absolute():
        evaluation_path = data_dir / evaluation_path
    layout_path = data_dir.parent / "grid_layout.json"
    with evaluation_path.open(encoding="utf-8", newline="") as file:
        first = next(csv.DictReader(file))
    env = DeliveryEnv(layout_path, first, completion_bonus=100, step_cost=0.1)
    sr = SRController(action_cost=0.1, rng=np.random.default_rng([seed, 2]))
    sr.reset(env.neighbors)
    routes = build_navigation_routes(sr)
    test_tasks = load_tasks(evaluation_path, env)
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation, all_weights, datasets = [], [], {}
    parameters = {
        "epochs": epochs, "seed": seed, "eval_repeats": eval_repeats,
        "library": "all", "schemas": list(SCHEMAS), "features": list(FEATURES),
        "step_cost": 0.1, "cognitive_cost": cognitive_cost, "completion_bonus": 100,
        "evaluation_path": str(evaluation_path.resolve()),
        "cognitive_units": SCHEMA_UNITS, "navigation_action_cost": sr.action_cost,
        "navigation_goal_reward": sr.goal_reward,
        "training_script": str(Path(__file__).resolve()),
        "training_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "script_version": 1,
        "selection_policy": "ucb", "epsilon": 0.1, "beta": 100.0,
        "ridge": 0.001, "gamma_sr": sr.gamma,
        "fit_rule": "每 epoch 对累计自身实际执行的收益做 ridge 回归；未执行模式没有奖励标签",
        "intercept_rule": f"认知成本恒为{cognitive_cost:g}，bias和cost列共线；比较有效截距 w_bias+{cognitive_cost:g}*w_cognitive_cost",
        "navigation_rule": "固定 SR 最大Q并列均匀；唯一动作链压缩保留实际步数与逐步随机数消耗",
        "evaluation_rule": "每5epoch及初始/最终使用同一评估任务集、固定独立种子、argmax、关闭学习",
    }
    start = time.perf_counter()
    for name in DATASETS:
        folder = output_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        tasks = load_tasks(data_dir / f"{name}.csv", env)
        meta = MetaController(library="all", rng=np.random.default_rng([seed, 1]))
        train_sr = copy.copy(sr)
        train_sr.rng = np.random.default_rng([seed, 2])
        agent = HRLAgent(meta, train_sr, cognitive_cost=cognitive_cost)
        order_rng = np.random.default_rng([seed, 3])
        history, weight_epochs, weight_values, test_rows = [], [0], [meta.weights.copy()], []
        sample_fields = ["epoch", "task_id", "layout_id", "trial_id", "source_class", "schema",
                         *FEATURES, "reward", "steps", "cognitive_penalty", "predicted", "prediction_error"]
        with (folder / "training_samples.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=sample_fields)
            writer.writeheader()
            for epoch in range(epochs + 1):
                if epoch:
                    rewards, steps, counts = [], [], {schema: 0 for schema in SCHEMAS}
                    for index in order_rng.permutation(len(tasks)):
                        task = tasks[int(index)]
                        record = run_episode(agent, env, task, routes)
                        counts[record["schema"]] += 1
                        rewards.append(record["reward"])
                        steps.append(record["steps"])
                        writer.writerow({
                            "epoch": epoch,
                            **{key: task["row"][key] for key in ("task_id", "layout_id", "trial_id")},
                            "source_class": task["row"]["class"], "schema": record["schema"],
                            **dict(zip(FEATURES, agent.features)),
                            **{key: record[key] for key in ("reward", "steps", "cognitive_penalty", "predicted", "prediction_error")},
                        })
                    residual = meta.fit()
                    history.append({
                        "epoch": epoch, "mean_reward": float(np.mean(rewards)),
                        "mean_steps": float(np.mean(steps)), "fit_rmse": residual,
                        **{f"{schema}_count": counts[schema] for schema in SCHEMAS},
                    })
                    weight_epochs.append(epoch)
                    weight_values.append(meta.weights.copy())
                if epoch % 5 == 0 or epoch == epochs:
                    current = evaluate(meta.weights, env, test_tasks, routes, sr, eval_repeats, seed, cognitive_cost)
                    test_rows.extend({"epoch": epoch, **row} for row in current)
                    for kind in ("all", "free", "package", "batch"):
                        selected = [row for row in current if kind == "all" or row["source_class"] == kind]
                        if selected:
                            evaluation.append({
                                "dataset": name, "epoch": epoch, "source_class": kind,
                                "episodes": len(selected),
                                "mean_reward": float(np.mean([row["reward"] for row in selected])),
                                "mean_steps": float(np.mean([row["steps"] for row in selected])),
                                **{f"{schema}_fraction": sum(row["schema"] == schema for row in selected) / len(selected)
                                   for schema in SCHEMAS},
                            })
                    print(f"{name} epoch {epoch:3d}/{epochs}: test reward={np.mean([r['reward'] for r in current]):.3f}, "
                          f"steps={np.mean([r['steps'] for r in current]):.2f}, elapsed={time.perf_counter()-start:.1f}s", flush=True)
        np.save(folder / "weights.npy", meta.weights)
        np.savez_compressed(folder / "weights_history.npz", epochs=weight_epochs, weights=weight_values)
        weight_rows = [{
            "dataset": name, "schema": schema, **dict(zip(FEATURES, meta.weights[i])),
            "effective_intercept": float(meta.weights[i, 0] + cognitive_cost * meta.weights[i, 4]),
            "sample_count": int(meta.counts[i]),
        } for i, schema in enumerate(SCHEMAS)]
        _write_csv(folder / "weights.csv", weight_rows)
        _write_csv(folder / "train_history.csv", history)
        _write_csv(folder / "test_episodes.csv", test_rows)
        all_weights.extend(weight_rows)
        datasets[name] = {
            "train_tasks": len(tasks), "training_episodes": epochs * len(tasks),
            "schema_counts": dict(zip(SCHEMAS, map(int, meta.counts))),
            "final_test": [row for row in evaluation if row["dataset"] == name and row["epoch"] == epochs],
        }
        metadata = {**parameters, **datasets[name], "dataset": name}
        (folder / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_csv(output_dir / "all_weights.csv", all_weights)
    _write_csv(output_dir / "evaluation.csv", evaluation)
    summary = {
        **parameters, "data_dir": str(data_dir.resolve()), "layout_sha256": hashlib.sha256(layout_path.read_bytes()).hexdigest(),
        "input_files_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in [*(data_dir / f"{name}.csv" for name in DATASETS), evaluation_path]},
        "test_tasks": len(test_tasks), "datasets": datasets, "elapsed_seconds": time.perf_counter() - start,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "README.md").write_text(f"""# 训练经历与三模式 Agent

三个模型均具有 `Package-all`、`Batch`、`Free`，分别在 `free_package`、`free_batch`、`all` 训练集上学习。
独立零权重，相同随机种子与超参数；每局只记录被选模式的实际执行收益，每个 epoch 以累计记录做 ridge 回归。

- 训练 `{epochs}` 个 epoch，每份训练集每局每 epoch 执行一次；测试为 `{evaluation_path.name}` 中共同的 `{len(test_tasks)}` 个任务，每任务 `{eval_repeats}` 次重复。
- 移动和交互每一步成本 `0.1`；认知单位成本 `{cognitive_cost:g}`，Package/Batch/Free 分别扣 `{cognitive_cost * SCHEMA_UNITS['Package-all']:g}/{cognitive_cost * SCHEMA_UNITS['Batch']:g}/{cognitive_cost * SCHEMA_UNITS['Free']:g}`；成功奖金 `100`。
- 特征为 `1, CA, CB, CP, cognitive_cost`。成本固定为{cognitive_cost:g}，因此两常数列共线；`effective_intercept=w_bias+{cognitive_cost:g}*w_cognitive_cost`，不能单独解释成本系数。
- 测试独立固定随机数，使用最大预测价值、关闭学习；初始、每5 epoch和最终均保存结果。

## 文件

每个模型目录包含最终权重、逐 epoch 参数、训练统计、全部实际训练样本、全部测试局及参数记录。
根目录 `all_weights.csv` 汇总参数，`evaluation.csv` 汇总整体与三种来源的测试表现，`summary.json` 保存输入校验和及实验设置。
训练 CSV 的结构类别只用于分析，未进入 Agent 特征、模式选择或回归目标。

固定 SR 的唯一动作链被压缩执行，随机分支、实际步数和随机数消耗均与逐步导航相同；不使用最短路线或未执行模式奖励训练。
""", encoding="utf-8")
    return summary


def choice_probs(weights, features, value_model="linear"):
    """冻结参数的贪婪策略；并列动作使用与 Meta 相同的均匀概率。"""
    values = build_value_features(features, value_model) @ weights.T
    best = np.isclose(values, values.max(axis=1, keepdims=True), rtol=0, atol=1e-10)
    return best / best.sum(axis=1, keepdims=True)


def prepare_probe(tasks, distances, cost):
    features = np.asarray([build_schema_features(distances, task["targets"], (0, 0, 0), cost) for task in tasks])
    kinds = ("package", "batch", "free")
    steps = np.asarray([[float(task["row"][f"{kind}_steps"]) for kind in kinds] for task in tasks])
    returns = 100 - 0.1 * steps - cost * np.asarray([SCHEMA_UNITS[name] for name in SCHEMAS])
    labels = np.asarray([kinds.index(task["row"]["class"]) for task in tasks])
    return features, returns, steps, labels


def evaluate_policy(weights, features, returns, steps, labels, value_model="linear"):
    """只用于评价：真实反事实收益不进入 Agent 的拟合样本。"""
    values = build_value_features(features, value_model) @ weights.T
    probs = choice_probs(weights, features, value_model)
    expected = (probs * returns).sum(axis=1)
    optimal = returns.max(axis=1)
    hit = probs[np.arange(len(labels)), labels]
    rows = []
    for kind, index in (("all", None), ("package", 0), ("batch", 1), ("free", 2)):
        selected = np.ones(len(labels), dtype=bool) if index is None else labels == index
        if not selected.any():
            continue
        margin = np.nan if index is None else (values[selected, index] - np.delete(values[selected], index, axis=1).max(axis=1)).mean()
        misuse = np.nan if index is None or selected.all() else probs[~selected, index].mean()
        rows.append({
            "source_class": kind, "tasks": int(selected.sum()),
            "correct": float(hit[selected].mean()), "misuse": float(misuse),
            "regret": float((optimal[selected] - expected[selected]).mean()),
            "expected_reward": float(expected[selected].mean()),
            "optimal_reward": float(optimal[selected].mean()),
            "expected_steps": float((probs[selected] * steps[selected]).sum(axis=1).mean()),
            "predicted_margin": float(margin),
            **{f"{name}_fraction": float(probs[selected, i].mean()) for i, name in enumerate(SCHEMAS)},
        })
    return rows


def run_learning(data_dir, output_dir, epochs=50, seed=0, fit_every=100,
                 value_model="linear", coverage_every=0):
    """在固定成本的三份经历中学习；每次真实参数更新后仅评估验证集。"""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    protocol = json.loads((data_dir / "summary.json").read_text())
    cost = float(protocol["cognitive_cost"])
    with (data_dir / "validation.csv").open(newline="", encoding="utf-8") as file:
        first = next(csv.DictReader(file))
    env = DeliveryEnv(data_dir / "grid_layout.json", first, step_cost=0.1)
    sr = SRController(action_cost=0.1)
    sr.reset(env.neighbors)
    routes = build_navigation_routes(sr)
    validation = load_tasks(data_dir / "validation.csv", env)
    probe = prepare_probe(validation, env.distances, cost)
    output_dir.mkdir(parents=True, exist_ok=True)
    params = {
        "seed": seed, "epochs": epochs, "fit_every": fit_every, "cognitive_cost": cost,
        "step_cost": 0.1, "completion_bonus": 100, "library": "all",
        "schemas": list(SCHEMAS), "features": list(FEATURES), "selection_policy": "ucb",
        "value_model": value_model,
        "value_features": list(MetaController(value_model=value_model).feature_names),
        "coverage_every": coverage_every,
        "coverage_rule": "每任务先实际执行全部三模式；随后每指定epoch执行该任务观察最少的模式；其余使用UCB" if coverage_every else "UCB与epsilon探索",
        "epsilon": 0.1, "beta": 100.0, "ridge": 0.001, "gamma_sr": 0.9,
        "data_dir": str(data_dir.resolve()),
        "fit_rule": "每100局（或指定fit_every）对累计自身已执行收益做ridge；不输入反事实收益或类别标签",
        "evaluation_rule": "训练期间仅验证；方案冻结后全部保存权重统一评价测试集",
        "input_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in [data_dir / filename for filename in
                                      (*[f"{name}.csv" for name in (*DATASETS, "validation", "test")],
                                       "grid_layout.json", "summary.json")]},
        "code_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in
                        (Path(__file__), *(ROOT / "src/cognitivemap/agent" / filename for filename in
                                          ("meta_controller.py", "hrl_agent.py", "sr_controller.py", "features.py", "schemas.py")),
                         ROOT / "src/cognitivemap/task/env.py", ROOT / "src/cognitivemap/task/grid.py")},
    }
    started, results = time.perf_counter(), {}
    for name in DATASETS:
        folder = output_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        tasks = load_tasks(data_dir / f"{name}.csv", env)
        meta = MetaController(library="all", rng=np.random.default_rng([seed, 1]), value_model=value_model)
        navigator = copy.copy(sr)
        navigator.rng = np.random.default_rng([seed, 2])
        agent = HRLAgent(meta, navigator, cognitive_cost=cost)
        order_rng = np.random.default_rng([seed, 3])
        coverage_rng = np.random.default_rng([seed, 4])
        task_counts = np.zeros((len(tasks), len(SCHEMAS)), dtype=int)
        coverage_trials = 0
        kinds = ("package", "batch", "free")
        seen = np.zeros(3, dtype=int)
        trials, epoch_values, weights = [0], [0.0], [meta.weights.copy()]
        seen_history, counts_history = [seen.copy()], [meta.counts.copy()]
        metrics = [{"trial": 0, "epoch": 0.0, **row}
                   for row in evaluate_policy(meta.weights, *probe, value_model=value_model)]
        history, block, trial = [], [], 0
        sample_fields = ["trial", "epoch", "task_id", "layout_id", "trial_id", "source_class", "schema",
                         *FEATURES, "reward", "steps", "cognitive_penalty", "predicted", "prediction_error", "coverage"]
        with (folder / "training_samples.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=sample_fields)
            writer.writeheader()
            for epoch in range(1, epochs + 1):
                for offset, index in enumerate(order_rng.permutation(len(tasks)), 1):
                    task = tasks[int(index)]
                    schema = None
                    if coverage_every and (task_counts[index].min() == 0 or epoch % coverage_every == 0):
                        candidates = np.flatnonzero(task_counts[index] == task_counts[index].min())
                        schema = SCHEMAS[int(coverage_rng.choice(candidates))]
                        coverage_trials += 1
                    record = run_episode(agent, env, task, routes, schema=schema)
                    task_counts[index, SCHEMAS.index(record["schema"])] += 1
                    trial += 1
                    seen[kinds.index(task["row"]["class"])] += 1
                    block.append((record["reward"], record["steps"], abs(record["prediction_error"])))
                    writer.writerow({
                        "trial": trial, "epoch": epoch,
                        **{key: task["row"][key] for key in ("task_id", "layout_id", "trial_id")},
                        "source_class": task["row"]["class"], "schema": record["schema"], "coverage": schema is not None,
                        **dict(zip(FEATURES, agent.features)),
                        **{key: record[key] for key in ("reward", "steps", "cognitive_penalty", "predicted", "prediction_error")},
                    })
                    if trial % fit_every == 0 or offset == len(tasks):
                        rmse = meta.fit()
                        position = trial / len(tasks)
                        trials.append(trial)
                        epoch_values.append(position)
                        weights.append(meta.weights.copy())
                        seen_history.append(seen.copy())
                        counts_history.append(meta.counts.copy())
                        current = evaluate_policy(meta.weights, *probe, value_model=value_model)
                        metrics.extend({"trial": trial, "epoch": position, **row} for row in current)
                        averages = np.mean(block, axis=0)
                        history.append({
                            "trial": trial, "epoch": position, "block_trials": len(block),
                            "mean_reward": float(averages[0]), "mean_steps": float(averages[1]),
                            "prediction_mae": float(averages[2]), "fit_rmse": rmse,
                            "unseen_task_modes": int((task_counts == 0).sum()),
                            "min_task_mode_count": int(task_counts.min()), "coverage_trials": coverage_trials,
                            **{f"seen_{kind}": int(seen[i]) for i, kind in enumerate(kinds)},
                            **{f"executed_{schema}": int(meta.counts[i]) for i, schema in enumerate(SCHEMAS)},
                        })
                        block.clear()
                if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                    hits = ", ".join(f"{row['source_class']}={row['correct']:.1%}" for row in current[1:])
                    print(f"seed={seed} {name} epoch={epoch}/{epochs} 验证 {hits}; elapsed={time.perf_counter()-started:.1f}s", flush=True)
        np.save(folder / "weights.npy", meta.weights)
        np.save(folder / "task_schema_counts.npy", task_counts)
        np.savez_compressed(folder / "weights_history.npz", trials=trials, epochs=epoch_values, weights=weights,
                            seen_counts=seen_history, schema_counts=counts_history)
        _write_csv(folder / "train_history.csv", history)
        _write_csv(folder / "validation_metrics.csv", metrics)
        _write_csv(folder / "weights.csv", [{
            "schema": schema, **dict(zip(meta.feature_names, meta.weights[i])),
            "effective_intercept": float(meta.weights[i, 0] + cost * meta.weights[i, 4]),
            "sample_count": int(meta.counts[i]),
        } for i, schema in enumerate(SCHEMAS)])
        results[name] = {"training_tasks": len(tasks), "training_trials": trial, "checkpoints": len(trials),
                         "schema_counts": dict(zip(SCHEMAS, map(int, meta.counts))), "final_validation": current,
                         "unseen_task_modes": int((task_counts == 0).sum()),
                         "min_task_mode_count": int(task_counts.min()), "coverage_trials": coverage_trials}
        (folder / "metadata.json").write_text(json.dumps({**params, "dataset": name, **results[name]}, ensure_ascii=False, indent=2) + "\n")
    summary = {**params, "datasets": results, "elapsed_seconds": time.perf_counter() - started, "status": "trained"}
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def confirm_learning(data_dir, output_dir, seed=0, repeats=10):
    """训练结束后确认：读取保存权重，对全部检查点评估未用于调整的测试集。"""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    summary = json.loads((output_dir / "summary.json").read_text())
    for name, digest in summary["input_sha256"].items():
        if hashlib.sha256((data_dir / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"确认数据与训练时不同：{name}")
    cost = summary["cognitive_cost"]
    value_model = summary.get("value_model", "linear")
    with (data_dir / "test.csv").open(newline="", encoding="utf-8") as file:
        first = next(csv.DictReader(file))
    env = DeliveryEnv(data_dir / "grid_layout.json", first, step_cost=0.1)
    sr = SRController(action_cost=0.1)
    sr.reset(env.neighbors)
    routes = build_navigation_routes(sr)
    tasks = load_tasks(data_dir / "test.csv", env)
    probe = prepare_probe(tasks, env.distances, cost)
    for name in DATASETS:
        folder = output_dir / name
        saved = np.load(folder / "weights_history.npz")
        rows = []
        for trial, epoch, weights in zip(saved["trials"], saved["epochs"], saved["weights"]):
            rows.extend({"trial": int(trial), "epoch": float(epoch), **row}
                        for row in evaluate_policy(weights, *probe, value_model=value_model))
        _write_csv(folder / "test_metrics.csv", rows)
        weights = np.load(folder / "weights.npy")
        loaded = MetaController(weights=weights, library="all", selection_policy="argmax", value_model=value_model)
        original = saved["weights"][-1]
        examples = [next(task for task in tasks if task["row"]["class"] == kind) for kind in ("package", "batch", "free")]
        before = evaluate(original, env, examples, routes, sr, 2, seed, cost, value_model)
        after = evaluate(loaded.weights, env, examples, routes, sr, 2, seed, cost, value_model)
        checks = {
            "weights_only": bool(not loaded.counts.any() and not loaded.gram.any()),
            "q_equal": bool(np.array_equal(build_value_features(probe[0], value_model) @ original.T,
                                          loaded.get_values(probe[0]))),
            "probs_equal": bool(np.array_equal(choice_probs(original, probe[0], value_model),
                                               choice_probs(loaded.weights, probe[0], value_model))),
            "episode_equal": before == after, "episode_checks": len(before),
        }
        assert all(checks[key] for key in ("weights_only", "q_equal", "probs_equal", "episode_equal"))
        (folder / "reload_check.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n")
        actual = evaluate(loaded.weights, env, tasks, routes, sr, repeats, seed, cost, value_model)
        _write_csv(folder / "final_episodes.csv", actual)
        final = [row for row in rows if row["trial"] == int(saved["trials"][-1])]
        summary["datasets"][name].update(final_test=final, reload_check=checks,
                                          actual_mean_reward=float(np.mean([row["reward"] for row in actual])),
                                          actual_mean_steps=float(np.mean([row["steps"] for row in actual])))
        print(f"seed={seed} {name} 最终确认完成，{len(actual)}局，权重重载一致", flush=True)
    summary.update(status="confirmed", eval_repeats=repeats)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def run_experiment(data_dir, output_dir, seeds=(0, 1, 2, 3, 4), epochs=50, fit_every=100,
                   repeats=10, jobs=5, phase="all", value_model="linear", coverage_every=0):
    """固定协议的多种子实验；全部训练完成后才开始确认测试。"""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    data = json.loads((data_dir / "summary.json").read_text())
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "seeds": list(seeds), "epochs": epochs, "fit_every": fit_every,
        "cognitive_cost": data["cognitive_cost"], "step_cost": data["step_cost"],
        "data_dir": str(data_dir.resolve()), "training_tasks": data.get("total_per_dataset", 3000),
        "eval_repeats": repeats, "status": "protocol_locked", "datasets": list(DATASETS),
        "value_model": value_model, "coverage_every": coverage_every,
        "composition": {"free_package": {"free": 0.5, "package": 0.5},
                        "free_batch": {"free": 0.5, "batch": 0.5},
                        "all": {"free": 1/3, "package": 1/3, "batch": 1/3}},
        "scope": "五个种子衡量给定训练集下的训练随机性；不代表重新抽样数据集的不确定性",
        "data_summary_sha256": hashlib.sha256((data_dir / "summary.json").read_bytes()).hexdigest(),
    }
    path = output_dir / "summary.json"
    if phase == "confirm":
        summary = json.loads(path.read_text())
        if hashlib.sha256((data_dir / "summary.json").read_bytes()).hexdigest() != summary["data_summary_sha256"]:
            raise ValueError("确认数据与锁定协议不同")
        seeds, repeats = summary["seeds"], summary["eval_repeats"]
    else:
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        if phase in ("all", "train"):
            futures = [pool.submit(run_learning, data_dir, output_dir / f"seed_{seed}", epochs, seed, fit_every,
                                   value_model, coverage_every) for seed in seeds]
            trained = [future.result() for future in futures]
            summary["runs"] = trained
            summary["status"] = "trained"
            path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        if phase in ("all", "confirm"):
            summary["status"] = "confirmation_started_after_training"
            path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
            futures = [pool.submit(confirm_learning, data_dir, output_dir / f"seed_{seed}", seed, repeats) for seed in seeds]
            summary["runs"] = [future.result() for future in futures]
            summary["status"] = "complete"
            path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0, help="历史实验的单个种子")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--fit-every", type=int, default=100)
    parser.add_argument("--eval-repeats", type=int, default=10)
    parser.add_argument("--phase", choices=["all", "train", "confirm"], default="all")
    parser.add_argument("--value-model", choices=["linear", "rbf"], default="linear")
    parser.add_argument("--coverage-every", type=int, default=0, help="每隔指定epoch补足每任务最少执行模式；0沿用UCB")
    parser.add_argument("--legacy", action="store_true", help="复现之前每epoch拟合的实验")
    parser.add_argument("--cognitive-cost", type=float, default=0.02, help="仅历史实验；新实验从数据元信息读取冻结成本")
    parser.add_argument("--eval-path", type=Path, help="仅历史实验的评估CSV")
    args = parser.parse_args()
    if args.legacy:
        data_dir = args.data_dir or DEFAULT_DATA
        run_training(data_dir, args.output_dir or data_dir.parent / "distribution_models",
                     args.epochs, args.seed, args.eval_repeats, args.cognitive_cost, args.eval_path)
    else:
        data_dir = args.data_dir or DEFAULT_DATA.parent / "learning_datasets"
        run_experiment(data_dir, args.output_dir or data_dir.parent / "learning_models",
                       args.seeds, args.epochs, args.fit_every, args.eval_repeats, args.jobs, args.phase,
                       args.value_model, args.coverage_every)


if __name__ == "__main__":
    main()

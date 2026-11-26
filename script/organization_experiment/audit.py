"""固定程序，在真实 SR 执行策略下核验取送组织任务的成本和行为分布。

B=1 时在最低成本首边中均匀选择。不限宽时均匀选择最低总成本完整路径，
执行其首边；两种设定都在每次交互后重新搜索，导航的并列方向按真实策略积分。
"""

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.agents import BasicAgent, ObjectAgent
from cognitivemap.agents.representation import DIRECTIONS
from cognitivemap.environment import DeliveryEnv
from script.organization_experiment.common import load_world, make_problem, pattern

PATTERNS = ("Package", "Batch", "Mixed")
CONDITIONS = ("Package", "Batch", "Basic")


def first_edge_probabilities(graph, node, goals, beam_width):
    """返回当前状态各可选首边及其概率，使用生产搜索相同的并列容差。"""
    edges = graph[node]
    if beam_width == 1:
        # 首轮只保留一条边，因而后续搜索不改变本轮执行哪条首边。
        alternatives = [(i, edge[3]) for i, edge in enumerate(edges)]
    elif beam_width is None:
        # 不剪枝时每条完整路径各占一个候选，包括抵达同一节点的不同历史。
        # 沿路径从左到右累计成本，与 BaseAgent.search 的浮点加法顺序一致。
        alternatives = []
        pending = [(i, edge[2], edge[3]) for i, edge in enumerate(edges)]
        while pending:
            first, next_node, accumulated = pending.pop()
            if next_node in goals:
                alternatives.append((first, accumulated))
                continue
            for _, _, successor, edge_cost in graph[next_node]:
                pending.append((first, successor, accumulated + edge_cost))
    else:
        raise ValueError("精确核验支持搜索宽度 1 或不限宽 None")
    if not alternatives:
        raise ValueError("搜索图中没有可完成的路径")

    minimum = min(cost for _, cost in alternatives)
    counts = [0] * len(edges)
    for first, cost in alternatives:
        if abs(cost - minimum) <= 1e-12 * abs(minimum):
            counts[first] += 1
    total = sum(counts)
    return [(edge, count / total) for edge, count in zip(edges, counts) if count]


class ExecutionAuditor:
    """复用一张固定地图的导航缓存，支持先审查题单、再分批核验补题。"""

    def __init__(self, room_map, start_cell, step_cost=0.1, item_cost=0.0, *, beam_width=1):
        if not (math.isfinite(step_cost) and step_cost > 0 and math.isfinite(item_cost) and item_cost >= 0):
            raise ValueError("动作成本须为有限正数，负载成本须为有限非负数")
        self.start_cell = start_cell
        if beam_width is not None and (type(beam_width) is not int or beam_width != 1):
            raise ValueError("精确核验支持搜索宽度 1 或不限宽 None")
        self.beam_width = beam_width
        self.basic = BasicAgent(room_map, step_cost=step_cost, item_cost=item_cost, beam_width=beam_width)
        self.object = ObjectAgent(room_map, step_cost=step_cost, item_cost=item_cost, beam_width=beam_width)
        self.step_variances = {}

    def navigation_variances(self, target):
        """给定终点，计算从每个格子出发的真实导航步数方差。"""
        if target in self.step_variances:
            return self.step_variances[target]
        mdp = self.basic.representation.mdp
        steps = mdp.expected_steps(target)
        size = len(steps)
        transition = np.zeros((size, size))
        # 目标格的零行对应停止。其余行使用与实际 env.step 执行相同的并列方向概率。
        for position in range(size):
            probabilities = mdp.action_probabilities(position, target)
            for index in np.flatnonzero(probabilities):
                landing = mdp.map.move(position, DIRECTIONS[index])
                transition[position, landing] += probabilities[index]
        # 全方差公式 v(z) = E[v(z')] + Var[t(z')]，每一步的常数成本不产生方差。
        next_mean = transition @ steps
        next_var = (transition * (steps[None, :] - next_mean[:, None]) ** 2).sum(axis=1)
        self.step_variances[target] = np.linalg.solve(np.eye(size) - transition, next_var)
        return self.step_variances[target]

    def evaluate_problem(self, problem, condition):
        """返回本题的期望成本、单次执行成本标准差、行为概率和可达的事件序列数。"""
        state = problem.initial_state
        if condition == "Basic":
            agent = self.basic
            agent.reset(problem)
            graph = agent.build_cognitive_map(state)
        else:
            agent = self.object
            agent.reset(problem)
            graph = agent.build_cognitive_map(state, schema=condition)

        items = sorted(state["progress"])
        start = (tuple(state["progress"][item] for item in items), state["player_pos"])
        required = [(items.index(item), stage) for item, stage in problem.goal.items()]
        goals = {node for node in graph if all(node[0][i] == stage for i, stage in required)}
        choices = {}
        # 每个取送宏动作在指定格子终止。由此，给定事件顺序时，各段耗时独立；
        # 按路径累加边期望与方差，再在并列目标的事件路径之间取混合。
        stack = [(start, (), 1.0, 0.0, 0.0)]
        paths = []
        while stack:
            node, events, mass, cost, variance = stack.pop()
            if node in goals:
                paths.append((pattern(events), mass, cost, variance))
                continue
            # 真实 Agent 到达每个新交互状态都从该节点清零累计成本，重新选首边。
            # 即使不同历史汇合，也只复用这一状态下的决策概率。
            if node not in choices:
                choices[node] = first_edge_probabilities(graph, node, goals, self.beam_width)
            cost_per_step = agent.step_cost + agent.item_cost * node[0].count(1)
            for (program, item, successor, edge_cost), chance in choices[node]:
                event = ("PICKUP" if program == "CollectItem" else "DELIVER", item)
                step_var = self.navigation_variances(successor[1])[node[1]]
                stack.append((successor, events + (event,), mass * chance, cost + edge_cost,
                              variance + cost_per_step**2 * step_var))
        # 并列路径反复分摊概率会引入微小浮点误差。用同一总质量归一化，
        # 唯一可达的行为类别严格为 1，零质量类别严格为 0。
        total = math.fsum(mass for _, mass, _, _ in paths)
        probabilities = {
            mode: math.fsum(mass for label, mass, _, _ in paths if label == mode) / total
            for mode in PATTERNS
        }
        mean = math.fsum(mass * cost for _, mass, cost, _ in paths) / total
        variance = math.fsum(mass * (var + (cost - mean)**2) for _, mass, cost, var in paths) / total
        return mean, math.sqrt(max(variance, 0.0)), probabilities, len(paths)

    def audit_frame(self, tasks, *, epsilon_j=0.2, mixed_threshold=0.5):
        """逐行保留输入题单字段，追加实际成本、行为概率与阈值判定。"""
        if not math.isfinite(epsilon_j) or epsilon_j <= 0 or not 0 <= mixed_threshold <= 1:
            raise ValueError("执行成本门槛须为有限正数，Mixed 门槛须为 0–1 之间的概率")
        results = []
        with threadpool_limits(limits=1, user_api="blas"):
            for task in tasks.itertuples(index=False):
                if task.category not in PATTERNS:
                    raise ValueError(f"未知题单类别 {task.category}")
                problem = make_problem(task, self.start_cell)
                result = dict(epsilon_j=epsilon_j, min_p_mixed=mixed_threshold)
                for condition in CONDITIONS:
                    mean, sd, probs, paths = self.evaluate_problem(problem, condition)
                    key = condition.lower()
                    result[f"cost_{key}"] = mean
                    result[f"sd_cost_{key}"] = sd
                    result[f"n_paths_{key}"] = paths
                    if condition == "Basic":
                        result.update({f"p_basic_{mode.lower()}": p for mode, p in probs.items()})

                package, batch, basic = (result[f"cost_{c.lower()}"] for c in CONDITIONS)
                if task.category == "Package":
                    gap = batch - package
                elif task.category == "Batch":
                    gap = package - batch
                else:
                    gap = min(batch, package) - basic
                # 允许浮点计算在理论门槛上的舍入误差。
                result["gap"] = gap
                result["passed_cost"] = gap >= epsilon_j or math.isclose(gap, epsilon_j, rel_tol=1e-12)
                mixed_probability = result["p_basic_mixed"]
                result["passed_pattern"] = (
                    task.category != "Mixed"
                    or mixed_probability >= mixed_threshold
                    or math.isclose(mixed_probability, mixed_threshold, rel_tol=1e-12)
                )
                result["passed"] = result["passed_cost"] and result["passed_pattern"]
                results.append(result)
        return pd.concat([tasks.reset_index(drop=True), pd.DataFrame(results)], axis=1)


# 保留旧名称，原有调用仍使用默认 B=1。
B1Auditor = ExecutionAuditor


def audit_frame(tasks, *, room_map=None, start_cell=None, step_cost=0.1, item_cost=0.0,
                epsilon_j=0.2, mixed_threshold=0.5, beam_width=1):
    """使用任务库地图与固定中心起点，执行一次无抽样误差的核验。"""
    if room_map is None and start_cell is None:
        room_map, start_cell = load_world()
    elif room_map is None or start_cell is None:
        raise ValueError("自定义地图与起点须同时给出")
    with threadpool_limits(limits=1, user_api="blas"):
        auditor = ExecutionAuditor(room_map, start_cell, step_cost, item_cost, beam_width=beam_width)
        return auditor.audit_frame(tasks, epsilon_j=epsilon_j, mixed_threshold=mixed_threshold)


def crosscheck_frame(audited, *, room_map, start_cell, step_cost=0.1, item_cost=0.0, repeats=64, seed=704, beam_width=1):
    """每类选并列路径最多的一题，真实独立执行每个程序，交叉核对精确期望。

    挑选核对题只依据存在几条可达 Basic 行为路径，与是否达标无关。每题、条件
    和重复各有独立种子。保存样本均值、标准误和实测行为比例，供与精确值比较。
    """
    if repeats < 2:
        raise ValueError("真实执行重复数至少为 2")
    examples = (audited.sort_values(["n_paths_basic", "task_id"], ascending=[False, True])
                .drop_duplicates("category").sort_values("category"))
    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        env = DeliveryEnv(room_map, step_cost=step_cost, item_cost=item_cost)
        basic = BasicAgent(room_map, step_cost=step_cost, item_cost=item_cost, beam_width=beam_width)
        obj = ObjectAgent(room_map, step_cost=step_cost, item_cost=item_cost, beam_width=beam_width)
        for task in examples.itertuples(index=False):
            problem = make_problem(task, start_cell)
            for index, condition in enumerate(CONDITIONS):
                agent = basic if condition == "Basic" else obj
                costs = []
                counts = dict.fromkeys(PATTERNS, 0)
                for repeat in range(repeats):
                    env.reset(problem)
                    agent.reset(problem)
                    agent.rng = np.random.default_rng([seed, int(task.task_id), index, repeat])
                    if condition != "Basic":
                        # 干预开局程序，后续真实规划、导航、交互及反馈保持生产执行方式。
                        obj.schema = condition
                        obj._trial_q = obj.q.copy()
                    events = []
                    while not env.terminated:
                        action = agent.act(env.state)
                        _, _, _, info = env.step(action)
                        agent.observe(info["record"])
                        if action.kind in ("PICKUP", "DELIVER"):
                            events.append((action.kind, action.item))
                    agent.finish_trial(learn=False)
                    costs.append(env.total_cost)
                    counts[pattern(events)] += 1
                result = dict(category=task.category, task_id=task.task_id, condition=condition, repeats=repeats,
                              exact_cost=getattr(task, f"cost_{condition.lower()}"), observed_cost=np.mean(costs),
                              observed_cost_se=np.std(costs, ddof=1) / math.sqrt(repeats))
                for name, count in counts.items():
                    result[f"observed_p_{name.lower()}"] = count / repeats
                    if condition == "Basic":
                        result[f"exact_p_{name.lower()}"] = getattr(task, f"p_basic_{name.lower()}")
                    else:
                        result[f"exact_p_{name.lower()}"] = float(name == condition)
                rows.append(result)
    return pd.DataFrame(rows)


def main():
    from script.organization_experiment.common import parse_beam_width, width_data_dir

    default_input = ROOT / "data/task_screening/advantage_6/selected_30_per_class.csv"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=default_input)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--beam-width", type=parse_beam_width, default=1, metavar="{1,unlimited}")
    parser.add_argument("--epsilon-j", type=float, default=0.2)
    parser.add_argument("--min-p-mixed", type=float, default=0.5)
    parser.add_argument("--step-cost", type=float, default=0.1)
    parser.add_argument("--item-cost", type=float, default=0.0)
    parser.add_argument("--check-repeats", type=int, default=64, help="每类一题的真实执行重复数，填 0 跳过交叉核对")
    args = parser.parse_args()
    if args.output is None:
        args.output = width_data_dir(args.beam_width) / "selected_audit.csv"
    room_map, start_cell = load_world()
    audited = audit_frame(pd.read_csv(args.input), room_map=room_map, start_cell=start_cell,
                          step_cost=args.step_cost, item_cost=args.item_cost, epsilon_j=args.epsilon_j,
                          mixed_threshold=args.min_p_mixed, beam_width=args.beam_width)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    audited.to_csv(args.output, index=False)
    if args.check_repeats:
        checked = crosscheck_frame(audited, room_map=room_map, start_cell=start_cell, step_cost=args.step_cost,
                                   item_cost=args.item_cost, repeats=args.check_repeats, beam_width=args.beam_width)
        checked.to_csv(args.output.with_name(args.output.stem + "_crosscheck.csv"), index=False)
    print(audited.groupby("category")["passed"].agg(["sum", "size"]).to_string())


if __name__ == "__main__":
    main()

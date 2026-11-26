"""物品导向 Agent：开局选择程序，在各自的搜索图上规划并执行。

两种图的搜索边均为单次取件或交付，只在允许展开的顺序约束上不同。
图分别构建，共用 Base 的按层束搜索和 Basic 的规划、基础动作展开。
程序 Q 在局内冻结，成功终局只按真实反馈更新选中的一项。
"""

import numpy as np

from .basic import BasicAgent


class ObjectAgent(BasicAgent):
    """复用 Basic 的取送子程序；顶层只选 Package/Batch，终局更新一次。"""

    PROGRAMS = ("Package", "Batch")

    def __init__(
        self,
        room_map,
        gamma=0.9,
        arrival_reward=1.0,
        alpha=0.1,
        beta=1.0,
        seed=0,
        step_cost=0.1,
        item_cost=0.0,
        beam_width=1,
        *,
        fixed_ties=False,
    ):
        """独立持有表征与随机流，程序Q跨任务共享。"""
        super().__init__(room_map, gamma, arrival_reward, seed, step_cost, item_cost, beam_width, fixed_ties=fixed_ties)
        if not 0 <= alpha <= 1 or not np.isfinite(beta) or beta < 0:
            raise ValueError("alpha须在0到1之间，beta须为有限非负值")
        self.alpha = alpha
        self.beta = beta
        self.q = np.zeros(2, dtype=np.float64)
        self._trial_q = None
        self.learning = None

    def reset(self, problem):
        """清空当局程序、物品承诺和学习记录，保留Q与随机流。"""
        super().reset(problem)
        self.schema = None
        self.stage = None
        self.item = None
        self.selection = None
        self._trial_q = None

    def program_probabilities(self):
        """返回Package/Batch的softmax概率；当局使用开局冻结的Q。"""
        if self._trial_q is not None and self.learning is None:
            values = self._trial_q
        else:
            values = self.q
        logits = self.beta * (values - values.max())
        probabilities = np.exp(logits)
        return probabilities / probabilities.sum()

    def build_package_cognitive_map(self, state):
        """构建 Package 图：取到物品后，必须先交付该件才能取下一件。

        节点为 (进度元组, 玩家位置)，边为 (程序, 物品, 后继节点, 成本)。
        每条边只使一件物品的进度增加 1，保留取件后的中间态和对应位置。
        标准初态下，合法路径最多携带一件，因此其进度中的 1 就指明了
        必须交付的物品，无需额外保存上一步动作。初态已携带多件时先送完。
        本函数只推演进度与 SR 成本，不改变真实状态、程序承诺或随机流。
        """
        # 1. 准备本题的进度顺序、起点和目标，不把物品位置放入可变搜索状态。
        problem = self.representation.problem
        items = sorted(state["progress"])
        start = (tuple(state["progress"][item] for item in items), state["player_pos"])
        required = [(items.index(item), stage) for item, stage in problem.goal.items()]
        graph = {start: []}
        pending = [start]

        # 2. 对每个假设节点都施加约束，而不只过滤第一层真实候选。
        # 已到任务目标的节点不再展开，部分目标也可在取件后直接结束。
        for node in pending:
            progress, position = node
            if all(progress[index] == stage for index, stage in required):
                continue
            carrying = 1 in progress
            load = progress.count(1)
            for index, item in enumerate(items):
                stage = progress[index]

                # 有携带件时只允许送件；没有携带件时才允许选择新的取件。
                if carrying:
                    if stage != 1:
                        continue
                    program = "DeliverItem"
                    destination = state["target_positions"][problem.matches[item]]
                else:
                    if stage != 0:
                        continue
                    program = "CollectItem"
                    destination = state["item_positions"][item]

                # 3. 和 Basic/Batch 使用相同的单段成本：源负载下的导航加一次交互。
                next_progress = list(progress)
                next_progress[index] += 1
                successor = (tuple(next_progress), destination)
                cost = self.representation.mdp.expected_cost(
                    position,
                    destination,
                    step_cost=self.step_cost,
                    item_cost=self.item_cost,
                    load=load,
                    interaction_steps=1,
                )
                graph[node].append((program, item, successor, cost))
                if successor not in graph:
                    graph[successor] = []
                    pending.append(successor)
        return graph

    def build_batch_cognitive_map(self, state):
        """构建 Batch 图：所有取件完成之前，不生成任何交付边。

        节点与边格式和 Package 相同，但每条边只完成一次取件或交付。
        阶段由每个搜索节点的进度决定，不读取真实执行中的 self.stage，
        因此约束作用于完整的假设路径，而不只是图的第一层。
        """
        # 1. 独立准备 Batch 的起点与目标；两个策略各自建图，不混合合法路径。
        problem = self.representation.problem
        items = sorted(state["progress"])
        start = (tuple(state["progress"][item] for item in items), state["player_pos"])
        required = [(items.index(item), stage) for item, stage in problem.goal.items()]
        graph = {start: []}
        pending = [start]
        for node in pending:
            progress, position = node
            if all(progress[index] == stage for index, stage in required):
                continue

            # 2. 每个节点重新判断阶段。只要还有 0，就只允许 0→1；
            # 没有 0 之后才允许 1→2，保证每条完整路径都先全取、再全送。
            collecting = 0 in progress
            load = progress.count(1)
            for index, item in enumerate(items):
                stage = progress[index]
                if collecting:
                    if stage != 0:
                        continue
                    program = "CollectItem"
                    destination = state["item_positions"][item]
                else:
                    if stage != 1:
                        continue
                    program = "DeliverItem"
                    destination = state["target_positions"][problem.matches[item]]

                # 3. 在边上保存源负载下的导航与一次交互成本，搜索只需累加。
                next_progress = list(progress)
                next_progress[index] += 1
                successor = (tuple(next_progress), destination)
                cost = self.representation.mdp.expected_cost(
                    position,
                    destination,
                    step_cost=self.step_cost,
                    item_cost=self.item_cost,
                    load=load,
                    interaction_steps=1,
                )
                graph[node].append((program, item, successor, cost))
                if successor not in graph:
                    graph[successor] = []
                    pending.append(successor)
        return graph

    def build_cognitive_map(self, state, schema=None):
        """按明确的程序调用对应建图函数；不在查询时选择或改变整局程序。"""
        if schema is None:
            schema = self.schema
        if schema == "Package":
            return self.build_package_cognitive_map(state)
        if schema == "Batch":
            return self.build_batch_cognitive_map(state)
        raise ValueError("构建 Object 认知图前须指定 Package 或 Batch")

    def _targets(self, state, context):
        """按给定程序与物品承诺筛取送目标，纯查询供执行和理论展开共同使用。"""
        targets = self.work_targets(state)
        schema, item = context.get("schema"), context.get("item")
        if schema == "Package":
            if item is not None and state["progress"][item] != 2:
                return [t for t in targets if t["item"] == item]
            carrying = [target for target in targets if target["program"] == "DeliverItem"]
            if carrying:
                return carrying
            uncollected = [t for t in targets if t["program"] == "CollectItem"]
            return uncollected or targets
        if schema == "Batch":
            uncollected = [t for t in targets if t["program"] == "CollectItem"]
            return uncollected or targets
        return targets

    def refinements(self, state, context=None):
        """列出指定程序当前允许的所有导航与交互展开，不进行Q抽样或成本剪枝。"""
        context = dict(schema=self.schema, item=self.item) if context is None else context
        return [self.refine(self.representation.domain, state, target) for target in self._targets(state, context)]

    def _plan(self, state):
        """开局选择程序，每次交互后在其约束图上重新搜索并执行首边。"""
        # 1. 开局只选择一次程序并冻结 Q。物品完成、阶段切换均不重选程序。
        if self.schema is None:
            self._trial_q = self.q.copy()
            probabilities = self.program_probabilities()
            schema_index = int(self.rng.choice(2, p=probabilities))
            self.schema = self.PROGRAMS[schema_index]
            self.selection = dict(
                step=len(self.records),
                q=self._trial_q.tolist(),
                probabilities=probabilities.tolist(),
                selected=self.schema,
            )

        # 2. 复用 Basic 的完整规划流程；其内部调用的是本类的建图分派。
        # Package取件后也重搜，但图中只允许交付已携带物品，因此不会换对象。
        plan = super()._plan(state)
        selected = self.decisions[-1]["selected"]
        self.item = selected["item"]
        if selected["program"] == "CollectItem":
            self.stage = "collect"
        else:
            self.stage = "deliver"
        self.decisions[-1].update(schema=self.schema, stage=self.stage, replanned=True)
        return plan

    def finish_trial(self, learn=True):
        """汇总整局真实反馈；只更新选中程序，重复结算或测试不会再学习。"""
        if not self.terminated or self.schema is None:
            return None
        if self.learning is not None:
            return self.learning
        total_return = float(sum(record.reward for record in self.records))
        index = self.PROGRAMS.index(self.schema)
        if learn:
            self.q[index] = self._trial_q[index] + self.alpha * (total_return - self._trial_q[index])
        self.learning = dict(
            program=self.schema,
            q_before=self._trial_q.tolist(),
            q_after=self.q.tolist(),
            updated=bool(learn),
            completed=True,
        )
        self.learning["return"] = total_return
        return self.learning

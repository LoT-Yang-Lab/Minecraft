"""位置导向 Agent：按 Q 选区域，在受区域和房间约束的图上搜索取送顺序。

搜索图和 Basic/Object 使用相同的节点、单次取送边及通用束搜索。
区别是只展开选定区域的工作，并以区域清空或整个任务完成为终点。
"""

from copy import deepcopy

import numpy as np

from .basic import BasicAgent


class LocationAgent(BasicAgent):
    """按共享 Q 选择区域，以受约束的取送搜索逐房间完成当前工作。"""

    PROGRAMS = ("R1", "R2", "R3")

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
        """复用三基础schema和SR，额外维护三个跨任务区域价值。"""
        super().__init__(room_map, gamma, arrival_reward, seed, step_cost, item_cost, beam_width, fixed_ties=fixed_ties)
        if not 0 <= alpha <= 1 or not np.isfinite(beta) or beta < 0:
            raise ValueError("alpha须在0到1之间，beta须为有限非负值")
        self.alpha, self.beta = alpha, beta
        self.q = np.zeros(3, dtype=np.float64)
        self._trial_q = None
        self.learning = None

    def reset(self, problem):
        """清空本局区域、房间、调用区间与结算，保留Q和空间模型。"""
        super().reset(problem)
        self.room = None
        self.selections = []
        self.region_calls = []
        self._previous_region = None
        self._processed_interaction = -1
        self._trial_q = None

    def work_targets(self, state):
        """当前进度产生合法取送目标，给每个目标附加静态房间与区域归属。"""
        targets = []
        for target in super().work_targets(state):
            room = self.representation.mdp.map.cell_rooms[target["target"]]
            targets.append({**target, "room": room, "region": self.representation.mdp.map.room_regions[room]})
        return targets

    def program_probabilities(self, available=None):
        """只在当前有工作的候选区域中softmax；未参与的区域概率为零。"""
        available = self.PROGRAMS if available is None else available
        indices = [self.PROGRAMS.index(region) for region in available]
        values = self._trial_q if self._trial_q is not None and self.learning is None else self.q
        selected = values[indices]
        weights = np.exp(self.beta * (selected - selected.max()))
        probabilities = np.zeros(3, dtype=np.float64)
        probabilities[indices] = weights / weights.sum()
        return probabilities

    def _normalized_context(self, targets, context=None):
        """纯查询交互后的有效承诺：建立房间承诺，释放已清空房间或区域。

        默认读取尚未处理的实际交互；显式 context 用于独立的理论状态。
        这里只返回上下文，调用日志、随机流和 Agent 当前承诺均不改变。
        """
        if context is None:
            region, room, previous = self.region, self.room, self._previous_region
            if self.last_interaction is not None and self.last_interaction["step"] > self._processed_interaction:
                room = room or self.representation.mdp.map.cell_rooms[self.last_interaction["target"]]
        else:
            region, room, previous = context.get("region"), context.get("room"), context.get("previous_region")
        if room is not None and not any(target["room"] == room for target in targets):
            room = None
        if region is not None and not any(target["region"] == region for target in targets):
            previous, region, room = region, None, None
        return region, room, previous

    def refinements(self, state, context=None):
        """枚举指定区域/房间承诺下的展开，不把贪心执行偏好当成合法性约束。"""
        targets = self.work_targets(state)
        region, room, previous = self._normalized_context(targets, context)
        targets = [
            t
            for t in targets
            if (t["region"] != previous if region is None else t["region"] == region)
            and (room is None or t["room"] == room)
        ]
        return [self.refine(self.representation.domain, state, target) for target in targets]

    def build_cognitive_map(self, state, region=None):
        """构建一次区域调用的加权图，不选择区域或改变真实执行上下文。

        节点为 (进度元组, 玩家位置)，边为 (程序, 物品, 后继节点, 成本)。
        起点继承当前有效房间承诺；其余节点的位置就是刚成功交互的房间，
        可直接推得房间承诺，因此无须把房间重复存入节点。
        每个假设节点都重新计算工作，取件新开启的本区交付也必须完成。
        满足整个任务目标或区域已无工作时停止展开，所有叶节点都是终点。
        """
        # 1. 区域由顶层选择或调用方显式给出；建图本身不采样、不更新 Q。
        if region is None:
            region = self.region
        if region not in self.PROGRAMS:
            raise ValueError("建图前须先选择区域，或显式指定 R1、R2、R3")
        problem = self.representation.problem
        room_map = self.representation.mdp.map
        items = sorted(state["progress"])
        start = (tuple(state["progress"][item] for item in items), state["player_pos"])
        required = [(items.index(item), stage) for item, stage in problem.goal.items()]
        initial_room = None
        if region == self.region:
            # 实际交互可能刚被 observe 接收、尚未进入下一次 _plan；查询时也
            # 应使用其生效后的承诺，但不能提前提交上下文或关闭区域调用。
            _, initial_room, _ = self._normalized_context(self.work_targets(state))
        graph = {start: []}
        pending = [start]

        for node in pending:
            progress, position = node
            if all(progress[index] == stage for index, stage in required):
                continue

            # 2. 根据假设进度产生区域内当前能做的工作。区域外尚未取到的
            # 物品，即使目的地在本区，也不会提前产生送件工作。
            work = []
            for index, item in enumerate(items):
                stage = progress[index]
                if stage == 2:
                    continue
                if stage == 0:
                    program = "CollectItem"
                    destination = state["item_positions"][item]
                else:
                    program = "DeliverItem"
                    destination = state["target_positions"][problem.matches[item]]
                room = room_map.cell_rooms[destination]
                if room_map.room_regions.get(room) == region:
                    work.append((index, program, item, destination, room))

            # 3. 首次交互后建立房间承诺；房间清空才允许转到本区域其他房间。
            # 起点可能仍处于接近区域的途中，不能仅凭当前位置提前承诺房间。
            if node == start:
                committed_room = initial_room
            else:
                committed_room = room_map.cell_rooms[position]
            room_work = [target for target in work if target[4] == committed_room]
            if room_work:
                work = room_work

            # 4. 区域无工作时不再建边。这既允许区域返回，也保留取件后只携带
            # 但需到其他区域送达的终点，而不把目标误写成固定的全送达进度。
            for index, program, item, destination, _ in work:
                next_progress = list(progress)
                next_progress[index] += 1
                successor = (tuple(next_progress), destination)
                cost = self.representation.mdp.expected_cost(
                    position,
                    destination,
                    step_cost=self.step_cost,
                    item_cost=self.item_cost,
                    load=progress.count(1),
                    region=region,
                    interaction_steps=1,
                )
                graph[node].append((program, item, successor, cost))
                if successor not in graph:
                    graph[successor] = []
                    pending.append(successor)
        return graph

    def _plan(self, state):
        """交互后维护承诺，必要时按 Q 选区域，再搜索并执行首条取送边。"""
        # 1. 仅在实际交互完成后更新房间/区域承诺；查询建图不关闭调用区间。
        if self._trial_q is None:
            self._trial_q = self.q.copy()
        targets = self.work_targets(state)
        region, room, previous = self._normalized_context(targets)
        if self.last_interaction is not None and self.last_interaction["step"] > self._processed_interaction:
            self._processed_interaction = self.last_interaction["step"]
        if self.region is not None and region is None:
            call = self.region_calls[-1]
            call["end_step"], call["end_state"] = len(self.records), deepcopy(state)
        self.region, self.room, self._previous_region = region, room, previous
        # 2. 区域返回后才重新选择；局内始终使用开局冻结的 Q。
        if self.region is None:
            available = [
                region
                for region in self.PROGRAMS
                if region != self._previous_region and any(t["region"] == region for t in targets)
            ]
            probabilities = self.program_probabilities(available)
            self.region = self.PROGRAMS[int(self.rng.choice(3, p=probabilities))]
            self.selections.append(
                dict(
                    step=len(self.records),
                    q=self._trial_q.tolist(),
                    available=available,
                    probabilities=probabilities.tolist(),
                    selected=self.region,
                )
            )
            # 调用从接近区域之前开始，区间内每个真实物理步均归该区域。
            self.region_calls.append(
                dict(
                    region=self.region,
                    start_step=len(self.records),
                    end_step=None,
                    start_state=deepcopy(state),
                    end_state=None,
                )
            )
        # 3. 搜索算法与其他 Agent 完全相同。区域清空或 G 都会停止图展开，
        # 因此无出边节点就是本次区域调用的终点集合。
        graph = self.build_cognitive_map(state)
        items = sorted(state["progress"])
        start = (tuple(state["progress"][item] for item in items), state["player_pos"])
        goals = {node for node, edges in graph.items() if not edges}
        self.planning = self.search(graph, start, goals, beam_width=self.beam_width)

        # 4. 只执行找到的首条边。保留候选的房间/区域信息供执行日志使用；
        # 下一次真实交互后重新建图，尚未清空的区域与房间仍保持承诺。
        candidates = []
        room_map = self.representation.mdp.map
        for program, item, successor, cost in graph[start]:
            room = room_map.cell_rooms[successor[1]]
            candidates.append(
                dict(program=program, item=item, target=successor[1], cost=cost, room=room, region=self.region)
            )
        first_program, first_item, first_node, first_cost = self.planning["path"][0]
        selected = dict(
            program=first_program,
            item=first_item,
            target=first_node[1],
            cost=first_cost,
            room=room_map.cell_rooms[first_node[1]],
            region=self.region,
        )
        plan = self._start_work(state, candidates, selected)
        self.decisions[-1].update(region=self.region, room=self.room, replanned=True)
        return plan

    def finish_trial(self, learn=True):
        """按实际调用区间累计奖励，每个使用区域只在终局更新一次Q。

        最后一次交互已由observe接收，这里关闭最后调用。区间是[start,end)，
        包含区域外接近；重复回访累加，不按持续时间平均，不重复计入子schema。
        """
        if not self.terminated or not self.region_calls:
            return None
        if self.learning is not None:
            return self.learning
        call = self.region_calls[-1]
        call["end_step"], call["end_state"] = len(self.records), deepcopy(self._last_state)
        self.region, self.room = None, None
        used = {call["region"] for call in self.region_calls}
        returns = {region: 0.0 for region in self.PROGRAMS if region in used}
        for call in self.region_calls:
            # 按每步原顺序累加，保持与逐物理步归属的旧数值结果一致。
            for record in self.records[call["start_step"] : call["end_step"]]:
                returns[call["region"]] += record.reward
        if learn:
            for region, total_return in returns.items():
                index = self.PROGRAMS.index(region)
                self.q[index] = self._trial_q[index] + self.alpha * (total_return - self._trial_q[index])
        self.learning = dict(
            programs=list(returns),
            returns=returns,
            q_before=self._trial_q.tolist(),
            q_after=self.q.tolist(),
            updated=bool(learn),
            completed=True,
        )
        self.learning["return"] = float(sum(returns.values()))
        return self.learning

"""Agent 的公共基类：持有表征，执行绑定的基础动作并接收真实反馈。

Representation 保存任务规则与空间知识；BaseAgent 提供两项通用能力：
搜索调用方给定的加权图，以及执行子类给定的基础绑定动作。
它只认识 Navigate、Pickup、Deliver；具体程序、图和成本由子类决定。
"""

from copy import deepcopy
from heapq import heappop, heappush
from itertools import count

import numpy as np

from .representation import DIRECTIONS, Representation
from ..environment import Action


class BaseAgent:
    """持有表征、搜索器与基础执行状态；子类用 _plan 决定下一段工作。"""

    def __init__(self, room_map, gamma=0.9, arrival_reward=1.0, seed=0, step_cost=0.1, item_cost=0.0, *, fixed_ties=False):
        """每个实例拥有独立表征与随机流，空间知识可跨该实例的多局任务复用。"""
        self.representation = Representation(room_map, gamma, arrival_reward, fixed_ties=fixed_ties)
        self.step_cost = step_cost
        self.item_cost = item_cost
        self.rng = np.random.default_rng(seed)

    def reset(self, problem):
        """接收任务事实并清空当局上下文，保留空间模型、随机流与 Agent 已学参数。"""
        self.representation.set_problem(problem)

        # 第一组是执行中的工作：当前绑定动作、尚未执行的计划和等待反馈的
        # 物理动作。新任务不能继续使用上一局的目标或尚未确认的动作。
        self.ground_action = None
        self._plan_queue = []
        self._pending_action = None

        # 第二组是当局状态与日志。初态要复制，避免Agent内部记录和Problem
        # 共用可变字典；是否结束直接按任务目标判断，也支持初态已达标的任务。
        self._last_state = deepcopy(problem.initial_state)
        self.terminated = self.representation.domain.is_goal(self._last_state, problem.goal)
        self.phase = None
        self.region = None
        self.last_interaction = None
        self.records = []
        # 保留 action_schemas 日志字段：每条记录表示一次 schema 的绑定调用。
        self.action_schemas = []
        # None表示本局尚未结算；finish_trial会缓存结果，避免重复结算。
        self.learning = None

    def search(self, graph, start, goals, beam_width=1):
        """在有限无环图上按层进行束搜索，返回保留的最低成本完整路径。

        graph 是邻接表，出边为 (程序, 对象, 目标节点, 成本)。初始节点与
        目标集合单独传入，节点已包含后续决策所需的完整状态。
        搜索只读取节点、连接和边成本，具体状态与动作的含义由子类定义。

        每轮先展开当前层的全部非目标候选，再从下一层候选中保留累计
        成本最低的 B 条；不同深度从不混合剪枝。堆只用于同层成本筛选，
        单调序号避免比较节点。相对误差 1e-12 内视为并列，默认均匀抽样；
        静态筛选使用 fixed_ties，按出边的生成顺序取最先的候选。

        已保留的目标路径单独收集且不再扩展，所有层结束后择优返回。
        None 表示每层均不剪枝，穷举当前有限任务图并取得全局最小成本。
        同一节点的不同候选路径分别保留，不按节点合并。
        """
        # 1. 准备起始候选。序号同时用于堆中的同成本排序和后续随机并列
        # 选择，避免Python尝试比较可能不可排序的节点对象或整条路径。
        if beam_width is not None:
            if type(beam_width) is not int or beam_width < 1:
                raise ValueError("beam_width 必须为正整数，或用 None 表示不剪枝")
        serial = count()
        # 候选条目：累计成本、唯一序号、当前节点、动作路径。
        layer = [(0.0, next(serial), start, [])]
        completed = []
        while layer:
            candidates = []

            # 2. 完整展开当前深度。先按生成顺序处理父路径，使并列候选的
            # 顺序可复现；到达目标的路径单独保存，不再生成后续动作。
            # 必须等本层所有父路径展开完，才能共同筛选下一层。
            for entry in sorted(layer, key=lambda candidate: candidate[1]):
                cost, _, node, path = entry
                if node in goals:
                    heappush(completed, entry)
                    continue
                for edge in graph.get(node, ()):
                    next_cost = cost + edge[3]
                    next_node = edge[2]
                    next_path = path + [edge]
                    next_entry = (next_cost, next(serial), next_node, next_path)
                    heappush(candidates, next_entry)

            # 3. 对下一层统一剪枝。只有候选数超过束宽时才需要筛选；
            # None或候选数不足时全部保留，不额外进行随机选择。
            if beam_width is not None and len(candidates) > beam_width:
                retained = [heappop(candidates) for _ in range(beam_width)]
                cutoff = retained[-1][0]

                # 先取成本最低的B项，再收齐与第B项近似同成本的候选。
                # 这样不会因堆先弹出了谁，就偏向保留某一条边界并列路径。
                while candidates and np.isclose(candidates[0][0], cutoff, rtol=1e-12, atol=0):
                    retained.append(heappop(candidates))
                below = []
                boundary = []
                for entry in retained:
                    at_boundary = np.isclose(entry[0], cutoff, rtol=1e-12, atol=0)
                    if at_boundary:
                        boundary.append(entry)
                    else:
                        below.append(entry)

                # 低于边界的路径全部保留，剩余名额由边界候选均匀随机填充。
                # 抽样前按生成序号排序，以保证同一随机种子可复现同一选择。
                boundary.sort(key=lambda entry: entry[1])
                slots = beam_width - len(below)
                if self.representation.mdp.fixed_ties:
                    boundary = boundary[:slots]
                elif len(boundary) > slots:
                    selected_indices = self.rng.choice(len(boundary), size=slots, replace=False)
                    boundary = [boundary[index] for index in selected_indices]
                layer = below + boundary
            else:
                layer = candidates

        # 4. 所有层结束后，在保留下来的完整路径中比较总成本。目标路径
        # 可以有不同深度，不能把第一个或最浅的目标直接当作最低成本解。
        if not completed:
            raise ValueError("当前搜索未找到通往目标的路径；有限束宽可能已剪去可行分支")
        best = heappop(completed)
        tied = [best]
        while completed and np.isclose(completed[0][0], best[0], rtol=1e-12, atol=0):
            tied.append(heappop(completed))
        if len(tied) > 1:
            tied.sort(key=lambda entry: entry[1])
            selected_index = 0 if self.representation.mdp.fixed_ties else int(self.rng.choice(len(tied)))
            best = tied[selected_index]
        return dict(path=best[3], cost=best[0])

    def act(self, state):
        """推进内部展开并返回一个物理动作；重复调用直到observe前返回同一动作。

        同格Navigate在内部零步完成，随后可继续执行列表中的下一绑定动作。
        不会自动给任意Navigate补取送操作；列表由具体Agent明确提供。
        """
        # 1. 已结束的任务不能继续行动；已发出但未收到反馈的动作直接复用，
        # 避免一次物理步被重复规划或重复随机采样。
        if self.terminated:
            raise ValueError("任务已经结束")
        if self._pending_action is not None:
            return self._pending_action

        # 2. 没有正在执行的绑定动作时，才从子类计划中取下一项。前提只在
        # 动作开始时检查一次，随后持续执行；导航途中不重新选择宏动作。
        while self.ground_action is None:
            if not self._plan_queue:
                self._plan_queue = list(self._plan(state))
            self.ground_action = self._plan_queue.pop(0)
            if not self.representation.domain.is_applicable(state, self.ground_action):
                raise ValueError(f"绑定动作前提不满足：{self.ground_action}")
            self.action_schemas.append(
                dict(
                    name=self.ground_action.name,
                    args=self.ground_action.args,
                    start_step=len(self.records),
                    end_step=None,
                    region=self.region or "all",
                )
            )

            # 同格导航不需要物理步，也不会产生真实反馈。因此在这里完成
            # 该绑定动作，再由循环继续取下一项；取送仍必须交给环境执行。
            if self.ground_action.name == "Navigate":
                target = int(self.ground_action.args[1][1:])
                if state["player_pos"] == target:
                    self.action_schemas[-1]["end_step"] = len(self.records)
                    self.ground_action = None

        # 3. 将当前绑定动作转换成恰好一个物理动作。导航由空间表征给出
        # 方向概率；取送直接给定物品，不在此处预先修改环境中的进度。
        if self.ground_action.name == "Navigate":
            self.phase = "navigate"
            target = int(self.ground_action.args[1][1:])
            navigation_region = self.region or "all"
            probabilities = self.representation.mdp.action_probabilities(
                state["player_pos"], target, region=navigation_region
            )
            direction_index = int(self.rng.choice(4, p=probabilities))
            direction = DIRECTIONS[direction_index]
            self._pending_action = Action(direction)
        else:
            self.phase = "interact"
            kind = {"Pickup": "PICKUP", "Deliver": "DELIVER"}[self.ground_action.name]
            self._pending_action = Action(kind, item=self.ground_action.args[0])
        return self._pending_action

    def observe(self, record):
        """依据真实位置和进度确认schema完成，保存每一物理步，包括末次交付。

        反馈只消费一次，不能把发出取送指令当成成功。符号推演result不在这里调用。
        程序收益稍后按这些真实记录结算；内部到达奖励不会进入本记录。
        """
        # 1. 只接受当前待执行动作的下一条反馈。先核对编号与动作，再保存
        # 快照，保证一条反馈只能消费一次且日志不会被外部后续修改。
        if record.index != len(self.records) or record.action != self._pending_action:
            raise ValueError("反馈与当前待执行动作或物理步编号不一致")
        self.records.append(deepcopy(record))
        self._last_state = deepcopy(record.next_state)
        self.terminated = record.terminated

        # 2. 用环境返回的实际状态确认绑定动作是否完成。导航看是否到达
        # 目标格；取送看物品进度，不能仅凭“已发出指令”判断成功。
        current = self.ground_action
        if current.name == "Navigate":
            target = int(current.args[1][1:])
            completed = record.next_state["player_pos"] == target
        else:
            item = current.args[0]
            if current.name == "Pickup":
                expected_progress = 1
            else:
                expected_progress = 2
            completed = record.next_state["progress"][item] == expected_progress
            if completed:
                self.last_interaction = dict(
                    name=current.name, item=item, target=record.next_state["player_pos"], step=record.index
                )

        # 3. 完成时关闭该schema的日志区间，下次act才会继续下一项。
        # 无论绑定动作是否完成，本次物理动作的反馈都已消费，可以发下一步。
        if completed:
            self.action_schemas[-1]["end_step"] = len(self.records)
            self.ground_action = None
        self._pending_action = None

    def _plan(self, state):
        """子类决策入口：返回下一段 GroundAction 列表，基类只负责执行。"""
        raise NotImplementedError("具体 Agent 必须实现 _plan，明确下一段绑定动作")

    def finish_trial(self, learn=True):
        """默认仅结算真实回报；有学习规则的子类自行实现程序收益归属及更新。"""
        # 未结束时不结算。已结束后仅首次汇总真实物理奖励，并缓存同一结果；
        # 基类没有参数更新规则，learn参数保留给具有学习能力的子类共用接口。
        if not self.terminated:
            return None
        if self.learning is None:
            trial_return = float(sum(record.reward for record in self.records))
            self.learning = {
                "return": trial_return,
                "updated": False,
                "completed": True,
            }
        return self.learning

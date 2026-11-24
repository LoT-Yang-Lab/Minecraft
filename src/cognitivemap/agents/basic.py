"""BasicAgent：定义取送程序，按进度、位置与 SR 成本规划下一条宏动作。

build_cognitive_map 构造当前任务的加权认知图；_plan 将图交给通用搜索，
_start_work 将选定结果展开为基础动作。
基础动作的逐步执行、真实反馈与完成判断由 BaseAgent 负责。
"""

import numpy as np

from .base import BaseAgent


class BasicAgent(BaseAgent):
    """以 CollectItem/DeliverItem 为程序，按 SR 期望成本搜索并在交互后重规划。"""

    def __init__(self, room_map, gamma=0.9, arrival_reward=1.0, seed=0, step_cost=0.1, item_cost=0.0, beam_width=1):
        """束宽指定每层保留的候选数；默认 1，None 表示逐层均不剪枝。"""
        super().__init__(room_map, gamma, arrival_reward, seed, step_cost, item_cost)
        self.beam_width = beam_width

    def reset(self, problem):
        """重置共同执行状态，并清空本局取送子程序的目标、绑定及选择日志。"""
        super().reset(problem)
        self.program = None
        self.target = None
        self.interaction = None
        self.decisions = []
        self.planning = None

    # Basic 的决策主流程：构建当前任务的加权认知图，再搜索完整计划。
    def build_cognitive_map(self, state):
        """返回当前任务的邻接表，节点为 (进度元组, 玩家位置)。

        从传入状态开始，只展开实际可达的取送动作；满足任务目标后停止。
        每条边存 (程序, 物品, 后继节点, 成本)，创建时按源位置、目标位置
        及源进度中的负载直接计算 SR 期望成本。同进度但位置不同的状态
        分别保留，因此每条边都有确定成本，搜索无需额外的位置上下文。
        """
        # 1. 固定进度元组的物品顺序，并准备起点和目标要求。
        # 目标可能只约束部分物品，因此不能一律用 (2, 2, 2) 判断结束。
        problem = self.representation.problem
        items = sorted(state["progress"])
        start = (tuple(state["progress"][item] for item in items), state["player_pos"])
        required = [(items.index(item), stage) for item, stage in problem.goal.items()]
        graph = {start: []}
        pending = [start]

        # 2. 逐个展开可达节点。新节点追加到 pending，之后也会进入本循环；
        # 已建节点只保存一次，但不同前驱到它的边都保留。
        for node in pending:
            progress, position = node
            if all(progress[index] == stage for index, stage in required):
                continue
            load = progress.count(1)
            for index, item in enumerate(items):
                stage = progress[index]
                if stage == 2:
                    continue

                # 3. 未取物品只能取件，已携带物品只能交付；动作终点决定后继位置。
                if stage == 0:
                    program = "CollectItem"
                    destination = state["item_positions"][item]
                else:
                    program = "DeliverItem"
                    destination_name = problem.matches[item]
                    destination = state["target_positions"][destination_name]
                next_progress = list(progress)
                next_progress[index] += 1
                successor = (tuple(next_progress), destination)

                # 4. 在建边时计算 SR 期望成本。导航与末尾的一次取／送，
                # 都按源节点的负载计费；这里只推演图节点，不修改真实环境。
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

    def _plan(self, state):
        """宏动作决策入口：建图、搜索到目标，再启动首边；交互后重新调用。"""
        # 1. 建立当前任务的带权图，并找出所有满足目标的节点。
        graph = self.build_cognitive_map(state)
        items = sorted(state["progress"])
        start = (tuple(state["progress"][item] for item in items), state["player_pos"])
        required = [(items.index(item), stage) for item, stage in self.representation.problem.goal.items()]
        goals = set()
        for node in graph:
            progress, _ = node
            if all(progress[index] == stage for index, stage in required):
                goals.add(node)

        # 2. 搜索到目标的完整路径，但这次只执行路径的首条宏动作。
        # 等它的真实交互完成后，再从环境反馈的新状态重新建图、搜索。
        self.planning = self.search(graph, start, goals, beam_width=self.beam_width)
        first_program, first_item, first_node, first_cost = self.planning["path"][0]
        selected = dict(program=first_program, item=first_item, target=first_node[1], cost=first_cost)

        # 3. 首层全部候选只用于记录和对照；实际执行项已经由搜索首边确定。
        candidates = []
        for program, item, successor, cost in graph[start]:
            candidates.append(dict(program=program, item=item, target=successor[1], cost=cost))
        return self._start_work(state, candidates, selected)

    # 选定程序后的共同执行入口，不在这里再次选择。
    def _start_work(self, state, candidates, selected):
        """将已选程序交给基础执行器，同时保存本次取送绑定与决策记录。

        这里不再选择目标，也不再次搜索。Basic 的搜索结果与 Object/Location
        的受约束选择都从此处进入同一套 Navigate 加交互执行流程。
        """
        # 将宏动作绑定到具体位置，再展开为 Navigate 和一次取／送。
        self.program = selected["program"]
        self.target = selected["target"]
        actions = self.refine(self.representation.domain, state, selected)
        self.interaction = actions[-1]

        # 保存决策当时的进度和候选，便于和之后的真实执行记录对照。
        self.decisions.append(
            dict(
                step=len(self.records),
                player_pos=state["player_pos"],
                progress=state["progress"].copy(),
                load=sum(value == 1 for value in state["progress"].values()),
                candidates=candidates,
                selected=selected.copy(),
            )
        )
        return actions

    @staticmethod
    def refine(domain, state, target):
        """将一个取送程序绑定为导航与交互；查询与实际执行共用这份定义。

        只读取传入状态和候选，不采样、不记录选择，也不修改执行上下文。
        显式接收符号规则，使理论分析无需创建运行中的 Agent 也能复用。
        每次展开按当前玩家位置绑定导航起点，目标保持候选指定的位置。
        """
        # 程序名属于 Basic 层；实际执行时只交给 Base 能识别的基础 schema。
        destination_cell = f"c{target['target']}"
        interaction_names = {"CollectItem": "Pickup", "DeliverItem": "Deliver"}
        interaction_name = interaction_names[target["program"]]
        navigation = domain.ground("Navigate", f"c{state['player_pos']}", destination_cell)
        interaction = domain.ground(interaction_name, target["item"], destination_cell)
        return [navigation, interaction]

    # 合法候选查询与派生 Agent 复用的局部选择。
    def work_targets(self, state):
        """将基础交互候选组织为取送子程序；这些程序从 Basic 层才开始定义。"""
        # Domain 负责给出合法的取／送交互，这里只转换为 Basic 的程序候选。
        candidates = []
        for interaction in self.representation.domain.candidate_interactions(state):
            if interaction.name == "Pickup":
                program = "CollectItem"
            else:
                program = "DeliverItem"
            item = interaction.args[0]
            position = int(interaction.args[1][1:])
            candidates.append(dict(program=program, item=item, target=position))
        return candidates

    def refinements(self, state, context=None):
        """返回所有合法取送工作的两个 schema 展开；不按贪心删去理论候选。"""
        return [self.refine(self.representation.domain, state, target) for target in self.work_targets(state)]

    def choose_target(self, state, candidates, region="all"):
        """供 Object/Location 使用：在它们允许的目标中选择并启动一段工作。

        只负责当前候选的 SR 成本比较，并列均匀随机；绑定、展开和记录统一
        交给 _start_work。Basic 自身的 _plan 使用完整搜索，不调用此方法。
        """
        # 1. 对当前允许的每个候选，估计导航加一次交互的 SR 成本。
        load = sum(value == 1 for value in state["progress"].values())
        scored = []
        for target in candidates:
            cost = self.representation.mdp.expected_cost(
                state["player_pos"],
                target["target"],
                step_cost=self.step_cost,
                item_cost=self.item_cost,
                load=load,
                region=region,
                interaction_steps=1,
            )
            scored.append({**target, "cost": float(cost)})
        # 2. 找到成本最小的全部候选，并列时等概率选择一个。
        costs = np.array([candidate["cost"] for candidate in scored])
        minimum_cost = costs.min()
        tied = np.isclose(costs, minimum_cost, rtol=1e-12, atol=0)
        best_indices = np.flatnonzero(tied)
        selected_index = int(self.rng.choice(best_indices))
        selected = scored[selected_index]

        # 3. 复用同一套绑定和记录流程，不在执行阶段再次改变选择。
        return self._start_work(state, scored, selected)

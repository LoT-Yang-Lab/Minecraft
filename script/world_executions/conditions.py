"""任务设计第 2.1 节的九个静态执行条件，共用正式 Agent 的规划和执行逻辑。"""

from itertools import permutations

import numpy as np

from cognitivemap.agents import BasicAgent, LocationAgent, ObjectAgent


PRIORITIES = tuple("".join(order) for order in permutations("123"))
CONDITIONS = ("Basic", *ObjectAgent.PROGRAMS, *PRIORITIES)


class _FixedObject(ObjectAgent):
    """顶层在开局选定指定程序，程序内部沿用 ObjectAgent 的搜索。"""

    def __init__(self, room_map, program, **settings):
        super().__init__(room_map, **settings)
        self.fixed_program = program

    def program_probabilities(self):
        return np.array([float(g == self.fixed_program) for g in self.PROGRAMS])


class _FixedLocation(LocationAgent):
    """每当一个 WorkInRegion 返回，都在仍有工作的区域中重新按固定优先级选。"""

    def __init__(self, room_map, priority, **settings):
        super().__init__(room_map, **settings)
        self.priority = tuple(f"R{number}" for number in priority)

    def program_probabilities(self, available=None):
        available = self.PROGRAMS if available is None else available
        selected = next(region for region in self.priority if region in available)
        return np.array([float(region == selected) for region in self.PROGRAMS])


def make_agents(room_map, *, gamma=0.9, arrival_reward=1.0, step_cost=0.1, item_cost=0.0):
    """创建九个执行器，各实例在一批布局中反复 reset；调用方用 finish_trial(learn=False) 结算。

    导航并列按 UP、DOWN、LEFT、RIGHT 排序，搜索并列按候选生成顺序（物品 A、B、C）。
    各实例的导航边成本由同一确定性移动策略计算。常规训练仍使用均匀并列选择。
    """
    settings = dict(gamma=gamma, arrival_reward=arrival_reward, step_cost=step_cost,
                    item_cost=item_cost, beam_width=1, fixed_ties=True)
    agents = {"Basic": BasicAgent(room_map, **settings)}
    for program in ObjectAgent.PROGRAMS:
        agents[program] = _FixedObject(room_map, program, **settings)
    for priority in PRIORITIES:
        agents[priority] = _FixedLocation(room_map, priority, **settings)
    return agents

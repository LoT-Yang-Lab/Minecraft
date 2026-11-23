"""BasicAgent：每次完成取送后，在全部合法目标中选择下一段工作。"""

import numpy as np

from . import execution
from .representation import Representation


class BasicAgent:
    """以CollectItem/DeliverItem为程序，每次成功交互后重新选择下一段工作。"""

    def __init__(self, room_map, gamma=0.9, arrival_reward=1.0, seed=0, step_cost=0.1, item_cost=0.0):
        """持有独立表征与随机流；目标选择和实际执行状态由自身维护。"""
        self.representation = Representation(room_map, gamma, arrival_reward)
        self.step_cost, self.item_cost = step_cost, item_cost
        self.rng = np.random.default_rng(seed)

    def reset(self, problem):
        """绑定本局任务并清空执行上下文，保留空间表征与随机流。"""
        execution.reset(self, problem)

    def refinements(self, state, context=None):
        """返回所有合法取送工作的两schema展开；不按贪心删去理论候选。"""
        return [
            [
                self.representation.domain.ground("Navigate", f"c{state['player_pos']}", f"c{target['target']}"),
                self.representation.domain.ground(
                    "Pickup" if target["program"] == "CollectItem" else "Deliver",
                    target["item"],
                    f"c{target['target']}",
                ),
            ]
            for target in execution.work_targets(self, state)
        ]

    def _plan(self, state):
        """在当前全部可取送目标中比较SR期望成本，绑定到一次交互完成为止。"""
        return execution.choose_target(self, state, execution.work_targets(self, state))

    def act(self, state):
        """按当前程序输出一个物理动作，等待真实反馈后再继续。"""
        return execution.act(self, state)

    def observe(self, record):
        """接收真实执行结果，推进本局动作与调用记录。"""
        execution.observe(self, record)

    def finish_trial(self, learn=True):
        """结算本局真实反馈；Basic没有程序Q，也不更新参数。"""
        if not self.terminated:
            return None
        if self.learning is None:
            self.learning = {
                "return": float(sum(record.reward for record in self.records)),
                "updated": False,
                "completed": True,
            }
        return self.learning

"""BasicAgent：每次完成取送后，在全部合法目标中选择下一段工作。"""

from ..base.agent import BaseAgent
from ..base.model import ActionSchema


class BasicAgent(BaseAgent):
    """以CollectItem/DeliverItem为程序，每次成功交互后重新选择下一段工作。"""

    def refinements(self, state, context=None):
        """返回所有合法取送工作的两schema展开；不按贪心删去理论候选。"""
        return [
            [
                ActionSchema("Navigate", (f"c{state['player_pos']}", f"c{target['target']}")),
                ActionSchema(
                    "Pickup" if target["program"] == "CollectItem" else "Deliver",
                    (target["item"], f"c{target['target']}"),
                ),
            ]
            for target in self.domain.targets(state)
        ]

    def _plan(self, state):
        """在当前全部可取送目标中比较SR期望成本，绑定到一次交互完成为止。"""
        return self.choose_target(state, self.domain.targets(state))

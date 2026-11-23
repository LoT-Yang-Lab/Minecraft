"""BasicAgent：每次完成取送后，在全部合法目标中选择下一段工作。"""

import numpy as np

from .base import BaseAgent


class BasicAgent(BaseAgent):
    """以CollectItem/DeliverItem为程序，每次成功交互后重新选择下一段工作。"""

    def reset(self, problem):
        """重置共同执行状态，并清空本局取送子程序的目标、绑定及选择日志。"""
        super().reset(problem)
        self.program = self.target = self.interaction = None
        self.decisions = []

    def work_targets(self, state):
        """将基础交互候选组织为取送子程序；这些程序从 Basic 层才开始定义。"""
        return [
            dict(
                program="CollectItem" if schema.name == "Pickup" else "DeliverItem",
                item=schema.args[0],
                target=int(schema.args[1][1:]),
            )
            for schema in self.representation.domain.candidate_interactions(state)
        ]

    def choose_target(self, state, candidates, region="all"):
        """在允许的取送子程序中作 B=1 选择，展开为导航加一次交互。

        同时保存候选成本，供上层 Agent 添加程序上下文。这里不执行实际动作，
        也不累计预测奖励到真实学习回报中。
        """
        load = sum(value == 1 for value in state["progress"].values())
        scored = []
        for target in candidates:
            steps = self.representation.mdp.expected_steps(target["target"], region=region)
            cost = (self.step_cost + self.item_cost * load) * (steps[state["player_pos"]] + 1)
            scored.append({**target, "cost": float(cost)})
        costs = np.array([candidate["cost"] for candidate in scored])
        best = np.flatnonzero(np.isclose(costs, costs.min(), rtol=1e-12, atol=0))
        selected = scored[int(self.rng.choice(best))]
        self.program, self.target = selected["program"], selected["target"]
        item, cell = selected["item"], f"c{self.target}"
        name = "Pickup" if self.program == "CollectItem" else "Deliver"
        self.interaction = self.representation.domain.ground(name, item, cell)
        self.decisions.append(
            dict(
                step=len(self.records),
                player_pos=state["player_pos"],
                progress=state["progress"].copy(),
                load=load,
                candidates=scored,
                selected=selected.copy(),
            )
        )
        return [self.representation.domain.ground("Navigate", f"c{state['player_pos']}", cell), self.interaction]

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
            for target in self.work_targets(state)
        ]

    def _plan(self, state):
        """在当前全部可取送目标中比较SR期望成本，绑定到一次交互完成为止。"""
        return self.choose_target(state, self.work_targets(state))

"""静态九条件必须在同一布局使用相同的确定性并列规则，按绑定条件产生真实行为。"""

import numpy as np

from cognitivemap.agents import SpatialMDP
from cognitivemap.agents.representation import DIRECTIONS
from cognitivemap.environment import DeliveryEnv
from script.world_executions.conditions import CONDITIONS, make_agents
from script.world_executions.worlds import World, load_map, make_problem


def test_all_conditions_on_document_example_ignore_random_seed():
    world = load_map()
    problem = make_problem(World(0, ("L1", "L4", "L7", "L5", "L2", "L8")), world)
    agents = make_agents(world)
    assert tuple(agents) == CONDITIONS and len(CONDITIONS) == 9
    for condition, agent in agents.items():
        histories = []
        for seed in (4, 17):
            env = DeliveryEnv(world)
            env.reset(problem)
            agent.reset(problem)
            agent.rng = np.random.default_rng(seed)
            path = []
            while not env.terminated:
                action = agent.act(env.state)
                state, _, _, info = env.step(action)
                agent.observe(info["record"])
                path.append((action.kind, action.item, state["player_pos"]))
            agent.finish_trial(learn=False)
            histories.append(path)
        assert histories[0] == histories[1]
        if condition in ("Package", "Batch"):
            events = "".join("C" if action == "PICKUP" else "D" for action, _, _ in path
                             if action in ("PICKUP", "DELIVER"))
            assert events == {"Package": "CDCDCD", "Batch": "CCCDDD"}[condition]
            assert not agent.learning["updated"]
        if condition.isdigit():
            for call in agent.selections:
                assert call["selected"] == next(f"R{n}" for n in condition if f"R{n}" in call["available"])
            assert not agent.learning["updated"]
        if condition == "123":
            assert [call["region"] for call in agent.region_calls] == ["R1", "R2", "R1", "R3"]


def test_fixed_navigation_cost_follows_the_executed_tie_rule():
    world = load_map()
    default = SpatialMDP(world)
    fixed = SpatialMDP(world, fixed_ties=True)
    target = world.cell_ids[tuple(world.layout["rooms"]["L4"])]
    observed_tie = False
    for domain in ("all", "R2"):
        steps = fixed.expected_steps(target, domain)
        for start in range(len(world.cells)):
            if start == target:
                continue
            usual = default.action_probabilities(start, target, domain)
            options = np.flatnonzero(usual)
            observed_tie |= len(options) > 1
            chosen, = np.flatnonzero(fixed.action_probabilities(start, target, domain))
            assert chosen == options.min()
            landing = world.move(start, DIRECTIONS[chosen])
            np.testing.assert_allclose(steps[start], 1 + steps[landing])
    assert observed_tie

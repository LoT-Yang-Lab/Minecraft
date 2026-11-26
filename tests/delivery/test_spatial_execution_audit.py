"""区域收益核验须按程序调用归属跨区导航和重访成本。"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from cognitivemap.agents import LocationAgent
from cognitivemap.environment import DeliveryEnv, RoomMap
from script.organization_experiment.common import make_problem
from script.spatial_experiment.step5_execution_audit import regional_returns


@pytest.mark.parametrize("beam_width", [1, None], ids=["width-1", "unlimited"])
def test_frozen_returns_include_every_step_of_repeated_region_calls(beam_width):
    layout = Path(__file__).resolve().parents[2] / "data/maps/rooms_pddl_001/grid_layout.json"
    world = RoomMap(json.loads(layout.read_text(encoding="utf-8")))
    trial = SimpleNamespace(task_id=227202, A1=22, A2=30, A3=65, B1=56, B2=39, B3=24)
    problem = make_problem(trial, 34)
    q = (0, 1, 0)
    with threadpool_limits(limits=1, user_api="blas"):
        env, agent = DeliveryEnv(world), LocationAgent(world, beam_width=beam_width)
        returns = regional_returns(agent, env, problem, q, np.random.default_rng(9))
        steps = {region: 0 for region in agent.PROGRAMS}
        for call in agent.region_calls:
            steps[call["region"]] += call["end_step"] - call["start_step"]
        assert len(agent.region_calls) > 3 and sum(steps.values()) == len(env.history)
        np.testing.assert_allclose(returns, [2 - 0.1 * steps[r] for r in agent.PROGRAMS])
        assert not agent.learning["updated"]
        replay = regional_returns(agent, env, problem, q, np.random.default_rng(9))
        np.testing.assert_array_equal(returns, replay)

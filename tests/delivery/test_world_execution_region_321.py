"""验证新模板的集合包含规则，以及紧凑执行摘要与已有完整记录器相符。"""

from itertools import islice

from cognitivemap.environment import DeliveryEnv
from script.world_executions.conditions import make_agents
from script.world_executions.recording import record_trial
from script.world_executions.screen_region_321 import (
    ITEMS, MAX_STEPS, PARAMS, REGIONS, init_worker, premature_switches, screen_batch, target_template,
)
from script.world_executions.worlds import enumerate_worlds, load_map, make_problem


def test_target_template_accepts_extra_endpoint():
    pick = dict(a="R1", b="R1", c="R2")
    drop = dict(a="R1", b="R3", c="R2")
    assert target_template(pick, drop, "R1") == "two_pickups|matched_pair"
    assert target_template(pick, drop, "R2") == "matched_pair"
    assert target_template(pick, drop, "R3") == ""
    assert target_template(pick, dict(a="R2", b="R3", c="R1"), "R1") == "two_pickups"


def test_nine_compact_outcomes_match_full_physical_recorder():
    room_map = load_map()
    env = DeliveryEnv(room_map, step_cost=PARAMS["step_cost"], item_cost=PARAMS["item_cost"])
    agents = make_agents(room_map, **PARAMS)
    world = next(islice(enumerate_worlds(room_map, 2, region_counts=(3, 2, 1)), 321, None))
    problem = make_problem(world, room_map)
    zones = [room_map.room_regions[room] for room in world.rooms]
    pickups, drops = dict(zip(ITEMS, zones[:3])), dict(zip(ITEMS, zones[3:]))
    init_worker()
    _, compact, _ = screen_batch([world])
    assert len(compact) == 9
    for ident, condition, complete, steps, reward, early, *regional in compact:
        trace = record_trial(env, agents[condition], problem, world_id=ident, condition=condition, max_steps=MAX_STEPS)
        assert complete and trace["completed"] and steps == trace["n_steps"]
        assert reward == round(trace["total_reward"], 1)
        assert early == premature_switches(trace["interactions"], pickups, drops)
        expected = trace["region_returns"]
        assert regional == ([round(expected[r], 1) for r in REGIONS] if expected else [None] * 3)

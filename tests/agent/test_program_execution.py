"""新版程序前沿、多目标执行及局末学习的集成验收。"""

import copy

import numpy as np
import pytest

from cognitivemap.agent import HRLAgent, MetaController, PROGRAMS, SRController, frontier
from script.agent_execution import run_episode


def task_for(env):
    return {"start_pos": env.start_pos, "targets": env.targets.copy()}


def program_sequences(program, progress=(0, 0, 0), item=None):
    if progress == (2, 2, 2):
        return {()}
    sequences = set()
    for event in frontier(program, progress, item):
        i = int(event[1]) - 1
        after = list(progress)
        after[i] += 1
        binding = (i if event[0] == "A" else None) if program == "Package" else None
        sequences.update((event, *rest) for rest in program_sequences(program, tuple(after), binding))
    return sequences


def test_program_frontiers_allow_documented_sequences():
    assert PROGRAMS == ("Package", "Batch", "Unigram")
    assert frontier("Package", (1, 0, 0), item=0) == ("B1",)
    assert frontier("Batch", (1, 0, 0)) == ("A2", "A3")
    assert frontier("Batch", (1, 2, 1)) == ("B1", "B3")
    assert set(frontier("Unigram", (1, 0, 2))) == {"B1", "A2"}
    for program in PROGRAMS:
        assert not frontier(program, (2, 2, 2))
    p, b, u = (program_sequences(program) for program in PROGRAMS)
    assert [len(p), len(b), len(u)] == [6, 36, 90]
    assert not p & b
    assert p | b <= u
    assert len(u - p - b) == 48


def test_initial_frontier_and_first_move_are_identical_across_programs(small_env):
    obs, _ = small_env.reset()
    actions, probabilities = [], []
    for program in PROGRAMS:
        agent = HRLAgent(MetaController(value_model="direct"), SRController(rng=np.random.default_rng(7)))
        agent.reset(small_env, program=program)
        actions.append(agent.get_action(obs))
        assert agent.item is None
        assert not hasattr(agent, "goal")
        probabilities.append(agent.sr.get_action_probs(obs["player_pos"],
                                                       [small_env.targets[f"A{i}"] for i in (1, 2, 3)]))
    assert len(set(actions)) == 1
    np.testing.assert_array_equal(probabilities, np.tile(probabilities[0], (3, 1)))


def test_package_binds_actual_pickup_and_ignores_other_pickups(small_env):
    env = small_env
    env.start_pos = env.targets["A2"]
    obs, _ = env.reset()
    agent = HRLAgent(MetaController(value_model="direct"), SRController(rng=np.random.default_rng(1)))
    agent.reset(env, program="Package")
    assert agent.item is None
    assert agent.get_action(obs) == env.Action.INTERACT
    assert agent.item is None
    obs, reward, done, _, _ = env.step(env.Action.INTERACT)
    agent.update(reward, obs, done, learn=False)
    assert agent.item == 1
    assert frontier(agent.program, obs["progress"], agent.item) == ("B2",)
    # 将观测位置放到另一个取件点，不能触发不在前沿的交互。
    other = {**obs, "player_pos": env.targets["A1"]}
    assert agent.get_action(other) != env.Action.INTERACT
    assert agent.item == 1
    env.player_pos = env.targets["B2"]
    assert agent.get_action(env._get_obs()) == env.Action.INTERACT
    obs, reward, done, _, _ = env.step(env.Action.INTERACT)
    agent.update(reward, obs, done, learn=False)
    assert agent.item is None
    assert frontier(agent.program, obs["progress"], agent.item) == ("A1", "A3")


def test_unigram_interacts_at_any_allowed_target(small_env):
    env = small_env
    env.start_pos = env.targets["A1"]
    obs, _ = env.reset()
    agent = HRLAgent(None, SRController())
    agent.reset(env)
    assert agent.get_action(obs) == env.Action.INTERACT
    obs, reward, done, _, _ = env.step(env.Action.INTERACT)
    agent.update(reward, obs, done, learn=False)
    for event in ("A2", "A3", "B1"):
        assert agent.get_action({**obs, "player_pos": env.targets[event]}) == env.Action.INTERACT
    assert agent.get_action({**obs, "player_pos": env.targets["B2"]}) != env.Action.INTERACT


@pytest.mark.parametrize("model", ["linear", "direct"])
@pytest.mark.parametrize("program", PROGRAMS)
@pytest.mark.parametrize("learn", [False, True])
def test_complete_trial_updates_only_selected_program_once(model, program, learn, small_env):
    env = small_env
    env.completion_bonus = 0
    features = np.array([1.5, 2., 2.5])
    meta = MetaController(value_model=model, alpha=.01)
    agent = HRLAgent(meta, SRController(rng=np.random.default_rng(0)))
    before = copy.deepcopy(meta.__dict__)
    record = run_episode(agent, env, task_for(env), features=features, program=program,
                         learn=learn, max_steps=2000)
    assert record["program"] == program
    assert record["steps"] == env.step_count == len(record["actions"])
    assert len(record["positions"]) == len(record["progresses"]) == record["steps"] + 1
    assert record["movement_steps"] + 6 == record["steps"]
    assert record["reward"] == pytest.approx(-env.step_cost * record["steps"])
    assert record["end_progress"] == (2, 2, 2)
    assert tuple(record["events"].split()) in program_sequences(program)
    index = PROGRAMS.index(program)
    assert meta.counts.sum() == int(learn)
    if model == "linear":
        expected = before["weights"]
        if learn:
            expected[index] += meta.alpha * record["reward"] * np.r_[1, features]
        np.testing.assert_allclose(meta.weights, expected)
    else:
        expected = before["q_values"]
        if learn:
            expected[index] += meta.alpha * record["reward"]
        np.testing.assert_allclose(meta.q_values, expected)
    assert record["prediction_error"] == (pytest.approx(record["reward"]) if learn else None)
    learned = meta.get_values(features).copy()
    agent.reset(env, features=features)
    assert agent.program is None and agent.item is None and agent.start_pos is None
    assert agent.steps == 0 and agent.reward == 0
    np.testing.assert_array_equal(meta.get_values(features), learned)


def test_meta_is_selected_once_and_no_updates_before_completion(small_env, monkeypatch):
    meta = MetaController(value_model="direct")
    calls = []
    monkeypatch.setattr(meta, "select_program", lambda features: calls.append(features) or "Batch")
    agent = HRLAgent(meta, SRController(rng=np.random.default_rng(3)))
    run_episode(agent, small_env, task_for(small_env), max_steps=2000)
    assert len(calls) == 1 and meta.counts.tolist() == [0, 1, 0]
    before = meta.q_values.copy()
    with pytest.raises(RuntimeError, match="未进行局末更新"):
        run_episode(agent, small_env, task_for(small_env), max_steps=1)
    np.testing.assert_array_equal(meta.q_values, before)
    assert meta.counts.sum() == 1


def test_grounded_matches_forced_unigram_without_learning(small_env):
    env = small_env
    first = HRLAgent(None, SRController(rng=np.random.default_rng(22)))
    meta = MetaController(value_model="direct")
    second = HRLAgent(meta, SRController(rng=np.random.default_rng(22)))
    a = run_episode(first, env, task_for(env), max_steps=2000)
    b = run_episode(second, env, task_for(env), program="Unigram", learn=False, max_steps=2000)
    assert a["events"] == b["events"] and a["actions"] == b["actions"]
    assert a["reward"] == b["reward"]
    assert a["predicted"] is a["prediction_error"] is None
    assert not meta.counts.any()


@pytest.mark.parametrize("program", PROGRAMS)
def test_paired_renaming_preserves_actions_and_cost(program, small_env):
    env = small_env
    task = task_for(env)
    permutation = {1: 3, 2: 1, 3: 2}
    renamed = {**task, "targets": {f"{label[0]}{permutation[int(label[1])]}": pos
                                   for label, pos in task["targets"].items()}}
    records = []
    for current in (task, renamed):
        agent = HRLAgent(MetaController(value_model="direct"), SRController(rng=np.random.default_rng(5)))
        records.append(run_episode(agent, env, current, program=program, learn=False, max_steps=2000))
    a, b = records
    assert a["actions"] == b["actions"] and a["reward"] == b["reward"]
    expected = [f"{event[0]}{permutation[int(event[1])]}" for event in a["events"].split()]
    assert b["events"].split() == expected


@pytest.mark.parametrize("program", PROGRAMS)
def test_current_grid_completes_with_documented_reward(program, current_env):
    env = current_env
    env.completion_bonus = 0
    agent = HRLAgent(MetaController(value_model="direct"), SRController(rng=np.random.default_rng(0)))
    record = run_episode(agent, env, task_for(env), program=program, learn=False, max_steps=100000)
    assert len(env.cells) == 208
    assert tuple(record["events"].split()) in program_sequences(program)
    assert record["reward"] == pytest.approx(-.1 * record["steps"])
    assert record["steps"] == record["movement_steps"] + 6

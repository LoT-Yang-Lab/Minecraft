"""静态执行一局并保存可回放的物理、逻辑轨迹。坐标和动作编号均从 0 开始。"""

from cognitivemap.agents import LocationAgent, ObjectAgent
from cognitivemap.environment import DeliveryEnv, Problem


ITEMS = ("a", "b", "c")
STATE_COLUMNS = ("player_cell", "progress_a", "progress_b", "progress_c")
STEP_COLUMNS = ("action", "item", "cost", "reward", "ground_action_index")


def decode_state(state_row, problem: Problem):
    """将一行压缩状态还原成环境盘面，可用 agent.representation.domain.facts 读取 PDDL 事实。"""
    cell, *stages = state_row
    initial = problem.initial_state
    progress = dict(zip(ITEMS, stages, strict=True))
    positions = {}
    for item, stage in progress.items():
        if stage == 0:
            positions[item] = initial["item_positions"][item]
        elif stage == 1:
            positions[item] = None
        elif stage == 2:
            positions[item] = initial["target_positions"][problem.matches[item]]
        else:
            raise ValueError(f"未知物品进度：{stage}")
    return dict(player_pos=cell, progress=progress, item_positions=positions,
                target_positions=initial["target_positions"].copy())


def record_trial(env: DeliveryEnv, agent, problem: Problem, *, world_id, condition, max_steps):
    """执行一个固定条件，记录到首次达标或步数上限。复用同一 Agent 的空间缓存，关闭学习。

    第 t 个物理动作位于 steps[t]，绑定动作由最后一列索引到 ground_actions，
    前后状态为 states[t]、states[t+1]。Navigate 的绑定在整个导航期间保持相同。
    步区间采用 [start_step, end_step)，截断时仍在执行的绑定或区域调用保留 end_step=None。
    """
    if max_steps < 0:
        raise ValueError("步数上限必须非负")
    env.reset(problem)
    agent.reset(problem)
    states = [[env.player_pos, *env.progress]]
    steps = []
    interactions = []
    while not env.terminated and len(steps) < max_steps:
        action = agent.act(env.state)
        binding = len(agent.action_schemas) - 1
        _, _, _, info = env.step(action)
        record = info["record"]
        agent.observe(record)
        state = record.next_state
        cell = state["player_pos"]
        states.append([cell, *(state["progress"][item] for item in ITEMS)])
        steps.append([action.kind, action.item, record.cost, record.reward, binding])
        if action.item is not None:
            room = env.map.cell_rooms[cell]
            interactions.append(dict(step=record.index, action=action.kind, item=action.item,
                                     cell=cell, room=room, region=env.map.room_regions[room]))

    # 从实际调用日志提取绑定，保留零步导航。导航的负载取动作开始时的背包，
    # 途中切换到局部 SR 不会改变此次绑定的区域和目标。
    actions = []
    for binding in agent.action_schemas:
        entry = dict(binding)
        if entry["name"] == "Navigate":
            stages = states[entry["start_step"]][1:]
            entry["carrying"] = [item for item, stage in zip(ITEMS, stages) if stage == 1]
        elif entry["name"] == "Deliver":
            entry["destination"] = problem.matches[entry["args"][0]]
        actions.append(entry)

    # 区域回报归给发起调用的区域，包含从区外接近目标的动作和以后返回该区的调用。
    # 正常终止后用 Agent 自身的结算独立核对；截断时仅统计已经执行的前缀。
    completed = env.terminated
    settlement = agent.finish_trial(learn=False) if completed else None
    calls = []
    regional = None
    if isinstance(agent, LocationAgent):
        regional = dict.fromkeys(agent.PROGRAMS, 0.0)
        for call in agent.region_calls:
            start, end = call["start_step"], call["end_step"]
            reward = sum(step[3] for step in steps[start:end])
            region = call["region"]
            calls.append(dict(region=region, start_step=start, end_step=end, reward=reward))
            regional[region] += reward
        if settlement:
            for region, value in settlement["returns"].items():
                if abs(regional[region] - value) > 1e-9:
                    raise ValueError(f"区域 {region} 的记录回报与 Agent 结算不一致")

    return dict(world_id=world_id, condition=condition, completed=completed,
                stop_reason="goal" if completed else "step_limit",
                n_steps=len(steps), total_reward=env.total_reward, total_cost=env.total_cost,
                states=states, steps=steps, ground_actions=actions, interactions=interactions,
                object_program=agent.schema if isinstance(agent, ObjectAgent) else None,
                region_calls=calls, region_returns=regional)

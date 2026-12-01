"""执行入口留空任务，并按实际发生的取送事件给序列分类。"""


def pattern(events):
    """从完整任务的六次交互区分 Package、Batch 和 Mixed。"""
    collected, delivered, order = set(), set(), []
    for kind, item in events:
        if kind == "PICKUP" and item not in collected:
            collected.add(item)
            order.append("C")
        elif kind == "DELIVER" and item in collected and item not in delivered:
            delivered.add(item)
            order.append("D")
        else:
            raise ValueError(f"不合法的取送交互 {kind}({item})")
    if len(order) != 6 or len(delivered) != 3:
        raise ValueError("三件货物须各取送一次，才能给完整行为序列分类。")
    return {"CDCDCD": "Package", "CCCDDD": "Batch"}.get("".join(order), "Mixed")


def execute_trial(agent, env, problem, *, learn):
    """记录真实取送事件，在整局完成后结算学习。"""
    env.reset(problem)
    agent.reset(problem)
    events = []
    while not env.terminated:
        if len(env.history) >= 512:
            raise RuntimeError(f"任务 {problem.name} 在 512 个动作内未完成")
        action = agent.act(env.state)
        _, _, _, info = env.step(action)
        agent.observe(info["record"])
        if action.kind in ("PICKUP", "DELIVER"):
            events.append((action.kind, action.item))
    agent.finish_trial(learn=learn)
    sequence = "".join(item.upper() if kind == "PICKUP" else item.lower() for kind, item in events)
    return sequence, pattern(events), len(env.history), env.total_reward

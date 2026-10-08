OPTIONS = ("A1", "A2", "A3", "B1", "B2", "B3", "P1", "P2", "P3", "Batch")


def legal_options(options, progress):
    """返回当前可以启动的 option；Package 仅能在未取件时启动。"""
    legal = []
    for option in options:
        if option == "Batch":
            if any(stage != 2 for stage in progress):
                legal.append(option)
        else:
            stage = progress[int(option[1]) - 1]
            if (option[0] in "AP" and stage == 0) or (option[0] == "B" and stage == 1):
                legal.append(option)
    return tuple(legal)


def eligible_goals(option, progress):
    """返回已启动 option 的候选目标；空集合表示该 option 已完成。"""
    if option == "Batch":
        pickups = tuple(f"A{i + 1}" for i, stage in enumerate(progress) if stage == 0)
        return pickups or tuple(f"B{i + 1}" for i, stage in enumerate(progress) if stage == 1)

    stage = progress[int(option[1]) - 1]
    if option[0] == "P":
        return (f"{'A' if stage == 0 else 'B'}{option[1]}",) if stage != 2 else ()
    completed = stage >= (1 if option[0] == "A" else 2)
    return () if completed else (option,)

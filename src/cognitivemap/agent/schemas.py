SCHEMAS = ("Package-all", "Batch")


def eligible_goals(schema, progress, package=None):
    """返回 schema 当前允许的目标；已选包裹必须连续完成取送。"""
    if schema == "Package-all":
        items = range(3) if package is None else (package,)
        return tuple(f"{'A' if progress[i] == 0 else 'B'}{i + 1}" for i in items if progress[i] < 2)
    pickups = tuple(f"A{i + 1}" for i, stage in enumerate(progress) if stage == 0)
    return pickups or tuple(f"B{i + 1}" for i, stage in enumerate(progress) if stage == 1)

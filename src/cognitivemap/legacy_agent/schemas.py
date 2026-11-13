"""历史单目标执行模型，仅供旧分析显式导入。"""

SCHEMAS = ("Package-all", "Batch", "Free")
AGENT_SCHEMAS = {
    "free": ("Free",),
    "package": ("Package-all", "Free"),
    "batch": ("Batch", "Free"),
    "all": SCHEMAS,
}
SCHEMA_UNITS = {"Package-all": 3, "Batch": 2, "Free": 6}


def eligible_goals(schema, progress, package=None):
    """返回模式允许的目标；Package-all 对已选包裹保持取送承诺。"""
    if schema in ("Package-all", "Free"):
        items = (package,) if schema == "Package-all" and package is not None else range(3)
        return tuple(f"{'A' if progress[i] == 0 else 'B'}{i + 1}" for i in items if progress[i] < 2)
    pickups = tuple(f"A{i + 1}" for i, stage in enumerate(progress) if stage == 0)
    return pickups or tuple(f"B{i + 1}" for i, stage in enumerate(progress) if stage == 1)

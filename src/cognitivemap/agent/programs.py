"""三个固定配送程序及其当前允许执行的子任务。"""

PROGRAMS = ("Package", "Batch", "Unigram")


def frontier(program, progress, item=None):
    """由实际任务进度与Package绑定返回完整可执行前沿。"""
    if program == "Package" and item is not None:
        return (f"B{item + 1}",)
    pickups = tuple(f"A{i + 1}" for i, stage in enumerate(progress) if stage == 0)
    if program == "Package" or (program == "Batch" and pickups):
        return pickups
    deliveries = tuple(f"B{i + 1}" for i, stage in enumerate(progress) if stage == 1)
    return deliveries if program == "Batch" else pickups + deliveries

from .rooms import ROOM_CENTERS


def plot_task(env, ax=None, title=None):
    """显示九个 3×3 房间、门连接和任务的初始格子。"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    cell_size = 0.36
    centers = [(2 * x, 2 * y) for x, y in ROOM_CENTERS]
    positions = [
        (x + (col - 1) * cell_size, y + (1 - row) * cell_size)
        for x, y in centers for row in range(3) for col in range(3)
    ]
    for pos, adjacent in enumerate(env.neighbors):
        for other in adjacent:
            if pos < other and pos // 9 != other // 9:
                xs, ys = zip(positions[pos], positions[other])
                ax.plot(xs, ys, color="#64748b", linewidth=2, zorder=1)
    labels = {pos: name for name, pos in env.targets.items()}
    labels[env.start_pos] = "P"
    for pos, (x, y) in enumerate(positions):
        label = labels.get(pos, "")
        color = "#dc2626" if label.startswith("A") else "#2563eb" if label.startswith("B") else "#111827"
        ax.add_patch(Rectangle((x - cell_size / 2, y - cell_size / 2), cell_size, cell_size,
                               facecolor=color if label else "#f1f5f9", edgecolor="#94a3b8",
                               linewidth=0.8, zorder=2))
        if label:
            ax.text(x, y, label, ha="center", va="center", color="white", weight="bold",
                    fontsize=10, zorder=3)
    for room, (x, y) in enumerate(centers):
        ax.text(x, y + 2 * cell_size, f"L{room + 1}", ha="center", va="bottom", fontsize=10)
    xs, ys = zip(*centers)
    ax.set_xlim(min(xs) - 0.75, max(xs) + 0.75)
    ax.set_ylim(min(ys) - 0.75, max(ys) + 1.05)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title)
    return ax

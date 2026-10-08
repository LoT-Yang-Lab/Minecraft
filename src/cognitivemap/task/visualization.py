def plot_task(env, ax=None, title=None):
    """以三角形拓扑显示任务的初始位置和六个目标。"""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    positions = (
        (-0.5, 2.1), (0.5, 2.1), (0, 3),
        (1.3, 0.9), (0.8, 0), (1.8, 0),
        (-0.8, 0), (-1.3, 0.9), (-1.8, 0),
    )
    labels = {room: name for name, room in env.targets.items()}
    labels[env.start_pos] = "P"
    for room, adjacent in enumerate(env.neighbors):
        for next_room in adjacent:
            if room < next_room:
                xs, ys = zip(positions[room], positions[next_room])
                ax.plot(xs, ys, color="#94a3b8", linewidth=2, zorder=1)
    for room, (x, y) in enumerate(positions):
        label = labels.get(room, "")
        color = "#dc2626" if label.startswith("A") else "#2563eb" if label.startswith("B") else "#111827"
        ax.scatter(x, y, s=1000, color=color if label else "#e2e8f0", zorder=2)
        ax.text(x, y, label, ha="center", va="center", color="white", weight="bold", fontsize=12)
        ax.text(x, y + 0.25, f"L{room + 1}", ha="center", va="bottom", fontsize=10)
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-0.45, 3.65)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title)
    return ax

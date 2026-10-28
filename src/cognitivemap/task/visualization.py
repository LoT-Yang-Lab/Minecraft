import numpy as np


def plot_task(env, ax=None, title=None):
    """显示实际方格地图、房间编号和任务的初始位置。"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 8))
    tiles = np.where(env.grid < 0, 0, np.where(env.grid == 0, 1, 2))
    ax.imshow(tiles, cmap=ListedColormap(["#243244", "#e7bb48", "#edf2f7"]), vmin=0, vmax=2)
    for room in np.unique(env.grid[env.grid > 0]):
        row, col = np.argwhere(env.grid == room).mean(axis=0)
        ax.text(col, row + 1.3, f"L{room}", ha="center", va="top", fontsize=8, color="#64748b")
    for name, pos in {**env.targets, "P": env.start_pos}.items():
        row, col = env.cells[pos]
        color = "#dc2626" if name.startswith("A") else "#2563eb" if name.startswith("B") else "#111827"
        ax.scatter(col, row, s=150, color=color, zorder=3)
        ax.text(col, row, name, ha="center", va="center", fontsize=8, color="white", weight="bold", zorder=4)
    ax.set_xticks(np.arange(-0.5, env.grid.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, env.grid.shape[0]), minor=True)
    ax.grid(which="minor", color="#94a3b8", alpha=0.35, linewidth=0.5)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("列")
    ax.set_ylabel("行")
    ax.set_aspect("equal")
    if title:
        ax.set_title(title)
    return ax

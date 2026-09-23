# 取送任务环境

`DeliveryEnv` 从 `map.txt` 读取地图，从任务文件读取玩家和四个目标的位置。示例位于 `data/maps/map_001/`。

地图只使用 `#`（墙）和空格（可走格），坐标按 `(row, col)` 计。任务文件每行写一个名称和坐标：`player`、`A1`、`B1`、`A2`、`B2`。数据应保证地图为矩形且外围是墙，五个位置位于连通的可走区域，四个目标互不重合。

```python
from cognitivemap.task import DeliveryEnv

env = DeliveryEnv(
    "data/maps/map_001/map.txt",
    "data/maps/map_001/tasks/task_001.txt",
    completion_bonus=100,
    step_cost=2,
    max_steps=100,
)
obs, info = env.reset()
```

动作使用 `DeliveryEnv.Action.UP`、`DOWN`、`LEFT`、`RIGHT`、`INTERACT`；它们对应 Gymnasium 动作空间中的整数 `0` 至 `4`。只有在目标位置交互才会推进任务进度；成功或超时时一次性返回整局奖励。

## HRL Agent

第一版 Agent 使用格子地图上的避墙最短步数构造 11 维特征。这是当前项目的简化输入，不是研究文档中的房间图距离。十个距离都除以 `distance_scale`，偏置保持为 `1`。单地图调用可省略该参数，函数会使用 `grid_diameter(grid)`；多地图实验应在开始前取各地图直径的最大值，显式传入并在所有 trial 中保持不变。Meta 使用传入的固定权重选择六种顺序之一；SR 只负责导航，Agent 在目标格执行交互。

```python
import numpy as np

from cognitivemap.agent import HRLAgent, MetaController, SRController, build_grid_distance_features

features = build_grid_distance_features(env.grid, env.start_pos, env.targets)
weights = np.zeros((6, 11))
weights[2, 0] = 1  # 选择 C3：A1 → A2 → B1 → B2
meta = MetaController(weights, selection_policy="argmax", rng=np.random.default_rng(0))
sr = SRController(rng=np.random.default_rng(0))
agent = HRLAgent(meta, sr)

obs, _ = env.reset()
agent.reset(env, features)
while True:
    action = agent.get_action(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

当前只执行固定权重，不更新 Meta。运行测试：`poetry run pytest tests/task/test_env.py tests/agent/test_agent.py`。

运行 `PYTHONPATH=src python script/run_10_tasks.py` 可在地图 1 上执行十个任务。脚本保留现有的 `task_001.txt`，用固定随机种子生成缺失的 `task_002.txt` 至 `task_010.txt`，复用一个 Agent 逐局执行并输出结果。示例权重固定选择 C3，不进行学习。

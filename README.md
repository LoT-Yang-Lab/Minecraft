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
    max_steps=21,
)
obs, info = env.reset()
```

动作使用 `DeliveryEnv.Action.UP`、`DOWN`、`LEFT`、`RIGHT`、`INTERACT`；它们对应 Gymnasium 动作空间中的整数 `0` 至 `4`。只有在目标位置交互才会推进任务进度；成功或超时时一次性返回整局奖励。运行测试：`poetry run pytest tests/task/test_env.py`。

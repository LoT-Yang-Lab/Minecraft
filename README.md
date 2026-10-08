# 九房间、三包裹 HRL

按照 `docs/normative agent as hierarchical RL(1).pdf` 实现房间级取送任务。Meta 选择 Event、Package 或 Batch；执行层确定当前目标；固定 SR 导航，Agent 到达目标房间后交互。学习只更新 Meta 的线性价值权重。

## 地图与任务数据

新版示例位于 `data/maps/rooms_001/`。`map.txt` 每行写一条无向连接，例如 `L1 L2`。九个房间组成三个小三角形，并通过三条边连接；共有十二条边，最短路径直径为 3。

任务文件有七行，使用房间名称：

```text
player L3
A1 L1
B1 L2
A2 L4
B2 L5
A3 L7
B3 L8
```

A1、A2、A3 分别位于三个小三角形，每个小三角形包含一个取件点和一个配送点。配送身份可以跨三角形排列；六个目标房间互异，玩家位于剩余房间之一。前两个任务来自文档的 Pair-favoring、Batch-favoring 示例。

仓库提供前十个样例。首次运行默认实验前，追加 490 个任务：

```bash
PYTHONPATH=src python script/generate_tasks.py data/maps/rooms_001/map.txt 490 --seed 42
```

直接点击运行 `script/generate_tasks.py`，或不传参数执行：

```bash
PYTHONPATH=src python script/generate_tasks.py
```

默认使用 `rooms_001/map.txt`，每次追加 10 个任务，随机种子为 42；默认地图路径根据脚本位置确定，不依赖当前工作目录。

`count` 是新增数量，脚本从现有最大编号继续追加，排除已存在的目标布局；可使用 `--output-dir` 指定目录。默认实验使用 500 个不同目标布局，避免相同布局只更换起点后分别进入训练集和测试集。`data/maps/` 只保留当前九房间地图和任务；基准、训练结果及图表由相应脚本和 notebook 重新生成。

## 环境与 Agent

环境内部房间索引为 `0..8`，文件和展示使用 `L1..L9`。移动动作的整数表示目的房间，交互使用 `DeliveryEnv.Action.INTERACT`，值为 `9`。移动只能到相邻房间；非邻接移动保持原地，但仍计一步。

观测包含 `player_pos` 与三个包裹的 `progress`；进度 `0/1/2` 分别表示未取件、携带中、已送达。到达目标不自动改变进度，合法交互才推进事件。每次移动或交互得到 `-step_cost`，最后一次配送额外得到 `completion_bonus`，因此整局奖励为 `completion_bonus - step_cost * 步数`。环境没有 deadline，`truncated` 始终为 `False`。

```python
import numpy as np

from cognitivemap.agent import HRLAgent, MetaController, SRController
from cognitivemap.task import DeliveryEnv

env = DeliveryEnv(
    "data/maps/rooms_001/map.txt",
    "data/maps/rooms_001/tasks/task_001.txt",
    completion_bonus=100,
    step_cost=2,
)
meta = MetaController(
    library="batch", encoding="egocentric",
    selection_policy="epsilon_greedy", alpha=0.01, epsilon=0.1,
    rng=np.random.default_rng(0),
)
sr = SRController(gamma=0.9, temperature=0.01, rng=np.random.default_rng(1))
agent = HRLAgent(meta, sr)

obs, _ = env.reset()
agent.reset(env)
total_reward = 0.0
while True:
    action = agent.get_action(obs)
    obs, reward, terminated, _, info = env.step(action)
    total_reward += reward
    segment = agent.update(reward, obs, terminated, learn=True)
    if terminated:
        break
print(total_reward)
```

**每一步都需要调用 `agent.update`。** 测试时设置 `learn=False`，仍然推进当前目标与 option 的执行状态。`agent.reset(env)` 清空执行状态并重建 SR，保留 Meta 权重，因此同一 Agent 可以继续执行其他任务。

| `library` | 可选择的 option | 数量 |
|---|---|---:|
| `event` | A1、A2、A3、B1、B2、B3 | 6 |
| `package` | Event，再加 P1、P2、P3 | 9 |
| `batch` | Package，再加 Batch | 10 |

Ai 仅在未取件时合法，Bi 仅在携带中合法；Pi 仅在未取件时启动，并连续完成 Ai→Bi。Batch 先取完剩余包裹，再送完；在每个阶段按归一化 SR 可达性选择目标，并列随机选择。目标一旦选中，保持到交互成功。

所有 Agent 共用邻居均匀随机游走下的 SR：

\[
\Psi=(I-\gamma_{SR}T)^{-1},\qquad H_{xg}=\Psi_{xg}/\Psi_{gg}
\]

Batch 最大化当前候选目标的 H；导航根据下一房间的 H 做 softmax 抽样。SR 固定，不学习移动动作权重。

## 特征与学习

`build_room_distance_features(distances, player_pos, targets, progress, encoding)` 返回 `float64` 向量，固定使用距离尺度 3。所有 option 共享输入特征，各有独立权重行。

| `encoding` | 特征顺序 | 维数 |
|---|---|---:|
| `allocentric` | 偏置、取件点两两距离之和/3、匹配取送距离之和/3、三个进度/2 | 6 |
| `egocentric` | 偏置、当前位置到 A1/A2/A3/B1/B2/B3 的距离/3、三个进度/2 | 10 |

每次 Meta 决策都重新构造特征，保留已完成目标的距离。Allocentric 的两个距离总和可以大于 1。`weights=None` 初始化零权重，也可以传入形状为 `option 数量 × 特征维数` 的矩阵。

训练默认 ε-greedy；测试设置 `selection_policy="argmax"`，合法最大值并列时均匀选择。Meta 也保留温度 softmax 选择。

学习发生在 option 结束时，Meta 折扣固定为 1：

\[
Y=R_{segment}+\max_{C'\in O(s')}w_{C'}^\top f(z'),
\qquad
w_C\leftarrow w_C+\alpha\bigl(Y-w_C^\top f(z)\bigr)f(z)
\]

任务成功时后续价值为零。只更新实际执行的 option，使用开始特征更新、结束特征 bootstrap；不从下一局任务 bootstrap，也不再使用全部 pattern 的 oracle 回报更新。`agent.update` 在 option 结束时返回段记录，包含开始/结束状态、奖励、步数、预测值与 TD 误差，其余步骤返回 `None`。

## 演示与可视化

执行前十个任务：

```bash
PYTHONPATH=src python script/run_10_tasks.py
```

默认使用未训练的 Batch-capable、Egocentric Agent；可通过 `--library` 与 `--encoding` 切换。每局输出实际 option 顺序、成功事件顺序、奖励、步数，以及动作和位置两个 list；位置 list 包含起点。

使用 CogMap 内核打开 `notebooks/visualize_tasks.ipynb`，设置 `map_path`、`task_dir`、`start_task`、`end_task` 和 `tasks_per_page`，从头运行。范围包含两端，默认每页 12 个任务。两份 notebook 共用 `cognitivemap.task.plot_task`，红色 A、蓝色 B、黑色 P；不预先给 Batch 目标标执行次序。

## Normative 基准与完整实验

预计算固定 SR 执行规则下的精确 option 价值：

```bash
PYTHONPATH=src python script/precompute_normative.py data/maps/rooms_001/map.txt --last-task 500
```

基准使用实际 SR softmax 策略的期望导航步数，交互另计一步，再对九个位置和 27 个进度状态递推。它包含 SR 随机导航与 Batch 内部选目标规则，不能用全局最短路径替代。默认保存到任务目录的 `normative_values.npz`；数组非法 option 为 `-inf`，进度索引为 `9*s1+3*s2+s3`。三个库都保留 Event，且 Meta 决策没有额外成本，所以精确最优状态价值相等。

使用 CogMap 内核打开 `notebooks/train_meta.ipynb`，运行全部单元格。默认比较三种库与两种特征的六个组合：

- 500 个不同布局，种子 0 固定划分 400 个训练、100 个测试。
- 100 个 epoch；每轮将全部训练任务打乱并各执行一次，六组合使用相同任务顺序。
- 学习率 `0.01`、探索率 `0.1`、成功奖励 `100`、步成本 `2`；SR 折扣 `0.9`、温度 `0.01`。
- 初始状态、每 5 个 epoch 和最终状态评估，每个测试任务重复 10 次。

每轮显示训练奖励、步数、Meta 决策次数和平均绝对 TD 误差。结果包括测试学习曲线、normative 期望基准、各库的随机合法 option 基线、option 类型比例、最终权重和六个测试任务示例。

初始最优命中率以 trial 为分母，边界最优命中率以实际 Meta 决策次数为分母，并列最优均算命中。测试使用独立 Agent 与固定随机种子，不更新权重，也不改变训练 RNG。有限次实测奖励与精确期望之间的差保留真实符号。

Notebook 按本次参数重新计算 normative 基准，结果和图表保存到 `data/maps/rooms_001/results/`。小规模检查可暂时将 `last_task=20`、`epochs=2`、`eval_repeats=1`；最终实验恢复默认值。修改 Python 模块后，请重启 Jupyter 内核并运行全部单元格。

运行测试：

```bash
PYTHONPATH=src python -m pytest
```

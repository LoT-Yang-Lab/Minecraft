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

仓库提供前十个样例。完整实验使用 1,100 个不同目标布局；首次运行时，从这十个样例追加 1,090 个任务：

```bash
PYTHONPATH=src python script/generate_tasks.py data/maps/rooms_001/map.txt 1090 --seed 42
```

已有全部 1,100 个任务时无需再次生成。脚本从现有最大编号继续追加，排除重复目标布局；`count` 是新增数量。相同 seed 下分批生成与一次生成一致。可使用 `--output-dir` 指定输出目录。

直接点击 `script/generate_tasks.py` 或不传参数执行时，默认使用 `rooms_001/map.txt`、追加 10 个任务、随机种子 42；默认路径根据脚本位置确定，不依赖当前工作目录。

固定划分保存在 `data/maps/rooms_001/task_split.json`：1,000 个训练任务、100 个测试任务。Notebook 直接读取两组编号及其顺序；测试布局不参与训练。任务目标布局互异，避免相同布局仅更换起点后分别进入训练集和测试集。

## 环境与 Agent

环境内部房间索引为 `0..8`，文件和展示使用 `L1..L9`。移动动作的整数表示目的房间，交互使用 `DeliveryEnv.Action.INTERACT`，值为 `9`。移动只能到相邻房间；非邻接移动保持原地，但仍计一步。

观测包含 `player_pos` 与三个包裹的 `progress`；进度 `0/1/2` 分别表示未取件、携带中、已送达。到达目标不自动改变进度，合法交互才推进事件。每次移动或交互得到 `-step_cost`，最后一次配送额外得到 `completion_bonus`，因此环境整局奖励为 `completion_bonus - step_cost * 步数`。环境没有 deadline，`truncated` 始终为 `False`。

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
    selection_policy="ucb", alpha=0.01, epsilon=0.1, beta=100.0,
    rng=np.random.default_rng(0),
)
sr = SRController(gamma=0.9, goal_reward=1.0, rng=np.random.default_rng(1))
agent = HRLAgent(meta, sr, option_cost=1.0)

obs, _ = env.reset()
agent.reset(env)
total_reward = 0.0
while True:
    action = agent.get_action(obs)
    obs, reward, terminated, _, info = env.step(action)
    segment = agent.update(reward, obs, terminated, learn=True)
    if segment is not None:
        total_reward += segment["reward"]
    if terminated:
        break
print(total_reward)
```

每次 Meta 选择一个 option，Agent 扣一次 `option_cost=1.0`；该 option 内部切换目标不另收费。段记录的 `reward` 包含认知成本，`option_cost` 单独记录本段扣费。整局学习与评估总奖励为 `completion_bonus - step_cost * 步数 - option_cost * Meta决策次数`，应累加段奖励；环境 step 奖励仍仅包含物理步成本与成功奖金。

**每一步都需要调用 `agent.update`。** 测试时设置 `learn=False`，仍然推进当前目标与 option 的执行状态。`agent.reset(env)` 清空执行状态并绑定当前地图的 SR，保留 Meta 权重，因此同一 Agent 可以继续执行其他任务。

| `library` | 可选择的 option | 数量 |
|---|---|---:|
| `event` | A1、A2、A3、B1、B2、B3 | 6 |
| `package` | Event，再加 P1、P2、P3 | 9 |
| `batch` | Package，再加 Batch | 10 |

Ai 仅在未取件时合法，Bi 仅在携带中合法；Pi 仅在未取件时启动，并连续完成 Ai→Bi。Batch 先取完剩余包裹，再送完；在每个阶段按最短房间距离选择最近目标，并列均匀随机选择。目标一旦选中，保持到交互成功。

所有 Agent 共用邻居均匀随机游走下的 SR：

\[
\Psi=(I-\gamma_{SR}T)^{-1},\qquad V=\Psi r_g
\]

给定目标 `g` 后，构造仅目标房间为 `goal_reward=1`、其他房间为零的内部奖励向量 `r_g`。SR 按当前状态奖励约定计算价值；`V` 已含当前状态奖励，因此相邻房间动作的分数为：

\[
Q_g(x,a)=r_g(x)-c_{nav}+\gamma_{SR}V(x_a)
\]

选择最大 Q 的相邻房间，并列使用 `np.isclose(rtol=0, atol=1e-10)` 识别后均匀抽样。目标处的交互由 Agent 负责，SR 不返回交互。内部奖励与导航动作成本不进入环境奖励。SR 固定，不学习移动动作权重。

Batch 目标选择使用 `env.distances`，这是当前讨论确定的最近目标贪心规则。当前执行规则替代研究文档中的最大 H 目标选择与 H softmax 导航；不再计算 H，也不使用导航温度。SR 基于固定参考策略的价值排序不保证任意拓扑上的最短路径；当前九房间图上的最大 Q 动作都沿最短路径。

`SR.reset` 在相同邻居图、折扣、目标奖励和动作成本下复用导航计算，更换地图或任一参数时重新构建。构建时预先计算所有当前位置—目标组合的最大 Q 并列概率，移动时直接读取；动作仍按同一邻居顺序和概率调用 `rng.choice`，保持原随机数消费。

## 特征与学习

`build_room_distance_features(distances, player_pos, targets, progress, encoding)` 返回 `float64` 向量，固定使用距离尺度 3。所有 option 共享输入特征，各有独立权重行。

| `encoding` | 特征顺序 | 维数 |
|---|---|---:|
| `allocentric` | 偏置、取件点两两距离之和/3、匹配取送距离之和/3、三个进度/2 | 6 |
| `egocentric` | 偏置、当前位置到 A1/A2/A3/B1/B2/B3 的距离/3、三个进度/2，再加九个目标间距离/3 | 19 |

Egocentric 前 10 维为偏置、六个当前位置距离和三个进度；第 11–19 维依次为 A1–B1、A2–B2、A3–B3、A1–A2、A1–A3、A2–A3、B1–B2、B1–B3、B2–B3 的房间距离，各除以 3。Allocentric 仍为 6 维。

每次 Meta 决策都重新构造特征，保留已完成目标的距离。Allocentric 的两个距离总和可以大于 1。`weights=None` 初始化零权重，也可以传入形状为 `option 数量 × 特征维数` 的矩阵。

Meta 保留 ε-greedy、温度 softmax 与 argmax。训练 notebook 默认使用 `selection_policy="ucb"`，按以下分数选择合法 option：

\[
S(z,C)=w_C^\top f(z)+\beta\sqrt{\frac{\log(1+\sum_{C'}N_{C'})}{1+N_C}}
\]

`beta=100.0` 是可调的探索系数，越大越鼓励选择训练次数少的 option；`beta=0` 等价于原 ε-greedy；`epsilon=0` 时仅按计数加分后的最大值选择。`meta.counts` 记录每个 option 的训练完成次数，跨任务保留，只在 TD 更新时增加。该策略使用全局 option 计数，是简化的计数探索，不能保证各状态覆盖充分，也不要求各项次数相等。UCB 也保留 ε 概率从合法集合均匀探索，其余步骤最大化上述分数；保留随机探索是为了覆盖总次数相同但状态不同的决策。

测试设置 `selection_policy="argmax"`，只比较原始 Q 值；合法最大值并列时均匀选择。探索项不进入环境奖励、TD 目标或 normative 基准，`learn=False` 不改变计数和权重。

学习发生在 option 结束时，Meta 折扣固定为 1：

\[
Y=R_{env,segment}-c_{option}+\max_{C'\in O(s')}w_{C'}^\top f(z'),
\qquad
w_C\leftarrow w_C+\alpha\bigl(Y-w_C^\top f(z)\bigr)f(z)
\]

其中 `c_option=option_cost=1`，每段扣一次。任务成功时后续价值为零。只更新实际执行的 option，使用开始特征更新、结束特征 bootstrap；不从下一局任务 bootstrap。`agent.update` 在 option 结束时返回段记录，包含开始/结束状态、含认知成本的奖励、option_cost、步数、预测值与 TD 误差，其余步骤返回 `None`。

## 演示与可视化

执行前十个任务：

```bash
PYTHONPATH=src python script/run_10_tasks.py
```

默认使用未训练的 Batch-capable、Egocentric Agent；可通过 `--library` 与 `--encoding` 切换。每局输出实际 option 顺序、成功事件顺序、奖励、步数，以及动作和位置两个 list；位置 list 包含起点。

使用 CogMap 内核打开 `notebooks/visualize_tasks.ipynb`，设置 `map_path`、`task_dir`、`start_task`、`end_task` 和 `tasks_per_page`，从头运行。范围包含两端，默认每页 12 个任务。两份 notebook 共用 `cognitivemap.task.plot_task`，红色 A、蓝色 B、黑色 P；不预先给 Batch 目标标执行次序。

### 三种 Agent 的行为分析

使用 CogMap 内核打开 `notebooks/analyze_agent_behavior.ipynb`，从头运行。它读取最终实验的 `meta_weights.npz` 和固定测试任务，每任务重复 10 次；首次只执行测试并保存轨迹，不训练。后续读取 `data/maps/rooms_001/behavior_analysis/rollouts.json` 绘图；改变权重、任务或重复次数后设置 `replay=True`。

五类图分别展示共同任务的事件序列与真实 option 边界、事件转移条件概率、携带数量、布局与行为关系，以及每任务的事件序列分布重合。完整动作、位置、成功事件和 option 段保存在逐局日志中。`example_tasks` 可指定对照任务，`timeline_repeats` 控制图中重复次数。

第 9 节展示 Meta 的价值地图与 option 选择地图：`meta_task` 指定测试任务，`meta_progresses` 指定进度，`meta_library` 选择价值图的库。默认任务 497、三种进度，价值图展示 Batch-capable 的全部合法 option；选择图比较全部三种库。左为已有 Normative，右为学习权重的预测；非法 option 排除，并列最大值全部标出。每个节点表示 player 假设位于该房间，属于无当前 option 的决策边界状态。图与数值 CSV 保存在 `behavior_analysis/meta_maps/`。

布局差为完整 Pair 与完整 Batch 各自最短物理路线之差；当前 Batch 执行仍使用最近原则。序列重合是有限重复的经验统计，不是识别准确率；内部 option 标签用于解释机制，不能默认是外部可观测的识别输入。

## Normative 基准与最终实验

预计算固定 SR 执行规则与认知成本下的精确 option 价值：

```bash
PYTHONPATH=src python script/precompute_normative.py data/maps/rooms_001/map.txt --last-task 1100
```

基准使用实际 SR argmax 策略（最大 Q 并列均匀抽样）的期望导航步数，交互另计一步，再对九个位置和 27 个进度状态递推。Batch 同样按最近房间距离选择目标，并对并列分支均匀平均；导航成本仍使用实际 SR 的期望步数。默认保存到任务目录的 `normative_values.npz`；数组非法 option 为 `-inf`，进度索引为 `9*s1+3*s2+s3`。每次 option 选择另扣一次认知成本。三个库的候选集合逐级包含，所以精确最优状态价值满足 Event ≤ Package ≤ Batch-capable；分别计算各库的奖励基准。总奖励含决策成本，不能据此反推物理最少步数。输出参数记录 `option_cost`、`goal_reward` 与 `navigation_policy="argmax"`。

使用 CogMap 内核打开 `notebooks/train_meta.ipynb`，运行全部单元格。最终设置为：

| 项目 | 设置 |
|---|---|
| 特征与模型 | 共同 19 维 Egocentric；Event、Package、Batch-capable |
| 数据 | 固定 1,000 个训练布局、100 个测试布局，读取 `task_split.json` |
| 训练 | 零权重开始，500 epoch；每轮打乱全部训练任务并各执行一次，每模型 500,000 trial |
| Meta | UCB，alpha=0.01、beta=100、epsilon=0.1；折扣 1 |
| 奖励与成本 | 成功奖金 100，每步成本 2，每次 Meta 选择 option 扣 1 |
| SR | 折扣 0.9、目标内部奖励 1、动作成本 0；最大 Q 并列均匀抽样 |
| 评估 | 初始状态及每 5 epoch，测试每任务重复 10 次；不学习 |
| 运行 | 三模型独立并行，固定种子 0，各模型使用独立 RNG |

三种 Agent 共用任务划分和每轮训练顺序。每轮记录训练奖励、步数、Meta 决策次数和平均绝对 TD 误差。测试创建独立 Agent、复制权重、关闭学习，不改变训练 RNG。

Notebook 按本次参数重新计算 normative 基准，结果保存在 `data/maps/rooms_001/results_1000_500epochs/`：

- `learning_curves.png`、`eval_history.csv`、`normative_values.npz`：完整 500 epoch 的测试总奖励、物理步数与初始最优命中率；奖励图附各库同色点线的 normative 基准，步数图不从含成本奖励反推基准。
- `training_curves.png`、`train_history.csv`：训练总奖励、物理步数、Meta 决策次数和平均绝对 TD 误差；历史 CSV 另外记录 `env_reward` 与 `cognitive_cost` 用于核对。
- `final_comparison.csv`、`option_usage.png`：最终模型与同一执行规则下的随机合法 option 基线，以及 option 类型比例。
- `meta_weights.npz`、`weights.png`、`option_counts.csv`：最终权重及其热力图、任务划分、参数和各 epoch 累计训练更新次数；三种 Agent 的权重图共用以零为中心的色标。两份 NPZ 均保存 `option_cost`、`feature_count=19` 与 `feature_names`；19 列权重热力图纵向排列三个 Agent，共用色标并标注格内数值。
- `test_examples.png`：六个测试任务的初始状态、首次 option 及一次实际执行顺序；notebook 同时输出动作和位置 list。

初始最优命中率以测试 trial 为分母，边界最优命中率以实际 Meta 决策次数为分母，并列最优均算命中。Option 类型比例的分母是 Meta 选择次数；有限次 rollout 与精确期望之间的差保留真实符号。单种子结果不足以证明稳定收敛。

本设置的总奖励为 $R=100-2T-N$，其中 T 是实际移动与交互步数，N 是 Meta 决策次数；长 option 可以通过减少决策次数节省认知成本。最终表按各库分别映射 normative 奖励，物理步数始终直接读取环境记录。

### 当前 19 维结果

| Agent | 测试总奖励 | 物理步数 | Meta 决策次数 | Normative 奖励 |
|---|---:|---:|---:|---:|
| Event | 63.400 | 15.300 | 6.000 | 64.88 |
| Package | 65.050 | 15.730 | 3.490 | 66.83 |
| Batch-capable | 66.464 | 15.943 | 1.650 | 68.05 |

总奖励同时计入物理步成本与 Meta 决策成本，因此物理路线更短不必然总奖励更高。这是一个固定训练种子的测试结果，不代表跨种子表现或已证明收敛。

### 并行运行与耗时

Notebook 使用 joblib 的 `loky` 后端，`n_jobs=3` 独立训练三个 Agent，各工作进程的线程池限制为 1。同一模型内部 trial 顺序、随机种子和学习更新固定，父进程按库顺序整合结果。`n_jobs=1` 可直接串行运行。SR 在同一地图和参数下复用导航矩阵与动作概率。

每个模型逐轮更新 `progress_<library>.txt`，完成后在 notebook 显示日志。`timing.csv` 分别记录训练与周期评估阶段的整体墙钟时间、各模型耗时，以及全部 notebook 单元格耗时；阶段计时包含进程启动与周期评估，单元格计时不含内核启动。权重文件记录 `n_jobs` 与 `training_wall_seconds`。

修改 Python 模块后，请重启 Jupyter 内核并运行全部单元格。

运行测试：

```bash
PYTHONPATH=src python -m pytest
```

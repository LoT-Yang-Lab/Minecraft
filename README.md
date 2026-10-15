# 九房间、三包裹 HRL

按照 `docs/normative agent as hierarchical RL(1).pdf` 实现房间级取送任务。Meta 选择 Event、Package 或 Batch；执行层确定当前目标；固定 SR 导航，Agent 到达目标房间后交互。学习只更新 Meta 的线性价值权重。当前训练 notebook 使用 7 维特征：bias、三个归一化进度、剩余 A 聚簇度、剩余 B 聚簇度、剩余 AB 配对度，并以真实执行经验进行 Fitted Q Iteration；本次试验设置 `option_cost=0`，历史 19 维结果单独保留。

当前模型的状态、特征、决策与学习公式见 [当前 HRL 模型说明](docs/current_model.md)。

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

以下是原在线 TD 的最小示例；完整 FQI7-cluster 训练见 `notebooks/train_meta.ipynb`。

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

核心与演示默认 `option_cost=1.0`，每次 Meta 选择一个 option 扣一次；该 option 内部切换目标不另收费。段记录的 `reward` 包含认知成本，`option_cost` 单独记录本段扣费。整局学习与评估总奖励为 `completion_bonus - step_cost * 步数 - option_cost * Meta决策次数`，应累加段奖励；环境 step 奖励仍仅包含物理步成本与成功奖金。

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

`build_room_distance_features(distances, player_pos, targets, progress, encoding="egocentric")` 返回 `float64` 向量。当前 `egocentric` 接口使用 7 维：`[bias, s1/2, s2/2, s3/2, C_A, C_B, C_P]`。所有 option 共享输入特征，各有独立权重行。

以当前地图直径 3 定义接近度 `k(d)=(3-d)/2`：距离 1、2、3 分别得到 1、0.5、0。

| 指标 | 定义 |
|---|---|
| `C_A` | 尚未取件的 A 目标之间，两两接近度的均值 |
| `C_B` | 尚未送达的 B 目标之间，两两接近度的均值，包括携带中的包裹 |
| `C_P` | 尚未取件包裹的匹配 Ai–Bi 接近度均值 |

只对有效项取平均；没有有效项时为 0。每次 Meta 决策按进度重新计算，全部七项均在 `[0,1]` 内。AAA 或 BBB 同在一个小三角形时对应聚簇度为 1；三个匹配 AB 对各自相邻时，初始配对度为 1。

该特征不含 player 位置，也不区分哪一个 AB 对更近。因此，同一布局和进度下，不同 player 房间的 Meta Q 相同。当前任务生成器固定每角一个 A、一个 B，本次继续沿用原训练和测试布局，不含 AAA/BBB 同角条件。

保留原函数签名和 `encoding="egocentric"` 参数名；另保留原 6 维 `allocentric` 接口，当前实验只用上述 7 维。`weights=None` 初始化零权重。元数据为 `feature_definition="remaining_cluster7"`、`feature_count=7`，历史 19/34 维权重不能直接配给当前函数。

Meta 保留 ε-greedy、温度 softmax 与 argmax。训练 notebook 默认使用 `selection_policy="ucb"`，按以下分数选择合法 option：

\[
S(z,C)=w_C^\top f(z)+\beta\sqrt{\frac{\log(1+\sum_{C'}N_{C'})}{1+N_C}}
\]

`beta=100.0` 是可调的探索系数，越大越鼓励选择训练次数少的 option；`beta=0` 等价于原 ε-greedy；`epsilon=0` 时仅按计数加分后的最大值选择。`meta.counts` 记录每个 option 的真实训练完成次数，跨任务保留；在线 TD 与 Fitted Q Iteration 都只对实际执行的段增加计数。该策略使用全局 option 计数，是简化的计数探索，不能保证各状态覆盖充分，也不要求各项次数相等。UCB 也保留 ε 概率从合法集合均匀探索，其余步骤最大化上述分数；保留随机探索是为了覆盖总次数相同但状态不同的决策。

测试设置 `selection_policy="argmax"`，只比较原始 Q 值；合法最大值并列时均匀选择。探索项不进入环境奖励、TD 目标或 normative 基准，`learn=False` 不改变计数和权重。

原在线 TD 模式为 `update_rule="td"`，学习发生在 option 结束时，Meta 折扣固定为 1：

\[
Y=R_{env,segment}-c_{option}+\max_{C'\in O(s')}w_{C'}^\top f(z'),
\qquad
w_C\leftarrow w_C+\alpha\bigl(Y-w_C^\top f(z)\bigr)f(z)
\]

其中 `c_option=option_cost`，核心默认值为 1，每段扣一次；本次训练 notebook 设置为 0。任务成功时后续价值为零。只更新实际执行的 option，使用开始特征更新、结束特征 bootstrap；不从下一局任务 bootstrap。`agent.update` 在 option 结束时返回段记录，包含开始/结束状态、含认知成本的奖励、option_cost、步数、预测值与 TD 误差，其余步骤返回 `None`。

### 当前 Fitted Q Iteration 模式

`MetaController(update_rule="fitted", ridge=0.001)` 使用当前 7 维特征。`agent.update(..., learn=True)` 在 option 结束时保存实际的开始特征、段奖励、结束特征、结束合法集合与终止标志，并增加该 option 的计数；此时不立即修改权重。

每个 epoch 完成全部训练任务后调用 `meta.fit(iterations=6)`。每一轮先冻结整份旧权重，用累计真实经验构造目标：

\[
y_i=R_i+\mathbf{1}[\text{未终止}]\max_{C'\in O(s'_i)}(w_{C'}^{old})^\top f(z'_i)
\]

再分别对有经验的 option 拟合带 ridge 的线性回归：

\[
w_C=(X_C^\top X_C+0.001I)^{-1}X_C^\top y_C
\]

六轮使用相同累计经验、逐轮更新冻结目标；只拟合该 option 真正执行过的样本。没有执行过的 option 不会获得虚构奖励，也不使用 normative Q、最优 option 或最短路线作为学习标签。`alpha` 只用于在线 TD，Fitted 模式的回归不使用它。测试仍调用 `agent.update(..., learn=False)` 推进执行，但不收集学习经验、不调用 `fit`。

## 演示与可视化

执行前十个任务：

```bash
PYTHONPATH=src python script/run_10_tasks.py
```

默认使用未训练的 Batch-capable、Egocentric Agent；可通过 `--library` 与 `--encoding` 切换。每局输出实际 option 顺序、成功事件顺序、奖励、步数，以及动作和位置两个 list；位置 list 包含起点。

使用 CogMap 内核打开 `notebooks/visualize_tasks.ipynb`，设置 `map_path`、`task_dir`、`start_task`、`end_task` 和 `tasks_per_page`，从头运行。范围包含两端，默认每页 12 个任务。两份 notebook 共用 `cognitivemap.task.plot_task`，红色 A、蓝色 B、黑色 P；不预先给 Batch 目标标执行次序。

### 三种 Agent 的行为分析

使用 CogMap 内核打开 `notebooks/analyze_agent_behavior.ipynb`，从头运行。它读取最终实验的 `meta_weights.npz` 和固定测试任务，每任务重复 10 次；首次只执行测试并保存轨迹，不训练。行为 notebook 默认读取 cost0 的 `results_fqi7_cluster_cost0/meta_weights.npz`，轨迹与图表保存在 `results_fqi7_cluster_cost0/behavior_analysis/`，成本从权重元数据读取。后续读取对应目录的 `rollouts.json` 绘图；改变权重、任务或重复次数后设置 `replay=True`。

五类图分别展示共同任务的事件序列与真实 option 边界、事件转移条件概率、携带数量、布局与行为关系，以及每任务的事件序列分布重合。完整动作、位置、成功事件和 option 段保存在逐局日志中。`example_tasks` 可指定对照任务；`timeline_repeats=1` 默认让每个任务仅显示三个 Agent 各一次贪婪执行，不按奖励筛选轨迹。统计仍使用每任务全部 10 次执行。图中的 option 是模型估值最高的合法候选，不保证是 Normative 最优。

第 9 节展示任务初始地图、Meta 的 Q 矩阵与 option 选择地图：`meta_task` 指定测试任务，`meta_progresses` 指定进度。默认任务 497、进度 `(0, 0, 0)`、`(1, 0, 0)`、`(2, 1, 0)`。第 9.1 节先显示一张初始地图，再为 Event、Package、Batch-capable 各显示一张图：三行对应三个进度，两列分别为 Normative 与学习结果；每个小矩阵的行固定为该库全部 option，列为 L1–L9，每格上行标出 Q 值，下行标出 argmax 选择概率 P（并列最大均分、其他为零）；颜色表示 Q，非零概率加粗，Q 与概率同时导出 CSV。不能在当前进度启动的 option 显示为灰色，三种 Agent、两种结果和全部进度共享色标。第 9.2 节保留三种库的 option 选择地图，并列最大值全部标出。每列或节点表示 player 假设位于该房间，属于无当前 option 的决策边界状态。图与数值 CSV 默认保存在 `results_fqi7_cluster_cost0/behavior_analysis/meta_maps/`。本 notebook 对 `feature_definition="remaining_cluster7"` 与 `feature_count=7` 作研究参数断言，使用当前特征定义。

布局差为完整 Pair 与完整 Batch 各自最短物理路线之差；当前 Batch 执行仍使用最近原则。序列重合是有限重复的经验统计，不是识别准确率；内部 option 标签用于解释机制，不能默认是外部可观测的识别输入。

## Normative 基准与最终实验

预计算固定 SR 执行规则与认知成本下的精确 option 价值：

```bash
PYTHONPATH=src python script/precompute_normative.py data/maps/rooms_001/map.txt --last-task 1100
```

基准使用实际 SR argmax 策略（最大 Q 并列均匀抽样）的期望导航步数，交互另计一步，再对九个位置和 27 个进度状态递推。Batch 同样按最近房间距离选择目标，并对并列分支均匀平均；导航成本仍使用实际 SR 的期望步数。默认保存到任务目录的 `normative_values.npz`；数组非法 option 为 `-inf`，进度索引为 `9*s1+3*s2+s3`。每次 option 选择另扣一次认知成本。三个库的候选集合逐级包含，所以精确最优状态价值满足 Event ≤ Package ≤ Batch-capable；分别计算各库的奖励基准。总奖励含决策成本，不能据此反推物理最少步数。输出参数记录 `option_cost`、`goal_reward` 与 `navigation_policy="argmax"`。

使用 CogMap 内核打开 `notebooks/train_meta.ipynb`，运行全部单元格。本次训练 notebook 的设置为：

| 项目 | 设置 |
|---|---|
| 特征与模型 | 共同 7 维聚簇/配对特征，按剩余任务更新；Event、Package、Batch-capable |
| 数据 | 固定 1,000 个训练布局、100 个测试布局，读取 `task_split.json` |
| 训练 | 全零权重开始，50 epoch；每轮打乱全部训练任务并各执行一次，每模型 50,000 个真实 trial |
| Meta 选择 | UCB，beta=100、epsilon=0.1；折扣 1 |
| 价值拟合 | 每 epoch 使用累计真实 option 段执行 6 轮冻结目标的 Fitted Q Iteration，ridge=0.001 |
| 奖励与成本 | 成功奖金 100，每步成本 2，option_cost=0，不扣 Meta 选择成本 |
| SR | 折扣 0.9、目标内部奖励 1、动作成本 0；最大 Q 并列均匀抽样 |
| 测试 | 完成训练后一次最终测试，每任务重复 10 次；不学习、不回调参数 |
| 参数量 | Event 42、Package 63、Batch-capable 70，共 175 个线性参数 |
| 运行 | 三模型独立并行，基础种子 0，各模型使用独立 RNG，任务顺序相同 |

本次按用户确定的七维定义从零重新拟合，训练数据、50 epoch、FQI 六轮、seed=0、option_cost=0 均沿用前一版。当前方法为 `FQI7-cluster-cost0`，结果保存到 `data/maps/rooms_001/results_fqi7_cluster_cost0/`。元数据记录 `feature_definition="remaining_cluster7"`、`feature_count=7`、`update_rule="fitted"`、`ridge=0.001`、`fit_iterations=6`。

最终对照仅读取历史 `results_fqi19_remaining_cost0/` 的已保存结果，不用当前特征重放历史权重；新旧均采用相同物理收益与 cost0 normative。Normative 仅用于评价与绘图，不参与学习。

一般回报为 $R=100-2T-c_{option}N$，T 是实际移动与交互步数，N 是 Meta 决策次数。本次 cost0 的回报为 $R=100-2T$；Normative 也按零 option 成本计算。比较 cost0 与历史 cost1 时统一使用物理回报 `env_reward=100−2T` 和步数，选择次数作为独立行为指标。去掉认知扣分直接抬高总奖励，不能将两种口径的总奖励差解释为学习改善。

### 当前 7 维聚簇特征试验

按原设置完成三模型各 1,000 个训练任务 × 50 epoch，最终各执行 100 个测试任务 × 10 次重复，3,000 局均完成。新旧均为 option_cost=0、同一数据划分和 Normative；新模型从零拟合，未读取旧权重。

| Agent | 旧19维收益 | 新7维收益 | 收益变化 | 新7维步数 | 新7维Meta决策次数 |
|---|---:|---:|---:|---:|---:|
| Event | 69.500 | 65.520 | -3.980 | 17.240 | 6.000 |
| Package | 69.660 | 65.680 | -3.980 | 17.160 | 4.080 |
| Batch-capable | 69.740 | 66.446 | -3.294 | 16.777 | 2.370 |

本次七维结果的收益均下降，三库共同 Normative 仍为 70.88。这是固定 seed=0 的一次比较，不代表跨训练种子的统计结论。

七维删除了 player 位置和单个目标距离，具有相同布局汇总值与进度的状态共用输入。1,000 个训练布局的初始输入仅有 60 种，C_A、C_B 的最大值均为 0.5；原生成约束不含 AAA/BBB 同角条件。因此新特征更容易解释整体聚簇，但对当前逐目标/逐包裹决策存在明确的信息损失。

新结果和图表位于 `results_fqi7_cluster_cost0/`；旧 19 维 cost0 文件保留。训练、行为 notebook 已切换为七维，权重、类型比例与每 Agent 的三进度 Q/P 热图使用本次新结果。

### 保留的 19 维 option_cost=0 试验

| Agent | cost0 测试物理回报 | 物理步数 | Meta 决策次数 | cost0 Normative 回报 | 奖励差 |
|---|---:|---:|---:|---:|---:|
| Event | 69.500 | 15.250 | 6.000 | 70.88 | 1.380 |
| Package | 69.660 | 15.170 | 4.960 | 70.88 | 1.220 |
| Batch-capable | 69.740 | 15.130 | 4.910 | 70.88 | 1.140 |

零 option 成本下，测试总回报等于物理回报。三个库的共同 Normative 回报为 70.88，该历史 19 维模型仍有 1.14–1.38 的差距。

与同一特征、FQI 设置的历史 cost1 训练模型比较，统一使用物理口径：

| Agent | cost1 模型的物理回报 | cost0 模型的物理回报变化 | 步数变化 | Meta 决策次数变化 |
|---|---:|---:|---:|---:|
| Event | 69.560 | -0.060 | +0.030 | +0.000 |
| Package | 69.320 | +0.340 | -0.170 | +1.170 |
| Batch-capable | 69.170 | +0.570 | -0.285 | +1.820 |

Event 的路线略差；Package 和 Batch-capable 的平均路线小幅改善，同时 Meta 决策次数更多。以上变化比较的是共同物理回报与实际步数；去掉历史认知扣分造成的总回报增加没有计为路线改善。

这是一次固定训练 seed=0 的拟合，每个测试任务重复 10 次；没有跨训练种子的不确定区间，不能据此声称稳定改善或收敛。成本设为零仍保留决策次数和 option 比例记录。

### 保留的 option_cost=1、19 维 FQI19-remaining 结果

| Agent | 测试总奖励 | 物理步数 | Meta 决策次数 | Normative 奖励 | 与 Normative 的奖励差 |
|---|---:|---:|---:|---:|---:|
| Event | 63.560 | 15.220 | 6.000 | 64.88 | 1.320 |
| Package | 65.530 | 15.340 | 3.790 | 66.83 | 1.300 |
| Batch-capable | 66.080 | 15.415 | 3.090 | 68.05 | 1.970 |

相对历史 FQI34，同一测试集上的奖励变化为 Event +0.040、Package −0.170、Batch-capable −0.450。相对历史静态 19 维、500 epoch 在线 TD，变化为 +0.160、+0.480、−0.384。当前定义按用户决定实施，这组结果没有显示三种 Agent 一致改善，也不能称为更优方案。

该 cost1 设置采用全零起点、1,000 个训练任务、50 epoch，每模型 50,000 个新 trial；每 epoch 对累计真实 option 段经验重放六轮。训练成本同时包含采集、目标计算和回归，不能仅按 epoch 或新 trial 数比较计算量。最终测试在模型冻结后执行，每个测试任务重复 10 次；行为 notebook 只固定权重重放与分析，不参与调整模型或参数。

该 cost1 设置只使用训练 seed=0，没有跨训练种子的区间。三种模型仍有约 1.30–1.97 的 normative 奖励差，结果不证明稳定收敛或统计显著改善。

### 保留的历史 option_cost=1、34 维 FQI 结果

| Agent | 测试总奖励 | 物理步数 | Meta 决策次数 | Normative 奖励 | 与 Normative 的奖励差 |
|---|---:|---:|---:|---:|---:|
| Event | 63.520 | 15.240 | 6.000 | 64.88 | 1.360 |
| Package | 65.700 | 15.260 | 3.780 | 66.83 | 1.130 |
| Batch-capable | 66.530 | 15.380 | 2.710 | 68.05 | 1.520 |

以下比较仅描述历史 34 维模型，结果保存在 `data/maps/rooms_001/results_fqi34/`。它在同一固定测试集上的奖励相对静态 19 维、500 epoch TD 基线分别提高 0.120、0.650、0.066。Package 改善较明显，Event 和 Batch-capable 的改善较小；三者仍有约 1.13–1.52 的 normative 奖励差。这次同时改变特征表达和价值拟合方式，结果不能单独归因于其中一项。

该历史模型使用全部训练任务重新拟合，测试在模型冻结后执行，每个测试任务重复 10 次。行为 notebook 的固定权重重放仅用于日志与图表，不参与选方案或改参数。该历史设置只有训练 seed=0，没有跨种子区间；这些小幅差异不代表已经稳定收敛或具有统计显著性。

每模型采集 50,000 个新 trial；每 epoch 另外对累计 option 段经验执行六轮目标计算和回归。训练成本包含真实执行与经验重放，不能从 epoch 或新采集 trial 数的十倍差异推断计算量、运行时间也减少十倍。

### 保留的 option_cost=1、19 维在线 TD 基线

此前结果保存在 `data/maps/rooms_001/results_1000_500epochs/`，使用原 19 维 Egocentric、全零权重、1,000 个训练任务和 500 epoch，每模型 500,000 个真实 trial；在线 TD 的 alpha=0.01，探索 beta=100、epsilon=0.1，每 5 epoch 测试每任务 10 次。该组结果作为历史基线保留，不与新模型共用行为缓存。

| Agent | 测试总奖励 | 物理步数 | Meta 决策次数 | Normative 奖励 |
|---|---:|---:|---:|---:|
| Event | 63.400 | 15.300 | 6.000 | 64.88 |
| Package | 65.050 | 15.730 | 3.490 | 66.83 |
| Batch-capable | 66.464 | 15.943 | 1.650 | 68.05 |

这组历史 19 维的九个目标间距离不随进度更新，原图表和结果保留。当前代码使用 7 维定义，训练 notebook 本次从头执行写入独立的 `results_fqi7_cluster_cost0/`。最优命中允许并列答案，初始命中的分母是测试 trial，边界命中的分母是实际 Meta 决策数；option 类型比例也以 Meta 决策数为分母。有限次 rollout 与精确期望的差保留真实符号。两个设置均为固定训练种子，不能据此证明稳定收敛或跨种子改善。

### 并行运行与耗时

Notebook 使用 joblib 的 `loky` 后端，`n_jobs=3` 独立训练三个 Agent，各工作进程的线程池限制为 1。同一模型内部 trial 顺序、随机种子和学习更新固定，父进程按库顺序整合结果。`n_jobs=1` 可直接串行运行。SR 在同一地图和参数下复用导航矩阵与动作概率。

每个模型逐轮更新 `progress_<library>.txt`，完成后在 notebook 显示日志。`timing.csv` 分别记录训练与最终测试阶段的整体墙钟时间、各模型耗时，以及全部 notebook 单元格耗时；阶段计时包含进程启动与最终测试，单元格计时不含内核启动。权重文件记录 `n_jobs` 与 `training_wall_seconds`。

修改 Python 模块后，请重启 Jupyter 内核并运行全部单元格。

运行测试：

```bash
PYTHONPATH=src python -m pytest
```

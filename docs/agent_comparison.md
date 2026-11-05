# Tabular full、Linear full 与共同 Free-only

这三种方式用于 `task-design.md` 中的新对照。现有分析2—4仍使用各自原有设置；新对照的完整执行结果在[分析6](../notebooks/6_agent_learning_comparison.ipynb)。

## 1．共同结构

| 方式 | 开局程序选择 | 学习参数 |
|---|---|---|
| Tabular full | Package-all、Batch、Free | 每个实际特征三元组的三个价值 |
| Linear full | Package-all、Batch、Free | 每程序三维权重，共9个参数 |
| 共同 Free-only | 固定 Free | 无 |

Full 每局开头选一次程序，整局保持。Package-all 选择一个取件目标后承诺完成其配送，再选择下一个包裹；Batch 先完成所有取件，再完成所有配送；Free 从当前全部合法事件中选择。

三者共用固定的 SR 和目标选择代码。给定合法候选集合 \(G\)，每个目标单独定义奖励向量 \(r_g(g)=1\)，读取

\[
M=(I-\gamma T)^{-1},\qquad V_g(x)=(Mr_g)_x,
\qquad p(g\mid x,G)=\frac{\exp(V_g(x)/\tau_{evt})}{\sum_{h\in G}\exp(V_h(x)/\tau_{evt})}.
\]

代码参数 `goal_temperature` 对应 \(\tau_{evt}=1/\beta_{evt}\)。目标选定后一直保持到成功交互；途中不重新抽目标。SR 导航在相邻格中选择最大动作价值，并列均匀选择；它不学习。目标处由 Agent 返回 `INTERACT`。

Free-only 即使接收 `learn=True` 也不更新任何参数。它也可能产生 Package-like、Batch-like 或 Mixed 的完整事件序列，因此不能把内部程序名称当作外部行为类别。

## 2．两种 Full 的输入与更新

两者读取相同的初始三维房间距离：

\[
f=\left[\frac13\sum_{i<j}d_R(A_i,A_j),\quad
\frac13\sum_{i<j}d_R(B_i,B_j),\quad
\frac13\sum_i d_R(A_i,B_i)\right]^\top.
\]

顺序为 `d_PP, d_DD, d_PD`。不加偏置，不转换为接近度，不归一化；整局固定。可直接读取当前任务 CSV 的这三列，或调用 `build_room_distance_features(room_distances, room_targets)`。该函数的输入是房间距离矩阵与目标房间索引，不能传格子距离和格子索引。

使用 `agent.reset(env, features=f)` 显式传入。环境自身的 `env.distances` 用于格子导航，不替代这里的房间距离。

开局共同使用 Meta softmax：

\[
\pi(C\mid f)=\frac{\exp(Q(f,C)/\tau_M)}{\sum_D\exp(Q(f,D)/\tau_M)}.
\]

`temperature` 对应 \(\tau_M=1/\beta_M\)。`get_schema_probs` 只读查询概率，支持单任务和批次，不更新价值或消耗随机数。

整局结束后仅更新实际执行的程序：

\[
\begin{aligned}
R&=-L,\\
Q^{tab}(f,C)&\leftarrow Q^{tab}(f,C)+\alpha[R-Q^{tab}(f,C)],\\
w_C&\leftarrow w_C+\alpha[R-w_C^\top f]f.
\end{aligned}
\]

\(L\) 是本局实际移动步数。不计交互、认知成本或终局奖金；不使用任务标签、最优值或未执行程序的反事实收益，也不接入下一局价值。整局反馈属于终止回报更新。

Tabular 的 `q_table` 以实际三元组为键；键保留12位小数，合并 CSV 序列化造成的末位误差。未访问条目默认三个价值均为0，可通过 `initial_value` 指定。只读查询不会创建条目。Linear 的 `weights` 默认为零矩阵，形状为 `(3, 3)`。两者初始 Q 均为0。

## 3．实例化与运行

```python
import numpy as np
from cognitivemap.agent import HRLAgent, MetaController, SRController

# 以下温度和学习率仅用于演示接口，正式实验需预先校准并固定。
def make_agent(kind, seed=0):
    meta = None
    if kind != "free_only":
        meta = MetaController(
            value_model=kind,              # "tabular" 或 "linear"
            library="all", feature_set="room3",
            selection_policy="softmax", temperature=1.0,
            alpha=0.01, rng=np.random.default_rng([seed, 1]),
        )
    return HRLAgent(
        meta, SRController(rng=np.random.default_rng([seed, 2])),
        goal_temperature=1.0, reward_mode="movement", cognitive_cost=0,
    )

agents = {kind: make_agent(kind) for kind in ("tabular", "linear", "free_only")}

# task 是当前任务 CSV 的一行，env 已按同一任务实例化。
features = np.array([float(task[name]) for name in ("d_PP", "d_DD", "d_PD")])
agent = agents["tabular"]
obs, _ = env.reset()
agent.reset(env, features=features)
events = []
while True:
    action = agent.get_action(obs)
    obs, env_reward, done, _, info = env.step(action)
    record = agent.update(env_reward, obs, done, learn=True)
    if info["event"]:
        events.append(info["event"])
    if done:
        break

assert record["reward"] == -record["movement_steps"]
```

在 `movement` 模式下，Agent 从实际动作累计移动成本，忽略环境返回的 `env_reward`；无需改变环境奖励设置。`record` 包含程序、总动作数、移动步数、实际回报、更新前预测与误差。Free-only 的预测和误差为 `None`。

评估时使用 `learn=False`，仍需每步调用 `update` 以推进执行状态。新任务调用 `reset` 清空执行状态并保留已学价值。三组应使用相同的执行参数和任务序列、各自独立的随机数流；共同 Free-only 只需保留一组。

## 4．与旧分析入口的关系

`MetaController` 默认仍为原线性模型。`HRLAgent` 默认 `goal_temperature=None`，沿用目标最大价值规则；默认 `reward_mode="environment"`，沿用环境收益加模式认知成本。新对照必须显式使用上例配置。

`MetaController(library="free")` 是旧分析的一行价值模型，仍可学习；本对照中的共同 Free-only 明确使用 `HRLAgent(None, sr, ...)`，不构造 Meta。

加速入口 `script.agent_execution.run_episode` 同样支持 `features=`，并保持普通逐动作循环的反馈与随机数消耗。现有旧实验的价值评估辅助函数仍针对各自原设置，本次未迁移为新的三组实验。

## 5．分析6：连续学习与固定测试

完整入口是[分析6](../notebooks/6_agent_learning_comparison.ipynb)：从房间布局划分、具体任务采样、优势筛选一直运行到训练与图表。`force_data` 控制重建数据，`force_training` 控制重训；默认只复用配置及输入代码 hash 一致的结果。生成脚本为 `script/build_top_gap_datasets.py`，训练脚本为 `script/compare_agent_learning.py`。

### 数据与学习过程

先枚举1,680个占位布局及其六种配对，共10,080个具体房间布局。房间特征的近阈值为≤5/3，远阈值为≥7/3，舍弃均值2。沿用Package的远远近、Batch的近近远、Mixed的远远远条件，分别有216、456、138个具体房间布局。

每个具体房间布局无放回采样1,000组房内格子位置，player固定L10中心，共评估810,000题。真实格子BFS距离定义每类事件顺序的最小移动数：Package含6条，Batch含36条，Mixed含其余48条。三类互斥，合计90条；Free程序允许全部90条，不能用它的全局最优替代Mixed的最优。

对目标类别C计算 `Delta_C=min(另两类J)-J_C`。保留Delta≥2的任务，在每个具体布局内按Delta降序，在布局之间按名次轮询选题。没有达标题的布局排除并记录；容量不足时该布局保留较少，因而是尽量均衡，而非强行完全均衡。筛选仅依赖几何成本，不使用SR执行结果或Agent学习表现。

| 类别 | 采样题数 | 达标题数 | 有达标任务的具体布局 | 最终题数 | Delta中位数（步） |
|---|---:|---:|---:|---:|---:|
| Package | 216,000 | 91,330 | 125 | 1,200 | 18 |
| Batch | 456,000 | 447,396 | 450 | 1,200 | 16 |
| Mixed | 138,000 | 121,839 | 138 | 1,200 | 15 |

生成前将全部占位 `layout_id` 全局划为校准／训练／测试，布局数量比例20%／40%／40%。配对和房内位置继承这一划分。每类最终选出校准240、训练480、测试候选480题，存入 `data/maps/rooms_center_001/top_gap_task_datasets/`。主测试从每类候选固定抽200题，共600题。

额外八条件热图使用各50道未筛选任务，也只从测试占位布局生成；不与主任务重复，不进入训练或校准。布局未见过和特征tuple未见过分别记录。

训练结构为 `30P→30B`、`30P→60B`、`30P→30B→30M`、`30P→60B→90M`，P/B/M分别表示三类任务来源。每种结构20次独立重复；同一重复中三组共享任务序列，各自行动。每个结构只初始化一次，阶段切换保留价值；不同结构的共同前缀使用相同任务和随机流，不是额外的独立样本。

只用校准任务冻结参数：Tabular学习率0.1；Linear学习率为 `0.1 / mean(||f||²)`，当前为0.007512172502。对应的是同一个输入点上的近似更新幅度，不能视作两类模型完全等价。Meta温度10，事件温度0.001；校准记录保存在 `calibration.csv`。未按最终测试表现选择参数。

### 固定测试与真实序列

每个repeat、每个测试任务、每个固定程序各独立执行一次，保存完整事件顺序及实际移动数。总计36,000条测试执行，不进入训练反馈。

每次训练更新后，读取当前Meta概率，用独立、固定的均匀随机数选择程序，并读取该程序已真实执行的序列。再根据完整序列分类为Package-like／Batch-like／Mixed。这是共用随机数的缓存评估：每个时刻的边际分布等于先抽程序再执行，但不表示每个时刻重新rollout。时点、模型与训练结构共享测试噪声；训练的程序选择和SR随机数完全独立。

同一固定测试集每个时刻同时保存程序概率与实际行为比例。Free-only的程序概率恒为`(0,0,1)`；其行为比例可能包含全部三类，但随训练时刻保持不变。

### 图与统计

Notebook先展示筛选前后优势分布，再分别画两张图：

1. **理论结构优势图**：每类全部1,200题，分别在Package的6条、Batch的36条、Mixed的48条顺序中求最短移动数。逐题计算“竞争结构最短步数−本类最短步数”，点为这些差值的中位数，竖线为四分位区间。
2. **实际SR执行图**：每类固定200道测试题，分别固定Package、Batch、Free程序；每题每程序先平均20次独立执行，再画跨任务中位数与四分位区间。表格汇报实际移动数均值。

Mixed是互斥的交错序列类别，Free程序允许全部90条合法顺序。两图的计算对象、纵轴和任务范围分别标明，不用Free最优值替代Mixed结构成本；实际执行图固定顶层程序，不经过Meta选择。

学习结果保留行为总图和两张阶段热图：总图每行一种训练结构、两列Tabular full与Linear full；同色点线叠加共同Free-only均值基线，阴影只表示Full的逐点95%区间。两张热图分别展示所选结构下两个Full的八条件程序概率。

区间是以20次独立repeat为单位的逐点95% t区间；配对差先在repeat内计算。它包含训练及缓存执行的随机性，但条件于这套固定测试布局，不是整个布局总体的区间，也不是整条曲线的同时置信带。阶段开始不足10局时按已有题数计算，窗口不跨阶段。

初始Full会均匀选择三种程序，与固定Free基线已经不同。因此同时报告“最终−初始”的变化，不能把训练前就存在的行为差异都归因于学习。

### 当前结果与边界

默认运行完成25,200次实际训练和36,000条测试执行缓存。对 `30P→30B→30M`，Linear full的对应行为比例阶段变化为：Package增加6.18个百分点（配对95%区间0.48～11.89）、Batch增加24.23个百分点（17.26～31.19）、Mixed增加1.35个百分点（−1.43～4.13）。Tabular相应为0.64、1.78、0.96个百分点。这里比较阶段末与该阶段初，条件于同一套固定测试题；不能把初始Full与Free的差异全部归因于学习。

| 测试任务来源 | 固定Package平均移动数 | 固定Batch | 固定Free |
|---|---:|---:|---:|
| Package | 112.00 | 147.32 | 114.64 |
| Batch | 163.63 | 100.88 | 109.41 |
| Mixed | 141.54 | 149.05 | 139.52 |

几何优势并未等量转化为程序优势：Free也能自发产生Package或Batch顺序；各程序的SR目标选择也不是对应结构下的全局路线规划。在Mixed来源上，逐题比较Free与另外两程序的最佳均值，Free仅有45.5%的任务更省步，平均优势约0.05步。它与表中的“跨任务先平均、再比较程序”是不同统计口径。Mixed阶段仍未出现明确的对应行为增强，不能宣称三个阶段的目标都已实现。

默认四种结构的最终Full平均移动数均高于共同Free-only（121.19步）；当前结果不支持“拥有更多程序就一定更省步”。数据筛选增强了客观路线区分，但仍未解决全部执行和学习差异。

三类训练来源的25种三维tuple彼此不交叉。Tabular旧阶段表项在后续阶段不会更新；八条件中五行的tuple完全未在训练池出现，保持初始1/3概率。热图应结合实际tuple访问比例阅读，不能仅凭保持不变推断记忆或遗忘。

数据目录仅保存任务、记录和参数：`*_tasks.csv`、`training.csv`、`history.csv`、`checkpoints.csv`、`test_rollouts.csv`、`model_states.npz`、`settings.json`及`summary.json`。图片分别保存到 `figures/agent_learning_comparison/`，并嵌入Notebook。当前不做系统识别，也不根据这次测试结果重新筛题或调参。

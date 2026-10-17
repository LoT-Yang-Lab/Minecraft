# 九房间、三包裹：入口 Schema 选择

当前模型分三层：**每局入口选择 Package-all／Batch／Free → 按模式规则与 SR 价值选择目标 → 给定目标后 SR 导航与交互**。入口使用四维特征 `[1, C_A, C_B, C_P]`，各模式四个权重，共十二个参数；只有入口价值学习。

完整数学定义见 [当前模型说明](docs/current_model.md)。

本文对应 2026-10-17 更新后的工作区模型。入口选择的是执行规则；选定后，内部逐步决定包裹或 goal，整局保持同一个 schema。下面的候选集合和 SR 目标选择规则是本项目确定的具体设定。

## 执行规则

| Schema | 内部选择与执行 |
|---|---|
| Package-all | 比较剩余包裹取件点 Ai 的 SR 价值，选最高者，连续执行 Ai→Bi；送达后再选包裹 |
| Batch | 在剩余 A 中选择 SR 价值最高者；全部取完后，在剩余 B 中按同样规则选择 |
| Free | 在全部合法取件与配送事件中选择 SR 价值最高者，允许交错取送 |

候选目标 g 的价值为 `V_g(x) = (Ψ @ r_g)[x] = Ψ[x,g]`，奖励向量只在 g 处为 1；并列均匀选择。原始 SR 价值包含图上的占据偏好，不等同于最近目标，也不保证全路线最短。目标选定后保持到成功交互；整局不切换 schema。部分进度入口下，Package-all 对已携带包裹直接追踪 Bi；当前训练全部从 `000` 开始。

## 成本设置

| 项目 | 当前值 |
|---|---:|
| 一步房间移动的损失 | 2 |
| 一次取件或配送交互的损失 | 2 |
| 一次入口 schema 选择的认知损失 | 0 |
| 内部选包裹、切换目标的额外损失 | 0 |
| 全部送达的成功奖金 | 100 |

`schema_cost` 参数保留，默认和当前实验均为 0；实际没有认知扣分。整局收益为 $R=100-2T$，其中 $T$ 包括移动和交互。最后一次配送交互的单步奖励为 98。SR 的目标内部奖励不进入环境收益。

## 入口特征

四维特征的接近度为 `k(d)=(3-d)/2`：

| 特征 | 定义 |
|---|---|
| `1` | 偏置 |
| `C_A` | 剩余未取 A 目标之间，两两接近度的均值 |
| `C_B` | 剩余未送达 B 目标之间，两两接近度的均值 |
| `C_P` | 尚未取件包裹的 Ai–Bi 接近度均值 |

只对有效项取平均，空集合为零。特征在每局入口计算一次，不含 player 位置或单个目标距离。`C_A/C_B/C_P` 沿用前版聚簇定义，已删除三个显式进度特征。

## 地图与数据

数据位于 `data/maps/rooms_001/`。房间 L1–L9 组成三个小三角形，连接边为 L2–L4、L5–L7、L8–L1；共有十二条无向边、直径 3。环境内部使用索引 `0..8`，文件与图中使用 `L1..L9`。

任务包含 player 和六个目标。每个小三角形有一个 A 和一个 B，配送身份可以跨三角形排列；所有目标互异，player 位于剩余房间。当前数据不包含 AAA/BBB 同角布局。

固定 `task_split.json` 保存 1,000 个训练布局和 100 个测试布局。仓库跟踪前十个任务样例；已有完整数据时无需再次生成。缺少完整数据时追加：

```bash
PYTHONPATH=src python script/generate_tasks.py data/maps/rooms_001/map.txt 1090 --seed 42
```

`count` 表示新增数量，已有任务不覆盖。直接执行生成脚本默认追加十个任务。

## 运行 Agent

```python
from cognitivemap.agent import HRLAgent, MetaController, SRController
from cognitivemap.task import DeliveryEnv

env = DeliveryEnv("data/maps/rooms_001/map.txt", "data/maps/rooms_001/tasks/task_001.txt")
meta = MetaController(selection_policy="ucb", epsilon=0.1, beta=100, ridge=0.001)
agent = HRLAgent(meta, SRController(), schema_cost=0)
obs, _ = env.reset()
agent.reset(env)
while True:
    action = agent.get_action(obs)
    obs, reward, terminated, _, info = env.step(action)
    episode = agent.update(reward, obs, terminated, learn=True)
    if terminated:
        break
# 实际训练每执行完一轮任务，再用累计真实经验拟合一次。
meta.fit()
```

`agent.update` 每一步都调用，整局结束时才返回记录。测试设 `learn=False`，仍推进目标状态，但不改变权重、计数或训练经验。`reset(env)` 清空执行状态，保留权重和累计经验。

演示十个任务：

```bash
PYTHONPATH=src python script/run_10_tasks.py
PYTHONPATH=src python script/run_10_tasks.py --schema Package-all
```

默认零权重、argmax 并列随机选择；每局输出 schema、事件序列、动作 list、含起点的位置 list、步数与收益。

## 学习与图表

用 CogMap 内核从头运行 [训练 notebook](notebooks/train_meta.ipynb)。

| 项目 | 设置 |
|---|---|
| 输入与参数 | 四维入口特征，三个 schema，共十二个线性参数；零权重开始 |
| 训练 | 1,000 任务 × 50 epoch，每轮打乱；每局真实执行一次 |
| 探索 | UCB 计数加分 beta=100，加 epsilon=0.1 随机选择 |
| 拟合 | 每轮使用全部累计真实整局收益，各 schema 独立 ridge 回归；lambda=0.001 |
| 奖励 | 成功奖金 100，移动或交互每步成本 2，schema_cost=0 |
| SR | gamma=0.9，目标内部奖励 1，动作成本 0；argmax 并列均匀选择 |
| 测试 | 完成训练后独立评估；100 个测试任务各重复十次 |
| 基线 | 固定 Package-all、固定 Batch、固定 Free、随机选择 schema |

入口 Q 估计实际整局收益。只记录本局选择的 schema，不生成其余两个 schema 的反事实标签。拟合目标直接是实际收益，没有 bootstrap、FQI 迭代或在线 TD 学习率。内部模式规则、SR 目标选择和导航均不学习。

每轮先执行完 1,000 个 trial，再调用一次 `meta.fit()`；整局完成时 `meta.update()` 只保存样本、增加计数。50 轮共采集 50,000 条实际入口样本，权重在 epoch 末统一更新。

新结果保存到 `data/maps/rooms_001/results_schema4_sr3_cost0/`：包含权重、训练历史、schema 次数、最终对照、5,000 条测试轨迹和图表。元数据为 `feature_definition="schema_cluster4"`、`feature_count=4`、`update_rule="episode_return"`、`goal_selection="sr_value"`。旧结果保留在各自目录。

本次 seed=0 的结果如下，五组均使用相同的 100 个测试任务，每任务十次执行：

| 策略 | 平均实际收益 | 平均步数 | Package-all／Batch／Free 比例 |
|---|---:|---:|---|
| 学习选择 | 69.068 | 15.466 | 44%／3%／53% |
| 固定 Package-all | 68.700 | 15.650 | 100%／0%／0% |
| 固定 Batch | 66.508 | 16.746 | 0%／100%／0% |
| 固定 Free | 69.014 | 15.493 | 0%／0%／100% |
| 随机 schema | 68.068 | 15.966 | 34.8%／33.5%／31.7% |

三个固定模式的完全信息入口期望基准为 69.540；学习策略所选模式的精确期望为 69.070，选择差为 0.470，实际收益另低 0.002。学习策略仅比固定 Free 高 0.054，单个训练种子不足以说明稳定优势。当前四维特征会合并最优模式不同的任务，不能保证达到完整信息基准。

[行为 notebook](notebooks/analyze_agent_behavior.ipynb) 直接读取上述最终轨迹，生成事件序列、转移概率、携带量、布局与选择关系、经验序列重合，以及任务地图和 Q/概率矩阵。三进度价值矩阵中，`000` 是训练入口；`100`、`210` 是未用于训练的部分进度入口探针，均假设从该状态新启动 schema，不代表执行中重新选择。学习 Q 因不含 player 位置而在九列相同。

两份 notebook 从头运行即可生成图表；[任务可视化 notebook](notebooks/visualize_tasks.ipynb) 继续支持指定地图、任务范围和分页。

## 精确期望基准

`build_normative_values` 计算固定 SR 目标价值、SR 导航、并列均匀规则下，三个 schema 分别完成全部剩余任务的精确期望收益。内部不会改变 schema，也不枚举或优化全部事件顺序。逐任务取三个入口价值的最大值，得到完全信息的 schema 选择基准，仅用于评价和绘图。

```bash
PYTHONPATH=src python script/precompute_normative.py data/maps/rooms_001/map.txt --last-task 1100
```

输出数组 `Q_schema` 的维度为 `任务 × 9位置 × 27进度 × 3schema`，进度索引为 `9*s1+3*s2+s3`，终态价值为零。它与旧版可反复选择 Event/Package/Batch 的基准不同，不能沿用旧的 70.88。

## 验证与历史

```bash
PYTHONPATH=src python -m pytest
```

修改 Python 模块后，请重启 notebook 内核，再从头执行。当前 schema 接口直接替换旧 API；旧七维、十九维与 FQI 实验可查阅历史提交 `6eba65d`，不把旧权重加载到当前模型。两模式最近规则版本的数据仍在 `results_schema4_greedy_cost0/`，其矩阵列数及执行规则与当前不同。`notebooks/improve_meta.ipynb` 是旧接口的历史探索记录。

当前只使用一个训练 seed，测试重复体现执行中的随机平局，不是跨训练种子的置信区间。入口四维特征丢失起点和物品身份信息，学习策略不保证每个具体任务都达到完全信息基准。

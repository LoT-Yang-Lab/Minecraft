# 当前模型：三模式选择、SR 目标选择与导航

当前 Agent 分为三层：**入口选一次模式 → 按模式规则与 SR 价值选目标 → 给定目标后用 SR 导航与交互**。只有第一层学习：Package-all、Batch、Free 各四个权重，共十二个参数。

本文描述 2026-10-17 更新后的工作区模型。研究文档提供控制程序框架；下面的三个入口候选、四维特征、SR 目标选择和整局收益回归，是本项目确定的具体模型设定。

## 模型概览

| 概念 | 当前含义 | 例子 |
|---|---|---|
| Schema | 规定执行阶段、顺序约束与内部选择点的程序模板 | Package-all、Batch、Free |
| 包裹选择 | 决定下一个完整处理的包裹，仅用于 Package-all | 选中包裹 2，连续完成 A2→B2 |
| Goal | 当前需要导航并交互的一个具体目标 | A2 或 B2 |
| 动作 | 环境执行的一次移动或交互 | 移动到相邻房间，或 INTERACT |

三个 schema 都绑定本局全部未完成包裹。它们的内部顺序随实际位置和并列抽样逐步产生，入口只决定采用哪套规则。

```mermaid
flowchart LR
    S[每局入口：四维特征选择一次 schema] --> G[按 schema 规则确定当前 goal]
    G --> A[SR 移动；到达后 Agent 交互]
    A -->|移动中：保持 goal| A
    A -->|目标完成：保持 schema| G
    A -->|全部送达| R[记录一条整局收益样本]
```

Package-all 在取件后通过已选包裹状态强制将 goal 推进为对应 Bi；只有配送完成才重新比较其他包裹。上图的“确定 goal”包含这种自动推进。

## 1．任务、状态与收益

无向图有九个房间、十二条边，最短路径直径为 3。记房间间最短移动距离为 $d(x,y)$。包裹 $i$ 的取件、配送房间分别为 $A_i,B_i$，三个包裹的六个目标互异。

完整物理状态为 $z=(x,s;\ell)$：当前位置 $x$、进度 $s=(s_1,s_2,s_3)$、一局内固定的布局 $\ell=(A_1,A_2,A_3,B_1,B_2,B_3)$。进度 $0/1/2$ 分别表示未取件、携带中、已送达。当前训练初始进度为 $000$，全部完成时为 $222$。

到达目标不自动完成事件，必须执行一次 `INTERACT`。移动或交互均计一步。最后一次配送额外发放成功奖金：

$$
r_t^{env}=-c_{step}+b\mathbf 1[\text{本步完成整局任务}].
$$

每局入口可另扣一次 schema 成本 $c_{schema}$。成功完成 $T$ 步的总收益为：

$$
R=b-c_{step}T-c_{schema}.
$$

当前 $b=100,c_{step}=2,c_{schema}=0$，所以 $R=100-2T$。schema 内换目标不再次扣费。

| 项目 | 当前收益变化 | 记账位置 |
|---|---:|---|
| 移动到相邻房间一步 | −2 | 环境单步奖励 |
| 一次取件或配送交互 | −2 | 环境单步奖励 |
| 入口选择 schema | 0 | Agent 的 schema_cost，整局扣一次 |
| 内部选择包裹或切换 goal | 0 | 不另扣费 |
| 完成最后一次配送 | 额外 +100 | 环境终局奖金 |

因此，最后一次配送交互的环境奖励为 $-2+100=98$；若共移动 10 步、交互 6 次，则 $T=16$、整局收益为 68。SR 的目标内部奖励只用于目标选择和导航计算，不计入这张成本表。

认知成本参数 `schema_cost` 保留且默认值为 0，当前实际没有认知扣分。在每局只有一次入口选择的模型中，若对三个 schema 统一收取相同正成本，它们的整局收益都会减少同一个常数。

## 2．入口四维特征

每局在第一次选择 schema 时计算一次：

$$
f_0=[1,C_A,C_B,C_P]^\top\in\mathbb R^4.
$$

距离接近度为 $k(d)=(3-d)/2$，因此距离 1、2、3 分别对应 1、0.5、0。设剩余取件集合 $I_A=\{i:s_i=0\}$、剩余配送集合 $I_B=\{i:s_i<2\}$：

$$
\begin{aligned}
C_A&=\underset{i<j,\ i,j\in I_A}{\operatorname{mean}}k(d(A_i,A_j)),\\
C_B&=\underset{i<j,\ i,j\in I_B}{\operatorname{mean}}k(d(B_i,B_j)),\\
C_P&=\underset{i\in I_A}{\operatorname{mean}}k(d(A_i,B_i)).
\end{aligned}
$$

只对有效项取平均；没有有效项时为零。四个元素均在 $[0,1]$ 内。当前训练从 $000$ 开始，因此使用全部三个包裹的初始布局汇总。

该输入不含 player 位置、显式进度和单个目标距离。相同四维输入必须得到相同的入口 Q。内部目标选择和 SR 导航仍读取真实位置及目标布局。

## 3．入口如何选择 Schema

当前候选集合固定为：

$$
\mathcal C=\{\text{Package-all},\text{Batch},\text{Free}\}.
$$

三者都处理当前全部未完成包裹，不在入口选择任意子集。每个 schema 使用独立权重，顺序固定为 Package-all、Batch、Free：

$$
\hat Q(z_0,C)=w_C^\top f_0,\qquad W\in\mathbb R^{3\times4}.
$$

其拟合对象是固定模式规则、SR 目标选择和 SR 导航下的整局期望收益：

$$
Q^{exec}(z_0,C)=\mathbb E\!\left[R\mid z_0,C,\pi_C^{goal},\pi^{SR}\right].
$$

入口特征是完整状态的汇总，线性预测对具有相同 $f_0$ 的状态给出相同值。上述期望包含内部目标价值和 SR 动作并列时的随机性。

训练时使用计数加分：

$$
U(z_0,C)=\hat Q(z_0,C)+\beta\sqrt{\frac{\log(1+\sum_{C'}n_{C'})}{1+n_C}}.
$$

以概率 $\epsilon=0.1$ 均匀随机选 schema，否则最大化 $U$；$\beta=100$，$n_C$ 统计实际完成的训练局数。探索加分不进入奖励或拟合目标。

测试只最大化原始 Q。对并列集合 $\mathcal B(z_0)=\arg\max_C\hat Q(z_0,C)$ 均匀选择：

$$
\pi(C\mid z_0)=\begin{cases}1/|\mathcal B(z_0)|,&C\in\mathcal B(z_0),\\0,&\text{否则}.\end{cases}
$$

并列判断使用绝对容差 $10^{-10}$。图中的选择概率是此 argmax 概率，不是 softmax。入口选定后，整局不重新选择 schema。

## 4．内部目标选择：模式规则与 SR 价值

第二层不学习参数。先由模式和进度确定候选目标，再为每个候选目标分别定义单目标奖励：

$$
r_g(y)=r_{goal}\mathbf 1[y=g],\qquad V_g=\Psi r_g.
$$

在当前位置 $x$ 比较这些候选目标各自的状态价值：

$$
S(x,g)=V_g(x)=r_{goal}\Psi_{xg},\qquad
 g^*\in\arg\max_{g\in\mathcal G_C(s)}S(x,g).
$$

当前 $r_{goal}=1$。每个候选使用自己的奖励向量；不把所有候选放进同一个奖励向量，也不使用 $H$ 归一化。对价值并列使用绝对容差 $10^{-10}$，均匀抽样。

### Package-all

从初始进度 $000$ 出发，比较剩余包裹的取件点 $A_i$ 的 SR 价值，选定包裹后连续完成 $A_i\to B_i$。只有配送成功后才比较下一包裹；即使另一个目标价值更高，也不能中途打断取送。

若从部分进度状态新启动，对每个未完成包裹使用其下一事件：$s_i=0$ 时为 $A_i$，$s_i=1$ 时为 $B_i$。按同一 SR 规则选择包裹，并执行到送达。

### Batch

候选集合为：

$$
\mathcal G_{Batch}(s)=\begin{cases}
\{A_i:s_i=0\},&\text{还有未取包裹},\\
\{B_i:s_i=1\},&\text{否则}.
\end{cases}
$$

每完成一次事件，以当前位置重新比较候选的 SR 价值。因此始终先完成全部 A，再完成全部 B，阶段内部顺序逐步产生。

### Free

候选为全部合法事件：

$$
\mathcal G_{Free}(s)=\{A_i:s_i=0\}\cup\{B_i:s_i=1\}.
$$

每完成一次事件重新比较，允许取送交错，也允许取完 $A_i$ 后先做其他包裹的事件；不能在取件前配送。

三个模式的目标一旦选中，都保持到成功交互。没有全路线搜索，也没有内部目标选择权重。

**最大 SR 价值不等于最近原则。** 原始 $\Psi$ 包含参考随机游走对目标房间的占据偏好。例如从 L1 出发，L9 距离 2、SR 价值约 0.652；L5 距离 3、SR 价值约 0.769。因此新规则可能选择更远的目标，不保证全路线最短。

## 5．固定 SR 的空间执行

参考策略在每个房间的邻居中均匀随机移动，构造：

$$
T_{xy}=\begin{cases}1/\deg(x),&(x,y)\in E,\\0,&\text{否则},\end{cases}
\qquad \Psi=(I-\gamma_{SR}T)^{-1}.
$$

给定具体目标房间 $g$，沿用第二层的内部奖励 $r_g(x)=r_{goal}\mathbf 1[x=g]$，读出 $V_g=\Psi r_g$。移动到邻居 $y$ 的得分为：

$$
Q_g^{SR}(x,y)=r_g(x)-c_{nav}+\gamma_{SR}V_g(y).
$$

当前 $\gamma_{SR}=0.9,c_{nav}=0$，实际选择 Q 最大的邻居，并列均匀选择。player 已在目标房间时，由 Agent 返回 `INTERACT`。内部奖励不进入任务收益。

SR 固定、不学习。相同地图与参数复用其矩阵和动作概率；当前实现不使用 H。

## 6．拟合入口价值：实际整局收益回归

每局结束，仅为实际选择的 schema 保存一条样本：

$$
(C_i,f_i,R_i).
$$

$R_i$ 是实际环境收益之和减一次入口成本。其余两个 schema 未执行，不生成其收益标签。测试不收集训练经验。

每个 epoch 完成全部训练局后，按 schema 对累计真实样本分别拟合：

$$
\begin{aligned}
w_C&=\arg\min_w\|X_Cw-y_C\|_2^2+\lambda\|w\|_2^2,\\
y_C&=(R_i:C_i=C),\\
w_C&=(X_C^\top X_C+\lambda I)^{-1}X_C^\top y_C,\qquad\lambda=0.001.
\end{aligned}
$$

代码求解线性方程，不显式求逆；正则项包含偏置。没有经验的 schema 保持原权重。

这是整局回报的 Monte Carlo 价值估计。每局只有一个入口决策，故没有 bootstrap、逐段 TD 或 FQI 目标迭代，也没有在线学习率 alpha。训练只学习入口十二个参数，内部目标选择和 SR 导航不学习。

每个 epoch 的时序固定为：

```text
打乱 1,000 个训练任务
    → 各执行一次：选 schema、按 SR 价值执行、完成后记录实际收益
    → 将这 1,000 条新样本加入累计经验
    → 对三个 schema 各做一次 ridge 回归
    → 进入下一 epoch
```

一局内的每一步 `agent.update` 负责推进执行状态；整局终止时才调用 `meta.update` 保存样本并增加一次计数。`meta.fit()` 在 epoch 结束时改权重。50 个 epoch 共采集 50,000 条入口样本、调用 50 次 `fit()`；每条样本只属于本局实际选中的 schema。

## 7．三个固定模式的精确期望基准

先按实际 SR 概率计算到目标的期望移动步数：

$$
h_g(g)=0,\qquad h_g(x)=1+\sum_yP_g(x,y)h_g(y),\quad x\ne g.
$$

完成一个事件还需一次交互，成本为 $c_{step}(h_g(x)+1)$。

对每个固定 schema，按进度逆序计算完整剩余收益。Batch、Free 每次完成一个合法事件后继续同一模式；Package-all 完成选中包裹的取送后继续同一模式。内部选择严格沿用最大 SR 价值规则，对价值并列分支均匀平均，奖金只计入最后配送，入口成本只扣一次。

得到 $Q^{exec}(z,C)$ 后，完全信息入口基准为：

$$
V^{entry}(z)=\max_{C\in\mathcal C}Q^{exec}(z,C).
$$

这里的 max 只用于入口评价；内部没有最优事件搜索或再次选择 schema。基准读取完整位置与布局，学习 Q 只读四维汇总特征，因此学习模型不保证每个任务都达到该基准。基准不参与拟合。

## 8．训练、测试与图表

| 项目 | 当前设置 |
|---|---|
| 数据 | 固定 1,000 个训练布局、100 个测试布局；沿用 task_split.json |
| 训练 | 零权重，50 epoch，每轮打乱全部任务并各执行一次，共 50,000 局 |
| 拟合 | 每 epoch 使用累计真实整局样本做一次 ridge 回归 |
| 探索 | beta=100，epsilon=0.1；基础种子 0 |
| 测试 | 最终冻结权重，100 个任务各重复十次；独立 RNG，不学习 |
| 对照 | 学习选择、固定 Package-all、固定 Batch、固定 Free、随机 schema |
| 输出 | results_schema4_sr3_cost0/；feature_definition=schema_cluster4 |

本次完成 50,000 局真实训练；五种策略均在相同 100 个测试任务上各执行十次，共 5,000 局：

| 策略 | 平均实际收益 | 平均步数 | 三模式最优命中率 |
|---|---:|---:|---:|
| 学习选择 | 69.068 | 15.466 | 78.0% |
| 固定 Package-all | 68.700 | 15.650 | 72.0% |
| 固定 Batch | 66.508 | 16.746 | 21.0% |
| 固定 Free | 69.014 | 15.493 | 74.0% |
| 随机 schema | 68.068 | 15.966 | 56.7% |

学习策略选择 Package-all、Batch、Free 的比例分别为 44%、3%、53%；三模式训练局数分别为 20,262、8,138、21,600。命中率以每局所选模式是否属于该任务三个固定模式的最高期望收益集合计算，允许并列。

三个模式的完全信息入口期望基准为 69.540。学习所选模式的精确期望均值为 69.070，入口选择造成的期望差为 0.470；实际收益比所选模式期望低 0.002，来自有限次执行的采样。基准只在三个固定执行规则中选择，不是全局最短事件路线的价值。

学习策略实际均值比固定 Free 高 0.054，不能凭一次训练认定稳定优于 Free。100 个测试任务对应 39 种四维特征，其中 8 个特征组不存在对组内全部任务都最优的共同模式，说明四维输入会合并需要不同选择的状态。这是当前数据上的信息丢失诊断，不用于改训练标签或选择超参。

训练图显示采样策略下的收益、预测 MAE 和 schema 次数、最终测试收益与步数、选择比例、3×4 权重及六个任务示例。行为图使用同一批保存轨迹，不重新训练。

价值矩阵的列是假设 player 所在房间，行是三个 schema；颜色为 Q，格内同时标注 Q 与 argmax 概率。`000` 为训练入口；`100`、`210` 是未用于训练的部分进度入口探针，假设从该状态新启动 schema，不代表执行中换 schema。

环境的 `reset()` 仍固定返回 `000`。后两种进度只用于计算和绘制入口探针，不是本次训练或测试任务的初始状态。所有选择比例均以整局 trial 为分母，一局只计一次 schema 选择。

图表和数值均位于 `data/maps/rooms_001/results_schema4_sr3_cost0/`：

| 文件 | 阅读内容 |
|---|---|
| training_curves.png | UCB＋epsilon 采样下的整局收益、拟合前后 MAE 和累计 schema 次数 |
| final_comparison.png、schema_usage.png | 五种入口策略的最终收益、步数与选择比例 |
| weights.png、test_examples.png | 3×4 权重，以及六个测试任务的初始图和实际事件顺序 |
| behavior_analysis/ | 事件序列、条件转移概率、携带数量、布局关系与经验序列分布重合 |
| behavior_analysis/meta_maps/task_497_schema_values.png | 三个进度入口下，Normative 与学习 Q/选择概率矩阵 |

主数值保存在 `history.csv`、`schema_counts.csv`、`final_comparison.csv`、`meta_weights.npz`、`normative_values.npz` 和 `test_rollouts.json`。训练结束后才计算测试基准和运行最终测试；行为 notebook 仅读取这批保存结果。

当前数据每个小三角形固定一个 A 和一个 B，不包含 AAA/BBB 同角布局。四维汇总会合并不同起点及物品身份的状态；一个训练 seed 和十次执行重复不能代表跨训练种子的稳定性。

## 9．实现与调用

| 模块 | 职责 |
|---|---|
| features.py、schemas.py | 入口特征和当前合法内部目标 |
| meta_controller.py | schema 选择、实际收益收集与回归 |
| hrl_agent.py | 保持 schema/包裹/goal，累计整局收益 |
| sr_controller.py | 单目标 SR 价值读出与给定目标的固定导航 |
| normative.py | 固定模式、SR 目标规则与导航下的精确期望收益 |

```python
obs, _ = env.reset()
agent.reset(env)
while True:
    action = agent.get_action(obs)
    obs, reward, terminated, _, info = env.step(action)
    episode = agent.update(reward, obs, terminated, learn=training)
    if terminated:
        break
```

每一步都调用 `update`；只在整局结束返回记录。记录包含 schema、入口与结束状态、整局收益、步数、入口预测和预测误差。训练每轮调用 `meta.fit()`；测试 `learn=False`。新任务 reset 清空执行状态，保留权重、训练计数和累计样本。

主要接口为：

```python
features = build_schema_features(distances, targets, progress)
schema = meta.select_schema(features)
error = meta.update(schema, features, episode_reward)
fit_mae = meta.fit()
```

正常运行由 `HRLAgent` 调用前三个步骤，训练 notebook 只在 epoch 末调用 `fit()`。`prediction_error` 是记录样本时的“实际整局收益 − 入口预测”，测试时为 `None`；`fit_mae` 是本次回归后全部累计训练样本的平均绝对误差。

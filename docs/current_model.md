# 当前模型：入口 Schema 选择与贪心执行

当前 Agent 的流程为：**入口选一次 schema → schema 内按最近原则选择对象 → SR 导航与交互**。入口只学习 Package-all、Batch 两个价值函数，各四个权重，共八个参数。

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

该输入不含 player 位置、显式进度和单个目标距离。相同四维输入必须得到相同的入口 Q。内部贪心和 SR 仍读取真实位置及目标布局。

## 3．入口如何选择 Schema

当前候选集合固定为：

$$
\mathcal C=\{\text{Package-all},\text{Batch}\}.
$$

两者都处理当前全部未完成包裹，不在入口选择任意子集。每个 schema 使用独立权重，顺序固定为 Package-all、Batch：

$$
\hat Q(z_0,C)=w_C^\top f_0,\qquad W\in\mathbb R^{2\times4}.
$$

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

## 4．内部对象选择：局部贪心

### Package-all

每次选择取件点最近的未取包裹：

$$
i^*\in\arg\min_{i:s_i=0}d(x,A_i).
$$

选定后强制完成 $A_i\to B_i$，送达后才重新选择下一包裹。这里不比较 $d(x,A_i)+d(A_i,B_i)$，也不枚举剩余包裹顺序。

若从部分进度状态新启动，已携带包裹无需取件。令其下一事件房间 $g_i=A_i$（$s_i=0$）或 $B_i$（$s_i=1$），在全部未完成包裹中按 $d(x,g_i)$ 选择；随后将选中包裹执行到送达。

### Batch

当前合法目标集合为：

$$
\mathcal G(s)=\begin{cases}\{A_i:s_i=0\},&\text{还有未取包裹},\\\{B_i:s_i=1\},&\text{否则}.\end{cases}
$$

每到一个内部选择点，选择最近目标：

$$
g^*\in\arg\min_{g\in\mathcal G(s)}d(x,g).
$$

因此先逐个取最近的 A，全部取完后再逐个送最近的 B。

两种 schema 都对最近距离并列均匀选择，目标一旦选中就保持到交互完成。没有全路线搜索，也没有内部对象选择权重。

## 5．固定 SR 的空间执行

参考策略在每个房间的邻居中均匀随机移动，构造：

$$
T_{xy}=\begin{cases}1/\deg(x),&(x,y)\in E,\\0,&\text{否则},\end{cases}
\qquad \Psi=(I-\gamma_{SR}T)^{-1}.
$$

给定具体目标房间 $g$，定义内部奖励 $r_g(x)=\mathbf 1[x=g]$，读出 $V_g=\Psi r_g$。移动到邻居 $y$ 的得分为：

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

$R_i$ 是实际环境收益之和减一次入口成本。另一 schema 未执行，不生成其收益标签。测试不收集训练经验。

每个 epoch 完成全部训练局后，按 schema 对累计真实样本分别拟合：

$$
\begin{aligned}
w_C&=\arg\min_w\|X_Cw-y_C\|_2^2+\lambda\|w\|_2^2,\\
y_C&=(R_i:C_i=C),\\
w_C&=(X_C^\top X_C+\lambda I)^{-1}X_C^\top y_C,\qquad\lambda=0.001.
\end{aligned}
$$

代码求解线性方程，不显式求逆；正则项包含偏置。没有经验的 schema 保持原权重。

这是整局回报的 Monte Carlo 价值估计。每局只有一个入口决策，故没有 bootstrap、逐段 TD 或 FQI 目标迭代，也没有在线学习率 alpha。训练只学习入口八个参数，内部贪心和 SR 不学习。

## 7．两个贪心 Schema 的精确期望基准

先按实际 SR 概率计算到目标的期望移动步数：

$$
h_g(g)=0,\qquad h_g(x)=1+\sum_yP_g(x,y)h_g(y),\quad x\ne g.
$$

完成一个事件还需一次交互，成本为 $c_{step}(h_g(x)+1)$。

对每个固定 schema，按进度逆序计算完整剩余收益。Batch 每次完成一个最近事件后继续同一 schema；Package-all 完成选中包裹的取送后继续同一 schema。对最近目标的并列分支均匀平均，奖金只计入最后配送，入口成本只扣一次。

得到 $Q^{greedy}(z,C)$ 后，完全信息入口基准为：

$$
V^{entry}(z)=\max_{C\in\mathcal C}Q^{greedy}(z,C).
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
| 对照 | 学习选择、固定 Package-all、固定 Batch、随机 schema |
| 输出 | results_schema4_greedy_cost0/；feature_definition=schema_cluster4 |

本次完成 50,000 局真实训练；最终学习策略平均收益 69.018、平均步数 15.491，86% 选择 Package-all、14% 选择 Batch。固定 Package-all、固定 Batch、随机 schema 的实际平均收益分别为 68.874、67.106、68.032。两个贪心 schema 的完全信息入口期望基准为 69.150，不能与旧版的可反复选 option 基准直接混用。

训练图显示采样策略下的预测/收益、schema 次数、最终测试收益与步数、选择比例、2×4 权重及六个任务示例。行为图使用同一批保存轨迹，不重新训练。

价值矩阵的列是假设 player 所在房间，行是两个 schema；颜色为 Q，格内同时标注 Q 与 argmax 概率。`000` 为训练入口；`100`、`210` 是未用于训练的部分进度入口探针，假设从该状态新启动 schema，不代表执行中换 schema。

当前数据每个小三角形固定一个 A 和一个 B，不包含 AAA/BBB 同角布局。四维汇总会合并不同起点及物品身份的状态；一个训练 seed 和十次执行重复不能代表跨训练种子的稳定性。

## 9．实现与调用

| 模块 | 职责 |
|---|---|
| features.py、schemas.py | 入口特征和当前合法内部目标 |
| meta_controller.py | schema 选择、实际收益收集与回归 |
| hrl_agent.py | 保持 schema/包裹/goal，累计整局收益 |
| sr_controller.py | 给定目标的固定导航 |
| normative.py | 固定贪心规则下的精确期望收益 |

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

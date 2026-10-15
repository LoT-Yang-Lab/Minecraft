# 当前 HRL 模型说明

当前模型有三个决策层次：**Meta 选择 option → 执行层确定 goal → SR 选择移动动作**。到达目标后，由 Agent 执行交互。

三种 Agent 使用相同的环境、7 维特征和导航规则，仅可选择的 option 库不同。当前训练采用真实执行经验的 Fitted Q Iteration（FQI），实验设置为 `option_cost=0`。

## 1．任务与状态

地图是无向图 $G=(\mathcal X,E)$：九个房间、十二条边，最短路径直径为 3。三个小三角形分别为 L1–L3、L4–L6、L7–L9，连接边为 L2–L4、L5–L7、L8–L1。记房间间的最短移动距离为 $d(x,y)$。

每个任务有三个包裹。$A_i$ 是包裹 $i$ 的取件房间，$B_i$ 是配送房间；这些位置在一局内固定。以下公式用 $A_i,B_i$ 同时表示对应房间。

记任务布局为 $\ell=(A_1,A_2,A_3,B_1,B_2,B_3)$。完整状态写为：

$$
z=(x,s;\ell),\qquad s=(s_1,s_2,s_3)\in\{0,1,2\}^3
$$

其中布局 $\ell$ 在一局内固定，$x$ 和 $s$ 随执行变化。$x$ 是 player 当前房间，$s_i$ 是包裹进度：

| $s_i$ | 含义 |
|---|---|
| 0 | 尚未取件 |
| 1 | 已取件、正在携带、尚未送达 |
| 2 | 已送达 |

例如，$(1,0,0)$ 表示只取到了包裹 1；$(2,1,0)$ 表示包裹 1 已送达、包裹 2 携带中、包裹 3 未取件。初始进度为 $(0,0,0)$，终止进度为 $(2,2,2)$。携带数量为 $\sum_i\mathbf 1[s_i=1]$，最多可同时携带三个包裹。

一次动作可以移动到相邻房间，或执行 `INTERACT`。**只有在对应目标房间成功交互，进度才从 0→1 或 1→2；经过或到达目标不自动完成事件。**

每次移动或交互计一步，环境奖励为：

$$
r_t^{\mathrm{env}}=-c_{\mathrm{step}}+b\,\mathbf 1[\text{本步完成整局任务}]
$$

每启动一个 option，Agent 另扣一次成本 $c_{\mathrm{option}}$。若完成任务共执行 $T$ 步、选择 $N$ 个 option，则总收益为：

$$
R=b-c_{\mathrm{step}}T-c_{\mathrm{option}}N
$$

当前实验 $b=100$、$c_{\mathrm{step}}=2$、$c_{\mathrm{option}}=0$，所以 $R=100-2T$。option 成本由 Agent 计入段收益，不写入环境单步奖励；option 内部更换目标不重复扣费。

## 2．三种 Agent 与 option 规则

option 是启动后持续执行的一段行为；goal 是该段当前追踪的一个具体取件点或配送点。

| Agent | option 库 | 独立权重向量数 | 7 维参数量 |
|---|---|---:|---:|
| Event | A1、A2、A3、B1、B2、B3 | 6 | 42 |
| Package | Event 库，再加 P1、P2、P3 | 9 | 63 |
| Batch-capable | Package 库，再加 Batch | 10 | 70 |

因此，Package 和 Batch-capable 也可以选择单个 Event。记当前库的合法 option 集合为 $\mathcal O(s)$：

| option | 启动条件 | 执行与结束条件 |
|---|---|---|
| $A_i$ | $s_i=0$ | 取到包裹 $i$ 后结束 |
| $B_i$ | $s_i=1$ | 送达包裹 $i$ 后结束 |
| $P_i$ | $s_i=0$ | 连续完成 $A_i\to B_i$，送达后结束 |
| Batch | $s\ne(2,2,2)$ | 先取完剩余包裹，再送完，整局完成后结束 |

**Meta 只在 option 边界重新决策。** 已启动的 $P_i$ 不会在取件后被其他 option 打断。Batch 可从中途状态启动，例如 $(1,0,0)$ 时先取 A2、A3，再配送剩余三个包裹。

## 3．共同的 7 维特征

每次 Meta 决策，根据布局和进度重新构造：

$$
f(z)=\left[1,\ s_1/2,\ s_2/2,\ s_3/2,\ C_A,\ C_B,\ C_P\right]^\top\in\mathbb R^7.
$$

当前地图直径为 3，目标房间互异。将距离转换为接近度：

$$
k(d)=\frac{3-d}{2}.
$$

相邻房间的接近度为 1，距离 2 时为 0.5，距离 3 时为 0。定义剩余取件集合 $I_A=\{i:s_i=0\}$、剩余配送集合 $I_B=\{i:s_i<2\}$：

$$
\begin{aligned}
C_A&=\underset{i<j,\ i,j\in I_A}{\operatorname{mean}}\ k(d(A_i,A_j)),\\
C_B&=\underset{i<j,\ i,j\in I_B}{\operatorname{mean}}\ k(d(B_i,B_j)),\\
C_P&=\underset{i\in I_A}{\operatorname{mean}}\ k(d(A_i,B_i)).
\end{aligned}
$$

每项按实际有效项数取平均；没有有效项时置零。$C_A,C_B$ 越大表示剩余同类目标越聚簇，$C_P$ 越大表示剩余匹配取送点越接近。AAA 或 BBB 都在一个小三角形时，对应聚簇指标为 1；三个 AB 对各自相邻时，初始配对指标为 1。

全部特征都在 $[0,1]$ 内。该定义不包含 player 位置，也不单独编码某个 Ai–Bi 的距离；固定布局与进度下，在不同房间得到相同特征和 Meta Q。不同目标仍由底层 SR 导航。

现有任务生成器在每个小三角形放一个 A 和一个 B，因此本次数据不包含 AAA 或 BBB 同角的强聚簇布局。此次只改特征，沿用原任务划分。代码保留原 `egocentric` 参数名与 6 维 `allocentric` 接口；当前实验统一使用上述 7 维定义，元数据为 `remaining_cluster7`。

## 4．Meta 如何选择 option

每个 option $C$ 有独立的权重 $w_C\in\mathbb R^7$，所有 option 共用同一个输入 $f(z)$。将权重按行排列，得到 $W\in\mathbb R^{|\mathcal O_{\mathrm{library}}|\times7}$：

$$
\hat Q(z,C)=w_C^\top f(z),\qquad \hat Q(z,\cdot)=Wf(z).
$$

$\hat Q$ 估计的是：**现在启动该 option，执行到它结束，再继续完成剩余任务的总收益**。它包含后续任务价值，并非只预测本段路程或该包裹的取送成本。

### 训练：计数探索加 ε 随机探索

当前训练使用以下选择分数：

$$
U(z,C)=\hat Q(z,C)+\beta\sqrt{\frac{\log(1+\sum_{C'}n_{C'})}{1+n_C}}.
$$

$n_C$ 是 option $C$ 在训练中实际完成的段数，跨任务累计。以概率 $\epsilon$ 从合法集合均匀选取，否则最大化 $U$；并列均匀抽样。当前 $\beta=100$、$\epsilon=0.1$。

探索加分只影响训练选择，不进入奖励或学习目标；它使用全局 option 计数，不保证不同状态下的探索均衡。

### 测试：只比较学习 Q

令最大值集合为：

$$
\mathcal B(z)=\operatorname*{arg\,max}_{C\in\mathcal O(s)}\hat Q(z,C).
$$

则测试选择概率为：

$$
\pi_M(C\mid z)=
\begin{cases}
1/|\mathcal B(z)|,&C\in\mathcal B(z),\\
0,&\text{其他 option}.
\end{cases}
$$

代码用绝对容差 $10^{-10}$ 判断并列。当前热图标注的 P 就是这个 **argmax 并列均分概率**；没有对 Q 做 softmax。代码保留 softmax 和 ε-greedy 作为其他可选策略。

## 5．option 内如何选择 goal、移动与交互

### 5.1．执行层选择 goal

Event 的目标就是对应的 Ai 或 Bi；Package 的目标先为 Ai，取件后变为 Bi。

Batch 的候选集合为：

$$
\mathcal G(s)=
\begin{cases}
\{A_i:s_i=0\},&\text{还有未取件包裹},\\
\{B_i:s_i=1\},&\text{否则}.
\end{cases}
$$

在需要新目标时，按最近原则选择：

$$
g\in\operatorname*{arg\,min}_{g'\in\mathcal G(s)}d(x,g').
$$

并列均匀抽样。**goal 选定后保持到成功交互**，途中不重选。该规则是逐目标贪心，不枚举整条 Batch 路线。

### 5.2．SR 根据给定 goal 选择移动

先以邻居均匀随机游走作为固定参考策略：

$$
T_{xy}=\begin{cases}1/\deg(x),&(x,y)\in E,\\0,&\text{其他情况},\end{cases}
\qquad
\Psi=(I-\gamma_{SR}T)^{-1}.
$$

给定目标房间 $g$，定义内部奖励并读出价值：

$$
r_g(x)=\mathbf 1[x=g],\qquad V_g=\Psi r_g.
$$

SR 采用当前状态奖励约定。对移动到相邻房间 $y$ 的动作，计算：

$$
Q_g^{SR}(x,y)=r_g(x)-c_{nav}+\gamma_{SR}V_g(y).
$$

选择 Q 最大的邻居，并列均匀抽样。当前 $\gamma_{SR}=0.9$、$c_{nav}=0$、目标内部奖励为 1。参考随机游走用于构造 $\Psi$；实际导航执行的是上述 argmax 策略。

若 player 已在目标房间，Agent 直接返回 `INTERACT`，不再调用 SR。内部奖励不进入任务收益。SR 固定、不学习；相同地图和参数下复用计算结果。**当前实现不计算 H，也不使用 H 选择 Batch 目标或导航动作。**

## 6．如何学习 Meta 价值：FQI

一次真实执行的 option 段形成样本：

$$
(C_i,f_i,R_i,f'_i,\mathcal O(s'_i),\mathrm{done}_i).
$$

其中 $f_i$ 是 option **开始时**的特征，$f'_i$ 是**结束时**的特征；$R_i$ 是本段所有环境奖励之和，再减一次 option 成本。只保存实际执行的段。

每个 epoch 收集新经验后，用全部累计经验执行 6 轮拟合。每轮 $k$ 先冻结全部旧权重 $W^{(k)}$，构造目标：

$$
y_i^{(k)}=R_i+
\begin{cases}
0,&\mathrm{done}_i,\\
\displaystyle\max_{C'\in\mathcal O(s'_i)}(w_{C'}^{(k)})^\top f'_i,&\text{否则}.
\end{cases}
$$

Meta 折扣固定为 1，因此没有按 option 持续步数增加折扣项。任务结束后不从下一局 bootstrap。

对每个 option 单独构造 $X_C$ 与 $y_C^{(k)}$，仅使用执行过该 option 的样本，求解：

$$
\begin{aligned}
w_C^{(k+1)}
&=\operatorname*{arg\,min}_w
\left\|X_Cw-y_C^{(k)}\right\|_2^2+\lambda\|w\|_2^2\\
&=(X_C^\top X_C+\lambda I)^{-1}X_C^\top y_C^{(k)},\qquad \lambda=0.001.
\end{aligned}
$$

代码用线性方程求解，不显式求逆；正则项包含偏置权重。没有经验的 option 保持原权重。六轮逐轮更新目标，使用同一批累计样本。

在当前 `update_rule="fitted"` 模式下，option 结束时只收集经验、增加计数，epoch 结束后才拟合权重。`alpha` 仅用于保留的在线 TD 模式，当前 FQI 不使用它。**训练不使用 Normative Q、最优 option 或最优路线作为标签。**

## 7．Normative 基准与图中的 Q

Normative 固定当前 SR 导航、Batch 最近规则和奖励参数，仅在 Meta 层求最优决策。

先根据实际 SR 动作概率构造每个目标的转移矩阵 $P_g$。到目标的期望移动步数满足：

$$
h_g(g)=0,\qquad h_g(x)=1+\sum_yP_g(x,y)h_g(y),\quad x\ne g.
$$

完成一次目标事件还需交互，所以期望步数为 $h_g(x)+1$。Package 累加两次事件成本；Batch 按最近规则逐目标递推，并对并列分支均匀平均。

对固定布局，在九个位置和 27 个进度状态上计算：

$$
\begin{aligned}
Q^*(z,C)&=\mathbb E\left[R_C+V^*(z')\mid z,C\right],\\
V^*(z)&=\max_{C\in\mathcal O(s)}Q^*(z,C),\qquad V^*(x,(2,2,2))=0.
\end{aligned}
$$

这里 $R_C$ 已含一次 option 成本，成功奖金只计入最终配送。进度每完成一个事件就增加，因此可按进度逆序计算。该基准是**固定执行规则下的最优 option 价值**；不允许更改 SR 或 Batch 内部规则。

图中，Normative Q 是上述 $Q^*$，学习 Q 是 $w_C^\top f(z)$。固定布局与进度、改变假设的 player 位置，就得到“option × L1～L9”的矩阵。灰色表示不能启动的 option。两类 Q 各自最大化后得到其选择概率。

## 8．当前实验设置

| 项目 | 当前设置 |
|---|---|
| 数据 | 固定 1,000 个训练布局、100 个测试布局，目标布局互不重复 |
| 模型 | 三种 Agent，共同使用 7 维特征，各自独立学习权重 |
| 初始权重 | 全零 |
| 训练 | 50 epoch；每轮打乱全部训练任务并各执行一次，每模型 50,000 局 |
| 拟合 | 每 epoch 使用累计真实段，执行 6 轮 FQI；ridge=0.001 |
| 探索 | 计数加分 beta=100，加 ε=0.1 合法随机探索 |
| 收益 | 成功奖金 100、每步成本 2、option_cost=0 |
| 测试 | 最终冻结权重，argmax；每个测试任务重复 10 次 |

三种 Agent 使用相同任务划分与训练任务顺序，各有独立随机数生成器，基础种子为 0。测试不更新权重、不收集训练样本，也不改变训练计数。当前结果目录为 `data/maps/rooms_001/results_fqi7_cluster_cost0/`。历史 19 维结果保留，用相同 cost0 口径比较；历史权重不直接加载到新特征中。

核心 `HRLAgent` 的默认 option 成本仍为 1，`MetaController` 的默认更新模式仍为在线 TD；上述 notebook 显式设置 `option_cost=0` 与 `update_rule="fitted"`。零 option 成本下没有直接奖励“更少 Meta 决策”，所以选择长 option 本身不产生额外收益。

### 本次七维拟合结果

相同的 100 个测试任务各重复 10 次，三种 Agent 共 3,000 局全部完成：

| Agent | 旧19维平均收益 | 新7维平均收益 | 新7维平均步数 |
|---|---:|---:|---:|
| Event | 69.500 | 65.520 | 17.240 |
| Package | 69.660 | 65.680 | 17.160 |
| Batch-capable | 69.740 | 66.446 | 16.777 |

共同 Normative 为 70.88。此次七维收益下降；位置与单个目标距离不再进入 Meta，固定布局和进度下的不同位置无法区分。训练集初始输入仅 60 种。以上是固定训练 seed=0 的结果，未使用测试反馈继续调参。

## 9．实现位置与执行顺序

| 功能 | 实现位置 |
|---|---|
| 环境与房间距离 | `src/cognitivemap/task/env.py`、`rooms.py` |
| 特征与 option 规则 | `src/cognitivemap/agent/features.py`、`options.py` |
| Meta 选择与拟合 | `src/cognitivemap/agent/meta_controller.py` |
| goal、导航与交互 | `src/cognitivemap/agent/hrl_agent.py`、`sr_controller.py` |
| 基准与实验 | `src/cognitivemap/agent/normative.py`、`notebooks/train_meta.ipynb` |

每局先执行 `env.reset()` 和 `agent.reset(env)`，之后每一步按以下顺序运行：

```python
action = agent.get_action(obs)
obs, reward, terminated, _, info = env.step(action)
segment = agent.update(reward, obs, terminated, learn=training)
```

`agent.update` 推进 goal 与 option 的完成状态，在 option 结束时返回段记录。测试同样必须调用它，只将 `learn` 设为 `False`。训练完成一个 epoch 后调用 `meta.fit(iterations=6)`；新任务的 `reset` 清空执行状态，保留已经学习的权重。

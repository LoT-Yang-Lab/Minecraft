# 当前模型：线性模式选择、目标选择与SR导航

当前主流程为：分析1构建任务与验证特征；[分析2](../notebooks/2_agent_sequential_learning.ipynb)执行线性Agent的独立block学习。Meta只保留标准线性价值预测与逐反馈在线更新，不保留其他价值模型、批量拟合或兼容旧模型的适配分支。

## 1．环境与状态

唯一地图为 `data/maps/rooms_center_001/grid_layout.json`：10个3×3房间加走廊，共208个可走格。只能上下左右移动。player固定从中心房间L10开始；六个目标占据外围六个不同房间，在各自房间的格子中放置。

状态为

\[
s=(x,p;\ell),\qquad p=(p_1,p_2,p_3)\in\{0,1,2\}^3.
\]

其中x为当前位置，ℓ为固定目标位置；每个包裹的进度0表示未取件、1表示携带中、2表示已送达。初态000，终态222。只有在目标格执行合法交互才改变进度，经过目标不会自动取送。

每个可走格对应一个状态索引。移动动作表示相邻目的格；`DeliveryEnv.Action.INTERACT=-1`。移动和交互都计为实际动作。

## 2．三层职责

1. **Meta选择模式**：任务开始时，根据初始盘面选择一次Package、Batch或Free，整局保持。
2. **Agent选择目标**：按照模式允许的目标集合，选择当前SR价值最大的目标，保持至交互完成。
3. **SR选择动作**：给定目标后选择导航动作。Agent在目标格返回交互。

只有顶层价值参数学习。中层和底层的规则不随训练变化，因此这里的能力变化指“何时使用已有模式”，不是学会新的导航技能。

## 3．模式约束与认知成本

| 模式 | 目标选择规则 | 认知单元数N |
|---|---|---:|
| Package-all | 从剩余包裹的A中选一个，执行其Ai→Bi后再选下一个包裹 | 3 |
| Batch | 先取完所有A，再送完所有B；组内实时选择目标 | 2 |
| Free | 从所有当前合法事件中选择：未取件可选Ai，携带中可选Bi | 6 |

目标价值并列时使用 `np.isclose(rtol=0, atol=1e-10)` 判定并均匀抽样。Package取件后保持同一包裹的配送承诺；所有模式均保持已选目标直至成功交互。

分析2的真实整局收益为

\[
R=100-0.5T-0.1N_C,
\]

T包含实际移动和六次成功交互。认知成本在选定模式时扣一次，不在每次选择目标时重复扣除。环境只发放动作成本与终局奖金；Agent累计时加入模式认知成本。

## 4．当前顶层输入

设d(u,v)为实际可走格图的最短距离，D为地图直径（当前D=43），定义接近度

\[
c(u,v)=\frac{D-d(u,v)}{D-1}.
\]

任务开始时构造三个特征：

\[
C_A=\frac13\sum_{i<j}c(A_i,A_j),\quad
C_B=\frac13\sum_{i<j}c(B_i,B_j),\quad
C_P=\frac13\sum_i c(A_i,B_i).
\]

CA、CB分别描述取件点和送件点的聚集，CP描述匹配取送点接近程度。当前模式只在初始状态选择一次，顶层输入不在途中改变。

分析2从全部block的master按task_id去重，使用3,086个训练盘面的特征计算固定均值μ与总体标准差σ（ddof=0）：

\[
z=\left[1,\frac{C_A-\mu_A}{\sigma_A},
\frac{C_B-\mu_B}{\sigma_B},\frac{C_P-\mu_P}{\sigma_P}\right]^\top.
\]

偏置保持1；所有block、验证任务和学习率共用相同标准化，不使用验证坐标或奖励拟合μ、σ。特征模块保留其他距离编码供独立特征分析使用，它们不构成不同的Meta价值模型。

## 5．唯一的Meta价值模型

三个模式各有一组独立参数：

\[
\widehat Q(s,C)=w_C^\top z(s),\qquad W\in\mathbb R^{3\times4}.
\]

每局只有一次顶层决策，执行完整模式后，以实际整局收益更新该行：

\[
\delta=R-w_C^\top z,\qquad
w_C\leftarrow w_C+\alpha\delta z.
\]

其他行不变；没有下一状态价值的bootstrap项。Meta是一次模式选择的线性上下文bandit式收益学习，不是途中重新选择option的多步Q-learning。

每局只学习实际执行模式的反馈，不使用任务类别标签、最优策略标签或未执行模式的反事实收益。`counts`仅记录各模式实际更新次数，不参与当前ε-greedy的价值更新。

`MetaController`提供三个方法：

```python
values = meta.get_values(features)
schema = meta.select_schema(features)
error = meta.update(schema, features, reward)
```

不需要也不存在独立的`fit()`步骤。核心类支持不同合法策略库和argmax、ε-greedy、softmax、UCB选择策略；它们共用同一个线性价值模型。分析2仅使用全部三模式和ε-greedy。

## 6．分析2的初始化与探索

每个block、每种任务结构均重置权重，三行初值相同：

\[
w_C=[30,0,0,0]^\top.
\]

故所有盘面的初始三模式预测均为30。每个阶段前6局安排两轮独立随机排列，使每个模式实际体验两次；其余trial使用ε=0.5的ε-greedy：以ε概率在三模式中均匀抽样，否则选择预测收益最大者，并列均分。

各block拥有独立随机流。相同block的四结构共用任务前缀与随机种子，训练结构的共同前缀权重应逐元素一致。学习率分别为0.01、0.03、0.05、0.1、0.2；每次实验内部固定。

## 7．固定SR执行器

在可走格图上构造邻居均匀随机游走转移矩阵T：

\[
T_{xy}=\begin{cases}1/\deg(x),&y\in\mathcal N(x),\\0,&\text{其他},\end{cases}
\qquad M=(I-\gamma T)^{-1},\quad\gamma=0.9.
\]

单目标奖励向量为r_g(g)=1，其余格为0。每个候选目标分别读出价值，不把所有候选的奖励相加：

\[
V_g=Mr_g,\qquad g^*\in\arg\max_{g\in G_C(p)}V_g(x).
\]

候选集合由当前模式及进度决定。目标选定后，动作值为

\[
Q_g(x,a)=r_g(x)-c_{nav}+\gamma V_g(x_a),
\]

动作在相邻格中取最大值，并列均匀选择；到达目标后由Agent执行交互。SR内部奖励不加入真实终局收益。当前实现没有H归一化或导航softmax。

`script/agent_execution.py`只压缩SR策略的唯一动作链；遇到随机分支仍实际采样，保留逐动作的随机数消耗与实际步数，不用期望收益替代反馈。

## 8．数据与训练结构

分析1先建立三类基础任务，再筛选最佳模式相对第二名SR期望收益严格领先20%的高优势任务。训练与验证按占位布局隔离。模式类别只用于构建任务来源，训练仍只接收实际收益。

分析2读取 `task_datasets/blocks/`，每个block准备P30、B60、F90，组成四种任务结构：30P→30B、30P→60B、30P→30B→30F、30P→60B→90F。每种结构20个独立block，每个学习率总计8,400次真实反馈。

固定验证集600题，Package、Batch、Free各200。高优势条件基于固定SR的精确期望收益，不读取学习参数。最优模式期望收益只用于筛选和后验评价，不作为训练反馈。

## 9．策略比例与误差条

每次更新后在固定验证集只读当前Q，关闭学习与探索。对第b个block、训练时刻t，令

\[
A_b(x,t)=\arg\max_C\widehat Q_b(x,C;t),\quad
p_{b,C}(x,t)=\frac{\mathbf1[C\in A_b(x,t)]}{|A_b(x,t)|},\quad
\pi_{b,C}(t)=\frac1{600}\sum_xp_{b,C}(x,t).
\]

π是整个验证集上的策略使用比例，不是正确率，也不是Q的softmax。每个block及跨block均值的三项之和都为1。

以20个block为独立重复单位，计算

\[
\bar\pi_C(t)=\frac1{20}\sum_b\pi_{b,C}(t),\qquad
CI_{95\%}=\bar\pi_C(t)\pm t_{0.975,19}\frac{s_C(t)}{\sqrt{20}}.
\]

曲线显示均值、95%区间阴影和阶段末误差条；另显示各block实际轨迹。区间是逐时刻区间，不是整条曲线的同时置信带，也不是按600题计算的标准误。CSV保存原值，图中限制到0—100%。

较大α可能更快响应新阶段，也可能降低早期任务上的表现；π升高不能单独证明能力提高。附带的最优模式命中率和期望收益损失用于后验解释。所有预设学习率均展示，不自动按验证表现选参。

## 10．入口与结果

- 任务与特征：[分析1](../notebooks/1_task_classification.ipynb)。
- Agent学习：[分析2](../notebooks/2_agent_sequential_learning.ipynb)。
- 单学习率：`script/train_block_learning.py`。
- 学习率对照：`script/compare_block_learning_rates.py`。
- 图表：`script/plot_block_learning.py`。

数据位于 `data/maps/rooms_center_001/task_datasets/`：0.01基线在`block_learning/`，其余α在`block_learning_rates/alpha_*/`。各目录保存实际反馈`samples.csv`、逐trial验证`history.csv`、汇总`summary.csv`、权重`weights.npz`、输入`inputs.npz`和完整线性模型`models.joblib`。来源指纹记录于`settings.json`，参数或代码变化时会重新运行。

图保存在 `figures/block_learning/`，并直接嵌入Notebook。分析1的SVM、MLP等属于监督特征诊断，不属于Agent模型；这些独立分类分析保留。

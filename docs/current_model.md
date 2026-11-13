> 本文保留历史模型设定。当前两种Meta（线性加bias／共享直接Q）与多目标SR执行器见 [Agent说明](agent_comparison.md)。历史实现已隔离至 `cognitivemap.legacy_agent`。

# 当前模型：模式价值学习、目标选择与SR导航

当前对照接口见[Direct-Q full、Linear full 与共同 Unigram 基线](agent_comparison.md)：线性输入含 bias，Object 使用整个目标集的SR首达评分。以下章节只描述历史分析2—4，其结果不适用于新模型。

当前主流程为：分析1构建任务与验证特征；[分析2](../notebooks/2_agent_sequential_learning.ipynb)执行三维线性Agent的独立block学习；[分析3](../notebooks/3_agent_rbf_learning.ipynb)使用九维固定RBF；[分析4](../notebooks/4_agent_neural_learning.ipynb)使用九维小型神经网络。分析3、4各自保留九维线性对照。所有Agent仅根据实际执行模式的收益逐trial更新，不使用批量拟合或反事实反馈。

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

## 5．分析2的线性Meta价值模型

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

不需要也不存在独立的`fit()`步骤。核心类支持不同合法策略库和argmax、ε-greedy、softmax、UCB选择策略；它们共用同一个线性参数更新规则。分析2仅使用全部三模式和ε-greedy。分析3的可选固定RBF映射见第11节。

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

## 11．分析3：九维固定RBF在线学习

分析3使用三组匹配AB关系、三组AA关系、三组BB关系，共九项实际格子接近度，顺序见`RELATION_PAIRS`。与分析2相同，只从master按task_id去重后的3,086个训练盘面拟合固定均值和标准差；不使用验证坐标、标签或收益。

令x为标准化后的九维向量，固定高斯映射为

\[
\phi_k(x)=\exp\left(-\frac{\|x-\mu_k\|^2}{2\sigma^2}\right),\qquad
\psi(x)=[1,x_1,\ldots,x_9,\phi_1(x),\ldots,\phi_8(x)]^\top.
\]

8个中心通过去重训练特征上的KMeans确定（n_init=10、random_state=0）。宽度取每个中心到其他最近中心距离的中位数，当前σ=2.588912393066399。映射在所有block、模式、结构和学习率之间固定共用，训练反馈不更新μ或σ。

九维线性对照使用偏置加九项输入，共30个可学习参数；固定RBF使用18项，共54个。两者都执行

\[
Q_C(x)=w_C^\top\psi(x),\qquad
w_C\leftarrow w_C+\alpha(R-Q_C(x))\psi(x).
\]

线性对照的ψ仅含前10项。构造Meta时传入`rbf_centers`和`rbf_width`即可启用；`get_values`与`update`接收包含偏置的原始标准化特征并自动追加激活，调用方不重复展开。中心不含偏置列。`rbf_centers=None`时沿用标准线性路径。

分析3读取与分析2相同的四结构、20个block、600题固定验证集和五种学习率；ε=0.5、初始Q=30、每阶段前6局均衡体验、SR执行及成本不变。每次只用实际所选模式的真实整局收益更新一次，共84,000次反馈；不输入反事实奖励。主图沿用分析2的五种学习率策略曲线、同结构学习率对照和α=0.01逐block轨迹；线性模型对照作为补充，不根据验证表现选择最优配置。

结果中每个trial记录三策略比例、最优模式命中率及期望收益损失，按20个block计算95% t区间。终点另外按相同block计算配对差值及区间；不将两个边际区间相减，也不进行事后最优checkpoint筛选。配对区间未作多重比较校正，属于探索性结果。

本次α=0.01下的终点：

| 训练结构 | 九维线性命中 | 固定RBF命中 | 九维线性收益损失 | 固定RBF收益损失 |
|---|---:|---:|---:|---:|
| 30P→30B | 61.95% | 58.65% | 4.938 | 5.169 |
| 30P→60B | 63.25% | 48.22% | 4.479 | 6.116 |
| 30P→30B→30F | 64.13% | 57.31% | 4.384 | 5.068 |
| 30P→60B→90F | 56.83% | 53.81% | 5.010 | 5.331 |

该固定映射未改善当前混合验证集上的终点表现，不能据此认为所有非线性表征都无效。固定RBF增加了非负激活，平均输入平方范数由10.000变为11.533，独立抽取两训练盘面的平均特征内积由1.000变为2.345。由

\[
\Delta Q_C(x')=\alpha\delta\,\psi(x')^\top\psi(x)
\]

可见追加RBF也改变了更新尺度和跨盘面耦合，可能强化最近阶段的整体选择倾向；本实验未把它确认为性能下降的唯一原因。

训练入口为`script/train_rbf_blocks.py`，图由`script/plot_rbf_blocks.py`生成，展示见[分析3](../notebooks/3_agent_rbf_learning.ipynb)。输出在`task_datasets/rbf_block_learning/`，图在`figures/rbf_block_learning/`。`common_inputs.npz`保存标准化、训练／验证ID与固定映射；各模型及学习率子目录保存完整反馈、权重、模型、验证统计和来源指纹。`paired_final.csv`保存终点配对差值。分析2的原三维线性数据保留。

## 12．分析4：可学习小网络

输入x为分析3相同的标准化九维接近度。三个模式各有独立网络，不共享参数：

\[
h_C=\tanh(W_Cx+b_C),\qquad
\widehat Q_C(x)=v_C^\top h_C+a_C.
\]

其中W为4×9，b、v各4维，a为标量，每模式45个参数，共135个。初始W在±√(6/13)内均匀抽样，b=v=0，a=30。初始化使用独立随机流，不消耗动作与模式选择的随机数。

执行模式C后取得实际整局收益R，最小化本次平方误差的一半。先用全部旧参数计算

\[
\delta=R-\widehat Q_C(x),\qquad
d_C=v_C\odot(1-h_C^2),
\]

再同时更新

\[
W_C\leftarrow W_C+\alpha\delta\,d_Cx^\top,\qquad
b_C\leftarrow b_C+\alpha\delta\,d_C,
\]
\[
v_C\leftarrow v_C+\alpha\delta\,h_C,\qquad
a_C\leftarrow a_C+\alpha\delta.
\]

其他模式参数保持不变。由于初始v=0，该模式首次反馈的隐藏层梯度为0；输出权重变化后，后续反馈可以更新隐藏层。这里是普通SGD，没有固定基函数、经验回放、Adam、梯度裁剪或奖励变换，也没有多步bootstrap项。

`NeuralMetaController`沿用`get_values`、`select_schema`、`update`接口。外部输入仍包含原偏置列，网络只读取后九项；所有层参数按模式保存在`weights`中，便于保存完整逐trial轨迹。

训练入口为`script/train_neural_blocks.py`。四结构、20个独立block、五种学习率、阶段均衡体验、ε=0.5、实际SR执行、收益与600题验证集均与分析2一致；共84,000次真实反馈。分析4的九维线性对照与分析3的九维线性对照在相同种子下完全一致。相同α不代表不同模型的梯度尺度或更新幅度相同。

主图沿用第9节π定义和block置信区间：五种学习率各一张2×2图、四张同结构学习率对照、四张α=0.01逐block图，以及阶段末比例表。补充图展示线性对照的命中率与收益损失、五种学习率终点比较、隐藏层参数相对初始化的均方根位移。后者只检验隐藏层是否变化，不代表学到了有效表征。

本次α=0.01的小网络最终命中率依四结构顺序为57.75%、49.90%、54.48%、50.08%；期望收益损失为5.376、5.914、5.521、5.796。该设定未优于九维线性对照，不能把采用非线性模型本身视为性能改善。

结果保存到`task_datasets/neural_block_learning/`，图在`figures/neural_block_learning/`，展示见[分析4](../notebooks/4_agent_neural_learning.ipynb)。共同输入、完整模型、逐trial反馈、参数轨迹、验证统计及终点配对差值均保存；所有预设学习率都展示，不依据验证表现挑选模型。

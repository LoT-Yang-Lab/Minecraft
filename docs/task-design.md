# Task design：客观优势筛选与连续 block 学习

本文规定首轮任务筛选的布局、成本、学习序列、评估指标和图表。采用固定 Object/SR，比较两种 full agent 的 policy，并用逐 trial 行为和窗口内的 pattern 分布比较 full-agent 与 Free-only agent。目前已提供八类条件的客观成本优势探索分析，见下文当前实现说明；本规范中的连续学习与行为对照尚无新模拟结果。

科学范围见 [SCOPE](../SCOPE.md)，术语见 [GLOSSARY](../GLOSSARY.md)，参数与接口的落实记录见 [PROGRESS](../PROGRESS.md)。设计依据为 [原讨论](chatgpt-conversation://6adc4fd1-a54c-83ec-a3cc-38efe1c5f742) 及本轮确认；[讨论原文](../archive/task-design/source-conversation.json) 可供追溯。模型规范参见 [normative-agent note](normative-agent.md)，但该文允许事件 Q 学习，本筛选固定事件控制，两种条件需区分。学习动力学的解释与模型恢复见 [system-identification note](system-identification.md)。

## 1. 本轮要回答什么

先用客观成本优势筛选布局，再检验这些布局是否使 agent 学到相应 policy、产生可观察的行为，并使 full-agent 与 Free-only agent 的行为分布可区分。输出包括：

| 输出 | 比较对象 | 回答的问题 |
|---|---|---|
| 客观优势覆盖率 $\rho_b(C;\epsilon)$ | Package-like、Batch-like、Mixed | 哪些条件稳定提供某种行为组织的成本优势？ |
| **Tabular Q learning Agent policy** | full agent 的 Package、Batch、Free 开局概率 | 独立存储各特征 tuple 的价值后，agent 学到怎样的程序 policy？ |
| **Linear approximate Q learning agent policy** | 相同的三个开局选项 | 共享三维线性权重时，policy 怎样随经验变化？ |
| 逐 trial 实际行为 $b_n=\operatorname{pat}(D_n)$ | 两种 full agent 与共同 Free-only 基线 | 在同一布局序列的每个 trial，实际出现哪类 pattern？ |
| 滑动窗口行为分布 $\widehat p^{\kappa,r}(b;W)$ | 相同的三组 agent | 行为是否符合 policy 经执行产生的预测，full 与 Free 是否具有稳定的可观察差异？ |

两类 agent policy 均指开局的程序选择分布，内部执行按第 3 节固定。Policy 是模拟中可直接读取的内部量；$b_n$ 与 $\widehat p(b;W)$ 仅由外部行为记录计算，是后续系统识别可使用的数据摘要。实际行为统计是主输出，不再仅作为辅助检查。

本轮先比较 tabular full、linear full 和 Free-only 三组，不替代空间—物品／事件的主比较或四库恢复。任务检验的重点是：客观优势能否转化为适当执行，以及有无复合程序选择是否产生可重复的行为差异。

## 2. 完整任务、三维特征与八类条件

### 2.1 完整实例与实际移动成本

一个完整实例 $\eta$ 包含地图和物理规则、起点、三件物品的取货位置 $a_j$ 与匹配目标 $b_j$、初始背包与进度，以及成本设置。物理状态 $s_t$ 保留当前位置、物品身份、配对、背包和进度 $\mathbf v_t$；三项均值不能替代这些信息。

沿用九房间、每间 $3\times3$ 格的任务结构。房间连接包括 $L_1$–$L_3$、$L_4$–$L_6$、$L_7$–$L_9$ 各自的三角形，以及 $L_2$–$L_4$、$L_5$–$L_7$、$L_8$–$L_1$，共十二条连接、二十四个配对门口端点。精确门格、走廊长度、交互位置与移动规则须在物理成本计算前冻结。

首轮讨论限定为 fresh trial：三件物品均未取、背包为空、每件取送一次，全部送到各自目标后结束。三类完整序列的比较以容量足以同时携带三件、六个取货／目标房间互异的候选设置为基础。部分进度起始的 probe 不直接使用下面的六事件分类。

用户已确认首轮成本为

$$
J(D;\eta)=L(D),
$$

其中 $D$ 是省略 trial 索引后的单局完整外部记录，对应 normative-agent note 的 $D_n$；$L$ 是实际原始移动步数。合法取送本身不另加成本，不要求在完成后返回起点。Meta 对合法完成 trial 使用 $R=-L$、$\gamma=1$，不另加完成奖励。失败／超时的终止和惩罚尚需定义，不能让提前失败因移动少而优于完成。

负重成本 $J=L+cW$ 留作后续扩展；$W$ 为各移动步开始时负重数之和，$c$ 是负重费率。扩展时须重算成本优势、重新训练；纯步数条件下的排名不自动保留。房间跳数只用于下述关系特征，不等于实际移动步数。

### 2.2 距离坐标与 Meta 输入

以房间图的最短跳数 $d_{\mathrm{room}}$ 定义三个初始距离：

$$
\begin{aligned}
\mathbf f_0(\eta)&=(\bar d_{\mathrm{PP}},\bar d_{\mathrm{DD}},\bar d_{\mathrm{PD}})^\top,\\
\bar d_{\mathrm{PP}}&=\frac13\sum_{i<j}d_{\mathrm{room}}(a_i,a_j),\\
\bar d_{\mathrm{DD}}&=\frac13\sum_{i<j}d_{\mathrm{room}}(b_i,b_j),\\
\bar d_{\mathrm{PD}}&=\frac13\sum_{j=1}^{3}d_{\mathrm{room}}(a_j,b_j).
\end{aligned}
$$

第三项只平均三个匹配取送对，不平均全部九种货物—目标组合。这些坐标描述初始指派布局，在一个 trial 内不重算。

首轮两种 Meta 读取相同的三个实际距离值，而非八类条件的标签。以 $\mathbf f$ 表示进入价值函数的三维编码；直接使用时 $\mathbf f=\mathbf f_0$，若作尺度处理则必须事先固定、保留三维信息，并在全部 block 与评估中保持一致。不能在每个 block 重新归一化。是否缩放及具体尺度属于运行前须固定的参数设置。

### 2.3 八类条件是抽样分组

每个距离坐标分别划分近／远，共得到八种组合 $C$。近／远阈值、等于阈值时的归属和抽样权重须事先声明。

当前仓库的八类数据生成采用以下固定规则，对三项平均房间距离分别应用：

- **近**：$\bar d\leq5/3$，可取 $1,4/3,5/3$。
- **远**：$\bar d\geq7/3$，可取 $7/3,8/3,3$。
- 任一项 $\bar d=2$ 的具体布局不进入八类数据集；阈值相等时计入对应近／远组。

CSV列名为 `d_PP`、`d_DD`、`d_PD`，直接保存第2.2节的三项初始平均距离，不转换为接近度、不归一化。文件名按三项顺序使用 `near`／`far`。先保留各条件的全部具体布局，未做等量抽样；各条件内具体布局等权。每个占位布局枚举六种取送配对，保留身份与配对信息。

**当前实现范围**：这批数据继续使用十房间版本（中心L10固定player），不是第2.1节所述的九房间版本。计数和条件成员以生成结果中的房间图为准。当前客观优势探索分析在每个条件内等概率、有放回抽取3,000个房间级具体布局；每次独立均匀抽取六个目标在各自3×3房间中的格子，player固定L10中心，初始空背包、进度000、容量3。不同配对视为不同具体布局；重复抽到布局时仍重抽格子位置，不去重、不按成本结果筛除。这给出了当前分析使用的 $p_C$，不代表已经迁移到九房间物理方案。

以八类近／远条件定义抽样集合：

$$
\mathcal T_C=\{\eta:\mathbf f_0(\eta)\in C\},
\qquad \eta\sim p_C,
\qquad \operatorname{supp}(p_C)\subseteq\mathcal T_C.
$$

$p_C$ 还必须规定起点、房间内位置、物品身份与配对等完整实例的抽样，不能由三个均值反推。两种 learner 接收同样的实例序列。下面仅给出任务生成的搜索方向，不把条件名称当作已验证的赢家。

| 货物间 | 目标间 | 匹配取送间 | 优先搜索与核查 |
|---|---|---|---|
| 近 | 近 | 近 | 不预设赢家；检查具体顺序及优势大小。 |
| 近 | 近 | 远 | 优先寻找 Batch-like 优势，检验集中收集是否减少往返。 |
| 近 | 远 | 近 | 先核查几何可行性。 |
| 近 | 远 | 远 | 搜索 Batch-like 及途经目标形成的 Mixed 优势。 |
| 远 | 近 | 近 | 先核查几何可行性。 |
| 远 | 近 | 远 | 搜索 Batch-like 及途中卸货形成的 Mixed 优势。 |
| 远 | 远 | 近 | 优先寻找 Package-like 优势，检验分离的局部取送对。 |
| 远 | 远 | 远 | 搜索 Mixed，同时保留其他两类可能获胜的布局。 |

三角不等式给出必要约束

$$
\left|\bar d_{\mathrm{PP}}-\bar d_{\mathrm{DD}}\right|
\leq 2\bar d_{\mathrm{PD}}.
$$

例如，目标“远”的下界若大于货物“近”的上界加两倍配对“近”的上界，则“近—远—近”不可行。该约束不是可行性的充分条件；有限房间图和位置互异规则还会进一步限制支持集。只有经过证明或穷举排除的条件才标为不可行，抽样未找到不能直接作此判断。

## 3. 行为分类与共同执行条件

### 3.1 三类外部序列

从单局记录 $D$ 提取带身份事件串。$P_j$ 为取走物品 $j$，$D_j$ 为送到其匹配目标；每个 $P_j$ 必须先于对应的 $D_j$。以下 P／D 分类只用于汇总，原始记录保留身份、配对、位置和时间。

| 类别 $b=\operatorname{pat}(D)$ | P／D 形式 | 合法带身份序列数 |
|---|---|---:|
| Package-like（Pkg） | `PDPDPD` | 6 |
| Batch-like（Bat） | `PPPDDD` | 36 |
| Mixed（Mix） | `PPDPDD`、`PPDDPD`、`PDPPDD` | 48 |

完整 fresh trial 共 $6!/2^3=90$ 条合法事件顺序。Mixed 只含合法交错型序列，失败、未完成和非法取送另报；这些数量不表示 Meta 动作数或实际发生概率。

### 3.2 三个开局分支

full agent 在开局从 $\mathcal G=\{g_F,g_P,g_B\}$ 中选一次，随后按选定组织完成整局。

| 分支 | 事件组织约束 | 成功终止条件 |
|---|---|---|
| Free，$g_F$ | 每完成一个事件，从当前合法事件中选择下一事件。 | 三件物品全部送达。 |
| Package，$g_P$ | 取走一件后先送到其匹配目标，再处理下一件。 | 三件物品逐件取送完毕。 |
| Batch，$g_B$ | 先取齐三件，再完成所有配送。 | 三件物品全部送达。 |

具体物品顺序由共同控制器在允许集合中选择；不增加中途 Meta 重选或任意 Batch 子集。事件目标一经选定，在导航期间保持身份、交互类型与目标位置，直到交互完成或 trial 终止。执行保留完整物理状态与程序承诺。

### 3.3 固定的共同控制器

两种 learner 共用固定 Object/SR。事件 Q 由 SR·r 读出，在当前合法且符合程序约束的事件集合上，用固定逆温度 $\beta_{\mathrm{evt}}$ 做 softmax；具体 SR 到事件 Q 及导航接口在实施前冻结。$\beta_{\mathrm{evt}}$ 是问答中的事件层 $\beta_O$，此处改名以区别于 normative note 的导航层温度；Meta 温度记为 $\beta_M$。

训练只更新 Meta，不更新事件控制器或 Object/SR。Free 可以生成全部三类外部 pattern，因此 Mixed 与 Free 的列名和统计量始终分开；Package-like／Batch-like 也不直接标识内部调用。

### 3.4 Full-agent 与 Free-only 基线

Full-agent 在开局选择 Free／Package／Batch；Free-only agent 每局都使用同一个固定 Free 事件控制器。两者共享完整物理信息、SR、事件 softmax、导航、成本和起始状态；区别是能否选择并承诺 Package／Batch。Free-only 也可生成全部三类 pattern。

这一定义沿用已确认的固定事件控制条件，不采用 normative-agent note 中可学习六事件 Q 的基础 agent。因此只需一个共同 Free-only 基线，无需再制造 tabular-Free 与 linear-Free 两种相同模型。它不学习程序偏好；其窗口行为仍可能因布局分布变化而改变。

每次重复为三组提供同一完整布局序列和预算，各自独立执行，按对应 trial 和窗口配对比较。

## 4. 先计算客观优势，再形成三个训练分布

### 4.1 最小成本、优势差与覆盖率

对完整实例 $\eta$，限制外部行为属于类别 $b$，求其物理最小移动成本：

$$
J_b^*(\eta)=
\min_{\substack{D\text{ 为合法完整轨迹}\\\operatorname{pat}(D)=b}}L(D),
\qquad b\in\{\mathrm{Pkg},\mathrm{Bat},\mathrm{Mix}\}.
$$

此处在所有合法物理轨迹中优化，不把固定 SR 执行器当成全局最短路求解器。计算必须保留位置、进度、身份配对和所需的类别约束状态；只把房间边数相加不足以得到实际移动成本。枚举事件顺序时，段间优化还须保留相关进出位置，不能丢掉门口和交互位置依赖。

定义

$$
\Delta_b(\eta)=\min_{b'\neq b}J_{b'}^*(\eta)-J_b^*(\eta),
\qquad
\rho_b(C;\epsilon)=\Pr_{\eta\sim p_C}[\Delta_b(\eta)\geq\epsilon],
\quad\epsilon>0.
$$

$\Delta_b>0$ 表示该类别严格更省；$\epsilon$ 是以移动步为单位的最低优势要求。$\rho_b$ 描述基准分布 $p_C$ 提供优势的覆盖率，不包含学习率、训练预算或 agent 的选择，因此不称为可学性本身。

当前探索入口为[分析5](../notebooks/5_task_advantage_coverage.ipynb)。主图暂用 $\epsilon=2$ 步，并对同一批任务报告 $\epsilon\in\{1,2,3,5,10\}$ 的敏感性；该展示值不视为已经确定的最终筛选门槛。保留每题全部三类最优成本与优势差，不按覆盖率最大化自动选阈值。各条件覆盖率分母为全部3,000题，报告95% Wilson区间，表示在声明的固定布局池与独立抽样规则下的Monte Carlo不确定性。

对同一批 $m_C$ 个独立抽样实例，估计

$$
\widehat\rho_b(C;\epsilon)
=\frac1{m_C}\sum_{i=1}^{m_C}
\mathbf1\{\Delta_b(\eta_i)\geq\epsilon\}.
$$

若采用非独立或加权抽样，应使用与声明分布一致的估计和不确定性计算，不能沿用简单的独立样本误差。正优势门槛下，每个布局至多有一个类别达标，故

$$
\sum_b\rho_b(C;\epsilon)\leq1,
\qquad
\rho_{\mathrm{none}}(C;\epsilon)=1-\sum_b\rho_b(C;\epsilon).
$$

余量表示平局或优势不足，不重新归一化。每类同时保存布局数、优势差分布和不确定性。几何上不可行、尚未估计、求解未完成与已估计为零须分开标记；未求得精确最优值的实例不能悄悄记为零优势。若某 pattern 没有合法轨迹，应先说明支持集为何变化，不能用未定义的无穷差继续套用本轮三类比较。

### 4.2 从八类条件筛出三种“有利”任务

分别保留满足 $\Delta_{\mathrm{Pkg}}\geq\epsilon$、$\Delta_{\mathrm{Bat}}\geq\epsilon$、$\Delta_{\mathrm{Mix}}\geq\epsilon$ 的布局，按预先声明的权重构成三个分布 $p_{\mathrm{Pkg}}^+$、$p_{\mathrm{Bat}}^+$、$p_{\mathrm{Mix}}^+$。每个分布可来自多个近／远条件，也可只包含某个条件中通过筛选的子集。

当前任务池固定采用 $\epsilon=2$ 步：Batch-like从近近远条件筛选，Package-like从远远近条件筛选，Mixed从远远远条件筛选。各自在全部达标任务中等概率、无放回抽取1,200题，不按优势大小排序；抽样种子为0，保留源任务ID和完整坐标。三个任务池共3,600题，保存于`data/maps/rooms_center_001/advantage_task_datasets/`，由`script/build_advantage_datasets.py`或分析5末节构建。尚未划分训练／验证／测试。

原讨论中的 $C_{\text{Package 有利}}$、$C_{\text{Batch 有利}}$、$C_{\text{Mixed 有利}}$ 指这些筛后任务分布，不是给八个条件直接重命名。计算覆盖率仍使用筛选前的 $p_C$；在已经只含达标实例的训练分布上重算覆盖率，不能说明原条件普遍有利。

三个均值相同的布局仍可能因起点、具体配对或房间内位置而具有不同优势。应在同一特征 tuple 内检查优势标签和程序回报的异质性，尤其检查各 block 是否把相同 tuple 配成相反的回报关系。两种 Meta 都只读取这三个距离；这种混叠会影响二者，不能全部归因于线性近似。

## 5. 学习对照与控制条件

两种 learner 只改变 Meta 的价值表示，读取相同的实际三维特征 $\mathbf f$。

| Learner | 价值表示 |
|---|---|
| Tabular | $Q^{\mathrm{tab}}(\mathbf f,g)$：每个可实现特征 tuple 与程序分别存值。 |
| Linear | $Q^{\mathrm{lin}}(\mathbf f,g)=\mathbf w_g^\top\mathbf f$：每个程序用同一个三维权重向量跨布局计算价值。 |

Tabular 不按八类标签合并，也不额外按完整布局索引。两者共用程序、固定执行器、奖励、Meta softmax 规则和训练布局序列，各自行动并取得实际回报。

每个 trial 开始时按当前 Q 选择分支，结束后以 $R=-L$ 为目标更新所选程序。Tabular 使用终止回报的表格更新，linear 使用对应的半梯度更新；其他条目／程序权重保持不变，不接入下一 trial 的价值。线性整局更新式见 [模型说明](normative-agent.md) 第 6.2 节，其事件层学习不用于本筛选。

初始化使两种模型的初始 Q 可比；tabular 未访问条目使用预先声明的初值。特征尺度、学习率和两层逆温度在运行前共同校准并固定，不用最终评估结果逐条件调参。共享同一个学习率数值不自动保证两种更新的幅度可比。

## 6. 完整 block 序列与固定评估

### 6.1 一次初始化，连续三个 block

$$
\xi:
\underbrace{p_{\mathrm{Pkg}}^+}_{N_P\text{ trials}}
\longrightarrow
\underbrace{p_{\mathrm{Bat}}^+}_{N_B\text{ trials}}
\longrightarrow
\underbrace{p_{\mathrm{Mix}}^+}_{N_M\text{ trials}}.
$$

每个 block 抽取变化的完整布局，不重复训练一张固定地图。整个序列只初始化一次：tabular 保留整张表，linear 保留同一组权重，固定 Object/SR 始终不更新。每个 trial 重置任务位置、物品和进度，切换 block 不清空价值。Block 名称和“哪类有利”的标签仅供实验者使用，不作为 Meta 输入或额外奖励。

两种 full learner 与 Free-only 在每次独立重复中接收相同的完整布局序列，分别行动；Free-only 的控制器始终固定。$N_P,N_B,N_M$ 是预先规定的交互预算，累计计数 $n$ 不在 block 边界归零；还应记录实际执行步数与持续时间，因为相同 trial 数不保证相同原始经验长度。

这里的“测试数据集”是一段检验学习机制的连续交互，agent 在其中继续更新。用于选布局／校准参数的数据与最终评估布局分开；固定评估不进入训练反馈。评估布局未见过与特征 tuple 未见过是不同层次，应同时记录，以解释 tabular 的未访问条目与 linear 的泛化。

### 6.2 每个检查点评估所有可行条件

为每个可行条件固定评估集 $\mathcal E_C=\{\eta_{C,i}\}_{i=1}^{m_C^{\mathrm{eval}}}$，从声明的 $p_C^{\mathrm{eval}}$ 抽取。至少保存四个检查点：

$$
\mathcal N=\{0,N_P,N_P+N_B,N_P+N_B+N_M\}.
$$

两种 full agent 在每个检查点复制／读取当前学习状态，面对同一套布局计算全部条件的 policy，不执行、不反馈、不更新主训练。$Q_n^{a,r}$ 为算法 $a\in\{\mathrm{tab},\mathrm{lin}\}$ 在第 $r$ 次独立重复中完成 $n$ 个 trial 后的价值。条件 $C$ 在检查点 $n$ 的热图量为

$$
\bar\pi_g^a(C;n\mid\xi)
=\mathbb E_{r,\,\eta\sim p_C^{\mathrm{eval}}}
\left[
\frac{\exp[\beta_M Q_n^{a,r}(\mathbf f(\eta),g\mid\xi)]}
{\sum_{h\in\mathcal G}\exp[\beta_M Q_n^{a,r}(\mathbf f(\eta),h\mid\xi)]}
\right].
$$

$r$ 索引独立训练重复。实际用 $K$ 次重复与每类 $m_C^{\mathrm{eval}}$ 张固定布局上的概率均值估计：先逐布局／重复做 softmax，再平均，不能先平均 Q。每行三项之和为 1。保留各训练重复的结果，并分别报告布局差异与训练重复差异。

固定评估同时保持布局输入与三个分支的合法性，使检查点差异反映学习状态的变化。每次评估所有条件，可同时观察当前条件的适应、旧条件的保留，以及尚未训练条件的变化；不要求每次切换都出现重新学习。

三个 block 各出现一次，能观察首次学习、切换和旧条件上的保留；它不直接检验“返回旧条件后的再学习／复用”。若要作该结论，需要增加返回 block 并另行规定顺序与预算。

## 7. Policy、实际 pattern 与 full–Free 比较

### 7.1 逐 trial 对齐 policy 与行为

对每次重复 $r$，保存 trial $n$ 开局的 policy $\pi_{g,n}^{a,r}$，其中 $a\in\{\mathrm{tab},\mathrm{lin}\}$。它使用完成前 $n-1$ 个 trial 后的 Q；同一 trial 结束后，直接从外部记录计算

$$
b_n^{\kappa,r}=\operatorname{pat}(D_n^{\kappa,r}).
$$

$\kappa$ 表示 tabular full、linear full 或 Free-only。合法完成的 trial 取 Pkg／Bat／Mix 标签；失败或未完成另作标记。以累计 trial 为横轴，在 policy 曲线下方画实际 pattern 色条，并标出 block 边界。每行对应一个 agent 的一次重复；保留逐 trial 结果，不仅展示平滑均值。

训练轨迹使用当时开局 policy，不能用 trial 更新后的 Q 或第 6.2 节固定布局集的平均 policy 替代。单个 trial 是一次随机执行，不要求其 pattern 与最大 policy 项一一对应。

### 7.2 滑动窗口中的行为分布

主图采用宽度为 $h$ 个 trial 的尾随窗口，在 block 边界截断。若当前 block 从 $n_{\mathrm{start}}$ 开始，则

$$
W_n=\{\max(n_{\mathrm{start}},n-h+1),\ldots,n\}.
$$

三组使用相同窗口位置。令 $\mathcal I^{\kappa,r}(W_n)$ 为该窗口内合法完成 trial 的索引集，定义

$$
\widehat p^{\kappa,r}(b;W_n)
=\frac{\sum_{i\in\mathcal I^{\kappa,r}(W_n)}
\mathbf1\{b_i^{\kappa,r}=b\}}
{|\mathcal I^{\kappa,r}(W_n)|},
\qquad b\in\{\mathrm{Pkg},\mathrm{Bat},\mathrm{Mix}\}.
$$

这里 $p(b)$ 明确以合法完成 trial 为条件；每窗同时报告有效样本量与失败／未完成比例。没有完成 trial 的窗口标为未估计，不能填零。Block 起始处不足 $h$ 时按实际窗口长度统计并标明；$h$、窗口步长和最小报告样本量在分析前固定。跨重复先各自计算曲线，再汇总均值与不确定性；重叠窗口不当作独立样本。

Policy 的选项是程序，行为类别是 pattern；尤其不能直接拿 $\pi_F$ 对比 $p(\mathrm{Mix})$。一致性检查使用保存的开局 policy 与同一固定执行器，在相同布局上做独立重复 rollout，得到其预测的 pattern 分布，再按相同窗口与完成分母汇总，与实际 $\widehat p(b;W_n)$ 叠加比较。存在不同完成率时，先汇总预测的各类完成量再归一化；不能简单平均逐 trial 的成功条件概率。Rollout 使用训练状态副本和独立随机数流，不更新或扰动主训练。

这一检查比较“policy 经共同执行器产生的行为预测”与实际行为，而非要求两种不同类别的概率逐列相等。原始行为记录保留完整事件次序、身份、配对和位置，窗口 $p(b)$ 不是全部可观察信息。

### 7.3 用 full–Free 的行为差异检验筛选任务

分别比较 tabular full 与 Free-only、linear full 与 Free-only 的窗口 $\widehat p(b)$，按相同布局序列与窗口计算配对差值，并在独立重复、未参与选参或筛选规则调整的新布局上检验其稳定性。任一组窗口未估计时不计算该配对差；汇总时注明有效重复数。失败率和执行成本同时报告，避免只在成功子集中出现差异。

客观优势覆盖率完成第一层筛选；行为比较是第二层检验。若希望仅凭本统计量区分 full 与 Free，则筛出的任务必须在预先规定的窗口、样本量和参数范围内，使其 $p(b)$ 差异稳定且足够大。单次随机轨迹的分离、内部 policy 不同，或高覆盖率本身都不足以通过这一检验。

有稳定差异支持所选任务在当前候选与观测下具有诊断性；是否通过学习利用了优势，还要结合 policy 的变化和执行成本判断。若要检验覆盖率筛法相对其他筛法带来的增益，应另与匹配预算的未筛选或低优势布局对照。没有 $p(b)$ 差异时，应检查复合程序是否实际使用，以及三类汇总是否遗漏了完整序列中的差异；不能把这一结果直接当作物理成本计算错误或两个候选在所有行为上等价。正式恢复分析见 [system-identification note](system-identification.md)。

### 7.4 图表安排与记录

| 图组 | 内容 | 对齐与标注 |
|---|---|---|
| A：客观优势 | $8\times3$ 热图，列为 Package-like／Batch-like／Mixed。 | 保留无明确优势比例、样本数和未估计状态。 |
| B：Tabular Q learning Agent policy | 三个程序的逐 trial 开局概率；保留四个检查点的固定评估热图。 | 时间轨迹与实际训练布局对应；固定评估结果单独标注。 |
| C：Linear approximate Q learning agent policy | 与 B 相同的 policy 图与检查点热图。 | 与 B 使用相同布局序列、预算和评估集。 |
| D：逐 trial 实际 pattern | Tabular full、linear full、Free-only 的 Pkg／Bat／Mix 色条；失败另色。 | 按重复分行，共用 trial 轴与 block 边界。 |
| E：窗口 $p(b)$ 与 full–Free 比较 | 三类 pattern 各一个 panel，叠加三组 agent 的窗口曲线及跨重复区间；另展示两种 full 相对 Free 的配对差值。 | Policy–行为一致性图叠加执行预测；使用相同窗口和分母规则。 |

A–C 的条件热图沿用八行：近近近、近近远、近远近、近远远、远近近、远近远、远远近、远远远。Policy 列为 Package／Batch／Free；行为列为 Package-like／Batch-like／Mixed。两种配色图例分开，概率轴采用 0–1，full–Free 差值轴保留正负；原始色条与窗口曲线始终共用 trial 轴。尚无模拟数据时仅保留作图规范，不填预想数值。

三组逐 trial 保存布局与条件、完整外部记录、$b_n$、回报、移动成本与终止状态；full agent 另存开局 Q／policy 和实际调用，Free-only 始终使用固定 Free。内部日志与外部记录分开，系统识别的行为摘要不使用调用真值标注 pattern。成本报告实际移动步数及合法完成 trial 的额外成本 $L(D_n)-\min_b J_b^*(\eta_n)$，用于检查行为是否利用了任务优势。

## 8. 实施配置与计算顺序

运行前固定以下配置，具体未决项统一见 [PROGRESS](../PROGRESS.md)。

| 配置 | 必须声明的内容 |
|---|---|
| 物理与执行 | 精确门格／走廊／交互与容量规则，固定 SR 事件评分及导航接口，失败／超时规则。 |
| 布局筛选 | 近／远阈值及边界归属，$p_C$，正优势门槛 $\epsilon$，三个筛后分布的抽样权重。 |
| 学习 | $N_P,N_B,N_M$、独立重复数 $K$、初始化、特征尺度、学习率、$\beta_M,\beta_{\mathrm{evt}}$。 |
| 评估 | 固定布局集、检查点、policy 预测 rollout 数量；窗口宽度 $h$、步长、边界与有效样本规则；配对重复数、差异判据及不确定性汇总方式。 |

1. 按固定物理规则和 $p_C$ 生成完整布局，核查八类条件的可行性。
2. 求各布局的三类 $J_b^*$，计算 $\Delta_b$ 与筛选前的覆盖率，保存最优性状态与优势分布。
3. 构成三个有利分布；分开选择／校准数据、训练序列和固定评估集，检查同 tuple 的回报混叠。
4. 每次独立重复只初始化一次，让两种 full agent 与共同 Free-only 经历相同 block 序列，保存开局 policy 和实际行为。
5. 读取固定检查点 policy，绘制逐 trial pattern 与窗口 $p(b)$；用独立 rollout 检查 policy–行为预测的一致性。
6. 比较两种 full 与 Free 的配对行为差异、完成率和成本，在新布局与独立重复上验证任务的可观察诊断性。

客观优势、agent policy 与外部行为共同用于筛选和验证任务。正式“可学”及“可区分”的判据仍需预先规定，包括成功标准、稳定窗口、成本容差和行为差异阈值。

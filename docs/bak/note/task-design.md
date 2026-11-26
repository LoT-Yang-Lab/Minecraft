# Task design：取送组织与空间收益的两条 block 操纵

本方案依据当前 [normative-agent](normative-agent.md) 与 [任务设计讨论](chatgpt-conversation://6adc4fd1-a54c-83ec-a3cc-38efe1c5f742)，比较 Basic、Object-oriented 和 Location-oriented。两条操纵分别改变取送组织的收益关系，以及收益与物理区域的对应。本文规定布局生成、筛选、连续学习与行为检验；目前是设计稿，尚未完成布局筛选或训练验证。

科学范围见 [SCOPE](../SCOPE.md)，记号见 [GLOSSARY](../GLOSSARY.md)，实施与待决项见 [PROGRESS](../PROGRESS.md)。讨论来源保存在 [block-design conversation](../archive/task-design/block-design-conversation.json)。旧 tabular／linear Full 与 Free-only 方案及其示意图见 [历史基准](../archive/task-design/full-free-baseline.md)，不作为当前三类 agent 的预测。

## 1. 两条操纵各自检验什么

$$
\begin{aligned}
\text{取送组织操纵：}&\quad
C_{\text{Package 有利}}
\longrightarrow C_{\text{Batch 有利}}
\longrightarrow C_{\text{Mixed 有利}};\\
\text{空间收益操纵：}&\quad
C_{\text{Region 1 有利}}
\longrightarrow C_{\text{Region 2 有利}}.
\end{aligned}
$$

这里 $C$ 表示完整布局的抽样条件，“有利”须通过下文的成本与回报检查，不能由局部配置名称直接指定。

| 操纵 | 要稳定或反转的关系 | 主要行为检验 |
|---|---|---|
| 取送组织 | 前两块改变 Package／Batch 的相对执行收益；第三块使当前 Basic 较常产生 Mixed，且整体执行成本更低。 | Object 的取送组织如何随经验改变；Mixed 块中 Basic 与 Object 的 pattern 和成本能否分离。 |
| 空间收益 | 保持全局 Package／Batch 收益分布近似匹配，将较高区域净回报从 R1 转到 R2。 | 在相同诊断盘面上，Location 的首次 collection 区域是否随训练历史改变，而 Basic／Object 保持相同首取分布。 |

两条序列均运行三类候选，使用共同的布局序列与交互预算；重点比较互补，不把某条操纵预先指定为只对一个候选有效。

**序列安排已确认。** 两条操纵作为两套独立序列，各自初始化一次，序列内跨 block 保留 Q。第二条从自己的初值开始，不继承取送组织序列的学习状态；每次独立重复均遵循同一规则。

## 2. 从模型继承的共同设置

### 2.1 三类 agent

| Agent | 顶层选择与学习 | 对本实验的含义 |
|---|---|---|
| Basic | 程序库仅含 CollectItem／DeliverItem，无 Q；每次交互后在这两类程序的可行绑定实例中重新搜索。 | 同一完整盘面、相同执行参数下，行为分布不随训练历史改变。 |
| Object-oriented | 开局在 Package／Batch 中选一次，执行至整局完成；局末更新所选程序 Q。 | 没有 Free 或 Mixed 分支；学习改变两个整局组织的混合比例。 |
| Location-oriented | 开局及区域返回后选择当前有工作的 WorkInRegion；房间返回不触发顶层选择。 | 学习三个物理区域的调用价值；区域内完成当前房间的工作，再处理其他房间。 |

Q 是程序常数 $Q_n(g)$，不读取三维距离特征；局内冻结，成功完成后按 [局末 RW](normative-agent.md#31-learning) 更新。同区重访的回报先相加，该区在局末只更新一次。默认 $Q_1=0$；block 名称不进入 agent 输入，不增加奖励，也不触发 Q 重置。

三类候选采用同一套 cost-ordered beam search，首轮使用当前默认 $B=1$。片段为“导航到一个已绑定目标＋一次 Collect／Deliver”，按实际 SR 导航策略下的预期成本排序，并列最低者均匀选择。选定后完成该片段才重新搜索。Location 入区前可用全图，首次进入所选区后受区域路径限制；这种限制与房间承诺均属于候选定义，不能为了统一路径而删除。[搜索](normative-agent.md#32-planning) · [认知图定义](normative-agent.md#23-cognitive-map)

### 2.2 任务、成本与布局描述

使用十个 $3\times3$ 房间 L0–L9：三组三角形 L1–L3、L4–L6、L7–L9，跨区连接 L2–L4、L5–L7、L8–L1，以及 L0–L1、L0–L4、L0–L7，共十五条配对门连接。通过门直接瞬移到另一房间的配对落点，没有 corridor 格点。R1／R2／R3 分别包含三个外围房间的全部格点；L0 不属于任何区域，区域内导航按后继落点屏蔽出区的门转移。Agent 从 L0 的固定起始格出发，容量为三件，三件货物和三个目标均在 L1–L9。物品—目的地配对与空间归属跨 trial 固定。

每个 trial 重置为三件均未取、空背包、完整配送，直到全部送达。精确门格、瞬移落点、交互格和区域格点归属须在计算前固定。当前外部成本与反馈为

$$
J_n=\sum_{t=0}^{T_n-1}
\left[c_{\rm step}+c_{\rm item}\operatorname{load}(s_{n,t})\right],
\qquad R_n=6-J_n.
$$

移动与交互均计费，负载按动作前状态计量；导航的局部到达奖励不加入 program 回报。采用 normative-agent 的当前执行读出进行成本评价；其 SR 评分与到达奖励 MDP 的待衔接事项须在实施前明确，不能在筛选和训练中使用不同版本。

三项 PP／DD／匹配 PD 平均 room-hop 距离可继续作为布局描述、分层和匹配变量；八类近／远条件不再决定 Q 的输入或本设计的主分组。完整配置仍保留格点、身份配对与进度，不能用房间跳数替代执行成本。

## 3. 取送组织操纵：Package → Batch → Mixed

### 3.1 按实际执行筛选

对布局 $\mathcal T$，分别在程序确定为 Package 或 Batch 时运行当前执行机制，得到

$$
\bar J_g(\mathcal T)=
\mathbb E[J_n\mid\mathcal T,\text{执行程序 }g],
\qquad g\in\{P,B\}.
$$

另计算不学习的 Basic 的 $\bar J_{\rm Basic}(\mathcal T)$ 及完整行为分类 $b=\operatorname{pat}(D)$ 的分布。这些期望包括导航最高分并列和搜索成本并列的随机选择；固定程序的评估用于比较收益，不替代正常训练中的 softmax 选择。

| 候选 block | 主要筛选条件 |
|---|---|
| Package 有利 | $\bar J_B-\bar J_P\ge\epsilon_J$。 |
| Batch 有利 | $\bar J_P-\bar J_B\ge\epsilon_J$。 |
| Mixed 有利 | Basic 产生 Mixed 的概率达到预定门槛，且 $\min(\bar J_P,\bar J_B)-\bar J_{\rm Basic}\ge\epsilon_J$。 |

$\epsilon_J>0$ 与 Mixed 概率门槛在筛选前规定，带估计误差报告。Mixed 条件要求 Basic 较常产生 Mixed，且完整行为分布上的平均成本更低；不据此断言其每一条 Mixed 轨迹都更省。全局最短 Mixed 路径更优不足以保证局部贪心 Basic 达标。Package／Batch 块用来建立和改变 Object 的偏好，不要求每张布局都能把它与 Basic 分开。

旧客观优势覆盖率 $\rho_b(C;\epsilon)$ 可以用于生成候选池，但须在十房间与当前成本下重算；它是静态成本优势，不能代替上述执行检验或有限预算内的学习检验。若与未筛选布局比较筛法增益，使用独立、匹配预算的验证集。

### 3.2 连续学习与外部预测

每块从相应筛后分布抽不同完整布局，共经历 $N_P,N_B,N_M$ 个 trial，跨块保留 Q。物品及匹配目标可一致重命名；三块中区域身份、首取位置等空间因素尽量平衡，避免把取送组织操纵同时变成固定区域收益操纵。

完整六事件序列分为 Package-like（CDCDCD）、Batch-like（CCCDDD）和 Mixed（其余合法交错型），其中 C 为 Collect，D 为 Deliver。身份与配对保留在原始记录中。当前 Object 的成功执行满足

$$
\Pr_{\rm Obj}(b=\mathrm{Pkg}\mid Q_n,\mathcal T)=\pi_M(P\mid Q_n,\{P,B\}),
\qquad
\Pr_{\rm Obj}(b=\mathrm{Mix}\mid Q_n,\mathcal T)=0.
$$

Batch-like 概率为余下部分。因此本版 Object 的 pattern 概率直接对应其两个程序的选择概率；这只在当前两个整局程序及合法完成条件下成立。Basic 与 Location 均可能产生全部三类 pattern，不能把它们的 Package-like／Batch-like 序列直接标为内部调用。

主要检验是 Object 的组织偏好能否在预算内从 Package 转向 Batch，以及 Mixed 块中其受限组织与 Basic 的实际行为和成本是否不同。Basic 跨块的行为变化可以来自盘面分布变化，不能据此说它在学习。

**共同执行机制给出的预测。** 以下均条件于默认 $B=1$、相同任务配置和导航参数，尚待行为与模拟检验：

- 首次收集前，Basic、Package、Batch 开放同样的取货候选，产生相同的首取身份与路径分布；首取 probe 见第 5 节。
- 取到 A 后，Basic 可比较送 A、取 B、取 C；Package 继续送 A；Batch 比较取 B／C。目标一经选定，保持到交互完成。
- 重复相同布局时，Basic 的分布不随训练改变；Object 的程序混合比例可随 Q 改变，但给定程序的执行分布不变。
- 一致重命名物品及匹配目的地不改变路径与成本分布。

## 4. 空间收益操纵：Region 1 → Region 2

### 4.1 用局部轮转生成完整布局

该序列采用每区两个任务点：三件货物和三个匹配目标共六点，不是每区两件货物。目标优势区在同一 block 内持续获得匹配对或双 collection 配置，具体身份、房间、格点在 trial 间变化。以下是以 R1 为目标区的两种完整生成模板：

| 模板 | R1 | R2 | R3 | 空背包时可选区域 |
|---|---|---|---|---|
| 匹配对 | $A,\mathrm{goalA}$ | $B,\mathrm{goalC}$ | $C,\mathrm{goalB}$ | R1、R2、R3 |
| 双 collection | $A,B$ | $C,\mathrm{goalA}$ | $\mathrm{goalB},\mathrm{goalC}$ | R1、R2 |

这两行只是搜索起点，不声明 R1 已经最高收益。补充的四个任务点必须一起筛选；$(A,\mathrm{goalA})$ 不等于全局 Package 有利，$(A,B)$ 也不等于全局 Batch 有利。两种模板按预先规定的比例随机交错，两个 block 保持该比例；一致重命名及房间内位置变化不改变物品配对规则。同房间／不同房间的分布也应控制，因为 WorkInRoom 会改变执行顺序。

第二块将有利配置的对应转到 R2，保持物理区域名称与已学 Q 的对应不变。可以先生成区域置换的候选配对，但必须检查精确格点、门位、起点及导航成本；room-hop 的对称不保证完整空间 MDP 对称。R3 的布局和回报也要记录，不能自动视作不变对照区。

### 4.2 “区域有利”按归属净回报定义

令 $g_j=\mathsf{WorkInRegion}(R_j)$。在每区恰有两个任务点且成功完成的 trial 中，

$$
R_n(g_j)=2-\widetilde J_{n,j},
\qquad
\widetilde J_{n,j}
=\sum_{k:g_{n,k}=g_j}
\ \sum_{t=t_{n,k}}^{t_{n,k+1}-1}
\left[c_{\rm step}+c_{\rm item}\operatorname{load}(s_{n,t})\right].
$$

每区最终完成两个交互，奖励总额相同；区别来自归给该区的全部调用成本，包括每次进入导航、区内执行、交互和负载成本。成本归属由当前调用决定，不能只统计物理上位于该区域内的步数。完整 trial 必须调用三个区域，所以三个区域 Q 均在局末更新一次；这不意味着每区只访问一次。

匹配对可能减少重访；双 collection 可一次完成区内取货，但之后配送与负载成本可能归到其他区域。错配 $(A,\mathrm{goalB})$ 是否需重访则取决于进入时是否已携带 B。因此，相对较高的区域 Q 不自动等于“先访问它使全局成本最低”。

区域回报还依赖访问历史。对冻结的区域价值向量 $Q$，用实际 Location 执行定义

$$
\mu_j(C;Q)=
\mathbb E_{\mathcal T\sim p_C,\ D\sim\mathrm{Loc}(Q,\mathcal T)}
[R_n(g_j)].
$$

筛选目标是在预先规定的学习状态范围内，目标区的 $\mu_j$ 相对其他区域稳定较高。至少检查初始无偏 Q、上一块形成的偏好和当前块后期的偏好，并在完整连续训练中复核反转。只在均匀访问或某一次顺序下占优的布局，不能直接标为稳定区域收益操纵。

### 4.3 保持全局程序收益关系近似不变

两块应尽量匹配 Package／Batch 的联合执行收益分布。对配对布局 $\mathcal T^{(1)},\mathcal T^{(2)}$，先检查

$$
\left|\bar J_g(\mathcal T^{(1)})-\bar J_g(\mathcal T^{(2)})\right|
\le\delta_J,\qquad g\in\{P,B\},
$$

再比较两块的成本差、各程序成本变异及模板比例。完整回报分布匹配是更强的控制；均值与分散程度的匹配只是有容差的近似，须报告剩余偏差。

只保留同一个“赢家”或同一个 Package–Batch 差值不够。Object 每局只更新被选程序，共同收益水平的平移也可能暂时改变两项 Q 的差。布局配对应尽量稳定两项绝对收益，而不是通过额外奖励或事后重标 Q 来抵消偏差。

取送组织收益匹配与区域回报反转必须同时通过。若候选池中做不到，应报告这一组合约束的失败，不能把区域模板名称当成已实现的收益操纵。

## 5. 用同一诊断盘面检验历史效应

### 5.1 固定 probe 集与评估时点

空间序列在初始、R1 块结束、R2 块结束，以及预定的切换早期检查点，使用同一组完整诊断盘面。每张盘面从 L0 的同一格、空背包开始，三块区域各有至少一件 collection，保证开局候选集合相同。Probe 布局不参与筛选规则调参。

模拟评估复制检查点的学习状态，冻结 Q，用独立执行重复估计行为分布，不更新或扰动主训练。完成 $n$ 局后使用 $Q_{n+1}$；首个检查点使用 $Q_1$。这规定的是模型验证方式，若转成人类插入式 probe，反馈及学习安排需另定。

保留“此前高收益区域不是当前最低预期 collection 成本所在区域”的冲突盘面，并配有非冲突盘面。这里比较完整导航—collection 片段的预期成本，不只比较欧氏距离或 room-hop。

### 5.2 主要读出是首次实际 collection 所在区域

从外部记录定义 $y_n\in\{1,2,3\}$：首次成功 collection 的目标格所属区域。首先经过或进入某区不计为该区的工作选择。

在当前 $B=1$、相同完整盘面及固定导航参数下，Basic、Package、Batch 的首个候选片段及排序相同，因此

$$
\Pr_{\rm Obj}(y=j\mid\mathcal T,Q)
=\Pr_{\rm Basic}(y=j\mid\mathcal T).
$$

Object 的程序偏好即使改变，也不改变这个首取分布。Location 先选有工作的区域，故在三个区域均可选的共同 probe 上，

$$
\Pr_{\rm Loc}(y=j\mid\mathcal T,Q)
=\frac{\exp[\beta_M Q(g_j)]}
{\sum_{h=1}^{3}\exp[\beta_M Q(g_h)]}.
$$

这给出待验证的行为预测：R1 块后首次 collection 更偏向 R1，R2 块后再向 R2 调整；Basic／Object 对同一 probe 的首取分布保持不变。反转的大小、速度与是否出现取决于回报、参数和预算，不能预先宣称成功。上述首取等式依赖默认 $B=1$，更宽搜索须另验。

双 collection 训练 trial 中会有区域初态不可选。训练曲线须按相同可选集合分层，或显示明确的不可选状态；不能把二选一与三选一的原始首取率直接比较为学习效应。共同 probe 的作用是把盘面与合法集合固定下来。

## 6. 记录、图表与判据

### 6.1 外部行为与内部验证量

保留完整 $D_n$，包括实际路径、身份、配对、交互顺序及 trial 边界。主要外部统计为：

- $b_n=\operatorname{pat}(D_n)$：Pkg／Bat／Mix。
- $y_n$：首次成功 collection 所在区域。
- 六次交互的房间／区域序列、交互区域序列中的重访、总成本 $J_n$。

将连续相同的交互区域标签压缩后，统计再次出现的区域作为“交互区域重访”。它是外部空间组织摘要，不直接标为 WorkInRegion 调用或程序返回。真实调用及返回边界、开局／局内冻结 Q、候选集合及 $R_n(g_j)$ 另存作模拟验证；系统识别仍使用外部记录。恢复分析见 [system-identification](system-identification.md)。

### 6.2 时间对齐的图表

对每次独立重复、每个 agent，保留逐 trial 的 $b_n$ 和 $y_n$。采用相同宽度 $h$ 的尾随窗口，在 block 边界截断。对窗口内具有所需完整观测的索引集 $\mathcal I(W_n)$，

$$
\widehat p(b;W_n)
=\frac{\sum_{i\in\mathcal I(W_n)}\mathbf1\{b_i=b\}}
{|\mathcal I(W_n)|}.
$$

首次 collection 区域的窗口频率同理；训练数据另按初态可选区域集合分层。完整配送的 pattern 与仅需首取记录的 $y$ 使用各自明确的有效分母；缺失和技术中断另报，空分母不填零。窗口宽度、步长和最低样本量预先固定，重叠窗口不作为独立重复。

| 图组 | 内容 |
|---|---|
| 取送组织序列 | Object 的 Package／Batch policy；三组的逐 trial pattern、窗口 $p(b)$ 和执行成本，共用 trial 轴。 |
| 空间收益序列 | 三个区域的归属回报与 Q；三组首次 collection 区域及分层窗口频率；共同 probe 上的首取概率随检查点变化。 |
| 任务操纵核查 | 两空间 block 的 Package／Batch 成本分布匹配，以及 Location 区域净回报是否按设计反转。 |

Object 在同一 Q 下对全部布局给出相同程序概率，不再画按八类距离条件分别变化的 Meta policy 热图。Location 的调用概率随当前可选集合变化，后续区域调用需按边界与支持集报告；Basic 不画不存在的学习型组织程序选择 policy；其 CollectItem／DeliverItem 绑定实例由成本搜索选择。

以下两图展示当前设计的读出形式。**两条序列分别初始化；所有数据为示意构造，不是真实任务训练或实测结果。** 图中的 trial 数量、窗口和数值参数仅供展示，正式设置仍待确定。

![图 1：取送组织序列的逐 trial pattern 与滑动窗口概率；示意结果](figures/task-design-organization-illustrative.png)

**图 1｜取送组织序列。** 上方逐 trial 显示三类 agent 的 Pkg／Bat／Mix，下方按同一 trial 轴分别比较三类 pattern 的窗口频率。每块 100 trial；尾随窗口宽 20、最少 10 个观测，并在 block 边界截断。窗口频率直接由上方标签计算，Object 的 Mixed 严格为零。Basic 跨块变化表示假设的布局分布变化；Location 的比例也只是示意，未验证区域执行约束。完整说明及人工概率设置见 [图 1 caption](figures/task-design-organization-illustrative-caption.md)。

![图 2：共同 probe 上首次 collection 区域概率随学习历史的变化；示意结果](figures/task-design-region-probe-illustrative.png)

**图 2｜空间收益序列。** 横轴是本序列已完成的训练 trial 数；两块各 100 trial，每 10 trial 在相同的假想 probe 池上读出一次，probe 内冻结 Q。三个区域均可选；默认 $B=1$ 下 Basic 与 Object 的首取区域分布重合且不随历史改变。Location 从自己的零 Q 开始，在人为指定的区域回报上做 RW 递推，示意 R1 偏好向 R2 的调整。未运行物理任务、核验区域收益或匹配 Package／Batch 回报。完整设置见 [图 2 caption](figures/task-design-region-probe-illustrative-caption.md)。

两图的数值来源、逐 trial 记录及核验见 [复现记录](../archive/task-design/two-sequence-illustrations/logistics/README.md)。真实训练曲线须在新候选实现后生成。旧 Full／Free-only 的 [PNG](figures/task-design-illustrative.png) 与 [caption](figures/task-design-illustrative-caption.md) 保留为历史示意，不用于当前候选比较。

### 6.3 通过标准

布局筛选、参数校准、训练序列和最终评估分开；在独立重复与未参与调参的布局上检验。数值阈值在运行前规定，至少要求：

1. 取送组织块具有声明的实际执行优势，Mixed 块的 Basic 行为与成本同时达标。
2. 空间块在 Package／Batch 回报近似匹配时，区域净回报在实际学习历史下反转。
3. 共同 probe 上出现符合候选预测的首取分布差异，并在预定预算与参数范围内可重复。

行为差异支持任务的诊断性，尚不等于模型恢复成功。若区域 Q 改变但首取行为无稳定变化，应检查选择温度、预算和读出；若首取变化只存在于训练布局而共同 probe 不变，不能据此宣称区域经验效应。

## 7. 实施顺序与待定设置

1. 固定十房间的格点配置、当前导航读出、成本与共享参数；检查片段成本评价和区域边界。
2. 分别建立取送组织候选池、区域轮转候选池及共同 probe 集。
3. 按当前执行机制评估 Package、Batch、Basic；对空间候选配对匹配两项程序回报，并检查 Location 的归属回报。
4. 在连续 block 中运行三类 agent，保留 Q 历史；用冻结状态在固定 probe 上评估。
5. 按相同 trial 轴作图，报告操纵是否实现、哪些行为可区分及哪些候选仍重合。

两套序列分别初始化、各自跨 block 保留 Q 已确定。正式 trial 预算、模板比例、房间配置、成本与选择参数、收益优势／匹配容差、probe 数量、重复数及窗口设置须在实施前落实。已制作两条序列的读出示意图；尚未开展真实任务训练、生成真实训练结果或据此调整模型规则。


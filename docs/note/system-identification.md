# System identification：从 learning dynamics 到内部表征识别

本文按 Bayesian Brain 稿件的两步论证组织 Minecraft 的系统识别：先分析 learning dynamics 为什么不能直接揭示内部表征，再用明确的 HRL 生成与学习规则，构造学习状态、程序调用及候选结构的联合恢复。这里记录分析框架与验证要求，尚无当前任务的恢复结果。

[Normative-agent note](normative-agent.md) 定义 agent 如何生成行为与更新价值；[task-design note](task-design.md) 规定布局筛选、连续 block 与评估；本文说明研究者可以从这些记录中识别什么。科学范围以 [SCOPE](../SCOPE.md) 为准，术语见 [GLOSSARY](../GLOSSARY.md)，实施状态与待决事项统一见 [PROGRESS](../PROGRESS.md)。

## 1. 与 Bayesian Brain 分析的对应

来源为 [Bayesian Brain 稿件](</Users/qianliyang/Library/CloudStorage/Dropbox/Apps/Overleaf/The structure of a Bayesian Brain/draft/main.pdf>) 第 2.3 节（PDF 第 8–10 页）与第 2.4 节（第 11–13 页）。对应的是分析步骤，而不是把 belief 与 Q 定义成同一种变量。

| 分析步骤 | Bayesian Brain | Minecraft |
|---|---|---|
| 动力学能否直接揭示结构？ | Belief dynamics 混合内部预测与感觉校正；有效递推不等于内部世界模型的连接。 | Learning dynamics 由输入、选择、反馈与更新规则共同决定；价值变化和有效学习算子不直接给出表征或程序库。 |
| 怎样用计算约束识别结构？ | KC-LDS 把候选结构放在内部世界模型上，由 Kalman 关系约束 belief 更新，并结合观测联合估计。 | 把候选组织落实为程序、执行与学习接口，由 HRL 规则约束潜在学习状态和行为概率，再检验能否联合恢复。 |

略去计算噪声，原稿的关键关系为

$$
\boldsymbol\mu_t=M_b\boldsymbol\mu_{t-1}+K_b\mathbf o_t,
\qquad M_b=(\mathrm{Id}-K_bH)A_b.
$$

即使准确恢复 belief 的有效递推 $M_b$，其非零元也不能直接作为内部转移 $A_b$ 的连接。KC-LDS 因而在 $A_b$ 上定义候选结构，并在给定观测与噪声设定下，通过 Kalman／Riccati 关系约束增益和递推。

这里借用这一论证顺序。原稿 2.3 仍有待补统计占位；2.4 的比较还涉及噪声与观测约束，不能归因于单一矩阵关系。它们均不构成 Minecraft 的识别结果，也不意味着 HRL 可以直接使用 Kalman smoother。

## 2. 第一步：Learning dynamics 不直接揭示内部表征结构

### 2.1 先分开学习状态、输入与行为

第 2.1–2.3 节保留 [历史 task-design](../archive/task-design/full-free-baseline.md) 的距离输入及线性更新作为分析基准。当前 Basic 不学习；Object-oriented 保存两个整局 program Q，Location-oriented 保存三个区域 Q，两者均局内冻结、局末按归属净回报作 Rescorla–Wagner 更新。三类 agent 共用 cost-ordered beam search，默认 $B=1$；Navigate 不学习 Q。以下特征、权重及输入变化分解不再描述当前模型。

以该历史基准中**固定 Object 控制器、仅学习整局程序价值** 的 linear full agent 为例。$\mathbf W^{\mathrm{trial}}_n$ 是第 $n$ 局开局的整局程序权重，$\mathbf w_{g,n}$ 是其中程序 $g$ 的三维权重。第 $n$ 局的选择使用这组权重，局末更新得到 $\mathbf W^{\mathrm{trial}}_{n+1}$。输入 $\mathbf f_n$ 为该布局的三维编码，$Q_n(\mathbf f,g)=\mathbf w_{g,n}^{\top}\mathbf f$。

跨 trial 观察到的价值变化，可按先更新权重、再改变输入的顺序写为

$$
\begin{aligned}
&Q_{n+1}(\mathbf f',g)-Q_n(\mathbf f,g)\\
&=(\mathbf w_{g,n+1}-\mathbf w_{g,n})^{\top}\mathbf f
+\mathbf w_{g,n+1}^{\top}(\mathbf f'-\mathbf f).
\end{aligned}
$$

第一项在固定输入上比较学习前后；第二项在固定新权重下比较输入。它是指定顺序的代数分解，不是因果归因。即使权重不变，新布局也可改变 Q；即使 Q 不变，基本子任务合法集合或程序允许集合改变，也可改变 softmax 的支持与归一化。

因此应分别检查权重、固定评估输入上的 Q，以及实际选择概率。Task-design 在每个 block 后使用同一套布局、冻结更新进行评估，正是为了避免把评估输入改变混入学习变化。Q 是预期回报的估计，不是归一化的 belief 概率。

### 2.2 共享权重如何产生跨条件影响

既有 task-design 筛选例子在合法完成 trial 后采用 $R_n=-L_n$、$\gamma=1$，不含负载成本。选中 $g_n$ 后，终止层误差及更新为

$$
\delta_n=R_n-\mathbf w_{g_n,n}^{\top}\mathbf f_n,
\qquad
\mathbf w_{g_n,n+1}=\mathbf w_{g_n,n}
+\alpha_n\delta_n\mathbf f_n.
$$

其他程序权重不更新。对固定的另一输入 $\mathbf f'$，

$$
Q_{n+1}(\mathbf f',g_n)-Q_n(\mathbf f',g_n)
=\alpha_n\delta_n\mathbf f_n^{\top}\mathbf f'.
$$

一次经验可以改变旧条件或尚未训练条件的价值读出；方向和大小由误差、特征与学习率共同决定，不能预设为正迁移。Tabular 只更新所选程序在当前 tuple 的条目；共享 tuple 的不同布局仍共享该条目。

如果每类条件分别重启，且输入总是同一个 $\mathbf f_C$，则该输入上的更新退化为有效学习率 $\alpha_n\|\mathbf f_C\|^2$ 的标量更新。这样的比较不足以检验跨条件共享；连续 block 和跨条件固定评估才提供相应诊断机会。

### 2.3 学习算子的耦合不等于程序结构

按 $F,P,B$ 堆叠权重，令 $e_{g_n}$ 为所选程序的单位向量，$\psi_n=e_{g_n}\otimes\mathbf f_n\in\mathbb R^9$，可将同一次更新写成

$$
\begin{aligned}
\mathbf W^{\mathrm{trial}}_{n+1}&=A_n^{\mathrm{learn}}\mathbf W^{\mathrm{trial}}_n
+\mathbf b_n^{\mathrm{learn}},\\
A_n^{\mathrm{learn}}&=\mathrm{Id}_9-\alpha_n\psi_n\psi_n^{\top},
\qquad
\mathbf b_n^{\mathrm{learn}}=\alpha_nR_n\psi_n.
\end{aligned}
$$

这里的矩阵由学习规则、调用与输入确定。其选中程序块内的非对角项来自特征共享，不能解释为程序之间的连接或认知地图的边。同一程序库可随输入产生不同算子；不同候选也可能在一段经历上产生相同更新。

这对应 Bayesian Brain 的核心区分：**有效递推的耦合与被识别的内部结构是不同对象。** 这里的 $A_n^{\mathrm{learn}}$ 不是原稿内部世界模型 $A_b$ 的替代符号，更不能把它的稀疏模式直接当作 program library。

**当前模型的对应。** 对本局用过的 program，$Q_{n+1}(g)=Q_n(g)+\alpha_M[R_n(g)-Q_n(g)]$；未使用者不变。同一区域重访反馈先求和，局末只更新一次，不含 bootstrap。$R_n(g)$ 为成功交互奖励减执行成本，每物理步只归属一次，完整试次满足 $\sum_gR_n(g)=6-J_n$。Basic 没有 Q 或学习更新；默认 $B=1$ 时，三类 agent 均按当前候选的片段成本局部贪心选择。候选变化可以改变行为，不等于价值更新。[Learning](normative-agent.md#31-learning)

### 2.4 先在已知内部状态的模拟中做诊断

对应原稿 2.3，第一步允许使用模拟真值，检查输入与反馈如何影响动力学估计。可以比较忽略输入的递推拟合、显式纳入输入／反馈的描述模型，以及由真实学习规则给定的递推；分别评价下一步预测和已知学习状态／更新的恢复。预测准确不自动意味着机制正确。

Minecraft 中，布局安排是实验给定的，实际动作、后续状态和回报则形成闭环。两 agent 接收相同布局序列，不意味着得到相同回报。若为诊断重放固定调用与回报历史，应明确这是条件化重放；自然交互下仍需各自执行并取得反馈。

这一阶段使用真值是为了说明混淆从何而来。下一步从外部记录做识别时，真实 Q 和调用必须退出拟合输入。

## 3. 第二步：用 HRL 约束联合恢复学习状态与内部结构

### 3.1 候选结构约束什么

令 $\mathcal M$ 表示完整候选假设：组织原则、程序库及调用／执行／学习接口；$\theta$ 表示待估参数。$\mathcal G$ 列出该类 agent 可独立选择的程序：Basic 的 CollectItem／DeliverItem、Object-oriented 的 Package／Batch，或 Location-oriented 的三个区域程序；内部 HLA 不增加库成员。Basic 由成本搜索选择可行绑定实例，不学习 Q。后两类学习其程序价值。

候选之间的结构差异须落实为可计算的行为生成约束：允许调用什么、何时调用和终止、程序如何选择目标、哪些经历更新哪些价值，以及这些价值如何进入后续选择。不能只给自由递推矩阵添加一组“程序连接”的零约束。

本版条件于固定程序库及其 refinement，学习只更新选项价值。[模型说明](normative-agent.md#21-programs-and-program-libraries)

历史 tabular／linear 对照改变价值参数化，不能直接替代当前组织方式比较。当前 Object-oriented 为 Package／Batch 保存两个 Q，Location-oriented 为三个区域各保存一个 Q；两者均用常数 Q 与局末 RW，区别还包括允许目标、导航约束及调用边界；应在共同物理信息、动作、规则和奖励／成本下比较完整候选。

### 3.2 把行为生成与学习更新绑定起来

记录 $D$ 按物理步对齐空间条目 $(z_t,a_t,z_{t+1})$ 与逻辑条目 $(s_t,u_t,s_{t+1})$，其中 At(agent,$z_t$) 与空间记录为同一位置。$u_t$ 保留执行 schema 的名称及绑定输入；同一 Navigate 的各移动步共享该实例，Collect／Deliver 各标注一次交互。完整模拟日志可保存全部输入，行为识别仅读取外部可观测字段及其派生标注：schema 类别、起终点、交互物品和携带集合可由完整轨迹恢复；区域输入 $R$ 由候选调用历史提供，真实调用日志仅用于验证。派生标注不另作独立证据或提前目标承诺。Schema 更新与 SR 执行均按 [任务与程序定义](normative-agent.md#1-task-definition)。

令 $g_{n,k}$ 为 trial $n$ 的第 $k$ 个顶层组织程序，$K_n$ 为这类调用数，$t_{n,k}$ 为起始物理步，$D_{n,k}$ 为调用覆盖的记录。隐藏历史 $\zeta$ 包含组织程序及边界，$\mathcal A_{n,k}$ 为当前可选集合；这些学习索引不计 Basic 的调用或其他程序的内部子任务。Object-oriented 每局只有一个调用；Location-oriented 在 $\neg\exists L\,(\mathrm{In}(L,R)\land\mathrm{HasWork}(L))$ 时返回并重选，首次入区后使用受限 SR。内部 WorkInRoom 在 $\neg\mathrm{HasWork}(L)$ 时返回；单件子任务与房间绑定均不增加独立 Q。以下执行核对应默认 $B=1$，在每个组织程序内以局部贪心选择下一导航与交互片段。

两类学习 agent 的单局调用读取同一组 $Q_n$。以下 $Q_{1:N+1}$ 为各 trial 的整组程序价值，$\xi$ 为已知任务排程，$\theta$ 为待估参数：

$$
\begin{aligned}
&p(D,\zeta,Q_{1:N+1}\mid\mathcal M,\theta,\xi)\\
&=p(Q_1\mid\mathcal M,\theta)
\prod_{n=1}^{N}\Biggl[
\prod_{k=1}^{K_n}\Bigl[
\pi_M(g_{n,k}\mid Q_n,\mathcal A_{n,k};\theta)\\
&\qquad\cdot
K_{g_{n,k}}(D_{n,k}\mid z_{n,t_{n,k}},s_{n,t_{n,k}},\mathcal T_n;\theta)
\Bigr]\,
\delta_{\operatorname{Update}(Q_n,D_n,\zeta_n;\theta)}
(Q_{n+1})\Biggr].
\end{aligned}
$$

每个 trial 包含所有调用的选择与执行概率，以及一次局末更新。$\pi_M$ 是合法候选上的 softmax；区域候选由事实及刚结束区域决定，起点 L0 不排除任何区域。$K_g$ 包含与调用范围相符的停止条件和路径约束，$\delta_y$ 将下一局价值限定为更新结果。执行核展开如下。

每个物理步只归属当前组织程序；区域趋近及区内执行记入活动区域，重访求和，局末各作一次 RW 更新。给定初值、参数和相容调用历史后，Q 轨迹由更新确定，不能逐 trial 自由拟合。$K_g$ 包含局部最低成本导航与交互片段的选择概率（并列时均匀）及单目标导航的动作概率；同一片段选择不另乘一次概率。Basic 使用相同的片段选择与运动因子，但没有学得的程序选择、Q 或更新因子，整局核为 $K_{\rm Basic}$。Navigate 接收起终点、区域限制 $R$ 与携带集合 $I$；$I$ 从片段起始事实读取，$R$ 来自候选调用上下文，均不新增选择概率或观测证据。交互对象及配对由片段中的 Collect／Deliver 确定，内部调用日志仍只用于验证。


**执行概率。** 在默认 $B=1$ 下，令 $\mathcal E(v)$ 为当前 PDDL state 与 program 允许的取送边，$\mathcal E_{\min}(v)$ 为其中成本最低者。搜索并列和导航最高分并列均均匀选择：

$$
\pi_{\rm greedy}(e\mid v)
=\frac{\mathbf1\{e\in\mathcal E_{\min}(v)\}}
{|\mathcal E_{\min}(v)|}.
$$

$\pi_O$ 在尚未到达指定目标时等于主规范的 $\pi_{\rm nav}$；到达后，对 program 指定的交互赋概率 1，其余动作赋概率 0。这不增加物品选择，也不改变已绑定目标。令 $j$ 索引调用内的取送边，$[t_j,t_j^+)$ 为其物理步区间，$u_j$ 为绑定的 Navigate，则

$$
K_g(D_k\mid z_{t_k},s_{t_k},\mathcal T;\theta_O)
=
\mathbf1\{\text{valid states, actions and program boundaries}\}
\prod_{j\text{ in }k}
\left[
\pi_{\rm greedy}(e_j\mid v_j)
\prod_{t=t_j}^{t_j^+-1}
\pi_O(a_t\mid z_t,u_j,R_t)
\right].
$$

有效性检查包含 PDDL 前提与效果、目标绑定、房间承诺、区域进入和返回条件。起终点及交互对象从完整外部记录读取；区域上下文来自候选调用历史，不读取验证日志。无效轨迹概率为零；导航不再给非最高分动作分配 softmax 概率。$\theta_O=(r_*,\gamma)$，任务成本由 $\mathcal T$ 给定。

Basic 的整局核使用相同的边选择与动作概率，但不含程序 softmax 或 Q 更新：

$$
p(D\mid\mathcal T_{1:N},\mathrm{Basic},\theta_O)
=\prod_{n=1}^{N}
K_{\rm Basic}(D_n\mid z_{n,0},s_{n,0},\mathcal T_n;\theta_O).
$$

当 $B>1$ 时，以束搜索返回首条边的概率替代 $\pi_{\rm greedy}$；导航和学习因子保持不变。给定程序历史，执行不依赖 Q；未知程序历史仍须边缘化。

### 3.3 联合恢复需要对隐藏历史求和

用于模型比较的行为似然为

$$
p(D\mid\mathcal M,\theta,\xi)
=\sum_{\zeta}\int
p(D,\zeta,Q_{1:N+1}\mid\mathcal M,\theta,\xi)
\,\mathrm dQ_{1:N+1}.
$$

Dirac 更新允许按每条调用历史前向重建 Q。外部 Package-like 序列也可能由 Basic 的连续 CollectItem／DeliverItem 选择或区域作业产生，故跨候选比较时不能按 pattern 固定真实组织程序调用。不同历史即使当前程序相同，也可能产生不同的 Q；在下一次 softmax 前用后验平均 Q 替代历史混合，通常不等价。区域返回边界与回报归属同样须在相容历史中处理。

模型后验还需候选先验和参数先验：

$$
p(\mathcal M\mid D,\xi)
\propto p(\mathcal M)
\int p(D\mid\mathcal M,\theta,\xi)
p(\theta\mid\mathcal M)\,\mathrm d\theta.
$$

给定参数的似然、拟合后预测与模型后验应分开报告。若采用近似推断或模型评分，需另行定义近似与校准方式；不直接照搬 KC-LDS 的 Kalman／EM／BIC 实现。可先用短序列的显式历史求和作为校验，再选择适用于长学习历史的算法。

真实调用日志只用于恢复评分；LoPS 与 pattern 都由外部记录派生，不能再作为独立证据乘入同一似然。当前首轮采用行为观测；神经记录的读出模型需另行定义，不能从 Bayesian Brain 移植一个未经确认的测量方程。

### 3.4 分开评价状态恢复与结构恢复

| 恢复对象 | 检验内容 |
|---|---|
| 学习状态 | 各选项 Q 及同一合法集合上的选择预测；Q 表示实际归属净收益，不是最优剩余价值。 |
| 实际调用 | 逐调用后验与真值的一致程度、漏检与误报；不以外部 pattern 当真值。 |
| 同一组织内部的库 | 候选程序是否存在及是否得到使用；稀少调用或未调用时是否仍能区分。 |
| 组织原则 | 空间与物品／事件完整候选的混淆及保留的不确定性。 |
| 数值参数 | 学习、选择与执行参数的恢复及相互补偿；搜索参数留到计划模型明确后单独检验。 |

借鉴原稿 2.4，应先在**给定真实生成候选**的条件下评价学习状态恢复，再评价选择候选之后的恢复。这样才能分开状态估计误差与模型选择误差。不同模型的 Q 语义或归属范围可能不同，不能直接逐坐标比较；可比较共同布局上的行为预测。

约束不保证唯一识别。单次 softmax 对所有程序 Q 的共同平移不敏感，并可能存在 Q 尺度与逆温度的补偿；这是读出层的歧义，是否延续到完整学习历史仍需检验。历史特征模型还存在未被输入约束的权重方向；当前常数 Q 模型不再包含这类自由度。导航改用 argmax 后，动作排序不再提供连续的运动逆温度参数；在当前正奖励与非负成本下，固定状态的 q 排序与首达读出 h 相同，不能从导航选择单独识别奖励／成本的幅度。成本仍影响取送边选择及程序回报。任务、初始化、奖励尺度与后续经历共同决定哪些歧义能被排除。

正式验证应跨生成候选和参数重复，保留未拟合布局／后续 trial 的预测，并纳入固定 Q、当前状态选择等实质替代。若比较自由动力学与 HRL 约束模型，应尽量匹配数据、观测与执行条件；无法匹配时说明改变了哪些组件，不能把全部增益归于学习约束。

## 4. 两步分析的交付边界

计划分析沿用[共同 cost-ordered beam search 规范](normative-agent.md#32-planning)：Q 只影响组织程序调用，三类 agent 共用束宽 $B$ 和累计成本排序；默认 $B=1$ 时选择当前预期成本最低的下一导航与交互片段，并列时均匀选择。Basic／Object-oriented 搜索至 $G$，Location-oriented 搜索至当前区域返回或 $G$；单件子任务、房间及阶段返回只推进程序。有限束宽不保证完整计划最优；$B>1$ 的执行核需使用搜索返回首片段的概率。Basic 无学习曲线是模型设定，不能独立作为 program 表征的证据；应比较受控布局上的行动、实际成本及泛化。仅报告首个组织程序与报告下一交互是不同的观测，测试读出需分别定义。


第一步形成 learning-dynamics 诊断：在模拟真值下区分局末 Q 更新、合法集合变化与行为读出；历史特征模型另分解输入变化，并说明有效算子为何不能直接解释为程序或地图结构。第二步形成恢复验证：报告调用与学习状态恢复、候选混淆、参数恢复及留出预测，保留无法区分的候选。

Task-design 的优势覆盖率和调用概率图提供任务筛选依据，不替代上述验证。当前文档完成的是分析归类；候选接口、参数设定、识别算法和实际恢复实验的未完成事项统一记录在 [PROGRESS](../PROGRESS.md)。

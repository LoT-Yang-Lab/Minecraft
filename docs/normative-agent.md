# Normative agent：任务、表征、计算与配送实例

本模型解释程序知识如何约束行为，以及经验如何改变程序选择。任务定义给出世界的规则；表征定义给出智能体掌握的信息与内部结构；计算定义给出选择、执行和学习过程；最后将三者落实到一个配送实例。

本文描述当前物品组织模型。项目的空间与物品组织主比较见 [SCOPE](../SCOPE.md)，跨文档记号见 [GLOSSARY](../GLOSSARY.md)。

## 1. 任务定义

### 1.1 空间运动

任务配置 $\mathcal T$ 给出有限的有类型对象、地图与位置绑定、初态、逻辑规则、目标及外部奖励。$n$ 计数 trial，$t$ 计数局内基本动作。

位置 $x_t$ 与基本动作 $a_t$ 决定下一位置。基本动作包括方向移动和原地交互，地图连通性给出可用表格存储的空间转移

$$
x_{t+1}\sim P(\,\cdot\mid x_t,a_t;\mathcal T).
$$

本版考虑连通性固定、位置转移不依赖逻辑任务进度的地图。原地交互保持位置。若任务中的开门等变化会改变通路，就须将相关逻辑状态纳入空间转移的条件。指定导航目标与局部奖励后，这套空间动力学构成导航 MDP；目标和控制算法在第 3 部分定义。

### 1.2 逻辑任务、action schema 与 Reward Machine

逻辑状态 $I_t$ 保存当前成立的对象属性、关系及任务进度。用一阶逻辑描述初始条件、目标、动作前提与效果；在有限对象与有限任务进度下，将其实例化为任务 Reward Machine（RM）。RM 规定初态 $I_0$、确定性转移 $\delta$ 和外部奖励输出 $r$。

**Action schema 是带参数的逻辑转移模板。** 它包含名称、有类型的对象参数、前提和效果。负效果删除对应事实，正效果加入事实，未涉及的事实保持不变。对象参数绑定后得到基本子任务 $u$；在满足前提的具体逻辑状态中，它对应一条成功转移边。同一 $u$ 可以出现在不同逻辑状态之间。本文沿用封闭世界与唯一名称假设：未列为真的基础事实为假，不同对象常量指向不同对象。[AIMA 第 11 章，§11.1](</Users/qianliyang/Library/CloudStorage/OneDrive-个人/ScienceBooks/AI/人工智能：现代方法（第4版）/第11章 自动规划.pdf>)

标准 RM 的输入是命题真值，边由命题公式触发。一阶逻辑在这里提供参数化规则，对有限对象 grounding 后得到具体命题与任务边。[Icarte 等（2018），§3、定义 3.1–3.3](https://proceedings.mlr.press/v80/icarte18a/icarte18a.pdf#page=3)

空间与任务通过实际交互标签连接。Label 将一个基本步映射为当前发生的交互命题，RM 再结合逻辑前提推进任务：

$$
I_{t+1}
=\delta\!\left(I_t,\operatorname{Label}(x_t,a_t,x_{t+1};\mathcal T)\right).
$$

交互标签描述发生了什么，是否构成成功子任务由当前 $I$ 和规则判断。2018 年原文使用后继环境状态的标签；本文让 Label 读取实际转移，以保留显式交互动作。把交互标记并入后继观测即可对齐原文接口。

完整外部状态记为 $s_t=(x_t,I_t)$。空间过程与 RM 的组合可以构成乘积 MDP；分别定义两部分可以保留空间关系与逻辑任务结构。[Icarte 等（2018），§3、Observation 1](https://proceedings.mlr.press/v80/icarte18a/icarte18a.pdf#page=4)

### 1.3 初态、目标、外部奖励与记录

配置指定初始位置和逻辑状态 $(x_0,I_0)$。$G$ 是待检查的逻辑目标公式，$I\models G$ 表示当前状态与配置中的静态事实共同满足目标。$G$ 不作为已成立的事实加入初态。首次满足目标时结束 trial，终止节点按吸收节点处理；依赖历史次序的目标须在 RM 状态中保留相应进度。

$r(I,I';x,a,x')$ 给出 RM 转移在实际基本步上的外部奖励，等价于“RM 边选择奖励函数，再评价环境转移”。令 $T_n$ 为第 $n$ 局首次达到目标的物理步数，则整局回报为

$$
R_n=\sum_{t=0}^{T_n-1}
r(I_{n,t},I_{n,t+1};x_{n,t},a_{n,t},x_{n,t+1}).
$$

完整外部记录定义为

$$
D_n=\bigl(s_{n,0},(a_{n,t},s_{n,t+1})_{0\le t<T_n}\bigr),
\qquad D=(D_1,\ldots,D_N),
$$

其中 $N$ 为 trial 数。成功交互的类型、对象身份与时刻可由状态转移读出，并作为派生字段保存。内部程序调用日志单独保留作验证，不作为外部行为记录的一部分。上述任务规则与外部评分对所有候选智能体相同。

## 2. 智能体的表征

### 2.1 已知信息与两层状态表示

任务 RM 是世界规则的规范，智能体使用什么内部表示则是模型假设。本文假设候选均准确掌握地图、位置绑定、逻辑规则与目标，并能观察完整外部状态。因此内部使用的任务规则与环境规范共用记号，不另增加一份有误差的状态估计。

**Meta 的状态抽象**保留对象属性、逻辑关系和任务目标，移除当前位置、对象坐标、地图连通性与距离。$\mathbf f_n$ 编码第 $n$ 局开局的抽象输入，并保留程序启动判断所需的信息。它规定当前估值和选择所使用的输入，不保证保留预测空间轨迹与耗时的全部信息。

**Object 的执行状态**包含位置、逻辑任务进度与程序进度，写为 $(x_t,I_t,m_t)$。其中 $I_t$ 是可观察的任务状态，$m_t$ 是当前程序的残余任务、对象绑定及返回位置。两者分别记录世界已经完成什么、所选程序接下来允许做什么。

### 2.2 Program、AND/OR 结构与 program library

**时间抽象**将多个基本子任务组织成可整体调用的程序 $g$。基本动作 $a$ 是一步运动或交互，子任务 $u$ 是一个 schema 实例的成功实现，程序 $g$ 则组织这些调用的先后关系。每个子任务可以包含多次移动及一次成功交互。

程序有启动条件、完成条件，以及由条件判断、循环、过程调用和 return 构成的程序体。其分解结构使用以下约定：

| 结构 | 表征含义 |
|---|---|
| OR | 同一任务的可选细化，完成其中一种即可。 |
| AND 与偏序 $\prec$ | 一个细化中的子任务全部须完成；$u\prec v$ 要求先完成 $u$ 再开始 $v$。未指定次序的任务可以按不同顺序逐个执行。 |
| 叶子 $u$ | 已绑定对象的基本子任务，其空间实现交给 Object。 |

这里的 AND/OR 表示任务分解。非确定性规划中覆盖环境全部可能结果的 AND 节点具有另一种含义。共享后续可以将树压缩为图；含循环的程序需保留回边或规定有限展开条件。[AIMA 第 11 章，§11.4–11.5](</Users/qianliyang/Library/CloudStorage/OneDrive-个人/ScienceBooks/AI/人工智能：现代方法（第4版）/第11章 自动规划.pdf>)

有限分解也可表示为任务网络：保存调用节点、子任务标签和严格偏序，节点标识区分同一子任务的多次调用。满足前提并按偏序执行全部节点，得到一个合法线性化。该结构采用 HTN 的任务、细化方法及偏序概念。[HDDL，§2–3](https://bercher.net/publications/2020/Hoeller2020HDDL.pdf)

**Program library $\mathcal G$ 是可调用程序的集合，构成 Meta 动作空间。** 库在本学习阶段给定。不同程序可以使用同一任务 RM，通过时序约束保留不同的合法路径。$m$ 保存被调用程序的残余分解结构；编译和推进操作在第 3.2 节及附录 C 定义。

世界规则与程序知识的这一区分，也见于 Pouncy 与 Gershman 对 VGDL 规则和分层 movement options 的分别定义；本文使用自己的编译接口及 SR 执行器。[Pouncy 与 Gershman（2022），§2.2、表 7–8、附录 A 算法 4](</Users/qianliyang/Library/CloudStorage/OneDrive-个人/Zotero/storage/RLYNIWVV/Pouncy.2022.pdf>)

### 2.3 空间 SR 与价值权重

Object 用共享的位置 successor representation（SR）保存空间访问关系。给定参考移动策略 $\mu$ 和折扣 $\gamma_O$，$\Psi(x,y)$ 表示从 $x$ 出发对位置 $y$ 的期望折扣访问次数，包含首次到达后的重访。它是一种内部空间表示；如何由地图构建，以及如何读出动作评分，见第 3.3 节。[Dayan（1993），第 3 节](https://www.gatsby.ucl.ac.uk/~dayan/papers/d93b.pdf#page=4)

Meta 为每个程序保存价值权重 $\mathbf w_{g,n}\in\mathbb R^d$，与 $d$ 维输入 $\mathbf f_n$ 配合使用。全部权重堆叠为学习状态 $\mathbf W_n\in\mathbb R^{d|\mathcal G|}$。本模型在学习阶段固定程序结构、空间 SR 和运动参数，只更新程序价值权重。

## 3. 智能体的计算

### 3.1 Meta 估值与程序选择

每局开局，Meta 对可启动程序作一次选择，使用线性读出

$$
Q_n(\mathbf f,g)=\mathbf w_{g,n}^{\top}\mathbf f.
$$

程序选择逆温度为有限的 $\beta_M\ge0$。选择概率为

$$
\pi_M(g\mid\mathbf f_n,\mathbf W_n)
=\frac{\exp\{\beta_M Q_n(\mathbf f_n,g)\}}
{\sum_{\substack{h\in\mathcal G\\h\text{ 可启动}}}
\exp\{\beta_M Q_n(\mathbf f_n,h)\}}.
$$

不可启动程序的概率为零。仅有一个程序时直接执行，无需拟合其选择价值。本版将一次调用维持到整局完成，局内的子任务切换由所选程序控制。

### 3.2 程序编译、前沿与空间 grounding

选择 $g$ 后，Compile 读取本局对象、逻辑初态、规则和目标，展开程序体，保留符合程序条件的细化。它不依据空间成本提前选定一条完整路线。用第 2.2 节的结构保存展开结果，初始程序状态为

$$
m_0=\operatorname{Compile}(g),
$$

其中省略已给定的抽象任务参数。程序与其展开结构应允许相同的成功子任务串；具体操作语义见[附录 C](#c-程序编译的操作语义)。

$\operatorname{frontier}(I,m)$ 给出没有未完成前驱、且程序条件和 schema 前提成立的叶子。本模型为每个基本子任务提供一个交互位置 $x(u)$；Object 读取配置中的位置绑定，得到当前空间目标集合

$$
Y_t=\{x(u):u\in\operatorname{frontier}(I_t,m_t)\}.
$$

对象 grounding 确定涉及哪些对象，空间 grounding 确定在哪里实现该子任务。子任务进入前沿时可以尚未到达其目标位置，交互发生后再检查实际效果。

$\operatorname{check}_u(s,a,s')$ 判断实际交互标签与 RM 转移是否完成了 $u$ 的效果。本执行接口要求成功交互能够确定已完成子任务的身份。效果检查将高层调用与实际执行连接起来；Ahmed 等采用类似接口，以低层 BFS 实现高层 operator 的效果。[Ahmed 等（2025），§3.3.1–3.3.2](</Users/qianliyang/Library/CloudStorage/OneDrive-个人/Zotero/storage/H8KQWDU8/Ahmed.2025.pdf>)

Object 使用整个前沿对应的目标集合，不在运动前另行抽样某个目标。实际完成的 $u$ 决定程序如何推进，$\operatorname{advance}(m,u)$ 保留与执行结果相容的后续。OR 备选在尚未确定时共同保留，不增加独立的内部选择概率。

### 3.3 SR 构建与动作选择

给定第 1.1 节的空间核，省略固定配置参数。$\mathcal A_{\rm nav}(x)$ 是位置 $x$ 处的可通行方向，参考移动策略 $\mu$ 在这些方向上给出概率，其位置转移矩阵为

$$
P^\mu(x,x')=\sum_{a\in\mathcal A_{\rm nav}(x)}
\mu(a\mid x)P(x'\mid x,a).
$$

共享 SR 在学习前由地图解析构建，随后固定：

$$
\Psi=(\mathrm{Id}-\gamma_O P^\mu)^{-1},
\qquad 0<\gamma_O<1.
$$

$\mathrm{Id}$ 是位置空间上的单位矩阵。Object 需要从该表示中读出首次完成当前子任务的评分。以下计算要求两次成功交互之间目标集合 $Y$ 固定；到达任一允许目标后，成功交互得同额局部奖励 $r_*>0$，此前移动的局部奖励为零。局部奖励不计入外部回报。

令 $\tau_Y$ 是参考策略首次到达 $Y$ 的移动步数，起点已在 $Y$ 时为零，则

$$
H_Y(x)=\mathbb E_\mu[\gamma_O^{\tau_Y}\mid X_0=x]
=\Psi(x,Y)[\Psi(Y,Y)]^{-1}\mathbf1.
$$

$X_t$ 是参考随机游走的位置，$\mathbf1$ 是长度为 $|Y|$ 的全一向量，目标格内的 $H_Y$ 为 1。实现时解相应线性方程，推导见[附录 A](#a-集合首达推导与三格核对)。

在 $x\notin Y$ 先执行移动 $a$，随后按 $\mu$ 抵达 $Y$ 并交互，动作评分为

$$
q(x,a;Y)=r_*\gamma_O\sum_{x'}P(x'\mid x,a)H_Y(x').
$$

从相邻格走到目标并交互共两步，因此评分是 $\gamma_O r_*$。实际控制器每步重新评分，以有限的运动逆温度 $\beta_O\ge0$ 做 softmax，到允许目标格后固定交互：

$$
\pi_O(a\mid x,Y)=
\begin{cases}
1,&x\in Y,\ a=\mathsf{interact},\\[2pt]
\dfrac{\exp\{\beta_Oq(x,a;Y)\}}
{\sum_{a'\in\mathcal A_{\rm nav}(x)}\exp\{\beta_Oq(x,a';Y)\}},
 &x\notin Y,\ a\in\mathcal A_{\rm nav}(x),\\[6pt]
0,&\text{其余动作}.
\end{cases}
$$

$q$ 的预测终点是下一次允许交互，后续子任务的成本没有加入当前评分。评分中的参考策略为 $\mu$，实际路径概率按逐步重算的 $\pi_O$ 计算。固定运动参数记为 $\theta_O=(r_*,\gamma_O,\beta_O)$。给定 $\gamma_O$，奖励尺度与逆温度以乘积 $\beta_O r_*$ 进入动作概率，须固定奖励单位后再校准。

### 3.4 执行闭环与价值学习

execute(s,candidates) 接收整个可执行前沿，按第 3.3 节的策略运行至下一次成功交互，返回新外部状态和完成的 $u$。每个实际基本步先更新位置，再按 Label 与 $\delta$ 推进任务 RM；完成检查通过后，advance 才推进程序状态。一次完整调用为

~~~python
g = only_program(library) if len(library) == 1 else sample_program(f_n, W_n)
m = compile(g, abstract_task)
s = initial_state

while not returned(m):
    candidates = frontier(s.inventory, m)
    if not candidates:
        return failure
    s, u = execute(s, candidates)
    m = advance(m, u)

assert satisfies_goal(s)
return s
~~~

library 对应 $\mathcal G$，abstract_task 给出本局逻辑初态、规则与目标，s.inventory 读取 $I$。sample_program 使用第 3.1 节的概率，returned 检查顶层程序的返回条件，satisfies_goal 检验 $I\models G$。未完成而前沿为空属于执行失败；当前配送实例的规则保证每个阶段有可达目标。

局末由外部记录计算第 1.3 节的 $R_n$，仅更新本局选择的程序：

$$
\mathbf w_{g_n,n+1}
=\mathbf w_{g_n,n}
+\alpha_M\bigl[R_n-Q_n(\mathbf f_n,g_n)\bigr]\mathbf f_n.
$$

$\alpha_M\ge0$ 是运行前给定的有限学习率，其他权重保留。每局只调用一个整局程序，学习目标直接使用完整回报，没有后继程序价值。将此更新记为 $\mathbf W_{n+1}=\operatorname{Update}_n(\mathbf W_n,g_n,D_n)$，配置与抽象输入已给定；该简写用于下一节。

实验排程给定下一局配置并重置外部状态与程序进度，价值跨 trial 和 block 保留。权重初值由指定初值或预训练记录提供，运动表示与参数不随本阶段回报更新。Meta 的价值尺度与 $\beta_M$ 须结合初值、外部奖励单位和更新规则校准。学习变化与输入变化的代数分解见[附录 B](#b-学习与输入变化的分解)。

### 3.5 行为生成的联合表达

这一节由研究者把上述闭环写成生成模型，用于评价外部记录的概率；它不增加智能体在线执行的推断步骤。

给定程序 $g$，完整记录中的实际交互可确定绑定与程序推进，再由 frontier 得到每步的 $Y_{n,t}$。起点已包含在配置 $\mathcal T_n$ 中，整局执行核为

$$
\begin{aligned}
K_g(D_n\mid\mathcal T_n;\theta_O)
={}&\mathbf1\{\text{初态、RM 推进、程序推进与首次目标终止均符合规则}\}\\
&\times\prod_{t=0}^{T_n-1}
\pi_O(a_{n,t}\mid x_{n,t},Y_{n,t})\,
P(x_{n,t+1}\mid x_{n,t},a_{n,t};\mathcal T_n).
\end{aligned}
$$

$\mathbf1\{\cdot\}$ 为条件成立时取 1 的指示函数。指示项要求程序可启动、记录从规定初态出发，每一步的 $I$ 满足第 1.2 节的 Label—$\delta$ 更新，并在末状态首次满足目标且顶层程序返回。RM 更新由该确定性约束给出，空间随机性由 $P$ 给出。派生的交互标签不再另乘一次观测概率。这个成功轨迹核适用于几乎必然完成的程序；若扩展任务允许失败，结果空间须包含失败记录。

$\theta$ 汇集运行前固定的运动、学习、选择参数及初值设定。对于有 Meta 学习的候选，给定配置序列后的联合分布为

$$
\begin{aligned}
&p(D,g_{1:N},\mathbf W_{1:N+1}\mid
\mathcal T_{1:N},\mathcal G,\theta)\\
&=p(\mathbf W_1\mid\theta)
\prod_{n=1}^N
\underbrace{\pi_M(g_n\mid\mathbf f_n,\mathbf W_n)}_{\text{选择程序}}\,
\underbrace{K_{g_n}(D_n\mid\mathcal T_n;\theta_O)}_{\text{生成行为}}\,
\underbrace{\delta_{\operatorname{Update}_n(\mathbf W_n,g_n,D_n)}
(\mathbf W_{n+1})}_{\text{更新价值}}.
\end{aligned}
$$

这里 $\delta_y$ 是集中于 $y$ 的分布，保证学习状态等于指定更新结果，区别于任务 RM 的转移函数 $\delta$。给定本局程序与配置后，固定 Object 的行为生成不再依赖 Meta 权重；权重通过程序选择影响行为，行为回报再改变后续权重。

行为似然须对相容的程序历史求和。每条历史与初值决定自己的权重轨迹，未知初值还需按指定先验积分。仅观测子任务串或部分动作时，也须对相容的未观测路径求和。推断算法与恢复检验见 [system identification](system-identification.md#3-第二步用-hrl-约束联合恢复学习状态与内部结构)。

## 4. 配送案例的具体实现

### 4.1 地图、状态、目标与评分

配置 $\mathcal T_n$ 给定三件物品 $i\in\{A,B,C\}$、各自的取货格与匹配送达格，以及起点。地图含九个 $3\times3$ 房间，六个交互格位于不同房间；配对门口与通道决定确定性的位置转移 $P$，具体几何见 [task design 第 2.1 节](task-design.md#21-任务配置与实际移动成本)。连通性不随取送进度变化。

每局背包容量为三，初始为空。配送 RM 的逻辑状态即按物品身份记录的 inventory：

$$
I_t(i)\in\{0,1,2\},\qquad
\begin{aligned}
\mathrm{Unpicked}(i)&\iff I(i)=0,\\
\mathrm{Carrying}(i)&\iff I(i)=1,\\
\mathrm{Delivered}(i)&\iff I(i)=2.
\end{aligned}
$$

每件物品恰好满足其中一个属性。向量按 $(A,B,C)$ 排列，初态为 $I_0=(0,0,0)$，目标节点为 $(2,2,2)$；对应的一阶逻辑描述为

$$
\begin{aligned}
I_0&\models
\mathrm{Unpicked}(A)\land\mathrm{Unpicked}(B)\land\mathrm{Unpicked}(C),\\
G&=
\mathrm{Delivered}(A)\land\mathrm{Delivered}(B)\land\mathrm{Delivered}(C).
\end{aligned}
$$

初始位置由配置单独给定，第三件送达即结束 trial，不再要求终止位置。每次移动或交互占一个物理步，原地交互保持位置。令 $c>0$，任务奖励为

$$
r(I,I';x,a,x')=
\begin{cases}
-c,& I\not\models G,\\
0,& I\models G.
\end{cases}
\qquad
R_n=-cT_n.
$$

$T_n$ 包含最后一次送达交互。若 $L_n$ 只数移动，则 $T_n=L_n+6$；首轮筛选的 $-L_n$ 评分见 [task design](task-design.md)。完整记录沿用第 1.3 节的 $D_n$，中断运行另标为不完整记录，不据此产生整局分数或局末更新。

### 4.2 配送 schema 与 RM 转移

两个 action schema 的参数 $i$ 类型为物品：

| Schema | 逻辑前提 | 成功效果 |
|---|---|---|
| $\mathsf{Pick}(i)$ | $\mathrm{Unpicked}(i)$ | $\neg\mathrm{Unpicked}(i)\land\mathrm{Carrying}(i)$ |
| $\mathsf{Deliver}(i)$ | $\mathrm{Carrying}(i)$ | $\neg\mathrm{Carrying}(i)\land\mathrm{Delivered}(i)$ |

绑定对象后得到基本子任务，例如 $u=\mathsf{Pick}(A)$。其他物品的进度不同，同一 $u$ 可以对应不同逻辑状态之间的任务边。Object 实现导航和交互后，实际标签与逻辑前提共同决定是否推进：

$$
\operatorname{Label}(x,a,x';\mathcal T)=
\begin{cases}
\{\mathrm{InteractPick}(i)\},
 & a=\mathsf{interact},\ x=x'=x(\mathsf{Pick}(i)),\\
\{\mathrm{InteractDeliver}(i)\},
 & a=\mathsf{interact},\ x=x'=x(\mathsf{Deliver}(i)),\\
\varnothing,&\text{其余情形}.
\end{cases}
$$

$\mathrm{InteractPick}(i)$ 和 $\mathrm{InteractDeliver}(i)$ 分别表示在取货格或匹配送达格执行了交互，尚不单独断言操作成功。六个交互格互不重合，所以实际标签至多含一个上述命题。移动到目标格仍返回空交互标签。

以局部变量 $\sigma$ 表示 Label 返回的真命题集合，schema 的前提与效果给出

$$
[\delta(I,\sigma)](i)=
\begin{cases}
1,&I(i)=0\ \land\ \mathrm{InteractPick}(i)\in\sigma,\\
2,&I(i)=1\ \land\ \mathrm{InteractDeliver}(i)\in\sigma,\\
I(i),&\text{其余情形}.
\end{cases}
$$

每步按更新前的 $I$ 判断前提，只改变成功取送的物品。移动、无关标签和前提不成立的交互均保持逻辑状态，目标节点吸收。保留完整物品进度时，共有 $3^3=27$ 个逻辑节点、54 条改变进度的边，不把空间坐标复制进各节点。

完成检查采用同一规则：例如，$\operatorname{check}_{\mathsf{Pick}(A)}$ 要求在 A 的取货格交互，并使 A 从未取变为携带。到达该格本身尚未完成子任务。当前 Object 只在前沿允许的目标格交互，成功结果唯一确定 $u$。

### 4.3 程序与候选库

两个候选共享任务信息、基本动作和 Object，只在可调用的程序库及相应 Meta 学习上不同：

| 候选 | 程序库 $\mathcal G$ | 开局选择 |
|---|---|---|
| Grounded | $\{\mathsf{Unigram}\}$ | 直接执行 Unigram。 |
| Abstract | $\{\mathsf{Unigram},\mathsf{Package},\mathsf{Batch}\}$ | Meta 选一次，整局保持所选程序。 |

以下伪代码中，items 是本局三件物品，unpicked 与 carrying 检查对应逻辑属性，all_delivered 检查 $G$。Pick、Deliver 构造基本子任务，execute 使用第 3.4 节的共同接口。

~~~python
def unigram(s):
    while not all_delivered(s):
        s, _ = execute(
            s,
            {Pick(i) for i in items if unpicked(s, i)}
            | {Deliver(i) for i in items if carrying(s, i)}
        )
    return s
~~~

Unigram 每次开放全部符合对象前提的子任务，完成一次后继续。

~~~python
def package(s):
    while not all_delivered(s):
        s, u = execute(
            s, {Pick(i) for i in items if unpicked(s, i)}
        )
        s, _ = execute(s, {Deliver(u.item)})
    return s
~~~

Package 先取到一件，再完成其匹配送达。u.item 读取实际成功子任务中的物品身份，送达后才开始下一轮。

~~~python
def batch(s):
    while any(unpicked(s, i) for i in items):
        s, _ = execute(
            s, {Pick(i) for i in items if unpicked(s, i)}
        )
    while not all_delivered(s):
        s, _ = execute(
            s, {Deliver(i) for i in items if carrying(s, i)}
        )
    return s
~~~

Batch 保留“全部取齐后再配送”的阶段约束，阶段内部顺序由 Object 执行产生。三者可编译为以下任务网络：

| 程序 | 任务网络 | 抽象序列数 |
|---|---|---:|
| Unigram | 各物品仅要求 $\mathsf{Pick}(i)\prec\mathsf{Deliver}(i)$。 | $6!/2^3=90$ |
| Package | 每个物品排列对应一条链，依次完整取送每件物品。 | $3!=6$ |
| Batch | 对所有 $i,j$ 要求 $\mathsf{Pick}(i)\prec\mathsf{Deliver}(j)$。 | $3!\times3!=36$ |

Package 保留六条候选链；将三个取送对作为互不排序的子树会允许交错，不能表达该程序。表中计数是抽象许可集合，具体地图与交互策略还可能排除部分次序。

当前每个细化都恰好包含六次成功调用。$m$ 非空且所有残余网络均已完成时，returned 为真；$m$ 为空表示没有相容细化，属于失败。运行时可以用阶段和绑定压缩 $m$：Package 保留当前待送物品，Batch 保留收集／配送阶段。当前可达状态中这些信息也可由 inventory 恢复，显式程序状态仍用于表达调用与返回。

### 4.4 参数化与算法设置

各局初始逻辑状态、取送规则和目标相同，移除空间信息后的 Meta 输入也相同。因此取 $d=1$、$\mathbf f_n=1$，线性读出化为

$$
Q_n(g)=w_{g,n},\qquad
\mathbf W_n=
(w_{\mathsf{Unigram},n},w_{\mathsf{Package},n},w_{\mathsf{Batch},n})^\top.
$$

这三个标量在所有当前配送布局间共享。Abstract 按第 3.1 节选择程序，并在局末按第 3.4 节更新。令 $\mathbf e_{g_n}\in\mathbb R^3$ 为所选程序的单位向量，$\mathrm{Id}_3$ 为三维单位矩阵，更新算子为

$$
\mathbf W_{n+1}
=\bigl(\mathrm{Id}_3-\alpha_M\mathbf e_{g_n}\mathbf e_{g_n}^{\top}\bigr)\mathbf W_n
+\alpha_M R_n\mathbf e_{g_n}.
$$

默认 $\mathbf W_1=\mathbf0$，有预训练则采用记录的末值。跨局及跨 block 保留规则沿用第 3.4 节；Meta 不读取布局类别、block 名称或距离。[Task design 第 6.1 节](task-design.md#61-一次初始化连续三个-block) 的保留原则相同，其中距离输入的学习对照另待衔接。

共同 Object 的参考策略 $\mu$ 在可通行方向上均匀选择。两个候选使用相同地图 SR 和固定运动参数，每两次成功交互之间的目标集合不变。有限连通地图中，有限 $\beta_O$ 使每个可通行方向有正概率，各阶段目标几乎必然被命中；每次成功交互增加物品进度，因此整局几乎必然终止。正式门位、通道与数值参数仍待固定或校准，见 [PROGRESS](../PROGRESS.md#仍待落实的接口与证据)。

将本节输入及第 4.1 节的回报代入第 3.5 节，即得到 Abstract 的配送生成模型。Grounded 没有在线学习权重，其行为似然直接为

$$
p(D\mid\mathcal T_{1:N},\mathrm{Grounded},\theta_O)
=\prod_{n=1}^N K_{\mathsf{Unigram}}(D_n\mid\mathcal T_n;\theta_O).
$$

### 4.5 单次执行与行为预测

设取送房间为 $A:L_1\to L_2$、$B:L_4\to L_5$、$C:L_7\to L_8$，空背包从 A 的取货格出发。Abstract 的零初值使三个程序各以 $1/3$ 被选中；Grounded 固定使用 Unigram。

三个程序初始都开放三件物品的取货，因此第一步确定性交互，inventory 变为 $(1,0,0)$。编译结构据此得到不同前沿：

| 程序 | 取 A 后的允许子任务 | 内部组织边界 |
|---|---|---|
| Unigram | 送 A、取 B 或取 C。 | 完成一个子任务后继续。 |
| Package | 送 A。 | 完成一对取送后继续。 |
| Batch | 取 B 或取 C。 | 取齐后转入配送阶段。 |

例如，Package 的六条候选链缩为两条以 A 开始的链，下一项均为送 A；完成后才开放 B、C 的取货。每次局部 SR 评分都止于下一次允许交互，表中的内部边界不触发 Meta 重选或学习。送齐后程序返回，计算整局回报并更新所选程序价值。

由该模型得到以下可检验预测：

- **首次取货之前。** 给定同一地图、起点与运动参数，三种程序的路径、物品身份与步数联合分布相同。把起点移到 B 的取货格，固定学习状态下 Meta 概率不变，首次取货却必为 B。
- **首次取货之后。** 程序前沿改变动作概率。一个逐件取送的子任务串可以同时符合 Package 和 Unigram；若完整路径显示取 A 后经过未取的 B 格并直接离开，该轨迹在 Unigram 下概率为零，Package 送 A 时则允许经过。到任何当前允许目标格，下一步都必须交互。
- **改变送达配置。** 固定地图、起点、取货格和运动参数，仅改变送达位置或配对，条件于 Package 的首次取货分布不变，后续成本可以改变。固定 $\mathbf W_n$ 时 Meta 概率仍相同，不同回报再影响后续学习。
- **成对重命名。** 仅重命名物品及匹配目的地，空间轨迹与成本分布不变，交互标签随之改变。该预测依赖程序对所有身份采用相同规则。

这些预测尚须用独立记录和留出布局检验。共享 SR 不保证全局最优配送；成本差距须按相同交互规则计算。程序价值与后续计划的连接见 [cognitive map](cognitive-map.md)。

## 附录

### A. 集合首达推导与三格核对

为推导第 3.3 节，局部记号 $F_Y(x,y)$ 表示从 $x$ 出发、首次在 $y\in Y$ 命中的折扣概率。

$$
F_Y(x,y)=
\mathbb E_\mu[
\gamma_O^{\tau_Y}\mathbf1\{X_{\tau_Y}=y\}\mid X_0=x].
$$

首次命中后对 $Y$ 的后续访问由 $\Psi(y,Y)$ 给出，因此

$$
\Psi(x,Y)=F_Y(x,Y)\Psi(Y,Y),\qquad
H_Y(x)=\Psi(x,Y)[\Psi(Y,Y)]^{-1}\mathbf1.
$$

目标格内 $H_Y(x)=1$，其余格满足 $H_Y(x)=\gamma_O\sum_{x'}P^\mu(x,x')H_Y(x')$。单目标时退化为 $\Psi(x,y)/\Psi(y,y)$。

三格直线的两端都是目标。从中点向任一端移动一步再交互，取 $r_*=1$、$\gamma_O=0.9$，两个动作评分均为 $0.9$，各以 $1/2$ 被选择。持续随机游走的两个目标列相加，则从中点得到 $0.9+0.9^3+\cdots\approx4.737$，额外项来自重访。因此目标列求和不能替代首达评分。

### B. 学习与输入变化的分解

对允许抽象输入变化的线性模型，相邻 trial 的价值差可精确分解为

$$
\begin{aligned}
&Q_{n+1}(\mathbf f_{n+1},g)-Q_n(\mathbf f_n,g)\\
&=(\mathbf w_{g,n+1}-\mathbf w_{g,n})^\top\mathbf f_n
+\mathbf w_{g,n+1}^{\top}(\mathbf f_{n+1}-\mathbf f_n).
\end{aligned}
$$

第一项来自权重学习，第二项来自抽象输入变化。外部状态变化只有进入抽象输入或后续回报，才会沿相应通道影响程序价值。

### C. 程序编译的操作语义

Compile 在抽象状态副本上展开程序，真实环境只由实际基本动作改变。编译规则为

| 程序内容 | 编译规则 |
|---|---|
| 顺序语句与过程调用 | 前一过程返回后才进入后一过程，展开时继承先后约束、参数和返回位置。 |
| execute(s,candidates) | 为每个合格子任务保留备选叶子与后续。在对应分支的状态副本上应用 schema 效果，再展开后续语句。 |
| if | 到达该语句时检验条件，展开相应分支。运行时才确定的条件保留为测试节点。 |
| while | 条件为真时展开一次循环体，再检验条件。有限展开需有终止或进度约束。 |
| 结果绑定与 return | 前者读取成功子任务的对象参数，后者返回调用位置。顶层 return 结束本次 Meta 调用。 |

原程序与编译结构须允许相同的成功子任务串。展开可按需进行，相同后续可共享存储。以下给出条件已展开、调用数有限时的操作语义；一般循环及运行时测试仍须保留相应控制结构，通用编译器尚未实现。

$m$ 保存与执行历史相容的残余任务网络集合。frontier 检查没有未完成前驱且前提成立的调用；advance 根据已完成的 $u$ 保留所有相容后续：

~~~python
def frontier(I, m):
    allowed = set()
    for network in m:
        for call in network.calls:
            if (not network.unfinished_predecessors(call)
                    and holds(I, call.precondition)):
                allowed.add(call.subtask)
    return allowed

def advance(m, u):
    remaining = []
    for network in m:
        for call in network.calls:
            if (call.subtask == u
                    and not network.unfinished_predecessors(call)):
                remaining.append(network.without(call))
    return merge_identical(remaining)
~~~

holds 根据当前 $I$ 检查前提。without 删除已完成调用，保留其余调用间的严格偏序，包括已有的传递约束；merge_identical 合并相同残余网络。实际交互已通过前提和完成检查，advance 不再次施加物理效果。移动保持 $m$，顶层返回遵守原程序的完成条件；配送中等长细化的返回判据见第 4.3 节。

这一定义在执行结果出现后才确定相容细化。若未来模型允许运动前承诺某个隐藏细化，则需另外定义承诺状态及其概率。

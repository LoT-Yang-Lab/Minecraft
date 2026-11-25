# Normative agent

1. **Task.** PDDL defines the task's logical rules; a spatial MDP defines map transitions and navigation costs.
2. **Agent knowledge.** HTNs organize the temporal structure of actions into programs; SR represents spatial connectivity for navigation.
3. **Agent computation.** Learning updates program values; Basic does not learn. All agents use cost-ordered beam search, with default beam width $B=1$.

## 1. Task definition

### 1.1 Grid world with logical rules

The tasks considered here combine grid-world navigation with changes in object state. Success requires satisfying a logical goal: in the delivery task, every item must be delivered to its matched destination, and each delivery requires a preceding collection.

We use PDDL to describe objects, properties, relations, action preconditions and effects, and the task goal. A spatial MDP specifies the grid-cell transitions, rewards and costs used to execute Navigate. The two descriptions share the agent's position: Navigate summarizes a change of location, while the MDP specifies the movements that realize it. The task configuration $\mathcal T$ specifies the objects, rules, layout, initial state, goal and rewards.

**Delivery task.** Deliver A, B and C to goalA, goalB and goalC on a connected map of ten $3\times3$ rooms L0–L9. The agent starts in L0 with capacity for three items. Items and destinations occupy L1–L9; L0 serves as the start and for transit.

### 1.2 PDDL

PDDL (Planning Domain Definition Language) defines a planning domain through a set of action schemas. An initial state and a goal specify a problem within that domain. We use AIMA's mathematical notation, with Init, Goal and Action. [AIMA §11.1, Figs.11.1–11.2, pp.363–365](</Users/qianliyang/Library/CloudStorage/OneDrive-个人/ScienceBooks/AI/4th-Artificial Intelligence A Modern Approach/Chapter 11 - Automated Planning.pdf>)

#### 1.2.1 State

Constants name objects; predicates describe spatial relations, task pairing and delivery progress. Distinct constants denote distinct objects. [AIMA §10.2–10.3, pp.335–341](</Users/qianliyang/Library/CloudStorage/OneDrive-个人/ScienceBooks/AI/4th-Artificial Intelligence A Modern Approach/Chapter 10 - Knowledge Representation.pdf>)

| Category                       | Representation and examples                                                                          | Meaning                                                                                                       |
| ------------------------------ | ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| Constants: objects             | Agent: agent; items: A–C; destinations: goalA–goalC; cells: c0, c1, …; rooms: L0–L9; regions: R1–R3. | The entities referenced by states and action schemas.                                                         |
| Predicate: spatial containment | $\mathrm{In}(\mathrm{c1},\mathrm{L1})$, $\mathrm{In}(\mathrm{L1},\mathrm{R1})$                       | Fixed membership of cells in rooms and rooms in regions.                                                      |
| Predicate: location            | $\mathrm{At}(A,\mathrm{c1})$                                                                         | An object's location. Agent and item locations can change; destination locations remain fixed within a trial. |
| Predicate: pairing             | $\mathrm{Matched}(A,\mathrm{goalA})$                                                                 | The destination assigned to an item, fixed across trials.                                                     |
| Predicates: delivery progress  | $\mathrm{Uncollected}(A)$, $\mathrm{Carrying}(A)$, $\mathrm{Delivered}(A)$                           | Three mutually exclusive stages of one dynamic item property; exactly one holds for each item.                |

A state $s$ records the ground atoms that are currently true. A ground atom applies a single predicate to constants, without variables. These true atoms are called facts; atoms absent from $s$ are false under the closed-world assumption. Action effects update the changing facts, while static facts persist. The changing properties and relations are called fluents.

#### 1.2.2 Fixed task rules

The task rules are shared across trials and assumed known to all agents. They specify item–destination pairing, spatial membership, interaction conditions and task completion.

**Pairing.** Each item must be delivered to its matched destination. The fixed pairings are

$$
\mathrm{Matched}(A,\mathrm{goalA})
\land\mathrm{Matched}(B,\mathrm{goalB})
\land\mathrm{Matched}(C,\mathrm{goalC}).
$$

**Spatial organization.** Each grid cell belongs to one room. Regions R1, R2 and R3 contain rooms L1–L3, L4–L6 and L7–L9, respectively; L0 belongs to no region. The fixed map supplies the cell–room and room–region In facts. Before any trial, also add $\mathrm{In}(z,R)$ whenever $\mathrm{In}(z,L)\land\mathrm{In}(L,R)$ holds. Rooms are connected by paired doorways that teleport the agent directly to the paired doorway's landing cell in the other room; there are no corridor cells.

**当前固定地图。** 二维展示网格为29行×35列，十个3×3房间合计90个可行走格子，其余位置不可通行。
L0中心坐标为`(row=14, col=17)`，按当前地图行列排序的格子编号为34，实验玩家固定从此开始。
每区三个房间两两相连；L0分别连接L1、L4、L7；跨区连接为L2—L6、L3—L8、L5—L9。
共15对门，每个房间恰有三个相邻房间；朝门外按一次方向键到达配对门格，展示距离不计入步数。
图中同色外侧门边线表示配对，细虚线只显示传送关系。具体门格与触发方向以`data/maps/rooms_pddl_001/grid_layout.json`为准。
旧布局的格子编号不能直接套用：固定任务按房间及房内相对位置迁移，批量任务、理论成本与真实执行结果使用新图重新生成。

**Interaction and completion.** The agent can carry all three items. Pickup and delivery follow the action schemas below, and the trial ends when all three items have been delivered.

The fixed Matched and In facts are implicitly included in every state $s$. Init specifies the trial's starting positions and item progress under these shared rules.

#### 1.2.3 Action schema

An action schema specifies an action name, parameters, a precondition and an effect. Preconditions are logical conditions on state facts and bound inputs; effects are conjunctions of positive or negated atoms. Grounding consistently replaces every object parameter with a constant from its declared domain, producing a ground action $u$.

A ground action is applicable in state $s$ when $s\models\operatorname{Precond}(u)$. Evaluate predicates against $s$, equalities using the bound inputs, and connectives by their usual logical meanings. Completing an applicable action gives

$$
s'=\operatorname{Result}(s,u)
=\bigl(s\setminus\operatorname{Del}(u)\bigr)
\cup\operatorname{Add}(u).
$$

$\operatorname{Del}(u)$ contains the atoms negated in the effect; $\operatorname{Add}(u)$ contains those asserted. All other facts persist. [AIMA §11.1, p.363](</Users/qianliyang/Library/CloudStorage/OneDrive-个人/ScienceBooks/AI/4th-Artificial Intelligence A Modern Approach/Chapter 11 - Automated Planning.pdf>)

**Delivery action schemas.** Parameters $i$ and $h$ range over items and destinations, respectively; position parameters range over traversable grid cells $\mathcal Z$.

Navigate also receives execution inputs $R$ and $I=\{i:\mathrm{Carrying}(i)\in s\}$, read from the caller and the starting state. $R=\mathrm{all}$ is the default. A regional call requires its target to lie in $R$; its start may lie outside, allowing approach navigation. The semicolon separates these inputs from the grounded position parameters. $I$ includes every carried item and may be empty.

$$
\begin{aligned}
\operatorname{Action}\bigl(&\mathsf{Navigate}(z_{\rm from},z_{\rm to};R,I),\\
&\text{Precond: }\mathrm{At}(\mathrm{agent},z_{\rm from})\\
&\qquad\land\bigl(R=\mathrm{all}\lor\mathrm{In}(z_{\rm to},R)\bigr),\\
&\text{Effect: }\neg\mathrm{At}(\mathrm{agent},z_{\rm from})
 \land\mathrm{At}(\mathrm{agent},z_{\rm to})\bigr).
\end{aligned}
$$

$$
\begin{aligned}
\operatorname{Action}\bigl(&\mathsf{Pickup}(i,z),\\
&\text{Precond: }\mathrm{Uncollected}(i)
 \land\mathrm{At}(\mathrm{agent},z)\land\mathrm{At}(i,z),\\
&\text{Effect: }\neg\mathrm{Uncollected}(i)
 \land\neg\mathrm{At}(i,z)\land\mathrm{Carrying}(i)\bigr).
\end{aligned}
$$

$$
\begin{aligned}
\operatorname{Action}\bigl(&\mathsf{Deliver}(i,h,z),\\
&\text{Precond: }\mathrm{Carrying}(i)\land\mathrm{Matched}(i,h)
 \land\mathrm{At}(\mathrm{agent},z)\land\mathrm{At}(h,z),\\
&\text{Effect: }\neg\mathrm{Carrying}(i)
 \land\mathrm{Delivered}(i)\land\mathrm{At}(i,z)\bigr).
\end{aligned}
$$

For example, $\mathsf{Pickup}(A,\mathrm{c1})$ is a ground action, applicable only when A is uncollected and both A and the agent are at c1.

**当前 Python 实现与上述定义的对应关系。** 基础动作统一命名为 Navigate、Pickup、Deliver；CollectItem、CollectAll 等高层程序名保持不变。环境只接受上下左右、PICKUP、DELIVER 六种物理动作；PDDL 表征属于 Agent，符号后继不直接修改环境。

- **谓词与状态：** 每个事实用元组表示，如 `("At", "agent", "c34")`、`("Matched", "a", "goala")`、`("Carrying", "a")`。`Domain.facts(state)` 从当前观察生成不可变 `frozenset`，加入任务配对与地图的静态 In 事实，包括格子到区域的包含关系。它是状态的符号视图，不另外维护可变状态。L0 不属于任何区域；省略地图独立构造 Domain 时不生成 In 事实。
- **规则模板：** `ActionSchema(name, parameters, preconditions, add_effects, delete_effects)` 保存含变量的规则；`Domain.schemas` 保存三个模板。`Domain.ground(name, *args)` 代入对象常量后生成 `GroundAction(name, args, preconditions, add_effects, delete_effects)`，前提与效果均已绑定。模板与绑定动作是两个不同概念。
- **检查与推演：** `is_applicable(state, action)` 检查绑定前提；`result(state, action)` 按上述 Result 公式应用删除／添加效果，再返回独立状态字典供规划与理论图使用。二者读取同一份规则。调用方在动作开始时检查一次前提；result 不重复检查。真实执行由环境反馈确认完成，不调用 result 更新盘面。
- **候选：** `candidate_interactions(state)` 给出 Pickup／Deliver 的绑定候选，候选可以在远处，仍需先导航；它们不等同于当前可执行的交互。高层 CollectItem／DeliverItem 目标由 Agent 执行层组织。
- **Deliver 的任务特化：** 本文数学定义与参考 `.pddl` 保留 `Deliver(i,h,z)`。Python 使用 `ground("Deliver", i, z)`，按 `matches[i]` 确定 h，再把 `Matched(i,h)` 与 `At(h,z)` 绑定进前提；最终动作参数记录为 `(i,z)`。这省去确定性重复参数，不省略配对检查，也不进行变量搜索。
- **Navigate 的上下文：** Python 仅绑定起点与终点；R 和 I 从程序与状态读取。区域候选约束保证目标属于 R，区域 SR 在进入区域后限制方向。它们属于执行上下文，不引入额外谓词或动作参数。负载参与空间成本及环境逐步成本。

例如，`domain.schemas["Pickup"]` 是含变量模板，`domain.ground("Pickup", "a", "c22")` 是具体绑定动作。配对来自本局 Problem，地图来自 RoomMap；Representation 组合二者，环境与表征各自使用同一任务配置。

**Agent 的代码组织。** 继承关系是 BaseAgent → BasicAgent → ObjectAgent／LocationAgent。
BaseAgent 创建各实例自己的 Representation，保存成本、随机流、绑定动作队列和执行记录，
执行 Navigate／Pickup／Deliver 及其物理反馈，并提供读取给定图的通用束搜索；
它不定义 CollectItem／DeliverItem，也不默认组合导航与交互。
BasicAgent 加入这两个取送程序、抽象认知图与具体目标绑定，并继承无学习终局结算。
三类 Agent 的搜索节点均包含物品进度与玩家位置；构建每条宏边时立即使用 SR 计算并保存其期望成本，
再调用 BaseAgent 的同一按层束搜索，差异由各自建图约束与搜索终点表达。
Object 与 Location 复用内部取送子程序，覆盖顶层选择并保留各自 Q 更新；其可独立选择的程序仍为 Package／Batch 和 WorkInRegion，
继承内部子程序不增加顶层 CollectItem／DeliverItem 选项。子类通过 `_plan()` 明确给出下一段绑定动作。
Representation 只提供符号与空间知识，环境只执行真实动作。

#### 1.2.4 Initial state and goal

**Initial state.** Init specifies the trial's starting facts, which combine with the fixed facts above to form $s_0$. For an example layout with starting cell c0 in L0:

$$
\begin{aligned}
\operatorname{Init}\bigl(&\mathrm{At}(\mathrm{agent},\mathrm{c0})\\
&\land\mathrm{At}(A,\mathrm{c1})\land\mathrm{At}(B,\mathrm{c4})
 \land\mathrm{At}(C,\mathrm{c7})\\
&\land\mathrm{At}(\mathrm{goalA},\mathrm{c2})
 \land\mathrm{At}(\mathrm{goalB},\mathrm{c5})
 \land\mathrm{At}(\mathrm{goalC},\mathrm{c8})\\
&\land\mathrm{Uncollected}(A)\land\mathrm{Uncollected}(B)
 \land\mathrm{Uncollected}(C)\bigr).
\end{aligned}
$$

**Goal.** The goal $G$ requires all three items to be delivered:

$$
\operatorname{Goal}\bigl(
\mathrm{Delivered}(A)\land\mathrm{Delivered}(B)\land\mathrm{Delivered}(C)
\bigr).
$$

The trial ends at the first state satisfying $s\models G$.

### 1.3 MDP

Executing Navigate requires step-by-step interaction with the environment. For its supplied inputs, this is a spatial MDP $(\mathcal Z,\mathcal A,P,r_{\rm nav},\gamma)$. The state is the current traversable cell $z\in\mathcal Z$ on the map given by $\mathcal T$, starting at $z_{\rm from}$ and terminating on first arrival at $z_{\rm to}$.

$R$ determines the movement range. With $R=\mathrm{all}$, all traversable directions are available. A regional call uses the whole map until entering $R$, then permits only directions whose successor cells satisfy $\mathrm{In}(z',R)$; a call starting inside $R$ is restricted immediately. Write $R_t$ for this active domain and $\mathcal A_{\rm nav}(z;R_t)$ for its available directions. Door transfers are checked by their landing cell; room returns retain the regional restriction, and regional returns release it. Program selection and logical returns take no physical steps.

$\mathcal A$ contains up, down, left and right. Each permitted action follows the map's physical transition $P(z'\mid z,a;\mathcal T)$: movement within a room or direct transfer to a paired doorway's landing cell. Either takes one step. Thus $R$ restricts available moves while preserving their physical transitions.

$I$ determines the carrying cost through its size $|I|$. The one-step reward is

$$
r_{\rm nav}(z,a,z')=
\begin{cases}
r_*-c_{\rm step}-c_{\rm item}|I|,&z'=z_{\rm to},\\
-c_{\rm step}-c_{\rm item}|I|,&z'\ne z_{\rm to}.
\end{cases}
$$

Here $r_*>0$ is the arrival reward, $c_{\rm step}>0$ is the step cost, $c_{\rm item}\ge0$ is the per-item carrying cost, and $\gamma$ is the discount factor.

**Task feedback.** The environment supplies a separate task feedback signal. Each successful Pickup or Deliver earns one point. Every physical step incurs a fixed step cost and a cost proportional to the number of carried items:

$$
r_{n,t}
=
\mathbf1\{\text{successful Pickup or Deliver}\}
-c_{\rm step}
-c_{\rm item}\operatorname{load}(s_{n,t}).
$$

Load is the number of carried items before the action. Navigation's local arrival reward is excluded.

### 1.4 Data structure

Each physical step $t$ in trial $n$ records two aligned descriptions of the same transition:

| Fields | Contents |
|---|---|
| $(z_t,a_t,z_{t+1})$ | Physical record: the movement or interaction $a_t$ and the positions before and after it. |
| $(s_t,u_t,s_{t+1})$ | Logical record: states before and after that physical step, annotated by the executing ground action $u_t$. |

For $N$ completed trials, each linked to its task configuration,

$$
D_n=\bigl((z_{n,t},a_{n,t},z_{n,t+1};s_{n,t},u_{n,t},s_{n,t+1})\bigr)_{t=0}^{T_n-1},
\qquad D=(D_1,\ldots,D_N).
$$

$T_n$ counts physical steps through the final delivery. The annotation $u_t$ retains the action schema name and its bound inputs. Preconditions are checked when that action starts. The same Navigate instance labels all its movements until arrival; Pickup and Deliver each label one interaction step.

Execution logs retain full action inputs. Behavioral inference uses only observed fields and annotations derived from them; internal inputs such as $R$ remain part of the candidate model's interpretation.

**A trial example.** The agent completes each item's collection and delivery in the order A–B–C, using whole-map navigation. Each row aggregates the physical-step records of one ground action from $t$ to completion at $t'$; its successor is $s_{t'}=\operatorname{Result}(s_t,u)$. The state columns show selected facts; omitted facts are retained unless changed by the action. With $R=\mathrm{all}$ and $I$ read from the current state, Navigate to any $z_{\rm to}\in\mathcal Z$ is applicable; the candidate column lists only applicable interactions. The trial stops at $G$ even though navigation remains applicable.

| Current state: $s_t$ | Applicable interactions | Executed action: $u$ | Successor state: $s_{t'}$ |
|---|---|---|---|
| $\mathrm{At}(\mathrm{agent},\mathrm{c0})$<br>$\mathrm{Uncollected}(A)\land\mathrm{At}(A,\mathrm{c1})$ | None | $\mathsf{Navigate}(\mathrm{c0},\mathrm{c1};\mathrm{all},\varnothing)$ | $\mathrm{At}(\mathrm{agent},\mathrm{c1})$<br>$\mathrm{Uncollected}(A)\land\mathrm{At}(A,\mathrm{c1})$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c1})$<br>$\mathrm{Uncollected}(A)\land\mathrm{At}(A,\mathrm{c1})$ | $\mathsf{Pickup}(A,\mathrm{c1})$ | $\mathsf{Pickup}(A,\mathrm{c1})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c1})$<br>$\mathrm{Carrying}(A)$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c1})$<br>$\mathrm{Carrying}(A)$ | None | $\mathsf{Navigate}(\mathrm{c1},\mathrm{c2};\mathrm{all},\{A\})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c2})$<br>$\mathrm{Carrying}(A)$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c2})$<br>$\mathrm{Carrying}(A)$ | $\mathsf{Deliver}(A,\mathrm{goalA},\mathrm{c2})$ | $\mathsf{Deliver}(A,\mathrm{goalA},\mathrm{c2})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c2})$<br>$\mathrm{Delivered}(A)\land\mathrm{At}(A,\mathrm{c2})$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c2})$<br>$\mathrm{Uncollected}(B)\land\mathrm{At}(B,\mathrm{c4})$ | None | $\mathsf{Navigate}(\mathrm{c2},\mathrm{c4};\mathrm{all},\varnothing)$ | $\mathrm{At}(\mathrm{agent},\mathrm{c4})$<br>$\mathrm{Uncollected}(B)\land\mathrm{At}(B,\mathrm{c4})$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c4})$<br>$\mathrm{Uncollected}(B)\land\mathrm{At}(B,\mathrm{c4})$ | $\mathsf{Pickup}(B,\mathrm{c4})$ | $\mathsf{Pickup}(B,\mathrm{c4})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c4})$<br>$\mathrm{Carrying}(B)$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c4})$<br>$\mathrm{Carrying}(B)$ | None | $\mathsf{Navigate}(\mathrm{c4},\mathrm{c5};\mathrm{all},\{B\})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c5})$<br>$\mathrm{Carrying}(B)$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c5})$<br>$\mathrm{Carrying}(B)$ | $\mathsf{Deliver}(B,\mathrm{goalB},\mathrm{c5})$ | $\mathsf{Deliver}(B,\mathrm{goalB},\mathrm{c5})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c5})$<br>$\mathrm{Delivered}(B)\land\mathrm{At}(B,\mathrm{c5})$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c5})$<br>$\mathrm{Uncollected}(C)\land\mathrm{At}(C,\mathrm{c7})$ | None | $\mathsf{Navigate}(\mathrm{c5},\mathrm{c7};\mathrm{all},\varnothing)$ | $\mathrm{At}(\mathrm{agent},\mathrm{c7})$<br>$\mathrm{Uncollected}(C)\land\mathrm{At}(C,\mathrm{c7})$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c7})$<br>$\mathrm{Uncollected}(C)\land\mathrm{At}(C,\mathrm{c7})$ | $\mathsf{Pickup}(C,\mathrm{c7})$ | $\mathsf{Pickup}(C,\mathrm{c7})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c7})$<br>$\mathrm{Carrying}(C)$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c7})$<br>$\mathrm{Carrying}(C)$ | None | $\mathsf{Navigate}(\mathrm{c7},\mathrm{c8};\mathrm{all},\{C\})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c8})$<br>$\mathrm{Carrying}(C)$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c8})$<br>$\mathrm{Carrying}(C)$ | $\mathsf{Deliver}(C,\mathrm{goalC},\mathrm{c8})$ | $\mathsf{Deliver}(C,\mathrm{goalC},\mathrm{c8})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c8})$<br>$\mathrm{Delivered}(C)\land\mathrm{At}(C,\mathrm{c8})$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c8})$<br>$\mathrm{Delivered}(A)$<br>$\mathrm{Delivered}(B)$<br>$\mathrm{Delivered}(C)$ | None | Stop: $G$ holds | — |

## 2. Agent representations

Building on the task definition, this section introduces three forms of knowledge abstraction for learning and planning: programs over PDDL action schemas, successor representations of the spatial MDP, and cognitive maps that integrate the two.

### 2.1 Programs and program libraries

A **program** is a high-level action (HLA) whose **refinements** specify how it can be carried out using action schemas or other HLAs. Each refinement gives a precondition and an ordered list of subtasks. A **program library** stores the programs an agent can independently select and their refinements. Internal subtasks specify the execution of the selected program. Task rules follow Section 1.2. [AIMA §11.4.1, Fig. 11.7](</Users/qianliyang/Library/CloudStorage/OneDrive-个人/ScienceBooks/AI/4th-Artificial Intelligence A Modern Approach/Chapter 11 - Automated Planning.pdf>)

The three agents have different program libraries:

| Agent | Program library | Call boundary |
|---|---|---|
| **Basic** | CollectItem, DeliverItem. | Choose a feasible bound instance at trial onset and after each interaction. |
| **Object-oriented** | Package, Batch. | Choose once at trial onset; return at $G$. |
| **Location-oriented** | WorkInRegion$(\mathrm{R1})$, WorkInRegion$(\mathrm{R2})$, WorkInRegion$(\mathrm{R3})$. | Choose at trial onset and after a regional return. |

Binding an item does not add a program type. Named subtasks inside another program's refinement are internal steps, not additional entries in that agent's library. In particular, CollectAll, DeliverAll and WorkInRoom are internal HLAs.

Each subtask is refined in its starting state, during both execution and search. Navigate inherits $R$ from the caller and reads $I$ from that subtask's starting state; neither input creates an additional choice. Empty Steps return; internal returns resume the parent.

#### 2.1.1 Basic agent

Basic's two programs, CollectItem and DeliverItem, each combine navigation with one interaction:

$$
\begin{aligned}
\operatorname{Refinement}\bigl(&\mathsf{CollectItem}(i),\\
&\text{Precond: }\mathrm{Uncollected}(i)\land\mathrm{At}(i,z_1)
\land\mathrm{At}(\mathrm{agent},z_0)\\
&\qquad\land\bigl(R=\mathrm{all}\lor\mathrm{In}(z_1,R)\bigr),\\
&\text{Steps: }[\mathsf{Navigate}(z_0,z_1;R,I),\ \mathsf{Pickup}(i,z_1)]\bigr).
\end{aligned}
$$

$$
\begin{aligned}
\operatorname{Refinement}\bigl(&\mathsf{DeliverItem}(i),\\
&\text{Precond: }\mathrm{Carrying}(i)\land\mathrm{Matched}(i,h)\\
&\qquad\land\mathrm{At}(h,z_1)\land\mathrm{At}(\mathrm{agent},z_0)\\
&\qquad\land\bigl(R=\mathrm{all}\lor\mathrm{In}(z_1,R)\bigr),\\
&\text{Steps: }[\mathsf{Navigate}(z_0,z_1;R,I),\ \mathsf{Deliver}(i,h,z_1)]\bigr).
\end{aligned}
$$

Here $z_0$ is the agent's current cell; $z_1$ is the item's cell or its matched destination's cell. The item and target bindings remain fixed during execution. CollectItem returns after Pickup establishes $\mathrm{Carrying}(i)$; DeliverItem returns after Deliver establishes $\mathrm{Delivered}(i)$. A Delivered item admits neither program. When these expansions appear inside a larger refinement, they complete an internal step and resume that parent.

#### 2.1.2 Object-oriented agent

Object-oriented selects Package or Batch once at trial onset and executes it until the trial goal holds.

**Package.** Pick up and deliver one item before proceeding to another. Each repetition binds an uncollected item $i$ and retains that binding through both steps:

$$
\operatorname{Refinement}\bigl(\mathsf{Package},\
\text{Precond: }\mathrm{Uncollected}(i),\
\text{Steps: }[\mathsf{CollectItem}(i),\ \mathsf{DeliverItem}(i),\ \mathsf{Package}]\bigr).
$$

$$
\operatorname{Refinement}\bigl(\mathsf{Package},\
\text{Precond: }G,\ \text{Steps: }[]\bigr).
$$

DeliverItem is refined after CollectItem completes, using the updated state and carried-item set. Package returns when $G$ holds.

**Batch.** Pick up every item, then deliver every item. CollectAll and DeliverAll are internal stages of this program:

$$
\operatorname{Refinement}\bigl(\mathsf{Batch},\
\text{Steps: }[\mathsf{CollectAll},\mathsf{DeliverAll}]\bigr).
$$

$$
\operatorname{Refinement}\bigl(\mathsf{CollectAll},\
\text{Precond: }\mathrm{Uncollected}(i),\
\text{Steps: }[\mathsf{CollectItem}(i),\ \mathsf{CollectAll}]\bigr).
$$

$$
\operatorname{Refinement}\bigl(\mathsf{CollectAll},\
\text{Precond: }\neg\exists i\,\mathrm{Uncollected}(i),\
\text{Steps: }[]\bigr).
$$

$$
\operatorname{Refinement}\bigl(\mathsf{DeliverAll},\
\text{Precond: }\mathrm{Carrying}(i),\
\text{Steps: }[\mathsf{DeliverItem}(i),\ \mathsf{DeliverAll}]\bigr).
$$

$$
\operatorname{Refinement}\bigl(\mathsf{DeliverAll},\
\text{Precond: }\neg\exists i\,\mathrm{Carrying}(i),\
\text{Steps: }[]\bigr).
$$

Item order is resolved within each stage. CollectAll returns to Batch, which continues with DeliverAll. Completion of both stages establishes $G$ and ends the Batch call; the stage transition does not select a new program.

**当前 Python 的规划与执行边界。** ObjectAgent 分别用
`build_package_cognitive_map(state)` 和 `build_batch_cognitive_map(state)` 建图；
两者是独立实现，`build_cognitive_map(state, schema=None)` 只负责分派。
两个图均以物品进度和玩家位置为节点，使用 Section 3.2 的按层束搜索规划到 \(G\)。
建图只查询任务与 SR，不抽样、不修改执行状态、Q 或日志；顶层仍在开局由两个共享 Q 选择一次程序。

Package／Batch 的一条搜索边统一为单次 CollectItem 或 DeliverItem，每次真实交互成功后都重新搜索。
Package 有携带物品时只允许送这些物品；无携带物品时才允许取新件。
从标准全未取初态出发，最多同时携带一件，因此取 \(i\) 后下一条边只能送 \(i\)；
程序约束直接由进度表达，不额外保存上一动作。初态已有多件携带物品时先送完它们。
Batch 则在仍有未取物品时只允许取件，无未取物品后才允许送件。
任一交互后若已满足整个部分任务目标，即在该处结束；两种程序到达 \(G\) 的节点都不再展开。

#### 2.1.3 Location-oriented agent

Location-oriented selects among WorkInRegion(R1), WorkInRegion(R2) and WorkInRegion(R3). Each regional program uses WorkInRoom as an internal subtask.

Let $L$ and $R$ denote a room and a region. The derived predicate HasWork states whether a room contains an uncollected item or a destination for a currently carried item:

$$
\begin{aligned}
\mathrm{HasWork}(L)\iff\exists i,z\;\bigl[
&\mathrm{In}(z,L)\land\bigl(
\mathrm{Uncollected}(i)\land\mathrm{At}(i,z)\\
&\quad\lor\mathrm{Carrying}(i)\land
\exists h\,(\mathrm{Matched}(i,h)\land\mathrm{At}(h,z))
\bigr)\bigr].
\end{aligned}
$$

HasWork is evaluated from the current state facts, independently of the agent's position. It is not a stored fluent and does not appear in action effects. Its truth is recomputed after each interaction.

**WorkInRoom$(L)$.** Pick up or deliver an eligible item whose interaction target lies in room $L$, then continue in the same room:

$$
\begin{aligned}
\operatorname{Refinement}\bigl(&\mathsf{WorkInRoom}(L),\\
&\text{Precond: }\mathrm{Uncollected}(i)\land\mathrm{At}(i,z)
\land\mathrm{In}(z,L),\\
&\text{Steps: }[\mathsf{CollectItem}(i),\ \mathsf{WorkInRoom}(L)]\bigr).
\end{aligned}
$$

$$
\begin{aligned}
\operatorname{Refinement}\bigl(&\mathsf{WorkInRoom}(L),\\
&\text{Precond: }\mathrm{Carrying}(i)\land\mathrm{Matched}(i,h)\\
&\qquad\land\mathrm{At}(h,z)\land\mathrm{In}(z,L),\\
&\text{Steps: }[\mathsf{DeliverItem}(i),\ \mathsf{WorkInRoom}(L)]\bigr).
\end{aligned}
$$

$$
\operatorname{Refinement}\bigl(\mathsf{WorkInRoom}(L),\
\text{Precond: }\neg\mathrm{HasWork}(L),\
\text{Steps: }[]\bigr).
$$

The selected subtask determines the target room; its first successful interaction establishes the room commitment. Subsequent subtasks remain in that room until no work remains, including newly enabled deliveries. WorkInRoom then returns to its parent WorkInRegion. Room membership restricts interaction targets; Navigate inherits the parent's regional constraint.

**WorkInRegion$(R)$.** Clear one room at a time until the region has no work:

$$
\begin{aligned}
\operatorname{Refinement}\bigl(&\mathsf{WorkInRegion}(R),\\
&\text{Precond: }\mathrm{HasWork}(L)
\land\mathrm{In}(L,R),\\
&\text{Steps: }[
\mathsf{WorkInRoom}(L),\ \mathsf{WorkInRegion}(R)]\bigr).
\end{aligned}
$$

$$
\operatorname{Refinement}\bigl(\mathsf{WorkInRegion}(R),\
\text{Precond: }\neg\exists L\,(\mathrm{In}(L,R)\land\mathrm{HasWork}(L)),\
\text{Steps: }[]\bigr).
$$

The region binding remains fixed until no room in the region has current work. Regional return permits another program selection unless the trial goal already holds. A destination whose item is still uncollected contributes no current delivery work; collecting that item later may require revisiting a previously cleared room or region. Navigation within a regional call follows [Section 1.3](#13-mdp).

**当前 Python 的规划与执行边界。** LocationAgent 在选定区域后构建单次取送图，
节点同样为 `(进度元组, 玩家位置)`，每条边为区域内目标的一次 CollectItem 或 DeliverItem，
并在建边时保存该区域导航规则下的 SR 成本。构造参数 `beam_width=1` 控制共用束搜索。
区域调用开始时没有房间承诺，首次成功交互才确定房间；该房间仍有动态 HasWork 时，
后续交互目标必须留在该房间，清空后才允许选择本区域其他房间。
搜索终点为任务目标 \(G\) 或所选区域已无当前工作；初始物品位置、目的地位置与进度足以推得本调用可产生的工作，
但区域返回条件仍按每个后继状态的动态 HasWork 判定，不把当前候选目标固定为完成清单。
每次真实取或送完成后重建图、重新搜索并只执行首边；区域未清空时保留当前区域，不重新按 Q 选择区域。

### 2.2 Successor representation

SR summarizes future multistep state visits within a navigation domain $R$: the whole map ($R=\mathrm{all}$) or a task region. Here $R$ indexes the active domain; a regional approach uses the whole-map SR until entry, as specified by $R_t$ in [Section 1.3](#13-mdp). Let $\mathcal A_{\rm nav}(z;R)$ contain the traversable directions that keep movement within this domain, and let $\mu_R$ choose uniformly among them. On the domain's tiles,

$$
P_R^\mu(z,z')=\sum_{a\in\mathcal A_{\rm nav}(z;R)}
\mu_R(a\mid z)P(z'\mid z,a),
\qquad
\Psi_R=(\mathrm{Id}-\gamma P_R^\mu)^{-1}
=\sum_{k=0}^{\infty}\gamma^k(P_R^\mu)^k,
\quad 0<\gamma<1.
$$

$\mathrm{Id}$ is the identity matrix. $\Psi_R(z,z')$ is the expected discounted number of visits to tile $z'$ starting at $z$ under $\mu_R$; different targets share this representation. [Dayan (1993), §3](https://www.gatsby.ucl.ac.uk/~dayan/papers/d93b.pdf#page=4)

**Navigation policy.** A ground Navigate action $u$ supplies its target $z_{\rm to}$ and carried-item set $I$. The shared SR gives the first-arrival readout

$$
h_u(z,a)=
\sum_{z'}P(z'\mid z,a)
\frac{\Psi_R(z',z_{\rm to})}{\Psi_R(z_{\rm to},z_{\rm to})},
$$

for $z\ne z_{\rm to}$. Combining it with the reward in Section 1.3 gives

$$
q(z,a\mid u,R)=
r_*h_u(z,a)
-\left(c_{\rm step}+c_{\rm item}|I|\right)
\frac{1-\gamma h_u(z,a)}{1-\gamma}.
$$

Here $h_u$ discounts first arrival from the successor cell; the second term sums discounted movement costs through arrival. A move directly reaching the target has score $r_*-c_{\rm step}-c_{\rm item}|I|$.

The navigation policy $\pi_{\rm nav}$ selects a maximum-scoring permitted direction:

$$
a\in\operatorname*{arg\,max}_{a'\in\mathcal A_{\rm nav}(z;R)}
q(z,a'\mid u,R).
$$

Ties are selected uniformly; all other directions have probability zero. Recompute scores at each cell using the active domain $R_t$ from Section 1.3. The SR predicts the reference policy in that domain; actual movement follows this greedy policy. Shared navigation parameters are $\theta_O=(r_*,\gamma)$, with task costs supplied by the environment.

Navigate returns on arrival, after which the program executes its specified Pickup or Deliver. If already at the target, navigation takes no step; interaction still takes one. Passing another interaction cell does not change the bound target.

### 2.3 Cognitive map

**认知图描述由任务规则和 Agent 程序库决定的程序边界状态连接。** 对当前三类 Agent 的运行搜索图，
节点为 \(v=(x,z)\)，其中 \(x=(p_A,p_B,p_C)\) 是物品进度，\(z\) 是玩家格子。
进度 0、1、2 分别表示 Uncollected、Carrying、Delivered。
每条边是绑定对象的 \(\mathsf{CollectItem}(i)\) 或 \(\mathsf{DeliverItem}(i)\)，
使对应物品进度由 0 变 1 或由 1 变 2，同时将玩家位置推进到物品或配对目的地。
相同进度下的位置不同，就属于不同搜索节点；从本次真实初态展开可达情况，目标节点不再扩展。

当前 Python 使用元组邻接表：键为 `(进度元组, 玩家位置)`，
值为 `(程序名, 物品名, 后继节点, 成本)` 四元组列表，进度中的物品顺序按名称排序。
入口为 `graph = build_cognitive_map(state)`，每条宏边生成时立即由 SR 计算成本并写入边。
搜索器直接读取图中的后继和成本，不再接收独立成本表或位置上下文。
供保存和画图的节点／边字典由分析导出层生成，不要求运行图保存一份完整状态字典。

任务的 PDDL 状态仍包含位置、配对等事实；在一个固定任务中，其他对象位置与配对由任务配置提供。
准备真实执行一个宏动作时，才把它展开为 Navigate 加一次 Pickup 或 Deliver。
搜索图已经区分空间位置，成本由相应源节点的进度、位置和任务布局确定。

Object-oriented 与 Location-oriented 还受其所选程序、未完成子任务和对象／房间承诺约束；
Object-oriented 的两个运行图及 Location-oriented 的区域内运行图均采用上述带位置、带权值的邻接表。
Package／Batch 每边均完成一次取或送，分别通过上述程序约束限定完整事件顺序。
Location-oriented 每边也只完成一次取或送，通过区域内目标及房间承诺限定合法顺序，
搜索到区域无动态 HasWork 或任务目标。下表区分运行图与用于汇总的进度显示投影；
既有 Location 区域调用显示图不等同于当前单次交互搜索图；其规模对应原图注的任务族。
当前固定地图下的单题图与批量结果分别由Location第1步和第3→2→4→5→6步生成，覆盖数值以新批次摘要为准。

| Agent | Cognitive-map structure in the delivery task |
|---|---|
| **Basic** | 标准三物品任务的**进度投影为 27 个节点、54 条 CollectItem／DeliverItem 边**；实际搜索图还区分玩家位置，其大小由本题可达状态决定。 |
| **Object-oriented** | 两程序分别构建保留位置的单次交互图。标准Package运行图 **25节点／27边**，进度投影 **20节点／24边**，另可仅作显示压缩为Paired **8节点／12边**；Batch运行图 **25节点／36边**，进度投影 **15节点／24边**。 |
| **Location-oriented** | 运行图保留位置，每边为一次 CollectItem／DeliverItem；下方循环布局的既有区域调用显示投影有 **17 个调用边界进度节点、27 条区域调用边**，每条显示边跨越完整 WorkInRegion 调用。该显示规模不是单次交互搜索图的规模。 |

Basic 的每条宏边在执行时展开为导航和一次交互。
Object-oriented 主图只显示理论。Package为一行两列，左侧Paired面板有8节点／12条橙色边，每边跨越同件取送两个内部宏动作，
仅是图的压缩显示，不进入搜索；右侧Expanded面板突出20个活跃节点／24条合法边。
Expanded及Batch单面板均以完整基础规则的27节点／54条单次交互边为背景，
Batch突出15个活跃节点／24条合法边；蓝色表示CollectItem（0→1），橙色表示DeliverItem（1→2）。
浅灰节点与边表示基础规则允许、当前程序未启用的部分，不表示观察匹配或缺失。
绘图仅使用已保存的理论边，观察与差异分析数据继续保留，主图不展示。
Location 第1步主图为一行三列：左列在27节点／54边的浅灰基础背景上突出本题全部合法C／D子图，Collect蓝色、Deliver橙色；
中列与左列的节点、边、坐标及浅灰背景完全相同，仅将活跃边按动作交互目标所属区域着色，R1绿色、R2蓝色、R3橙色；
右列为完整WorkInRegion区域调用理论图，使用相同区域配色。三列均显示全部合法理论边，不读取实际路径。
Basic 图按进度合并位置后得到用于跨任务汇总的纯进度投影，27／54 是此投影的规模。
实际搜索使用含位置的节点和 SR 边成本；其他程序的压缩步骤仍保留其执行含义。
成本定义见 [Section 3.2](#32-planning)。

**区域调用显示图。** 节点记录调用边界的进度；每条边包含接近导航及内部所有房间调用，直到该区域无当前工作。
其时间尺度跨越多条运行搜索边，节点和边数只适用于既有图示布局；图未因本次搜索实现调整而重绘。
运行时位置仍参与搜索节点和成本计算；布局与可达性细节见图注。

**Action schemas alone.** Without program refinements, applicable ground Navigate, Pickup and Deliver actions directly connect task states. Position remains explicit: Navigate changes the agent's cell while preserving item progress; Pickup and Deliver change progress only at their required interaction cells. This defines a transition graph without imposing a choice policy or compulsory interaction.

![Program-organized progress graphs and an action-schema graph in two panels](figures/task-cognitive-maps-horizontal.png)

**图：任务状态与认知图。** **A，左侧**，只使用基础 schema 的局部任务状态图把三个格子与 A 的三种进度组合，B/C 保持未取；蓝色双向箭头是 Navigate，另外两类箭头是在指定格子执行的 Pickup 和 Deliver。**B，右侧**，显示三类程序库下的进度投影；三类 Agent 的实际搜索图均包含玩家位置，显示图省略位置。箭头均指向进度增加的方向。Object 边是 Package 或 Batch 内部片段，Location 显示边跨越一次完整 WorkInRegion 调用，与其单次 C／D 运行搜索边的时间尺度不同。本轮未重绘此图。节点为白色圆点，边颜色按图例区分动作或程序。参见[完整图注与核验记录](figures/cognitive-map-comparison-caption.md)。

## 3. Agent computation

Learning updates program values for Object-oriented and Location-oriented; Basic does not learn. Q governs program selection; policy-evaluated costs govern search.
默认束宽 \(B=1\) 下，Basic／Package／Batch／Location-oriented 均在各自程序约束内比较下一次取或送的成本。

### 3.1 Learning

Learning changes program-selection preferences across trials. Basic does not learn program values. Object-oriented and Location-oriented agents maintain one scalar value $Q_n(g)$ per selectable program, held fixed throughout trial $n$.

| Agent | Program selection | Learned values |
|---|---|---|
| **Basic** | Choose feasible CollectItem or DeliverItem instances using the cost-based search in Section 3.2. | None. |
| **Object-oriented** | Choose Package or Batch once at trial onset and retain it until completion. | Two program values. |
| **Location-oriented** | Choose WorkInRegion at trial onset and after each regional return, until the trial ends. | Three regional values. |

**Program selection.** For the two learning agents, let $k=1,\ldots,K_n$ index program calls and $\mathcal A_{n,k}$ denote the currently available programs. Object-oriented always chooses between Package and Batch. Location-oriented chooses among regions satisfying

$$
\exists L\,\bigl(\mathrm{In}(L,R)\land\mathrm{HasWork}(L)\bigr),
$$

excluding the just-ended region. No region is excluded at trial onset; earlier regions may become available again after new collections. Selection follows

$$
\pi_M(g\mid Q_n,\mathcal A_{n,k})
=
\frac{\exp\{\beta_M Q_n(g)\}}
{\sum_{h\in\mathcal A_{n,k}}\exp\{\beta_M Q_n(h)\}},
\qquad g\in\mathcal A_{n,k},
$$

where finite $\beta_M\ge0$ controls selection sensitivity. Within a trial, probabilities can change as the available set changes, although $Q_n$ remains fixed. Internal item, room and phase completions only advance the active program.

**Return attribution.** The environment supplies the feedback defined in [Section 1.3](#13-mdp). $R_n(g)$ is the sum of this feedback over all physical steps executed under program $g$ during trial $n$. Package or Batch receives the entire trial return. A regional program receives the feedback from its approach navigation and within-region execution; repeated visits are added together. Each step is credited once, without averaging by duration or number of calls.

**Trial-end update.** Let $\mathcal U_n=\{g_{n,k}:1\le k\le K_n\}$ contain the programs used during trial $n$. After successful completion, each used program receives one Rescorla–Wagner update, with learning rate $0\le\alpha_M\le1$. [Rescorla & Wagner (1972)](https://www.columbia.edu/~rk566/Session4/Theory%20of%20Pavlovian%20Conditioning.pdf)

$$
Q_{n+1}(g)=
\begin{cases}
Q_n(g)+\alpha_M\bigl[R_n(g)-Q_n(g)\bigr],
&g\in\mathcal U_n,\\
Q_n(g),&g\notin\mathcal U_n.
\end{cases}
$$

All updates use the same frozen $Q_n$, with no successor-value bootstrap. A regional return triggers reselection but no value update.

For example, a trial may call R1 → R2 → R3 → R1. The returns from both R1 calls are added to form $R_n(\mathsf{WorkInRegion}(R1))$; its Q is updated once at trial end. R2 and R3 are also each updated once. Regional Q therefore learns the total net return attributed to that region in a trial in which it was used.

Values start at $Q_1(g)=0$ and persist across trials and blocks within a training sequence. The two task-design sequences initialize separately. Interrupted trials do not trigger an update. Planning tests do not update Q. Likelihoods are specified in [system identification](system-identification.md#32-把行为生成与学习更新绑定起来); behavioral predictions are given in [task design](task-design.md#32-连续学习与外部预测).

### 3.2 Planning

All agents search the [cognitive map](#23-cognitive-map) using **cost-ordered beam search**.

**搜索成本。** 对一个固定任务，设 Basic／Package／Batch／Location-oriented 的搜索边 \(e:(x,z)\to(x',z')\)，
其中任务配置给出物品、目的地位置和配对，\(z'\) 是该宏动作绑定的目标格子。
建边时按 Section 2.2 的 SR 导航策略预测移动步数，并加上末尾一次取／送交互，得到

$$
c(e)=
\left(c_{\rm step}+c_{\rm item}\operatorname{load}(x)\right)
\left(\mathbb E_{\pi_{\rm nav}}[T(z,z')]+1\right).
$$

负载由源进度 \(x\) 中值为 1 的物品数确定；目标由该边绑定的物品及程序确定。
成本保存在边上，后继节点的位置为目标格子。并列导航方向按策略取期望；
取送奖励及导航内部到达奖励均不计入搜索成本。区域程序仍按 Section 1.3 使用相应的导航范围。

**Package的合法边。** 在未满足目标的节点，若 \(\operatorname{load}(x)>0\)，只生成 \(p_i=1\) 的DeliverItem边；
否则只生成 \(p_i=0\) 的CollectItem边。每条边均使用上述单段成本，送件时的负载由该送件边的源进度重新确定。
标准三物品Package只有6种完整取送顺序，Batch有36种先全取后全送顺序；每条完整计划均含6条单次交互边。
不剪枝时，拆分边保留相同合法顺序和累计成本，因此对应程序约束内最优不变；
有限束宽的筛选粒度已改变，不能据此认为 \(B=1\) 的行为不变。
Package若需在选择取件对象时考虑后续送达成本，应增大束宽；默认 \(B=1\) 只比较下一次边的成本。

**Location 的合法边与终点。** 只生成交互目标位于当前区域的边；已有房间承诺且该房间仍有 HasWork 时，
只允许该房间的边，否则可选择本区域任一有工作的房间。调用开始时不预先承诺房间；
搜索中的首次交互后按其目标房间继续展开，真实执行在该交互成功后建立承诺。
每个后继状态重新计算 HasWork，包含取件后新启用的送件工作；任务目标 \(G\) 或区域无当前工作时停止展开。

**搜索算法。** 三类 Agent 复用 BaseAgent 的同一束搜索，每条候选记录为 \((v,\pi,C)\)：当前图节点、
已选宏动作序列和累计成本；玩家位置已包含在节点 \(v\) 中，无须另外传递位置上下文。
初始节点来自当前真实进度与位置，累计成本为 0。以搜索图边数作为深度，
其中 Basic／Package／Batch／Location-oriented 的一边均包含一次交互。
每一轮展开当前层的全部活跃候选，沿图中的带权边生成下一层候选，累计成本为

$$
C'=C+c(e).
$$

同一轮的下一层候选全部生成后，再按累计成本保留最低的 \(B\) 条候选路径，
不同深度的候选不混合剪枝。实现中的堆只用于同层前 \(B\) 条选择；
相对容差 \(10^{-12}\)、绝对容差 0 范围内的并列候选均匀随机选择。
刚到达目标的候选也先参与所在层的筛选；被保留的目标路径单独收集，
不再扩展，也不与后续层的活跃候选竞争束宽；
搜索结束后返回已收集目标路径中累计成本最低者。
Basic 与 Object-oriented 搜索到 \(G\)；Location-oriented 搜索到 \(G\) 或当前区域无动态 HasWork。
三类 Agent 均只执行找到的计划的第一条边，在每次真实取或送完成后重新建图与规划，
下一次导航和交互根据当前真实反馈绑定。Location 的区域尚未清空时不重新选择区域；
区域返回仅触发下一次区域选择，Q 仍保持整局冻结。
同一节点的不同到达路径分别保留，不增加按节点去重的 visited 规则。

默认 \(B=1\) 对应当前图边尺度上的局部成本选择；有限束宽不保证全局最优。
\(B=\infty\)（Python 的 `beam_width=None`）表示在当前有限有向无环图上按层不剪枝，
收集各深度的合法目标路径后选取累计成本最低者，因此仍可作为本任务的全局最优比较。

**执行日志的尺度。** Object／Location 的 `decisions` 每次实际 CollectItem／DeliverItem 各记一条，
候选 `cost` 就是该搜索边的单段SR成本，不再重复保存 `search_cost`。
每次决策均为新搜索，保留 `replanned=True`；`planning` 保存最近完整计划。

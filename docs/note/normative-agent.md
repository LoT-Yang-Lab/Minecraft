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
| Constants: objects             | Agent: agent; items: A–C; destinations: goalA–goalC; cells: c0, c1, …; rooms: L0–L9; regions: $\Lambda_1$, $\Lambda_2$, $\Lambda_3$. | The entities referenced by states and action schemas.                                                         |
| Predicate: spatial containment | $\mathrm{In}(\mathrm{c1},\mathrm{L1})$, $\mathrm{In}(\mathrm{L1},\Lambda_1)$                       | Fixed membership of cells in rooms and rooms in regions.                                                      |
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

**Spatial organization.** Write $L_i$ for room $i$ and $\Lambda_j$ for the set of rooms in region $j$: $\Lambda_1=\{L_1,L_2,L_3\}$, $\Lambda_2=\{L_4,L_5,L_6\}$ and $\Lambda_3=\{L_7,L_8,L_9\}$. The start room $L_0$ lies outside all three sets. The map supplies $\mathrm{In}(z,L)$ for the unique room containing each cell $z$, and $\mathrm{In}(L,\Lambda_j)$ when $L\in\Lambda_j$. Before any trial, derive $\mathrm{In}(z,\Lambda_j)$ when both facts hold. Rooms are connected by paired doorways that teleport the agent directly to the paired doorway's landing cell in the other room; there are no corridor cells.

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

Navigate also receives execution inputs $\Lambda$ and $I=\{i:\mathrm{Carrying}(i)\in s\}$, read from the caller and the starting state. $\Lambda=\mathrm{all}$ is the default. A regional call supplies one of the three room sets, $\Lambda=\Lambda_j$. Its target cell must belong to a room in this set. Its starting cell may lie outside those rooms. The semicolon separates these inputs from the grounded position parameters. $I$ includes every carried item and may be empty.

$$
\begin{aligned}
\operatorname{Action}\bigl(&\mathsf{Navigate}(z_{\rm from},z_{\rm to};\Lambda,I),\\
&\text{Precond: }\mathrm{At}(\mathrm{agent},z_{\rm from})\\
&\qquad\land\bigl(\Lambda=\mathrm{all}\lor\mathrm{In}(z_{\rm to},\Lambda)\bigr),\\
&\text{Effect: }\neg\mathrm{At}(\mathrm{agent},z_{\rm from})
 \land\mathrm{At}(\mathrm{agent},z_{\rm to})\bigr).
\end{aligned}
$$

$$
\begin{aligned}
\operatorname{Action}\bigl(&\mathsf{Collect}(i,z),\\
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

For example, $\mathsf{Collect}(A,\mathrm{c1})$ is a ground action, applicable only when A is uncollected and both A and the agent are at c1.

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

$\Lambda$ determines the movement range. With $\Lambda=\mathrm{all}$, all traversable directions are available. A regional call uses the whole map until entering $\Lambda$, then permits only directions whose successor cells satisfy $\mathrm{In}(z',\Lambda)$; a call starting inside $\Lambda$ is restricted immediately. Write $\Lambda_t$ for this active domain and $\mathcal A_{\rm nav}(z;\Lambda_t)$ for its available directions. Door transfers are checked by their landing cell; room returns retain the regional restriction, and regional returns release it. Program selection and logical returns take no physical steps.

$\mathcal A$ contains up, down, left and right. Each permitted action follows the map's physical transition $P(z'\mid z,a;\mathcal T)$: movement within a room or direct transfer to a paired doorway's landing cell. Either takes one step. Thus $\Lambda$ restricts available moves while preserving their physical transitions.

$I$ determines the carrying cost through its size $|I|$. The one-step reward is

$$
r_{\rm nav}(z,a,z')=
\begin{cases}
r_*-c_{\rm step}-c_{\rm item}|I|,&z'=z_{\rm to},\\
-c_{\rm step}-c_{\rm item}|I|,&z'\ne z_{\rm to}.
\end{cases}
$$

Here $r_*>0$ is the arrival reward, $c_{\rm step}>0$ is the step cost, $c_{\rm item}\ge0$ is the per-item carrying cost, and $\gamma$ is the discount factor.

### 1.4 Task reward

Each successful Collect or Deliver earns one point. Every physical step, including an interaction or a door transfer, incurs the fixed cost $c_{\rm step}>0$ and a carrying cost $c_{\rm item}\geq 0$ per item held immediately before the action. The environment applies the same reward rule to every agent. In trial $n$,

$$
r_{n,t}
=
\mathbf{1}\{\text{successful Collect or Deliver at step }t\}
-c_{\rm step}
-c_{\rm item}\operatorname{load}(s_{n,t}),
\qquad
\operatorname{load}(s_{n,t})
=\#\{i:\mathrm{Carrying}(i)\in s_{n,t}\}.
$$

For a single trial record $D_n$ with $T_n$ physical steps, the undiscounted task return is

$$
R(D_n)=R_n=\sum_{t=0}^{T_n-1}r_{n,t}.
$$

A completed trial earns six interaction points. Writing $J_n$ for its accumulated step and carrying costs gives $R(D_n)=6-J_n$. Reward parameters are fixed across layouts and blocks. The arrival reward $r_*$ enters the local navigation calculation in [Section 1.3](#13-mdp) only.

![Task reward during collection, a loaded move, and delivery](figures/task-reward-three-steps.png)

**Task reward over three physical steps.** Suppose A is collected, carried one step and delivered. The two interactions earn two points. All three actions incur the step cost and the last two incur the one-item carrying cost. The return over this illustrative fragment is $2-3c_{\rm step}-2c_{\rm item}$.

### 1.5 Data structure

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

$T_n$ counts physical steps through the final delivery. The annotation $u_t$ retains the action schema name and its bound inputs. Preconditions are checked when that action starts. The same Navigate instance labels all its movements until arrival; Collect and Deliver each label one interaction step.

Execution logs retain full action inputs. Behavioral inference uses only observed fields and annotations derived from them; internal inputs such as $\Lambda$ remain part of the candidate model's interpretation.

**A trial example.** The agent completes each item's collection and delivery in the order A–B–C, using whole-map navigation. Each row aggregates the physical-step records of one ground action from $t$ to completion at $t'$; its successor is $s_{t'}=\operatorname{Result}(s_t,u)$. The state columns show selected facts; omitted facts are retained unless changed by the action. With $\Lambda=\mathrm{all}$ and $I$ read from the current state, Navigate to any $z_{\rm to}\in\mathcal Z$ is applicable; the candidate column lists only applicable interactions. The trial stops at $G$ even though navigation remains applicable.

| Current state: $s_t$ | Applicable interactions | Executed action: $u$ | Successor state: $s_{t'}$ |
|---|---|---|---|
| $\mathrm{At}(\mathrm{agent},\mathrm{c0})$<br>$\mathrm{Uncollected}(A)\land\mathrm{At}(A,\mathrm{c1})$ | None | $\mathsf{Navigate}(\mathrm{c0},\mathrm{c1};\mathrm{all},\varnothing)$ | $\mathrm{At}(\mathrm{agent},\mathrm{c1})$<br>$\mathrm{Uncollected}(A)\land\mathrm{At}(A,\mathrm{c1})$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c1})$<br>$\mathrm{Uncollected}(A)\land\mathrm{At}(A,\mathrm{c1})$ | $\mathsf{Collect}(A,\mathrm{c1})$ | $\mathsf{Collect}(A,\mathrm{c1})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c1})$<br>$\mathrm{Carrying}(A)$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c1})$<br>$\mathrm{Carrying}(A)$ | None | $\mathsf{Navigate}(\mathrm{c1},\mathrm{c2};\mathrm{all},\{A\})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c2})$<br>$\mathrm{Carrying}(A)$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c2})$<br>$\mathrm{Carrying}(A)$ | $\mathsf{Deliver}(A,\mathrm{goalA},\mathrm{c2})$ | $\mathsf{Deliver}(A,\mathrm{goalA},\mathrm{c2})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c2})$<br>$\mathrm{Delivered}(A)\land\mathrm{At}(A,\mathrm{c2})$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c2})$<br>$\mathrm{Uncollected}(B)\land\mathrm{At}(B,\mathrm{c4})$ | None | $\mathsf{Navigate}(\mathrm{c2},\mathrm{c4};\mathrm{all},\varnothing)$ | $\mathrm{At}(\mathrm{agent},\mathrm{c4})$<br>$\mathrm{Uncollected}(B)\land\mathrm{At}(B,\mathrm{c4})$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c4})$<br>$\mathrm{Uncollected}(B)\land\mathrm{At}(B,\mathrm{c4})$ | $\mathsf{Collect}(B,\mathrm{c4})$ | $\mathsf{Collect}(B,\mathrm{c4})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c4})$<br>$\mathrm{Carrying}(B)$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c4})$<br>$\mathrm{Carrying}(B)$ | None | $\mathsf{Navigate}(\mathrm{c4},\mathrm{c5};\mathrm{all},\{B\})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c5})$<br>$\mathrm{Carrying}(B)$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c5})$<br>$\mathrm{Carrying}(B)$ | $\mathsf{Deliver}(B,\mathrm{goalB},\mathrm{c5})$ | $\mathsf{Deliver}(B,\mathrm{goalB},\mathrm{c5})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c5})$<br>$\mathrm{Delivered}(B)\land\mathrm{At}(B,\mathrm{c5})$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c5})$<br>$\mathrm{Uncollected}(C)\land\mathrm{At}(C,\mathrm{c7})$ | None | $\mathsf{Navigate}(\mathrm{c5},\mathrm{c7};\mathrm{all},\varnothing)$ | $\mathrm{At}(\mathrm{agent},\mathrm{c7})$<br>$\mathrm{Uncollected}(C)\land\mathrm{At}(C,\mathrm{c7})$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c7})$<br>$\mathrm{Uncollected}(C)\land\mathrm{At}(C,\mathrm{c7})$ | $\mathsf{Collect}(C,\mathrm{c7})$ | $\mathsf{Collect}(C,\mathrm{c7})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c7})$<br>$\mathrm{Carrying}(C)$ |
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
| **Location-oriented** | WorkInRegion$(\Lambda_1)$, WorkInRegion$(\Lambda_2)$, WorkInRegion$(\Lambda_3)$. | Choose at trial onset and after a regional return. |

Binding an item does not add a program type. Named subtasks inside another program's refinement are internal steps, not additional entries in that agent's library. In particular, CollectAll, DeliverAll and WorkInRoom are internal HLAs.

Each subtask is refined in its starting state, during both execution and search. Navigate inherits $\Lambda$ from the caller and reads $I$ from that subtask's starting state; neither input creates an additional choice. Empty Steps return; internal returns resume the parent.

#### 2.1.1 Basic agent

Basic's two programs, CollectItem and DeliverItem, each combine navigation with one interaction:

$$
\begin{aligned}
\operatorname{Refinement}\bigl(&\mathsf{CollectItem}(i),\\
&\text{Precond: }\mathrm{Uncollected}(i)\land\mathrm{At}(i,z_1)
\land\mathrm{At}(\mathrm{agent},z_0)\\
&\qquad\land\bigl(\Lambda=\mathrm{all}\lor\mathrm{In}(z_1,\Lambda)\bigr),\\
&\text{Steps: }[\mathsf{Navigate}(z_0,z_1;\Lambda,I),\ \mathsf{Collect}(i,z_1)]\bigr).
\end{aligned}
$$

$$
\begin{aligned}
\operatorname{Refinement}\bigl(&\mathsf{DeliverItem}(i),\\
&\text{Precond: }\mathrm{Carrying}(i)\land\mathrm{Matched}(i,h)\\
&\qquad\land\mathrm{At}(h,z_1)\land\mathrm{At}(\mathrm{agent},z_0)\\
&\qquad\land\bigl(\Lambda=\mathrm{all}\lor\mathrm{In}(z_1,\Lambda)\bigr),\\
&\text{Steps: }[\mathsf{Navigate}(z_0,z_1;\Lambda,I),\ \mathsf{Deliver}(i,h,z_1)]\bigr).
\end{aligned}
$$

Here $z_0$ is the agent's current cell; $z_1$ is the item's cell or its matched destination's cell. The item and target bindings remain fixed during execution. CollectItem returns after Collect establishes $\mathrm{Carrying}(i)$; DeliverItem returns after Deliver establishes $\mathrm{Delivered}(i)$. A Delivered item admits neither program. When these expansions appear inside a larger refinement, they complete an internal step and resume that parent.

#### 2.1.2 Object-oriented agent

Object-oriented selects Package or Batch once at trial onset and executes it until the trial goal holds.

**Package.** Collect and deliver one item before proceeding to another. Each repetition binds an uncollected item $i$ and retains that binding through both steps:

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

**Batch.** Collect every item, then deliver every item. CollectAll and DeliverAll are internal stages of this program:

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

#### 2.1.3 Location-oriented agent

Location-oriented selects among $\mathsf{WorkInRegion}(\Lambda_1)$, $\mathsf{WorkInRegion}(\Lambda_2)$ and $\mathsf{WorkInRegion}(\Lambda_3)$. Each regional program uses WorkInRoom as an internal subtask.

Let $L$ and $\Lambda$ denote a room and a region. The derived predicate HasWork states whether a room contains an uncollected item or a destination for a currently carried item:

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

**WorkInRoom$(L)$.** Collect or deliver an eligible item whose interaction target lies in room $L$, then continue in the same room:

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

**WorkInRegion$(\Lambda)$.** Clear one room at a time until the region has no work:

$$
\begin{aligned}
\operatorname{Refinement}\bigl(&\mathsf{WorkInRegion}(\Lambda),\\
&\text{Precond: }\mathrm{HasWork}(L)
\land\mathrm{In}(L,\Lambda),\\
&\text{Steps: }[
\mathsf{WorkInRoom}(L),\ \mathsf{WorkInRegion}(\Lambda)]\bigr).
\end{aligned}
$$

$$
\operatorname{Refinement}\bigl(\mathsf{WorkInRegion}(\Lambda),\
\text{Precond: }\neg\exists L\,(\mathrm{In}(L,\Lambda)\land\mathrm{HasWork}(L)),\
\text{Steps: }[]\bigr).
$$

The region binding remains fixed until no room in the region has current work. Regional return permits another program selection unless the trial goal already holds. A destination whose item is still uncollected contributes no current delivery work; collecting that item later may require revisiting a previously cleared room or region. Navigation within a regional call follows [Section 1.3](#13-mdp).

### 2.2 Successor representation

SR summarizes future multistep state visits within a navigation domain $\Lambda$: the whole map ($\Lambda=\mathrm{all}$) or a task region. Here $\Lambda$ indexes the active domain; a regional approach uses the whole-map SR until entry, as specified by $\Lambda_t$ in [Section 1.3](#13-mdp). Let $\mathcal A_{\rm nav}(z;\Lambda)$ contain the traversable directions that keep movement within this domain, and let $\mu_\Lambda$ choose uniformly among them. On the domain's tiles,

$$
P_\Lambda^\mu(z,z')=\sum_{a\in\mathcal A_{\rm nav}(z;\Lambda)}
\mu_\Lambda(a\mid z)P(z'\mid z,a),
\qquad
\Psi_\Lambda=(\mathrm{Id}-\gamma P_\Lambda^\mu)^{-1}
=\sum_{k=0}^{\infty}\gamma^k(P_\Lambda^\mu)^k,
\quad 0<\gamma<1.
$$

$\mathrm{Id}$ is the identity matrix. $\Psi_\Lambda(z,z')$ is the expected discounted number of visits to tile $z'$ starting at $z$ under $\mu_\Lambda$; different targets share this representation. [Dayan (1993), §3](https://www.gatsby.ucl.ac.uk/~dayan/papers/d93b.pdf#page=4)

**Navigation policy.** A ground Navigate action $u$ supplies its target $z_{\rm to}$ and carried-item set $I$. The shared SR gives the first-arrival readout

$$
h_u(z,a)=
\sum_{z'}P(z'\mid z,a)
\frac{\Psi_\Lambda(z',z_{\rm to})}{\Psi_\Lambda(z_{\rm to},z_{\rm to})},
$$

for $z\ne z_{\rm to}$. Combining it with the reward in Section 1.3 gives

$$
q(z,a\mid u,\Lambda)=
r_*h_u(z,a)
-\left(c_{\rm step}+c_{\rm item}|I|\right)
\frac{1-\gamma h_u(z,a)}{1-\gamma}.
$$

Here $h_u$ discounts first arrival from the successor cell; the second term sums discounted movement costs through arrival. A move directly reaching the target has score $r_*-c_{\rm step}-c_{\rm item}|I|$.

The navigation policy $\pi_{\rm nav}$ selects a maximum-scoring permitted direction:

$$
a\in\operatorname*{arg\,max}_{a'\in\mathcal A_{\rm nav}(z;\Lambda)}
q(z,a'\mid u,\Lambda).
$$

Ties are selected uniformly; all other directions have probability zero. Recompute scores at each cell using the active domain $\Lambda_t$ from Section 1.3. The SR predicts the reference policy in that domain; actual movement follows this greedy policy. Shared navigation parameters are $\theta_O=(r_*,\gamma)$, with task costs supplied by the environment.

Navigate returns on arrival, after which the program executes its specified Collect or Deliver. If already at the target, navigation takes no step; interaction still takes one. Passing another interaction cell does not change the bound target.

### 2.3 Cognitive map

**A cognitive graph is the search graph induced by PDDL states, action schemas and the agent's program library.** Each node records a PDDL state $s$ together with the active program and its unfinished refinement, including bound objects and rooms. Each search edge applies a ground Navigate action followed by a ground Collect or Deliver action permitted by that refinement. Their effects determine the next PDDL state through Result and advance the program. Basic expands feasible CollectItem and DeliverItem instances; the other agents expand their selected program.

Identical ground-action sequences with the same remaining refinement are counted once; different object bindings remain distinct. The graphs below are display projections of this graph.

| Agent | Cognitive-map structure in the delivery task |
|---|---|
| **Basic** | **27 progress nodes and 54 collection/delivery edges**, retaining all legal item orders. |
| **Object-oriented** | **15 displayed progress nodes and 24 colored edges** within Package or Batch executions. The 12 intermediate nodes with exactly one carried item are compressed. |
| **Location-oriented** | **17 displayed call-boundary progress nodes and 27 regional-call edges** for the cyclic layout illustrated below. Each edge completes one WorkInRegion call. |

In the Basic view, each collection/delivery edge expands into navigation and one interaction; a compressed Object-oriented edge may span two such steps. Progress digits for A/B/C use 0, 1 and 2 for Uncollected, Carrying and Delivered. These diagrams are projections: actual search retains the PDDL state and the active program's refinement; compressed steps remain part of execution. Costs are defined in [Section 3.2](#32-planning).

**Regional-call view.** Nodes show progress at call boundaries; each edge includes approach navigation and all internal room calls until the region has no current work. The counts apply to the illustrated layout. Positions remain part of execution and cost evaluation; layout and reachability details are given in the figure caption.

**Action schemas alone.** Without program refinements, applicable ground Navigate, Collect and Deliver actions directly connect task states. Position remains explicit: Navigate changes the agent's cell while preserving item progress; Collect and Deliver change progress only at their required interaction cells. This defines a transition graph without imposing a choice policy or compulsory interaction.

![Program-organized progress graphs and an action-schema graph in two panels](figures/task-cognitive-maps-horizontal.png)

**Figure: task map and cognitive maps.** **A, left**, a schema-only task-state slice combines three cells with A's three progress stages while B/C remain uncollected. Blue bidirectional arrows represent Navigate; single arrows mark Collect at c1 and Deliver at c2. Navigate may span multiple physical steps. **B, right**, progress projections under the three program libraries, with arrows pointing toward increasing progress. Object-oriented edges are internal Package or Batch fragments; Location-oriented edges each span a complete WorkInRegion call. These edges therefore use different temporal scales. All nodes are white circles; colors identify actions or programs according to each legend. The figure labels R1, R2 and R3 denote $\Lambda_1$, $\Lambda_2$ and $\Lambda_3$, respectively. See the [full caption and verification record](figures/cognitive-map-comparison-caption.md).

## 3. Agent computation

Learning updates program values for Object-oriented and Location-oriented; Basic does not learn. All three share cost-ordered beam search, defaulting to $B=1$, which gives local greedy choices. Q governs program selection; policy-evaluated costs govern search.

### 3.1 Learning

Learning changes program-selection preferences across trials. Basic does not learn program values. Object-oriented and Location-oriented agents maintain one scalar value $Q_n(g)$ per selectable program, held fixed throughout trial $n$.

| Agent | Program selection | Learned values |
|---|---|---|
| **Basic** | Choose feasible CollectItem or DeliverItem instances using the cost-based search in Section 3.2. | None. |
| **Object-oriented** | Choose Package or Batch once at trial onset and retain it until completion. | Two program values. |
| **Location-oriented** | Choose WorkInRegion at trial onset and after each regional return, until the trial ends. | Three regional values. |

**Program selection.** For the two learning agents, let $k=1,\ldots,K_n$ index program calls and $\mathcal A_{n,k}$ denote the currently available programs. Object-oriented always chooses between Package and Batch. Location-oriented chooses among regions satisfying

$$
\exists L\,\bigl(\mathrm{In}(L,\Lambda)\land\mathrm{HasWork}(L)\bigr),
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

**Return attribution.** The environment supplies the feedback defined in [Section 1.4](#14-task-reward). $R_n(g)$ is the sum of this feedback over all physical steps executed under program $g$ during trial $n$. Package or Batch receives the entire trial return. A regional program receives the feedback from its approach navigation and within-region execution; repeated visits are added together. Each step is credited once, without averaging by duration or number of calls.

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

For example, a trial may visit $\Lambda_1\to\Lambda_2\to\Lambda_3\to\Lambda_1$. The returns from both calls to the first region are added to form $R_n(\mathsf{WorkInRegion}(\Lambda_1))$; its Q is updated once at trial end. The programs for $\Lambda_2$ and $\Lambda_3$ are also updated once each. Regional Q therefore learns the total net return attributed to that region in a trial in which it was used.

Values start at $Q_1(g)=0$ and persist across trials and blocks within a training sequence. The two training sequences initialize separately. Interrupted trials skip the update. Planning tests hold Q fixed. [Training sequences](task-design.md#4-block-design) · [Likelihood](system-identification.md#31-likelihood)

### 3.2 Planning

All agents search the [cognitive map](#23-cognitive-map) using **cost-ordered beam search**.

**Search cost.** For an edge $e$, predict its navigation and final Collect or Deliver in the task model using the policy in Section 2.2, and sum the environment's step and carrying costs. This defines $c(e)$; if maximum-scoring moves tie, use the mean over the policy's tie choices. The target and carried-item set are supplied by the ground Navigate action, with regional switching as in Section 1.3. Rewards do not enter this cost.

**Search algorithm.** Initialize $C(v_0)=0$. Repeatedly remove the frontier node with lowest accumulated cost. If it satisfies the search endpoint, recover its path; otherwise expand its permitted edges and assign

$$
C(v')=C(v)+c(e).
$$

After each expansion, retain the $B$ lowest-cost frontier nodes; break ties uniformly. Basic and Object-oriented search to $G$; Location-oriented searches to its current regional return or $G$. Execute the recovered path's first edge, then replan after its interaction.

The shared default $B=1$ gives local greedy selection. With no pruning ($B=\infty$), the algorithm is uniform-cost search; finite width does not guarantee a minimum-cost plan.

Static layout simulations use a common deterministic order for tied navigation directions and tied search paths. Edge costs in those simulations follow the same deterministic navigation rule. Learning trials use the uniform tie rules above. [Static execution conditions](task-design.md#21-behavior-generation)

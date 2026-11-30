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

| Fields              | Contents                                                                                                    |
| ------------------- | ----------------------------------------------------------------------------------------------------------- |
| $(z_t,a_t,z_{t+1})$ | Physical record: the movement or interaction $a_t$ and the positions before and after it.                   |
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

A **program** is a high-level action (HLA) whose refinements specify how it can be carried out using action schemas or other HLAs. Each refinement specifies a precondition and an ordered list of subtasks. [AIMA §11.4.1, Fig. 11.7](</Users/qianliyang/Library/CloudStorage/OneDrive-个人/ScienceBooks/AI/4th-Artificial Intelligence A Modern Approach/Chapter 11 - Automated Planning.pdf>)

A **program library** contains the programs that an agent can independently select. Internal HLAs organize the execution of these programs.

| Agent | Program library | Organizing HLAs used internally | Selection boundary |
|---|---|---|---|
| **Basic** | CollectItem, DeliverItem | — | Trial onset and after each interaction |
| **Object-oriented** | Package, Batch | CollectDeliverItem, CollectAll, DeliverAll | Trial onset |
| **Location-oriented** | PrioritizeRegion($\Lambda_1$), PrioritizeRegion($\Lambda_2$), PrioritizeRegion($\Lambda_3$) | WorkInRegion, WorkInRoom | Trial onset |

Object-oriented and Location-oriented agents share CollectItem and DeliverItem as lower-level HLAs. Both select one program at trial onset and retain it until the task goal is satisfied.

Binding an object or location within a selected program does not constitute a new program selection. Each subtask is refined in its starting state during execution and search. Navigate inherits $\Lambda$ from its caller and reads $I$ from its starting state. Empty Steps return control to the parent program.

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

The Object-oriented agent selects Package or Batch at trial onset. Package groups interactions by object identity, whereas Batch groups interactions by action type.

**CollectDeliverItem$(i)$.** Collect and deliver item $i$.

$$
\begin{aligned}
\operatorname{Refinement}\bigl(
&\mathsf{CollectDeliverItem}(i),\\
&\text{Precond: }\mathrm{Uncollected}(i),\\
&\text{Steps: }[
\mathsf{CollectItem}(i),
\mathsf{DeliverItem}(i)]\bigr).
\end{aligned}
$$

Both subtasks share the same object binding $i$. DeliverItem is refined after CollectItem completes, using the updated state.

**Package.** Repeatedly call CollectDeliverItem until $G$ holds.

$$
\operatorname{Refinement}\bigl(
\mathsf{Package},
\text{Precond: }\mathrm{Uncollected}(i),
\text{Steps: }[
\mathsf{CollectDeliverItem}(i),
\mathsf{Package}]\bigr).
$$

$$
\operatorname{Refinement}\bigl(
\mathsf{Package},
\text{Precond: }G,
\text{Steps: }[]\bigr).
$$

Each iteration binds a new item after the preceding delivery.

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

The Location-oriented agent groups interactions by spatial membership. Its program library contains three programs, each giving one region priority and tying the other two.

$$
\begin{aligned}
\mathsf{PrioritizeRegion}(\Lambda_1)&:
\Lambda_1\succ\Lambda_2\sim\Lambda_3,\\
\mathsf{PrioritizeRegion}(\Lambda_2)&:
\Lambda_2\succ\Lambda_1\sim\Lambda_3,\\
\mathsf{PrioritizeRegion}(\Lambda_3)&:
\Lambda_3\succ\Lambda_1\sim\Lambda_2.
\end{aligned}
$$

The selected priority remains fixed throughout the trial. Each program uses WorkInRegion and WorkInRoom as internal HLAs.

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

The region binding remains fixed until no room in the region has available work. WorkInRegion then returns to its parent PrioritizeRegion. A previously cleared region may become available again after an item is collected elsewhere. Navigation within a regional call follows [Section 1.3](#13-mdp).

**PrioritizeRegion($\Lambda_j$).** Prioritize one region throughout the trial.

Let

$$
\mathcal E(s)=
\{\Lambda_k:
\exists L\in\Lambda_k,\ \mathrm{HasWork}(L;s)\}
$$

denote the regions with available work, where $\mathrm{HasWork}(L;s)$ evaluates HasWork$(L)$ in state $s$. Under PrioritizeRegion($\Lambda_j$), the admissible regions are

$$
\mathcal E_j(s)=
\begin{cases}
\{\Lambda_j\}, & \Lambda_j\in\mathcal E(s),\\
\mathcal E(s), & \text{otherwise}.
\end{cases}
$$

$$
\begin{aligned}
\operatorname{Refinement}\bigl(
&\mathsf{PrioritizeRegion}(\Lambda_j),\\
&\text{Precond: }\Lambda_k\in\mathcal E_j(s),\\
&\text{Steps: }[
\mathsf{WorkInRegion}(\Lambda_k),
\mathsf{PrioritizeRegion}(\Lambda_j)]\bigr).
\end{aligned}
$$

$$
\operatorname{Refinement}\bigl(
\mathsf{PrioritizeRegion}(\Lambda_j),
\text{Precond: }G,
\text{Steps: }[]\bigr).
$$

The program checks priority at trial onset and after each WorkInRegion return. Each active regional call runs to completion.

In interactive delivery, choose uniformly among admissible regions. In interactive planning, each admissible region defines a search branch.

PrioritizeRegion returns only when $G$ holds.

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

The program library and the PDDL action schemas induce a cognitive graph. Each node records a PDDL state $s$, the selected program and its unfinished refinement, including bound objects, rooms and regions.

Basic expands feasible CollectItem and DeliverItem instances. Object-oriented expands refinements of the selected Package or Batch program. Location-oriented expands refinements of the selected PrioritizeRegion program, retaining its regional priority throughout the trial.

Internal HLAs define the temporal units of the cognitive graph. A search edge may correspond to one interaction or a sequence of interactions, depending on the program and the search representation.

The three-item illustrations below project this graph onto progress labels. Their counts combine identical ground-action sequences with the same remaining refinement and distinguish different object bindings.

| Agent | Cognitive-map structure in the delivery task |
|---|---|
| **Basic** | **27 progress nodes and 54 collection/delivery edges**, retaining all legal item orders. |
| **Object-oriented** | **15 displayed progress nodes and 24 colored edges** within Package or Batch executions. The 12 intermediate nodes with exactly one carried item are compressed. |
| **Location-oriented** | **17 displayed call-boundary progress nodes and 27 regional-call edges** for the illustrated cyclic layout *before imposing a fixed priority*. Each edge completes one WorkInRegion call. |

In the Basic view, each collection/delivery edge expands into navigation and one interaction; a compressed Object-oriented edge may span two such steps. Progress digits for A/B/C use 0, 1 and 2 for Uncollected, Carrying and Delivered. These diagrams are projections: actual search retains the PDDL state and the active program's refinement; compressed steps remain part of execution. Costs are defined in [Section 3.2](#32-planning).

**Regional-call view.** Nodes show progress at call boundaries; each edge includes approach navigation and all internal room calls until the region has no current work. The illustrated graph admits every eligible regional call. Counts for the three fixed PrioritizeRegion graphs require separate enumeration. Positions remain part of execution and cost evaluation; layout and reachability details are given in the figure caption.

**Four-item interactive search in Task 2.** The label on each node gives the delivery progress $\boldsymbol p(s)=(p_A,p_B,p_C,p_D)$. Each revealed path endpoint retains its own node ID, grid cell, program context and accumulated cost.

| Program | Search edge | Next expansion boundary |
|---|---|---|
| Basic | CollectItem or DeliverItem | After each interaction |
| Package | CollectDeliverItem | After each completed item |
| Batch | CollectItem within CollectAll, or DeliverItem within DeliverAll | After each interaction |
| PrioritizeRegion | CollectItem or DeliverItem within WorkInRoom and WorkInRegion | After each interaction |

A Package edge includes both navigation segments and both interactions for its bound item.

Within PrioritizeRegion, room and regional returns determine the next admissible refinement without changing the selected priority.

Program entry, phase transitions and internal returns introduce no additional physical steps or search nodes.

Each edge retains all constituent actions and their execution costs. Distinct paths with the same progress label may have different positions, unfinished refinements and accumulated costs. The Task 2 builder also supports participant-defined programs, including callable WorkInRegion. [Task 2 successor rules](Task-design-exp2.md#42-program-induced-successors)

**Action schemas alone.** Without program refinements, applicable ground Navigate, Collect and Deliver actions directly connect task states. Position remains explicit: Navigate changes the agent's cell while preserving item progress; Collect and Deliver change progress only at their required interaction cells. This defines a transition graph without imposing a choice policy or compulsory interaction.

![Program-organized progress graphs and an action-schema graph in two panels](figures/task-cognitive-maps-horizontal.png)

**Figure: task map and cognitive maps.** **A, left**, a schema-only task-state slice combines three cells with A's three progress stages while B/C remain uncollected. Blue bidirectional arrows represent Navigate; single arrows mark Collect at c1 and Deliver at c2. Navigate may span multiple physical steps. **B, right**, three-item progress projections, with arrows pointing toward increasing progress. Object-oriented edges are internal Package or Batch fragments; the illustrated regional edges each span one WorkInRegion call with unrestricted choice among eligible regions. These edges therefore use different temporal scales. All nodes are white circles; colors identify actions or programs according to each legend. The figure labels R1, R2 and R3 denote $\Lambda_1$, $\Lambda_2$ and $\Lambda_3$, respectively. See the [full caption and verification record](figures/cognitive-map-comparison-caption.md).

## 3. Agent computation

Learning updates program values for Object-oriented and Location-oriented; Basic does not learn. All three share cost-ordered beam search, defaulting to $B=1$, which gives local greedy choices. Q governs program selection; policy-evaluated costs govern search.

### 3.1 Learning

Object-oriented and Location-oriented agents learn program values as in a multi-armed bandit task. Basic does not learn program values.

Let $\mathcal G_M$ denote the program library of agent $M$. Each learning agent maintains one scalar value $Q_n(g)$ for each program $g\in\mathcal G_M$.

At the beginning of trial $n$, the agent selects a program $g_n$ according to

$$
\pi_M(g\mid Q_n)
=
\frac{\exp[\beta_M Q_n(g)]}
{\sum_{h\in\mathcal G_M}\exp[\beta_M Q_n(h)]},
$$

where $\beta_M\geq0$ is the inverse temperature.

The selected program governs execution throughout the trial. Upon successful completion, its value is updated using the total trial return $R_n$ from [Section 1.4](#14-task-reward) and the Rescorla–Wagner rule. [Rescorla & Wagner (1972)](https://www.columbia.edu/~rk566/Session4/Theory%20of%20Pavlovian%20Conditioning.pdf)

$$
Q_{n+1}(g_n)
=
Q_n(g_n)+\alpha_M[R_n-Q_n(g_n)],
$$

where $\alpha_M\in[0,1]$ is the learning rate. Values of unselected programs remain unchanged.

Program values are initialized at zero and retained across trials and training blocks. Completed common probe trials follow the same update rule. Values stay fixed on interrupted trials and during planning tests. [Common probe trials](Task-design-exp1.md#43-common-probe-trials)

### 3.2 Planning

All agents search their cognitive graphs using cost-ordered beam search. The selected program determines admissible refinements. Accumulated execution cost orders the frontier.

**Search cost.** Let $e$ denote a search edge containing one or more navigation–interaction pairs. Sum the predicted step and carrying costs $c(u)$ of its ground actions in execution order, counting each navigation and each interaction once.

$$
c(e)=\sum_{u\in e}c(u).
$$

Evaluate navigation under the [policy in Section 2.2](#22-successor-representation), taking the expected execution cost over tied movements. The cost includes step and carrying charges only.

**Search algorithm.** Initialize $C(v_0)=0$. Repeatedly remove the frontier node with the lowest accumulated cost. If the node satisfies the search endpoint, recover its path. Otherwise expand its admissible successors and assign

$$
C(v')=C(v)+c(e).
$$

After each expansion, retain the $B$ lowest-cost frontier nodes, breaking ties uniformly.

**Interactive delivery (Task 1).** Search uses elementary navigation–interaction edges. Basic and Object-oriented search to $G$. Location-oriented searches to the current WorkInRegion return or $G$, with regional dispatch determined by the selected PrioritizeRegion program. Execute the first navigation–interaction pair of the recovered path, then replan.

**Interactive planning (Task 2).** Search uses the program-specific edges defined in Section 2.3. Package therefore expands CollectDeliverItem as one edge, whereas Basic, Batch and the internal regional refinements expand individual interactions.

Insert every generated endpoint into the frontier, including states with only one admissible successor. For example, the unfinished Package state `2220` competes with other open paths at its current accumulated cost. The cost of collecting and delivering the final item enters the search only when that node is expanded.

Participants choose which revealed node to expand and may revisit earlier branches before submitting a root-to-goal path. Offline models compare global and within-call search using the same successor definitions. [Search operations and plan submission](Task-design-exp2.md#43-search-operations-and-plan-submission)

The default beam width is $B=1$, yielding greedy selection at the current search-edge scale. With no pruning ($B=\infty$), the algorithm is uniform-cost search to the specified endpoint. Finite beam widths do not guarantee minimum-cost solutions.

Static layout simulations use a common deterministic order for tied navigation directions and tied search paths. Evaluate edge costs in those simulations under the same deterministic navigation rule. Learning trials use the uniform tie rules above.

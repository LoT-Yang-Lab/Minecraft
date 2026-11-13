# Normative agent

1. **Task.** PDDL defines the task's logical rules; a spatial MDP defines map transitions and navigation costs.
2. **Agent knowledge.** HTNs organize the temporal structure of actions into programs; SR represents spatial connectivity for navigation.
3. **Agent computation.** Learning updates program values; Basic does not learn. All agents use cost-ordered beam search, with default beam width $B=1$.

## 1. Task definition

### 1.1 Grid world with logical rules

The tasks considered here require an agent to navigate a grid world, acquire objects and change their states according to logical rules until a specified goal is achieved. Spatial structure determines where the agent can move; logical rules determine the conditions and effects of interactions. Examples include Zelda, Pac-Man and Montezuma's Revenge. [Schaul, *A Video Game Description Language*, §IV](https://people.idsia.ch/~schaul/publications/pyvgdl.pdf)

We use PDDL to describe logical states and rules, and an MDP to describe spatial transitions and navigation costs. Objects are bound to map locations to connect the two descriptions. The task configuration $\mathcal T$ specifies the objects, rules, layout, initial state, goal and rewards.

**Delivery task.** Deliver A, B and C to goalA, goalB and goalC on a connected map of ten $3\times3$ rooms L0–L9. The agent starts in L0 with capacity for three items. Items and destinations occupy L1–L9; L0 serves as the start and for transit.

### 1.2 PDDL

PDDL (Planning Domain Definition Language) defines a planning domain through a set of action schemas. An initial state and a goal specify a problem within that domain. We use AIMA's mathematical notation, with Init, Goal and Action. [AIMA §11.1, Figs.11.1–11.2, pp.363–365](</Users/qianliyang/Library/CloudStorage/OneDrive-个人/ScienceBooks/AI/4th-Artificial Intelligence A Modern Approach/Chapter 11 - Automated Planning.pdf>)

#### 1.2.1 State

A state $s$ is a conjunction of ground atomic fluents.

- **Ground** means that an expression contains no variables; in this PDDL representation, its arguments are constants.
- **Atomic** means a single predicate applied to its arguments, without logical connectives or quantifiers.
- **Fluent** describes an aspect of the world that can change over time.
- **Constant** is a name for a specific entity, with distinct names denoting distinct entities.
- **Fact** is a ground atom asserted to be true in the current state.

We treat $s$ as a set of facts; unlisted atoms are false under the closed-world assumption.

**Delivery task.**

| Kind | Constants |
|---|---|
| Agent | $\mathrm{agent}$ |
| Items | $A,B,C$ |
| Destinations | $\mathrm{goalA},\mathrm{goalB},\mathrm{goalC}$ |
| Grid cells named in the example | $\mathrm{c0},\mathrm{c1},\mathrm{c2},\mathrm{c4},\mathrm{c5},\mathrm{c7},\mathrm{c8}$ |
| Rooms | L0, L1, L2, L3, L4, L5, L6, L7, L8, L9 |
| Regions | R1, R2, R3 |

| Facts (ground examples)                                                                                                | Meaning                                                                        |
| ---------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c0})$, $\mathrm{At}(A,\mathrm{c1})$, $\mathrm{At}(\mathrm{goalA},\mathrm{c2})$     | Locations of the agent, an item and a destination.                             |
| $\mathrm{Matched}(A,\mathrm{goalA})$                                                                                   | A must be delivered to goalA.                                                  |
| $\mathrm{In}(\mathrm{c1},\mathrm{L1})$, $\mathrm{In}(\mathrm{c2},\mathrm{L2})$, $\mathrm{In}(\mathrm{c1},\mathrm{R1})$ | Cell membership in a room or region.                                           |
| $\mathrm{Unpicked}(A)$, $\mathrm{Carrying}(A)$, $\mathrm{Delivered}(A)$                                                | Mutually exclusive stages: not yet picked up, currently carried, or delivered. |

In takes a grid cell as its first argument and a room or region as its second. Each cell belongs to at most one room. R1, R2 and R3 contain rooms L1–L3, L4–L6 and L7–L9, respectively; regional membership includes internal corridor cells and excludes inter-region corridors. All interaction targets lie in rooms.

**Initial state.** Init specifies $s_0$ by listing all facts that hold at the start of this trial:

$$
\begin{aligned}
\operatorname{Init}\bigl(&\mathrm{At}(\mathrm{agent},\mathrm{c0})\\
&\land\mathrm{At}(A,\mathrm{c1})\land\mathrm{At}(B,\mathrm{c4})
 \land\mathrm{At}(C,\mathrm{c7})\\
&\land\mathrm{Unpicked}(A)\land\mathrm{Unpicked}(B)
 \land\mathrm{Unpicked}(C)\\
&\land\mathrm{Matched}(A,\mathrm{goalA})
 \land\mathrm{Matched}(B,\mathrm{goalB})
 \land\mathrm{Matched}(C,\mathrm{goalC})\\
&\land\mathrm{At}(\mathrm{goalA},\mathrm{c2})
 \land\mathrm{At}(\mathrm{goalB},\mathrm{c5})
 \land\mathrm{At}(\mathrm{goalC},\mathrm{c8})\\
&\land\bigwedge_{L\in\{\mathrm{L0},\ldots,\mathrm{L9}\}}
 \ \bigwedge_{c\text{ in room }L}\mathrm{In}(c,L)\\
&\land\bigwedge_{R\in\{\mathrm{R1},\mathrm{R2},\mathrm{R3}\}}
 \ \bigwedge_{c\text{ in region }R}\mathrm{In}(c,R)\bigr).
\end{aligned}
$$

The final two conjunctions abbreviate the fixed room and region membership facts supplied by the task configuration.

**Goal.** Goal specifies $G$, a conjunction of literals. The trial ends at the first state satisfying $s\models G$:

$$
\operatorname{Goal}\bigl(
\mathrm{Delivered}(A)\land\mathrm{Delivered}(B)\land\mathrm{Delivered}(C)
\bigr).
$$

#### 1.2.2 Action schema

An action schema defines a family of ground actions through a name, parameters, preconditions and effects; preconditions and effects are conjunctions of positive or negated atoms. Unification matches the preconditions against $s$ to find consistent substitutions $\sigma$: positive atoms must be present and atoms under negation absent. Applying each successful substitution to the whole schema produces an applicable ground action $u$:

$$
u\in\operatorname{Actions}(s)
\quad\Longleftrightarrow\quad
s\models\operatorname{Precond}(u).
$$

Here $\operatorname{Actions}(s)$ is the set of applicable ground actions, and $\operatorname{Precond}(u)$ is the grounded precondition. Executing an applicable $u$ applies its effects:

$$
s'=\operatorname{Result}(s,u)
=\bigl(s\setminus\operatorname{Del}(u)\bigr)
\cup\operatorname{Add}(u).
$$

$\operatorname{Del}(u)$ and $\operatorname{Add}(u)$ contain the atoms negated and asserted in the effect, respectively; all other facts persist. [AIMA §11.1, p.363](</Users/qianliyang/Library/CloudStorage/OneDrive-个人/ScienceBooks/AI/4th-Artificial Intelligence A Modern Approach/Chapter 11 - Automated Planning.pdf>)

**Delivery action schemas.** The parameters $i,h$ denote an item and its matched destination; $z,z_{\rm from},z_{\rm to}$ are grid-cell variables.

$$
\begin{aligned}
\operatorname{Action}\bigl(&\mathsf{NavigateToItem}(i,z_{\rm from},z_{\rm to}),\\
&\text{Precond: }\mathrm{At}(\mathrm{agent},z_{\rm from})
 \land\mathrm{Unpicked}(i)\land\mathrm{At}(i,z_{\rm to}),\\
&\text{Effect: }\neg\mathrm{At}(\mathrm{agent},z_{\rm from})
 \land\mathrm{At}(\mathrm{agent},z_{\rm to})\bigr).
\end{aligned}
$$

$$
\begin{aligned}
\operatorname{Action}\bigl(&\mathsf{NavigateToGoal}(i,h,z_{\rm from},z_{\rm to}),\\
&\text{Precond: }\mathrm{At}(\mathrm{agent},z_{\rm from})
 \land\mathrm{Carrying}(i)\\
&\qquad\land\mathrm{Matched}(i,h)\land\mathrm{At}(h,z_{\rm to}),\\
&\text{Effect: }\neg\mathrm{At}(\mathrm{agent},z_{\rm from})
 \land\mathrm{At}(\mathrm{agent},z_{\rm to})\bigr).
\end{aligned}
$$

$$
\begin{aligned}
\operatorname{Action}\bigl(&\mathsf{Pick}(i,z),\\
&\text{Precond: }\mathrm{Unpicked}(i)
 \land\mathrm{At}(\mathrm{agent},z)\land\mathrm{At}(i,z),\\
&\text{Effect: }\neg\mathrm{Unpicked}(i)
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

### 1.3 MDP

A ground NavigateToItem or NavigateToGoal passes its bound cells $z_{\rm from}$ and $z_{\rm to}$ as the initial and terminal states. Navigation stops at first arrival at $z_{\rm to}$; coincident endpoints return immediately.

The spatial MDP is $(\mathcal Z,\mathcal A,P,r_{\rm nav},\gamma)$: grid cells, movement actions, transition probabilities $P(z'\mid z,a;\mathcal T)$, navigation reward and discount factor. The available directions are $\mathcal A_{\rm nav}(z)\subseteq\mathcal A$. The target, carried load and map remain fixed during each call.

**Reward and cost.** Navigate assigns a one-time reward $r_*>0$ for reaching its terminal cell. The external task specifies the step cost $c_{\rm step}>0$ and per-item load cost $c_{\rm item}\ge0$:

$$
r_{\rm nav}(z_t,a_t,z_{t+1})=
r_*\mathbf1\{z_{t+1}=z_{\rm to}\}
-c_{\rm step}-c_{\rm item}\operatorname{load}(s_t),
\qquad
\operatorname{load}(s)=\#\{i:\mathrm{Carrying}(i)\in s\}.
$$

### 1.4 Data structure

Each physical step $t$ in trial $n$ records two aligned entries:

| Fields              | Contents                                                                          |
| ------------------- | --------------------------------------------------------------------------------- |
| $(z_t,a_t,z_{t+1})$ | MDP data: Position before and after the physical action $a_t$.                    |
| $(s_t,u_t,s_{t+1})$ | PDDL data: States before and after the step, with ground-action annotation $u_t$. |

For $N$ completed trials, each linked to its task configuration,

$$
D_n=\bigl((z_{n,t},a_{n,t},z_{n,t+1};s_{n,t},u_{n,t},s_{n,t+1})\bigr)_{t=0}^{T_n-1},
\qquad D=(D_1,\ldots,D_N).
$$

$T_n$ counts the trial's physical steps; $u_t$ labels the navigation segment or interaction containing step $t$.

**A trial example.** The agent completes each item's pickup and delivery in the order A–B–C. Each row summarizes a ground action from $t$ to completion at $t'$; Navigate may span multiple physical steps. Only relevant facts are shown; all other facts persist unless changed by an action.

| Current state: $s_t$                                                                                                       | Applicable actions: $\operatorname{Actions}(s_t)$                                                                                                                                                                                       | Executed action: $u$                                                | Successor state: $s_{t'}$                                                                           |
| -------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| $\mathrm{At}(\mathrm{agent},\mathrm{c0})$<br>$\mathrm{Unpicked}(A)\land\mathrm{At}(A,\mathrm{c1})$                         | $\mathsf{NavigateToItem}(A,\mathrm{c0},\mathrm{c1})$<br>$\mathsf{NavigateToItem}(B,\mathrm{c0},\mathrm{c4})$<br>$\mathsf{NavigateToItem}(C,\mathrm{c0},\mathrm{c7})$                                                                    | $\mathsf{NavigateToItem}(A,\mathrm{c0},\mathrm{c1})$                | $\mathrm{At}(\mathrm{agent},\mathrm{c1})$<br>$\mathrm{Unpicked}(A)\land\mathrm{At}(A,\mathrm{c1})$  |
| $\mathrm{At}(\mathrm{agent},\mathrm{c1})$<br>$\mathrm{Unpicked}(A)\land\mathrm{At}(A,\mathrm{c1})$                         | $\mathsf{NavigateToItem}(A,\mathrm{c1},\mathrm{c1})$<br>$\mathsf{NavigateToItem}(B,\mathrm{c1},\mathrm{c4})$<br>$\mathsf{NavigateToItem}(C,\mathrm{c1},\mathrm{c7})$<br>$\mathsf{Pick}(A,\mathrm{c1})$                                  | $\mathsf{Pick}(A,\mathrm{c1})$                                      | $\mathrm{At}(\mathrm{agent},\mathrm{c1})$<br>$\mathrm{Carrying}(A)$                                 |
| $\mathrm{At}(\mathrm{agent},\mathrm{c1})$<br>$\mathrm{Carrying}(A)$                                                        | $\mathsf{NavigateToGoal}(A,\mathrm{goalA},\mathrm{c1},\mathrm{c2})$<br>$\mathsf{NavigateToItem}(B,\mathrm{c1},\mathrm{c4})$<br>$\mathsf{NavigateToItem}(C,\mathrm{c1},\mathrm{c7})$                                                     | $\mathsf{NavigateToGoal}(A,\mathrm{goalA},\mathrm{c1},\mathrm{c2})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c2})$<br>$\mathrm{Carrying}(A)$                                 |
| $\mathrm{At}(\mathrm{agent},\mathrm{c2})$<br>$\mathrm{Carrying}(A)$                                                        | $\mathsf{NavigateToGoal}(A,\mathrm{goalA},\mathrm{c2},\mathrm{c2})$<br>$\mathsf{NavigateToItem}(B,\mathrm{c2},\mathrm{c4})$<br>$\mathsf{NavigateToItem}(C,\mathrm{c2},\mathrm{c7})$<br>$\mathsf{Deliver}(A,\mathrm{goalA},\mathrm{c2})$ | $\mathsf{Deliver}(A,\mathrm{goalA},\mathrm{c2})$                    | $\mathrm{At}(\mathrm{agent},\mathrm{c2})$<br>$\mathrm{Delivered}(A)\land\mathrm{At}(A,\mathrm{c2})$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c2})$<br>$\mathrm{Unpicked}(B)\land\mathrm{At}(B,\mathrm{c4})$                         | $\mathsf{NavigateToItem}(B,\mathrm{c2},\mathrm{c4})$<br>$\mathsf{NavigateToItem}(C,\mathrm{c2},\mathrm{c7})$                                                                                                                            | $\mathsf{NavigateToItem}(B,\mathrm{c2},\mathrm{c4})$                | $\mathrm{At}(\mathrm{agent},\mathrm{c4})$<br>$\mathrm{Unpicked}(B)\land\mathrm{At}(B,\mathrm{c4})$  |
| $\mathrm{At}(\mathrm{agent},\mathrm{c4})$<br>$\mathrm{Unpicked}(B)\land\mathrm{At}(B,\mathrm{c4})$                         | $\mathsf{NavigateToItem}(B,\mathrm{c4},\mathrm{c4})$<br>$\mathsf{NavigateToItem}(C,\mathrm{c4},\mathrm{c7})$<br>$\mathsf{Pick}(B,\mathrm{c4})$                                                                                          | $\mathsf{Pick}(B,\mathrm{c4})$                                      | $\mathrm{At}(\mathrm{agent},\mathrm{c4})$<br>$\mathrm{Carrying}(B)$                                 |
| $\mathrm{At}(\mathrm{agent},\mathrm{c4})$<br>$\mathrm{Carrying}(B)$                                                        | $\mathsf{NavigateToGoal}(B,\mathrm{goalB},\mathrm{c4},\mathrm{c5})$<br>$\mathsf{NavigateToItem}(C,\mathrm{c4},\mathrm{c7})$                                                                                                             | $\mathsf{NavigateToGoal}(B,\mathrm{goalB},\mathrm{c4},\mathrm{c5})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c5})$<br>$\mathrm{Carrying}(B)$                                 |
| $\mathrm{At}(\mathrm{agent},\mathrm{c5})$<br>$\mathrm{Carrying}(B)$                                                        | $\mathsf{NavigateToGoal}(B,\mathrm{goalB},\mathrm{c5},\mathrm{c5})$<br>$\mathsf{NavigateToItem}(C,\mathrm{c5},\mathrm{c7})$<br>$\mathsf{Deliver}(B,\mathrm{goalB},\mathrm{c5})$                                                         | $\mathsf{Deliver}(B,\mathrm{goalB},\mathrm{c5})$                    | $\mathrm{At}(\mathrm{agent},\mathrm{c5})$<br>$\mathrm{Delivered}(B)\land\mathrm{At}(B,\mathrm{c5})$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c5})$<br>$\mathrm{Unpicked}(C)\land\mathrm{At}(C,\mathrm{c7})$                         | $\mathsf{NavigateToItem}(C,\mathrm{c5},\mathrm{c7})$                                                                                                                                                                                    | $\mathsf{NavigateToItem}(C,\mathrm{c5},\mathrm{c7})$                | $\mathrm{At}(\mathrm{agent},\mathrm{c7})$<br>$\mathrm{Unpicked}(C)\land\mathrm{At}(C,\mathrm{c7})$  |
| $\mathrm{At}(\mathrm{agent},\mathrm{c7})$<br>$\mathrm{Unpicked}(C)\land\mathrm{At}(C,\mathrm{c7})$                         | $\mathsf{NavigateToItem}(C,\mathrm{c7},\mathrm{c7})$<br>$\mathsf{Pick}(C,\mathrm{c7})$                                                                                                                                                  | $\mathsf{Pick}(C,\mathrm{c7})$                                      | $\mathrm{At}(\mathrm{agent},\mathrm{c7})$<br>$\mathrm{Carrying}(C)$                                 |
| $\mathrm{At}(\mathrm{agent},\mathrm{c7})$<br>$\mathrm{Carrying}(C)$                                                        | $\mathsf{NavigateToGoal}(C,\mathrm{goalC},\mathrm{c7},\mathrm{c8})$                                                                                                                                                                     | $\mathsf{NavigateToGoal}(C,\mathrm{goalC},\mathrm{c7},\mathrm{c8})$ | $\mathrm{At}(\mathrm{agent},\mathrm{c8})$<br>$\mathrm{Carrying}(C)$                                 |
| $\mathrm{At}(\mathrm{agent},\mathrm{c8})$<br>$\mathrm{Carrying}(C)$                                                        | $\mathsf{NavigateToGoal}(C,\mathrm{goalC},\mathrm{c8},\mathrm{c8})$<br>$\mathsf{Deliver}(C,\mathrm{goalC},\mathrm{c8})$                                                                                                                 | $\mathsf{Deliver}(C,\mathrm{goalC},\mathrm{c8})$                    | $\mathrm{At}(\mathrm{agent},\mathrm{c8})$<br>$\mathrm{Delivered}(C)\land\mathrm{At}(C,\mathrm{c8})$ |
| $\mathrm{At}(\mathrm{agent},\mathrm{c8})$<br>$\mathrm{Delivered}(A)$<br>$\mathrm{Delivered}(B)$<br>$\mathrm{Delivered}(C)$ | None | Stop: $G$ holds                                                           | —                                                                                                   |

## 2. Agent representations

Building on the task definition, this section introduces three forms of knowledge abstraction for learning and planning: programs over PDDL action schemas, successor representations of the spatial MDP, and cognitive maps that integrate the two.

### 2.1 Programs and program libraries

Programs provide temporal abstraction over task action schemas. A **program** is an HLA whose **refinements** specify allowed sequences of actions or subtasks. A **program library** contains these HLAs and their refinements. Action applicability, parameter binding and state transitions follow Section 1.2. [AIMA §11.4.1, Fig. 11.7](</Users/qianliyang/Library/CloudStorage/OneDrive-个人/ScienceBooks/AI/4th-Artificial Intelligence A Modern Approach/Chapter 11 - Automated Planning.pdf>)

All agents share the task schemas. Their program libraries and top-level calls differ:

| Agent                 | Programs       | Top-level call                                                                  |
| --------------------- | -------------- | ------------------------------------------------------------------------------- |
| **Basic**             | None.          | Use the shared planner over feasible pickups and deliveries; no value learning. |
| **Object-oriented**   | Package, Batch | Choose Package or Batch once per trial.                                         |
| **Location-oriented** | WorkInRegion   | Choose a region with work; choose again on return.                              |

Each refinement is evaluated in the current state $s$. Item $i$, its matched destination $h$, the starting cell $z_0$ and target cells $z_1,z_2$ are bound through the task schemas. Empty Steps return; recursive calls continue the same top-level invocation.

**Package.** Complete one item's pickup and delivery, then repeat until the trial goal holds:

$$
\begin{aligned}
\operatorname{Refinement}\bigl(&\mathsf{Package},\\
&\text{Precond: }\mathrm{Unpicked}(i),\\
&\text{Steps: }[
\mathsf{NavigateToItem}(i,z_0,z_1),\ \mathsf{Pick}(i,z_1),\\
&\qquad\mathsf{NavigateToGoal}(i,h,z_1,z_2),\
\mathsf{Deliver}(i,h,z_2),\ \mathsf{Package}]\bigr).
\end{aligned}
$$

$$
\operatorname{Refinement}\bigl(\mathsf{Package},\
\text{Precond: }G,\ \text{Steps: }[]\bigr).
$$

**Batch.** Complete all pickups before any deliveries:

$$
\operatorname{Refinement}\bigl(\mathsf{Batch},\
\text{Steps: }[\mathsf{PickAll},\mathsf{DeliverAll}]\bigr).
$$

$$
\begin{aligned}
\operatorname{Refinement}\bigl(&\mathsf{PickAll},\\
&\text{Precond: }\mathrm{Unpicked}(i),\\
&\text{Steps: }[
\mathsf{NavigateToItem}(i,z_0,z_1),\
\mathsf{Pick}(i,z_1),\ \mathsf{PickAll}]\bigr).
\end{aligned}
$$

$$
\operatorname{Refinement}\bigl(\mathsf{PickAll},\
\text{Precond: }\neg\exists i\,\mathrm{Unpicked}(i),\
\text{Steps: }[]\bigr).
$$

$$
\begin{aligned}
\operatorname{Refinement}\bigl(&\mathsf{DeliverAll},\\
&\text{Precond: }\mathrm{Carrying}(i),\\
&\text{Steps: }[
\mathsf{NavigateToGoal}(i,h,z_0,z_1),\
\mathsf{Deliver}(i,h,z_1),\ \mathsf{DeliverAll}]\bigr).
\end{aligned}
$$

$$
\operatorname{Refinement}\bigl(\mathsf{DeliverAll},\
\text{Precond: }\neg\exists i\,\mathrm{Carrying}(i),\
\text{Steps: }[]\bigr).
$$

Package and Batch start at the trial's initial state and finish at $G$. These rules allow six Package orders and 36 Batch orders; intermediate returns do not trigger a new program choice.

**WorkInRoom$(L)$.** Repeat legal navigation–interaction pairs in the same room. Write $\operatorname{Actions}(s;L)$ for applicable ground actions whose target cell, bound by At$(i,z)$ for pickup or At$(h,z)$ for delivery, satisfies In$(z,L)$. Using In$(z,R)$ defines $\operatorname{Actions}(s;R)$ for a region. Both sets include navigation.

$$
\begin{aligned}
\operatorname{Refinement}\bigl(&\mathsf{WorkInRoom}(L),\\
&\text{Precond: }\mathrm{Unpicked}(i)\land
\mathrm{At}(i,z_1)\land\mathrm{In}(z_1,L),\\
&\text{Steps: }[
\mathsf{NavigateToItem}(i,z_0,z_1),\
\mathsf{Pick}(i,z_1),\ \mathsf{WorkInRoom}(L)]\bigr).
\end{aligned}
$$

$$
\begin{aligned}
\operatorname{Refinement}\bigl(&\mathsf{WorkInRoom}(L),\\
&\text{Precond: }\mathrm{Carrying}(i)\land\mathrm{Matched}(i,h)
\land\mathrm{At}(h,z_1)\land\mathrm{In}(z_1,L),\\
&\text{Steps: }[
\mathsf{NavigateToGoal}(i,h,z_0,z_1),\
\mathsf{Deliver}(i,h,z_1),\ \mathsf{WorkInRoom}(L)]\bigr).
\end{aligned}
$$

$$
\operatorname{Refinement}\bigl(\mathsf{WorkInRoom}(L),\
\text{Precond: }\operatorname{Actions}(s;L)=\varnothing,\
\text{Steps: }[]\bigr).
$$

**WorkInRegion$(R)$.** Finish one room's current work before choosing another room in the region:

$$
\begin{aligned}
\operatorname{Refinement}\bigl(&\mathsf{WorkInRegion}(R),\\
&\text{Precond: }\operatorname{Actions}(s;L)\ne\varnothing
\land\exists z\,[\mathrm{In}(z,L)\land\mathrm{In}(z,R)],\\
&\text{Steps: }[
\mathsf{WorkInRoom}(L),\ \mathsf{WorkInRegion}(R)]\bigr).
\end{aligned}
$$

$$
\operatorname{Refinement}\bigl(\mathsf{WorkInRegion}(R),\
\text{Precond: }\operatorname{Actions}(s;R)=\varnothing,\
\text{Steps: }[]\bigr).
$$

New deliveries enabled within a room are completed before returning. Rooms and regions may be revisited when new work becomes available; only regional returns trigger top-level reselection. Navigation stays within the active region after first entry. Binding and movement rules are specified in [Appendix B](#b-execution-and-likelihood).

These refinements organize action schemas; Section 2.3 relates them to the task's search graph.

### 2.2 Successor representation

SR summarizes future multistep state visits within a navigation domain $R$: the whole map ($R=\mathrm{all}$) or a task region. Let $\mathcal A_{\rm nav}(z;R)$ contain the traversable directions that keep movement within this domain, and let $\mu_R$ choose uniformly among them. On the domain's tiles,

$$
P_R^\mu(z,z')=\sum_{a\in\mathcal A_{\rm nav}(z;R)}
\mu_R(a\mid z)P(z'\mid z,a),
\qquad
\Psi_R=(\mathrm{Id}-\gamma_O P_R^\mu)^{-1}
=\sum_{k=0}^{\infty}\gamma_O^k(P_R^\mu)^k,
\quad 0<\gamma_O<1.
$$

$\mathrm{Id}$ is the identity matrix. $\Psi_R(z,z')$ is the expected discounted number of visits to tile $z'$ starting at $z$ under $\mu_R$; different targets share this representation. [Dayan (1993), §3](https://www.gatsby.ucl.ac.uk/~dayan/papers/d93b.pdf#page=4)

**Navigation policy.** A ground NavigateToItem or NavigateToGoal action $u$ specifies one target cell $z_{\rm to}$. Its local reward vector $\mathbf r_u$ assigns $r_*$ to that cell and zero elsewhere. Let $\mathrm{SR}_R(z,a\mid u)$ be the row of expected discounted tile visits after choosing $a$ and then following $\mu_R$, stopped at first arrival at $z_{\rm to}$ and including that arrival. For $z\ne z_{\rm to}$,

$$
q(z,a\mid u,R)=\mathrm{SR}_R(z,a\mid u)\,\mathbf r_u.
$$

Movement follows softmax with finite inverse temperature $\beta_O\ge0$:

$$
\pi_{\rm nav}(a\mid z,u,R)=
\frac{\exp\{\beta_Oq(z,a\mid u,R)\}}
{\sum_{a'\in\mathcal A_{\rm nav}(z;R)}\exp\{\beta_Oq(z,a'\mid u,R)\}},
\qquad a\in\mathcal A_{\rm nav}(z;R).
$$

Other movements have probability zero. Navigation ends at its target. [Appendix A](#a-single-target-readout) derives this readout from $\Psi_R$; [Section 3.2](#32-planning) evaluates the policy's execution cost. The existing local reward convention and execution are specified in [Appendix B.2](#b2-spatial-readout-and-action-choice).

### 2.3 Cognitive map

**Refinements specify how action schemas may be organized; together with the task structure, they induce the agent’s search graph—the cognitive map.**

| Agent | Cognitive-map structure in the delivery task |
|---|---|
| **Basic** | **27 progress nodes and 54 pickup/delivery edges**, retaining all legal item orders. |
| **Object-oriented** | **15 displayed progress nodes**, compressing the 12 intermediate nodes with exactly one carried item. Package links each pickup to its delivery; Batch separates pickup and delivery phases. |
| **Location-oriented** | **10 room nodes and 15 spatial links**, grouped into R1/R2/R3. Work is organized room by room within the selected region; rooms and regions can be revisited. |

Progress digits for A/B/C use 0, 1 and 2 for Unpicked, Carrying and Delivered. These diagrams are projections: actual search retains task facts, position and program context; compressed steps remain part of execution. Costs are defined in [Section 3.2](#32-planning).

![Cognitive search graphs for Basic, Object-oriented and Location-oriented agents](figures/agent-cognitive-maps.png)

**Figure: cognitive-map structures under the three libraries.** [Full caption](figures/agent-cognitive-maps-caption.md).

## 3. Agent computation

Learning updates program values for Object-oriented and Location-oriented; Basic does not learn. All three share cost-ordered beam search, defaulting to $B=1$, which gives local greedy choices. Q governs program selection; policy-evaluated costs govern search.

![Learning and planning on a fixed cognitive graph](figures/learning-planning-framework-v5.png)

**Figure: learning and planning on a fixed cognitive graph.** This retained UCS draft shows cumulative-cost ordering; Section 3.2 adds the frontier-width limit $B$, defaulting to 1. Basic has no Q. Figure layout does not encode cost. [Full caption](figures/learning-planning-framework-caption.md).

### 3.1 Learning

**Basic agents do not learn.** They plan directly on the cognitive map.

**Program selection.** For the other agents, $Q_n(g)$ is the constant value of program $g\in\mathcal G$ in trial $n$. Let $k=1,\ldots,K_n$ index program calls and $\mathcal A_{n,k}\subseteq\mathcal G$ the current candidates:

| Agent | Selection time | $\mathcal A_{n,k}$ |
|---|---|---|
| **Object-oriented** | Once at trial onset, $K_n=1$. | Package and Batch. |
| **Location-oriented** | At trial onset and after each regional return. | WorkInRegion$(R)$ with $\operatorname{Actions}(s;R)\ne\varnothing$, excluding the just-ended region. |

No region is excluded at trial onset; earlier regions may be revisited. Program selection uses softmax with finite inverse temperature $\beta_M\ge0$:

$$
\pi_M(g\mid Q_n,\mathcal A_{n,k})
=\frac{\exp\{\beta_M Q_n(g)\}}
{\sum_{h\in\mathcal A_{n,k}}\exp\{\beta_M Q_n(h)\}},
\qquad g\in\mathcal A_{n,k}.
$$

By default, $Q_1(g)=0$; values are frozen within each trial and retained across trials and blocks.

**Return attribution.** External feedback and total execution cost are

$$
r_{n,t}=\mathbf1\{\text{successful Pick or Deliver at this step}\}
-c_{\rm step}-c_{\rm item}\operatorname{load}(s_{n,t}).
$$

$$
J_n=\sum_{t=0}^{T_n-1}
\left[c_{\rm step}+c_{\rm item}\operatorname{load}(s_{n,t})\right].
$$

Load is measured before each action; navigation's local reward is excluded. Call $k$ selects $g_{n,k}$ and covers $[t_{n,k},t_{n,k+1})$, with $t_{n,1}=0$ and $t_{n,K_n+1}=T_n$. The return credited to program $g$ is

$$
R_n(g)=\sum_{k:g_{n,k}=g}
\ \sum_{t=t_{n,k}}^{t_{n,k+1}-1}r_{n,t}.
$$

- Object-oriented credits the entire trial return to its selected program.
- Location-oriented credits approach navigation and all within-region execution to the active regional call, summing repeated visits to the same region.

Each physical step is credited once, without averaging by duration or visit count: $\sum_{g\in\mathcal G}R_n(g)=R_n=6-J_n$ for a completed trial.

**Trial-end update.** Let $\mathcal U_n=\{g_{n,k}:1\le k\le K_n\}$ be the programs used in the trial. After successful completion, update each once by the Rescorla–Wagner rule, with learning rate $\alpha_M$. [Rescorla & Wagner (1972)](https://www.columbia.edu/~rk566/Session4/Theory%20of%20Pavlovian%20Conditioning.pdf)

$$
Q_{n+1}(g)=
\begin{cases}
Q_n(g)+\alpha_M\bigl[R_n(g)-Q_n(g)\bigr],&g\in\mathcal U_n,\\
Q_n(g),&g\notin\mathcal U_n.
\end{cases}
$$

All updates read the same frozen $Q_n$; unused program values are retained. Execution and likelihood are specified in [Appendix B](#b-execution-and-likelihood); behavioral predictions are listed in [B.5](#b5-predictions-during-learning).

### 3.2 Planning

All agents use **cost-ordered beam search** on the [cognitive map](#23-cognitive-map): retain UCS's cumulative-cost ordering and limit the frontier to $B$ nodes. The default is $B=1$; no depth limit is added. [AIMA §3.4.2 and §3.5.5, pp.67–68 and 80](</Users/qianliyang/Library/CloudStorage/OneDrive-个人/ECNU/个人教学/人工智能导论-2026F/Book/13 - 第3章 通过搜索进行问题求解.pdf>)

**Candidates.** A node $v$ retains task facts, position and active program context. Let $\mathcal E(v)$ contain the feasible next fragments $e$, each ending in one Pick or Deliver. Basic retains all feasible pickups and deliveries; an active program retains those allowed by its refinement and room/region commitments. Navigation establishes the interaction's position precondition. Each search edge uses this same navigation–interaction unit, including within compressed graph drawings.

**Edge cost.** Bind the fragment's ground Navigate action $u$ and use $\pi_{\rm nav}(a\mid z,u,R)$ from [Section 2.2](#22-successor-representation), with the current navigation domain. With duration $\tau_e$ including the final interaction, its cost is

$$
c(e)=
\mathbb E_{\pi_{\rm nav}}
\left[
\sum_{t=0}^{\tau_e-1}
\left(c_{\rm step}
+c_{\rm item}\operatorname{load}(s_t)\right)
\right].
$$

Load is measured before each physical action; navigation reward is excluded. [Policy evaluation](cognitive-map.md#2-policy-evaluation).

**Search and execute.** Initialize the current node with $C(v_0)=0$. Pop the frontier node with minimum accumulated cost. If it satisfies the goal or the active program's return condition, recover the plan; otherwise generate its legal successors, with $C(v')=C(v)+c(e)$. After each expansion, keep only the $B$ lowest-cost frontier nodes; break cost ties uniformly. Retain predecessor links. Execute the returned plan's first fragment and replan after its interaction.

Without frontier pruning ($B=\infty$), this is UCS on the same search problem. Finite $B$ does not guarantee completeness or minimum plan cost. For $B=1$, only one branch survives, so each retained successor is chosen uniformly from

$$
\mathcal E_{\min}(v)=\operatorname*{arg\,min}_{e\in\mathcal E(v)}c(e).
$$

Thus the default reproduces the local greedy rule without a separate planning algorithm. Keep the selected target through navigation and interaction, then apply Result. The trial ends only when $G$ holds.

Program selection and return boundaries follow Section 3.1; internal search does not trigger program reselection. During planning tests, program values remain frozen and receive no feedback updates. All agents share $B$ and tie-breaking; program constraints and regional navigation restrictions remain agent-specific. [Implementation and readout](cognitive-map.md#3-cost-ordered-beam-search).

## Appendices

### A. Single-target readout

For a ground Navigate action $u$, let $\tau_u$ be the first arrival time at its target $z_{\rm to}$. The action-conditioned SR in Section 2.2 has entries

$$
\mathrm{SR}_R(z,a;w\mid u)=
\mathbb E_{\mu_R}\left[
\sum_{k=0}^{\tau_u}\gamma_O^k\mathbf1\{Z_k=w\}
\mid Z_0=z,A_0=a\right].
$$

Only the target entry contributes to $\mathrm{SR}_R(z,a\mid u)\mathbf r_u$. For $z\ne z_{\rm to}$, the first-passage identity gives

$$
\mathrm{SR}_R(z,a;z_{\rm to}\mid u)
=\gamma_O\sum_{z'}P(z'\mid z,a)
\frac{\Psi_R(z',z_{\rm to})}{\Psi_R(z_{\rm to},z_{\rm to})}.
$$

This counts the target once and preserves the existing single-target score: a direction reaching it in one move scores $\gamma_O r_*$. All agents now bind one interaction target before navigation.

### B. Execution and likelihood

This appendix specifies the default $B=1$ case of Section 3.2, whose fragment choices are locally greedy. Object-oriented and Location-oriented additionally select programs using frozen within-trial Q values and update them at trial end. Basic has neither a program selector nor value learning.

#### B.1 Allowed interactions

Unification generates feasible pickup and delivery requirements. Their ground Navigate actions establish the position preconditions of Pick/Deliver; a requirement need not be immediately executable at the current cell. Basic uses $\operatorname{next\_interactions}(s)$; an active program uses $\operatorname{next\_interactions}(g,s,\ell)$:

| Agent / program | Next interaction requirements |
|---|---|
| Basic | All unpicked items' pickups and carried items' matched deliveries. |
| Package | The carried item's delivery; otherwise candidate pickups. |
| Batch | Candidate pickups while any Unpicked fact remains; otherwise candidate deliveries. |
| WorkInRegion$(R)$, $\ell=\bot$ | Current pickups and deliveries in the selected region. |
| WorkInRegion$(R)$, $\ell=L$ | Current pickups and deliveries in the bound room. |

For Package/Batch, $\ell=\bot$. During regional work, the first successful interaction binds its room; passing through a room does not bind it. Release this binding when the room has no current work. Return from WorkInRegion only when the whole region has no current work.

Each requirement becomes one candidate navigation–interaction fragment in $\mathcal E(v)$. Choose one by local greedy cost comparison, retaining its target until the interaction completes. Multiple refinements yielding the same concrete fragment do not give it extra weight.

#### B.2 Spatial readout and action choice

**Current scope.** The SR score retains the previous local reward timing and omits explicit costs from its action score. Its alignment with the arrival-reward MDP in Section 1.3 remains to be specified. Fragment selection evaluates the resulting policy's external execution cost.

**Navigation domain.** Basic and Object-oriented use $R_t=\mathrm{all}$. For a regional call to $R$ starting at $t_{\rm call}$ and returning at $t_{\rm return}$, define

$$
\begin{aligned}
\tau_R&=\inf\{t\ge t_{\rm call}:\mathrm{In}(z_t,R)\in s_t\},\\
R_t&=
\begin{cases}
\mathrm{all},&t<\tau_R,\\
R,&\tau_R\le t<t_{\rm return}.
\end{cases}
\end{aligned}
$$

Within a region, $\mathcal A_{\rm nav}(z;R)$ retains only directions whose possible successor cells satisfy In$(z',R)$. Room binding restricts targets; room return retains the domain, while regional return releases it. Entry and logical returns add no physical steps.

**Physical execution.** Let $u$ be the chosen fragment's ground Navigate action, with target $z_{\rm to}$. Section 2.2 supplies the movement policy; the physical controller adds the selected interaction:

$$
\pi_O(a\mid z,u,R)=
\begin{cases}
\pi_{\rm nav}(a\mid z,u,R),&z\ne z_{\rm to},\ a\in\mathcal A_{\rm nav}(z;R),\\
1,&z=z_{\rm to},\ a=\mathsf{interact},\\
0,&\text{otherwise}.
\end{cases}
$$

Navigation returns at arrival, followed by the selected Pick or Deliver. Passing another feasible interaction cell does not change the target. Zero-step navigation still leaves one interaction to execute.

The fixed movement parameters are $\theta_O=(r_*,\gamma_O,\beta_O)$. Since $\beta_O r_*$ jointly determines choice scale, fix the local reward unit before calibration. Local navigation reward is not added to program feedback. All agents share these parameters; regional restrictions change the permitted transitions and corresponding SR.

On the finite connected domains, finite softmax parameters give every permitted direction positive probability. Each selected target is therefore reached almost surely, and each successful interaction advances progress. Proper room/region returns preserve available work until $G$ holds. Exact grid configuration and numerical parameters remain to be fixed; see [PROGRESS](../PROGRESS.md#仍待落实的接口与证据).

#### B.3 Execution loop

The same local greedy controller runs during learning and planning. Only learning trials for agents with program libraries update Q.

~~~text
z ← initial cell; s ← s₀
g ← no current program; last_region ← none; entered ← false; ℓ ← unbound
if agent has a program library:
    freeze Q_n; R_n(g) ← 0 for each program; U_n ← empty set

while s does not satisfy G:
    if agent has a program library and g is absent:
        Object-oriented: choose Package or Batch by softmax of Q_n
        Location-oriented:
            choose a region with current work, excluding last_region, by softmax of Q_n
        record program start; add g to U_n
        entered ← whether z is already in the selected region (regional calls only)
        ℓ ← unbound

    if a regional call has a bound room with no current work:
        release ℓ
    if a regional call has no current work anywhere in its region:
        record return; last_region ← current region
        release region restriction; g ← no current program; continue

    generate feasible next interaction requirements
    if a program is active: apply its refinement and room/region constraints
    expand each requirement into a concrete Navigate + Pick/Deliver fragment
    evaluate each fragment's expected execution cost under π_nav
    choose uniformly among minimum-cost fragments
    keep that fragment's interaction target until completion

    for each physical movement and the final interaction:
        choose a using π_O, with the current whole-map or regional domain
        record pre-action load; execute a and update position/facts
        if this is first regional entry: retain the regional movement restriction
        r ← successful-interaction indicator − c_step − c_item × pre-action load
        if a program is active: add r to R_n(g)
        save the physical record
    if regional work has no bound room: bind the completed interaction's room
    record the completed fragment

if G holds:
    close any active program and complete schema annotations
    if this is a learning trial and the agent has a program library:
        update each program in U_n once by RW, reading the same frozen Q_n
        retain unused program values
~~~

An empty candidate set after valid returns, before $G$, is a configuration error. Basic completes six fragments without creating program calls or Q values. Object-oriented keeps its program until $G$; regional calls may span several fragments. Room returns do not trigger a new program choice.

The final Deliver is rewarded and charged before termination; no subsequent choice occurs. Interrupted trials remain incomplete and do not trigger a trial-end update. Internal program and target-choice logs are validation records, not additional behavioral observations.

#### B.4 Learning likelihood

For the default $B=1$, the shared fragment-choice probability at a complete decision node $v$ is

$$
\pi_{\rm greedy}(e\mid v)
=\frac{\mathbf1\{e\in\mathcal E_{\min}(v)\}}
{|\mathcal E_{\min}(v)|},
\qquad \mathcal E(v)\ne\varnothing.
$$

A fragment runs from the previous interaction boundary to its selected interaction. In a complete physical record, its target and endpoints are determined by the interaction sequence. For fragment $j$, write these as $e_j$, starting node $v_j$, time interval $[t_j,t_j^+)$, and bound Navigate action $u_j$.

For a program segment, let $K_g$ include every completed fragment within that call. On the deterministic map,

$$
K_g(D_k\mid z_{t_k},s_{t_k},\mathcal T;\theta_O)
=
\mathbf1\{\text{valid trajectory and program boundaries}\}
\prod_{j\text{ in }k}
\left[
\pi_{\rm greedy}(e_j\mid v_j)
\prod_{t=t_j}^{t_j^+-1}\pi_O(a_t\mid z_t,u_j,R_t)
\right].
$$

The validity indicator checks state continuity, schema effects, target completion, room binding and regional entry/return rules. Candidate costs use the same starting state and prospective domain changes as actual execution. Derived schema annotations add no independent evidence. Fragment choice contributes its probability once; movement probabilities condition on that chosen fragment.

For Object-oriented and Location-oriented, let $\zeta_n=(g_{n,k},t_{n,k})_{k=1}^{K_n}$ be the program history, with $t_{n,K_n+1}=T_n$. Write $\zeta=(\zeta_1,\ldots,\zeta_N)$ and let $\theta$ collect fixed parameters and initialization settings. Their joint model remains

$$
\begin{aligned}
&p(D,\zeta,Q_{1:N+1}\mid\mathcal T_{1:N},\mathcal G,\theta)\\
&=p(Q_1\mid\theta)\prod_{n=1}^{N}
\left[
\prod_{k=1}^{K_n}
\underbrace{\pi_M(g_{n,k}\mid Q_n,\mathcal A_{n,k})}_{\text{select program}}
\underbrace{K_{g_{n,k}}(D_{n,k}\mid
 z_{n,t_{n,k}},s_{n,t_{n,k}},\mathcal T_n;\theta_O)}_{\text{generate behavior}}
\right]\\
&\qquad{}\times
\prod_{n=1}^{N}
\underbrace{\delta_{\operatorname{Update}(Q_n,D_n,\zeta_n)}
(Q_{n+1})}_{\text{trial-end value update}}.
\end{aligned}
$$

Here $\delta_y$ is concentrated at $y$, and Update is the trial-end RW rule. Conditional on the program history, execution does not depend on Q. Identification sums over compatible program histories and missing paths; observed fragments must have minimum cost among the appropriate allowed candidates.

For Basic, $K_{\mathrm{Basic}}$ uses the same fragment-choice and movement factors over the whole trial, with all feasible next interactions available:

$$
p(D\mid\mathcal T_{1:N},\mathrm{Basic},\theta_O)
=\prod_{n=1}^{N}
K_{\mathrm{Basic}}(D_n\mid z_{n,0},s_{n,0},\mathcal T_n;\theta_O).
$$

There is no Basic Q, program-selection factor or learning update. For $B>1$, replace the local fragment-choice factor by the probability of the beam search returning that first fragment under its random tie-breaking; the movement and program-learning factors are unchanged. All candidates explain the same raw records. See [system identification](system-identification.md).

#### B.5 Predictions during learning

The following predictions concern the default $B=1$ under matched task and movement parameters:

- **Before the first pickup**, Basic, Package and Batch allow the same fragments and use the same greedy rule, giving the same first-pickup and path distributions.
- **After picking A**, Basic compares Deliver(A), Pick(B) and Pick(C); Package requires Deliver(A), while Batch compares Pick(B/C). Each commits to its chosen target through the next interaction.
- **Across repeated identical layouts**, Basic's distribution is stationary because it does not learn. Object-oriented can change its program mixture through Q updates; behavior conditional on a fixed program remains stationary.
- **Consistently renaming items and matched destinations** preserves path and cost distributions.

These predictions remain untested. Local greedy selection does not guarantee minimum whole-trial cost; compare performance using the same interaction and load charges.

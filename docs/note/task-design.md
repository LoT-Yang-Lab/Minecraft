# Task design

We design tasks to identify the program library an agent uses and how it learns program values from experience. We first select layouts where the target library produces behavior distinguishable from the alternatives. We then ask whether one of its executions earns more task reward than Basic on the same layout. From the layouts that pass both screens, we form blocks favoring different programs and examine how program selection changes with experience.

| Section                                    | Input                                  | Output                                                                           |
| ------------------------------------------ | -------------------------------------- | -------------------------------------------------------------------------------- |
| [1. Task space](#1-task-space)             | Spatial map and item–destination pairs | Admissible worlds                                                                |
| [2. Agent simulation](#2-agent-simulation) | Worlds and execution conditions        | Trajectories, object patterns, premature switch counts, and task rewards         |
| [3. Task selection](#3-task-selection)     | Nine completed records per world       | Behavioral sets, worlds with a reward advantage over Basic, and training subsets |
| [4. Block design](#4-block-design)         | Training subsets                       | Training sequences                                                               |

## 1. Task space

All tasks share the same spatial map, task rules, and reward function. Only the locations of the three items and their matched destinations vary.

The nine placement rooms form three regions. For $j=1,2,3$, region $j$ contains the rooms

$$
\Lambda_j=\{L_{3j-2},L_{3j-1},L_{3j}\}.
$$

Every pair of rooms in a region shares a doorway link. Room $L_0$ is reserved for the agent's starting position and transit.

A world is defined by the room assignments of the six objects,

$$
\omega=(p_A,p_B,p_C,d_A,d_B,d_C),
$$

where $p_i$ and $d_i$ denote the pickup and matched destination rooms of item $i$, respectively.

To balance the spatial distribution of objects, we allow at most one object per room and exactly two objects per region. The resulting task space is

$$
\Omega=
\left\{
\omega\in\{L_1,\ldots,L_9\}^{6}:
\begin{aligned}
&\omega_u\neq\omega_v && (1\leq u<v\leq 6),\\
&\sum_{u=1}^{6}\mathbf{1}\{\omega_u\in\Lambda_j\}=2 && (j=1,2,3)
\end{aligned}
\right\}.
$$

The total number of admissible worlds is

$$
|\Omega|=\binom{3}{2}^{3}\,6!=19{,}440.
$$

With a fixed interaction cell in each room, every world $\omega$ specifies a complete task instance $\mathcal T_\omega$ (Figure 1).

![The balanced layout space](figures/task-space-balanced-layouts.png)

**Figure 1. The balanced layout space.** (A) An example world with six objects distributed across three regions. Squares denote items, and circles with the same letter denote their destinations. Only within-region links are shown. (B) Enumeration of admissible worlds under the spatial constraints. (C) Four possible object relationships within a region.

## 2. Agent simulation

### 2.1 Behavior generation

For each world $\omega$, all three agents start in $L_0$ with an empty backpack and all three items uncollected. The simulator generates one trajectory for each of nine execution conditions $g$.

| Agent | Execution condition | Trajectories per world |
|---|---|---:|
| Basic | At trial onset and after each interaction, search the legal CollectItem and DeliverItem instances. | 1 |
| Object-oriented | Fix Package ($P$) or Batch ($B$) at trial onset and run it to completion. | 2 |
| Location-oriented | Fix one regional priority $\sigma\in\mathcal P=\{123,132,213,231,312,321\}$. | 6 |

A priority such as $123$ ranks $\Lambda_1$ first, $\Lambda_2$ second, and $\Lambda_3$ third. At trial onset and after each regional program returns, the agent chooses the highest-ranked region with legal work. It finishes the work currently available there. Collecting an item elsewhere can make a previously visited region eligible again (Figure 2A).

All conditions use the same successor-representation navigation parameters and cost-ordered beam search with width $B=1$. Fixed orders resolve tied navigation directions and equal-cost search paths, and edge costs use the same navigation rule. Static screening fixes the object program or the regional priority and omits value learning. During learning, the regional agent makes a fresh softmax choice among eligible regions at each call, so it can produce histories beyond the six fixed priorities. [Execution rules](normative-agent.md#32-planning) · [Program selection](normative-agent.md#31-learning)

Each physical step pairs an observed action and its start and end cells $(z_t,a_t,z_{t+1})$ with the corresponding PDDL states and grounded action $(s_t,u_t,s_{t+1})$. Over $T_g(\omega)$ steps this gives the trajectory

$$
D_g(\omega)=
\bigl((z_t,a_t,z_{t+1};\,s_t,u_t,s_{t+1})\bigr)_{t=0}^{T_g(\omega)-1}.
$$

An interrupted execution retains its trajectory prefix and completion flag. Across 19,440 worlds, the design specifies $19{,}440\times9=174{,}960$ execution records. [Trajectory fields](normative-agent.md#15-data-structure)

### 2.2 Behavioral characterization

For each completed trajectory, we read the same six successful interactions in two ways. Let $\tau_k$ be the physical step of interaction $k$.

**Object pattern.** Reading Collect as C and Deliver as D gives the event sequence $\mathbf b_g(\omega)=(b_1,\ldots,b_6)$. Its order determines the object pattern $\operatorname{pat}_{\rm Obj}(D_g)$.

| Event sequence | Object pattern |
|---|---|
| CDCDCD | Package |
| CCCDDD | Batch |
| Any other legal sequence of six interactions | Mixed |

**Location sequence.** Let $\rho(z)$ be the room containing cell $z$. We keep the room at every physical step, including transit rooms. At each successful interaction we also record its room $l_k=\rho(z_{\tau_k+1})$ and the region $\lambda_k$ containing that room. The three sequences are

$$
\begin{aligned}
\mathbf l_g^{\rm full}(\omega)&=(\rho(z_0),\ldots,\rho(z_{T_g(\omega)})),\\
\mathbf l_g(\omega)&=(l_1,\ldots,l_6),\\
\boldsymbol\lambda_g(\omega)&=(\lambda_1,\ldots,\lambda_6).
\end{aligned}
$$

Count one **premature regional switch** when the next interaction occurs in a different region even though the previous region still had legal work immediately after interaction $k$. Summing over the five adjacent pairs gives

$$
N_{\rm pre}(D_g)=
\sum_{k=1}^{5}
\mathbf 1\{\lambda_{k+1}\ne\lambda_k\}\,
\mathbf 1\!\left\{\exists L\in\lambda_k:
\mathrm{HasWork}(L;s_{\tau_k+1})\right\}.
$$

Here legal work means a pickup or delivery allowed by the current state. For example, returning to a region to deliver a newly collected item adds no count if the region just left had no remaining legal work. Only the locations of successive interactions enter this count. [HasWork definition](normative-agent.md#213-location-oriented-agent)

**Task reward.** For each completed trajectory we record the cumulative task reward $V_g(\omega)$. For each regional priority $\sigma$, we also record the reward $V_{\sigma,j}(\omega)$ attributed to all calls to $\Lambda_j$ in that trial. [Task reward](normative-agent.md#14-task-reward) · [Reward attribution](normative-agent.md#31-learning)

![One trial's observed interactions give a Mixed object pattern and zero premature regional switches](figures/task-agent-simulation.png)

**Figure 2. Reading one execution record.** (A) In the example world $\omega=(L_1,L_4,L_7,L_5,L_2,L_8)$, collecting B unlocks a delivery in $\Lambda_1$. Priority $123$ therefore calls regions $1,2,1,3$. (B) The illustrated order of six interactions gives CCDDCD (Mixed). At each of the three switches the region just left has no legal work, so $N_{\rm pre}=0$. (C) Every completed record stores these behavioral measurements and its cumulative task reward. The six regional-priority records also store the reward attributed to each region.

## 3. Task selection

The unit of selection is a **world**. For each world with nine completed records, we first compare the behaviors of the three agents. We then apply two reward thresholds to the worlds that passed the behavioral screen (Figure 3). Below, trajectories and rewards in the same comparison all refer to the same $\omega$.

### 3.1 Pattern-based classification

**Object organization.** Package and Batch always produce their respective object patterns on completion. A world belongs to $\Omega_{\rm Obj}$ when Basic and all six regional priorities produce Mixed on that same layout.

$$
\Omega_{\rm Obj}=
\left\{\omega\in\Omega:
\begin{aligned}
&\operatorname{pat}_{\rm Obj}(D_{\rm Basic})=\mathrm{Mixed},\\
&\operatorname{pat}_{\rm Obj}(D_\sigma)=\mathrm{Mixed}
  \quad(\forall\sigma\in\mathcal P)
\end{aligned}
\right\}.
$$

Membership in $\Omega_{\rm Obj}$ requires one pickup and one destination per region. Otherwise, label the regions $X,Y,Z$ by their pickup counts $(2,1,0)$. If $Y$ contains a matched pair, priority $XYZ$ collects both items in $X$ before collecting the last item in $Y$. If the pair is unmatched, the destination in $Y$ accepts an item from $X$. Priority $YXZ$ therefore collects the item in $Y$ and both items in $X$ before any delivery. In either case one priority yields Batch. One pickup per region alone is insufficient. For example, three matched pairs yield Package under every regional priority.

**Location organization.** A world belongs to $\Omega_{\rm Loc}$ when every regional priority gives zero premature switches and Basic, Package, and Batch each give at least one.

$$
\Omega_{\rm Loc}=
\left\{\omega\in\Omega:
\begin{aligned}
&N_{\rm pre}(D_\sigma)=0 &&(\forall\sigma\in\mathcal P),\\
&N_{\rm pre}(D_g)>0 &&(\forall g\in\{\mathrm{Basic},P,B\})
\end{aligned}
\right\}.
$$

Both memberships depend only on behavior. They are evaluated separately, so a world can qualify under both rules.

### 3.2 Reward-based selection

Within each behavioral set, we first require an available whole-trial reward advantage over Basic. We then select layouts that favor a particular program. We specify the minimum advantage over Basic, $\epsilon_{\rm lib}>0$, and the within-library preference margin, $\epsilon_{\rm pref}>0$, before screening.

**Object organization.** Retain a world if the better of Package and Batch meets the threshold against Basic. Within that set, the difference between the two programs determines eligibility for each training block.

$$
\begin{aligned}
C_{\rm Obj}&=\{\omega\in\Omega_{\rm Obj}:
     \max(V_P,V_B)-V_{\rm Basic}\geq\epsilon_{\rm lib}\},\\
C_P&=\{\omega\in C_{\rm Obj}:V_P-V_B\geq\epsilon_{\rm pref}\},\\
C_B&=\{\omega\in C_{\rm Obj}:V_B-V_P\geq\epsilon_{\rm pref}\}.
\end{aligned}
$$

**Location organization.** A world qualifies for $C_{\rm Loc}$ if at least one of the six fixed priorities meets the whole-trial reward threshold against Basic.

$$
C_{\rm Loc}=\left\{\omega\in\Omega_{\rm Loc}:
\max_{\sigma\in\mathcal P}V_\sigma-V_{\rm Basic}\geq\epsilon_{\rm lib}
\right\}.
$$

To choose a training world for $\Lambda_j$, compare the **attributed rewards** of the three regions under each priority. The target's smallest advantage over its strongest alternative is

$$
\Delta_{\Lambda_j}(\omega)=
\min_{\sigma\in\mathcal P}
\left[V_{\sigma,j}-\max_{k\ne j}V_{\sigma,k}\right].
$$

Let $\mathcal O_j(\omega)$ denote the two objects in $\Lambda_j$. The allowed combinations are an item with its own destination or two distinct items, giving the set

$$
\mathcal S=
\bigl\{\{i,\mathrm{goal}(i)\}:i\in\{A,B,C\}\bigr\}
\cup\bigl\{\{A,B\},\{A,C\},\{B,C\}\bigr\}.
$$

Let $\mathcal P_j=\{\sigma\in\mathcal P:\sigma_1=j\}$ be the two priorities that rank $\Lambda_j$ first. Each allowed target configuration has a pickup available at trial onset, so both priorities select $\Lambda_j$ for the first regional call. At least one of them must beat Basic by the whole-trial margin. Together the three conditions define the regional training sets

$$
C_{\Lambda_j}=
\left\{\omega\in C_{\rm Loc}:
\begin{aligned}
&\mathcal O_j(\omega)\in\mathcal S,\\
&\Delta_{\Lambda_j}(\omega)\geq\epsilon_{\rm pref},\\
&\max_{\sigma\in\mathcal P_j}V_\sigma-V_{\rm Basic}\geq\epsilon_{\rm lib}
\end{aligned}
\right\},\qquad j=1,2.
$$

Report how many worlds survive each screen, including how many regional candidates pass the target-first test. This test establishes that a target-first advantage is available on each selected world. How much of that advantage the agent achieves as it learns remains an empirical question.

![Three successive screens for worlds based on behavioral differences, reward over Basic, and program preference](figures/task-selection-return-criteria.png)

**Figure 3. From behavioral differences to training worlds.** The rows show the behavioral screen, the whole-trial reward advantage over Basic, and the criteria for each training subset. For a regional training world, the target must have an allowed configuration, its attributed reward must exceed the alternatives by the required margin under all six priorities, and at least one of the two target-first priorities must beat Basic by the whole-trial margin.

## 4. Block design

Draw worlds at random from the four training subsets to form two independent sequences (Figure 4). The object sequence presents $C_P$ followed by $C_B$. The location sequence presents $C_{\Lambda_1}$ followed by $C_{\Lambda_2}$. Use equally many trials per block and randomize their order within each block. All three agents receive the same ordered worlds within each sequence. The two learning agents start each sequence with fresh program values and retain them across the block transition.

Use the Section 2 records for the sampled worlds to check for unintended differences. In the object sequence, compare the three regions' attributed rewards within each block under each fixed priority. In the location sequence, compare the distribution of $V_P$ across blocks and do the same for $V_B$.

![Two independent training sequences, each with two equal-length blocks sampled from the selected worlds](figures/task-block-design.png)

**Figure 4. Training sequences for program value learning.** (A) Package-favorable trials precede Batch-favorable trials. (B) Trials favoring $\Lambda_1$ precede trials favoring $\Lambda_2$. Each rectangle represents one sampled trial. The number shown is illustrative.

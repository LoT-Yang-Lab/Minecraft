# Task 1 — Identifying program libraries through reversal learning

[Task design overview](task-design.md)

## 1. Experimental rationale

### 1.1 Scientific question

How does the organization of knowledge shape what people learn from reward? In reversal learning, the relative rewards of two options switch (Hampton et al., 2006). We apply this manipulation to programs (Eckstein & Collins, 2020). Participants receive the delivery goal and rules and choose how to solve each layout. We test whether their order of collection and delivery or their first pickup region follows the program rewarded in the preceding block.

### 1.2 Task environment

The delivery task uses ten rooms. The agent starts in $L_0$ with an empty backpack. Rooms $L_1$–$L_3$, $L_4$–$L_6$ and $L_7$–$L_9$ form regions $\Lambda_1$, $\Lambda_2$ and $\Lambda_3$, respectively.

A three-item world $\omega$ lists the initial room numbers of $A,B,C,\mathrm{goalA},\mathrm{goalB},\mathrm{goalC}$, in that order. For example, $\omega=(1,4,7,2,5,8)$ places item $A$ in $L_1$ and its matched destination $\mathrm{goalA}$ in $L_2$. Each placement room has one designated interaction cell.

The goal $G$ is to deliver each item to its matched destination. The agent receives a point for each successful interaction and pays movement, interaction and load costs under the shared task rules. [Normative agent](normative-agent.md)

## 2. Task space

The task space $\Omega_3$ contains all worlds in which three items and their matched destinations occupy six distinct rooms, with exactly two interaction targets per region.

We characterize each world by its delivery relationships between regions and its spatial placement of objects within each region.

### 2.1 Regional delivery structure

For a world $\omega$, we define the regional delivery matrix $\mathbf M(\omega)$ as

$$
M_{jk}(\omega)
=
\#\{i:p_i\in\Lambda_j,\ d_i\in\Lambda_k\},
$$

where $p_i$ and $d_i$ denote the initial pickup and matched destination rooms of item $i$. Each row gives a pickup region and each column gives a destination region.

Diagonal entries count within-region deliveries and off-diagonal entries count cross-region deliveries. The two-object constraint in each region gives

$$
\sum_k M_{jk}+\sum_k M_{kj}=2,
\qquad j=1,2,3.
$$

Up to a simultaneous permutation of rows and columns, the admissible matrices form five structural types.

| Type | Delivery structure | Representative matrix | Number of matrices |
|---|---|---|---:|
| I | Fully matched | $\begin{pmatrix}1&0&0\\0&1&0\\0&0&1\end{pmatrix}$ | 1 |
| II | Reciprocal delivery | $\begin{pmatrix}1&0&0\\0&0&1\\0&1&0\end{pmatrix}$ | 3 |
| III | Parallel delivery | $\begin{pmatrix}1&0&0\\0&0&2\\0&0&0\end{pmatrix}$ | 6 |
| IV | Cyclic delivery | $\begin{pmatrix}0&1&0\\0&0&1\\1&0&0\end{pmatrix}$ | 2 |
| V | Acyclic delivery | $\begin{pmatrix}0&1&1\\0&0&1\\0&0&0\end{pmatrix}$ | 6 |
| Total | | | 18 |

Figure 1 pairs each layout with its regional delivery matrix, $\mathbf M_{\rm I},\ldots,\mathbf M_{\rm V}$. Use the first column as a room key for all five layouts.

![Five layouts on the same ten-room map and their regional delivery matrices](figures/task-space-delivery-matrix.png)

**Figure 1. Regional delivery structures.** (A) All five layouts use the same six rooms. The first map labels all ten rooms outside their boxes. A charcoal meeple marks the agent’s starting room in each layout. The three regions are labeled $\Lambda_1,\Lambda_2,\Lambda_3$. Filled squares mark items and outlined circles mark their destinations. Item and destination letters match, with indigo for A, purple for B and teal for C. (B) Rows give pickup regions and columns give destination regions. Cell colors identify the items and numerals give the delivery counts. In Type III, the purple and teal triangles share a cell because items B and C both travel from $\Lambda_2$ to $\Lambda_3$. White cells indicate zero deliveries.

The matrix also describes the work available within each region. Starting with an empty backpack and all items uncollected, the number of interactions that can be completed without leaving region $\Lambda_j$ is

$$
a_j(\mathbf M)=\sum_k M_{jk}+M_{jj}.
$$

| Within-region relationship | Pair type | $a_j$ |
|---|---|---:|
| Matched item–destination pair | M | 2 |
| Two items | I | 2 |
| Unmatched item–destination pair | U | 1 |
| Two destinations | D | 0 |

### 2.2 Spatial placement

Each region contains one entry room (E) directly connected to $L_0$ and two non-entry rooms (N).

Read the two objects in each region in the order they appear in $\omega$ (§1.2). In the spatial configuration $\kappa_j$, the first letter gives the room type of the first object and the second letter gives the room type of the second object.

$$
\kappa_j\in\{\mathrm{EN},\mathrm{NE},\mathrm{NN}\}.
$$

Each configuration admits two concrete room assignments. The spatial configuration of a world is therefore

$$
\boldsymbol\kappa(\omega)
=(\kappa_1,\kappa_2,\kappa_3).
$$

Each regional delivery matrix admits $3^3=27$ spatial configurations.

### 2.3 Trial specification

A trial structure is defined by its regional delivery matrix and spatial configuration,

$$
\theta=(\mathbf M,\boldsymbol\kappa).
$$

The corresponding set of worlds is

$$
\Omega_\theta=
\{\omega\in\Omega_3:
(\mathbf M(\omega),\boldsymbol\kappa(\omega))=\theta\}.
$$

For each trial structure, the number of compatible worlds is

$$
|\Omega_\theta|
=
2^3\frac{3!}{\prod_{j,k}M_{jk}!}.
$$

The complete task space consists of 486 trial structures and 19,440 concrete worlds.

| Type | Delivery matrices | Spatial configurations | Trial structures | Worlds per structure |
|---|---:|---:|---:|---:|
| I | 1 | 27 | 27 | 48 |
| II | 3 | 27 | 81 | 48 |
| III | 6 | 27 | 162 | 24 |
| IV | 2 | 27 | 54 | 48 |
| V | 6 | 27 | 162 | 48 |
| Total | 18 | | 486 | |

| | Delivery matrix | Spatial configuration | Compatible worlds |
|---|---|---|---|
| Example | $\mathbf M_{\rm II}$ | $(\mathrm{EN},\mathrm{NN},\mathrm{NE})$ | $(1,5,8,2,7,6)$, $(1,5,8,3,7,6)$, … (48 worlds) |

To generate a trial, select the entry with the desired matrix and spatial configuration, then sample a six-room tuple from its list of worlds. [Complete lookup table](trial-structure-worlds.json)

Worlds within the same trial structure share regional delivery relationships and coarse spatial configurations but may differ in their exact navigation costs. Behavioral predictions and task rewards are evaluated on concrete worlds.

## 3. Agent hypotheses

We design two blockwise learning tasks, comparing Object-oriented and Location-oriented agents with Basic, respectively.

### 3.1 Program preferences

We consider three program libraries and six agent configurations.

| Agent | Program library | Configuration | Preferred program |
|---|---|---|---|
| Basic | CollectItem, DeliverItem | Basic | None |
| Object-oriented | Package, Batch | $O_P$ | Package |
| Object-oriented | Package, Batch | $O_B$ | Batch |
| Location-oriented | WorkInRegion($\Lambda_j$) | $\mathrm{Loc}_1$ | Region 1 |
| Location-oriented | WorkInRegion($\Lambda_j$) | $\mathrm{Loc}_2$ | Region 2 |
| Location-oriented | WorkInRegion($\Lambda_j$) | $\mathrm{Loc}_3$ | Region 3 |

### 3.2 Agent simulation

Select one representative world $\omega_\theta\in\Omega_\theta$ for each of the 486 matrix and spatial configuration combinations. Simulate the six configurations at beam width $B=1$ with shared navigation parameters and deterministic tie-breaking. Each structured agent selects its preferred program whenever eligible. Program values stay fixed.

Record the execution sequence $D_g$ and whole-trial return $V_g$ for configuration $g$. For each regional configuration, also record the cumulative return attributed to each region across all its calls. [Agent definition](normative-agent.md)

## 4. Blockwise task design

### 4.1 Object-oriented sequence

We construct two blocks favoring Package and Batch, respectively.

**Execution patterns.** The six interactions are classified into three patterns.

| Pattern | Interaction sequence | Legal grounded sequences |
|---|---|---:|
| Package | CDCDCD | 6 |
| Batch | CCCDDD | 36 |
| Mixed | CCDCDD, CCDDCD, CDCCDD | 48 |

Enumerate all $6!/2^3=90$ grounded sequences that collect each item before delivering it. Let $\operatorname{pat}_{\rm Obj}(D_g)$ denote the execution pattern of agent $g$.

**Path-length comparison.** Let $\mathcal Y_p(\omega)$ denote the legal interaction sequences of pattern $p$. For a sequence $Y$ visiting interaction rooms $(l_1,\ldots,l_6)$, define its room-level path length as

$$
H(Y)=\sum_{k=0}^{5}d_R(l_k,l_{k+1}),
\qquad l_0=L_0,
$$

where $d_R$ is the shortest room-hop distance.

For each execution pattern, compute

$$
H_p^*(\omega)
=
\min_{Y\in\mathcal Y_p(\omega)}H(Y),
\qquad p\in\{\mathrm{Package},\mathrm{Batch},\mathrm{Mixed}\}.
$$

Record the shortest pattern and any ties. The simulated return also depends on within-room navigation and the load carried.

| Trial structure   | $H_{\mathrm{Package}}^*$ | $H_{\mathrm{Batch}}^*$ | $H_{\mathrm{Mixed}}^*$ | Shortest pattern | Basic pattern | $V_{\mathrm{Package}}$ | $V_{\mathrm{Batch}}$ | $V_{\mathrm{Basic}}$ | Block |
| ----------------- | -----------------------: | ---------------------: | ---------------------: | ---------------- | ------------- | ---------------------: | -------------------: | -------------------: | ----- |
| $(\mathbf M_{\rm I},(\mathrm{EN},\mathrm{NE},\mathrm{NN}))$  |                        — |                      — |                      — | —                | —             |                      — |                    — |                    — | —     |
| $(\mathbf M_{\rm II},(\mathrm{NN},\mathrm{EN},\mathrm{NE}))$ |                        — |                      — |                      — | —                | —             |                      — |                    — |                    — | —     |

Select training worlds with a unique shortest pattern and the following simulated behavior and returns. Sample multiple structures and balance regional delivery matrices across the two blocks.

| Block | Shortest pattern | Basic pattern | Return ordering |
|---|---|---|---|
| Package | Package | Mixed | $V_{\mathrm{Package}}>\max(V_{\mathrm{Batch}},V_{\mathrm{Basic}})$ |
| Batch | Batch | Mixed | $V_{\mathrm{Batch}}>\max(V_{\mathrm{Package}},V_{\mathrm{Basic}})$ |

### 4.2 Location-oriented sequence

We construct three blocks favoring the regional programs associated with $\Lambda_1$, $\Lambda_2$ and $\Lambda_3$, respectively.

**Candidate regional values.** Use the local interaction count $a_j(\mathbf M)$ from §2.1. Mark region $\Lambda_j$ with $+$ if $a_j=2$ and with $-$ otherwise. Select delivery matrices with exactly one $+$, then use simulated regional returns to check the learning signal. The three-letter codes below give the local pair types in region order $\Lambda_1,\Lambda_2,\Lambda_3$.

| Block | Preferred region | Candidate value signs | Type II · Reciprocal delivery | Type V · Acyclic delivery |
|---|---|---|---|---|
| 1 | $\Lambda_1$ | $(+,-,-)$ | MUU | IUD, IDU |
| 2 | $\Lambda_2$ | $(-,+,-)$ | UMU | UID, DIU |
| 3 | $\Lambda_3$ | $(-,-,+)$ | UUM | UDI, DUI |

**Premature regional switches.** Let $\lambda_k$ denote the region of interaction $k$, and $\tau_k$ its physical step. Define

$$
N_{\rm pre}(D_g)=
\sum_{k=1}^{5}
\mathbf 1\{\lambda_{k+1}\ne\lambda_k\}
\mathbf 1\left\{
\exists L\in\lambda_k:
\mathrm{HasWork}(L;s_{\tau_k+1})
\right\}.
$$

The Location-oriented agent completes available work within a region before switching, giving $N_{\rm pre}=0$.

**Regional returns.** On a completed trial, each region earns two interaction points. Its attributed return is $V_{g,j}=2-J_{g,j}$, where $J_{g,j}$ includes the approach and execution costs of every call to $\Lambda_j$. Repeat each row for $g=\mathrm{Loc}_1,\mathrm{Loc}_2,\mathrm{Loc}_3$ so each configuration retains its own return vector.

| Trial structure | Candidate value signs | $N_{\rm pre}(D_{\rm Basic})$ | Configuration $g$ | $V_{g,1}$ | $V_{g,2}$ | $V_{g,3}$ | Block |
|---|---|---:|---|---:|---:|---:|---|
| $(\mathbf M_{\rm II},(\mathrm{EN},\mathrm{NN},\mathrm{NE}))$ | $(+,-,-)$ | — | $\mathrm{Loc}_1$ | — | — | — | — |
| $(\mathbf M_{\rm II},(\mathrm{EN},\mathrm{NN},\mathrm{NE}))$ | $(+,-,-)$ | — | $\mathrm{Loc}_2$ | — | — | — | — |
| $(\mathbf M_{\rm II},(\mathrm{EN},\mathrm{NN},\mathrm{NE}))$ | $(+,-,-)$ | — | $\mathrm{Loc}_3$ | — | — | — | — |

Select worlds where Basic switches prematurely ($N_{\rm pre}>0$) and the target region earns more than either alternative when preferred. Favor worlds where that ordering holds under all three configurations. Vary delivery matrices and spatial configurations within each block.

### 4.3 Common probe trials

Reserve Type IV (cyclic delivery) worlds for probes in both sequences. Both cycle directions have one pickup and one unmatched destination in each region (UUU), so all three regional programs are eligible at trial onset. The two directions have distinct delivery matrices.

Select probe trials using the behavioral characterization in §§4.1–4.2.

| Probe | Delivery structure | Selection criterion |
|---|---|---|
| Object probe | IV · Cyclic | Basic pattern is Mixed |
| Location probe | IV · Cyclic | $N_{\rm pre}(D_{\rm Basic})>0$ |

Worlds satisfying both criteria can be used in both sequences.

Repeat the same probe worlds within each sequence. The table shows one possible order. Block order can be counterbalanced across participants, and pilot data will determine trial counts.

| Sequence | Baseline | Block 1 | Probe 1 | Block 2 | Probe 2 | Block 3 | Probe 3 |
|---|---|---|---|---|---|---|---|
| Object | IV probes | Package | IV probes | Batch | IV probes | — | — |
| Location | IV probes | Region 1 | IV probes | Region 2 | IV probes | Region 3 | IV probes |

For the learning simulation, run each sequence continuously. Initialize program values at zero at the start of each sequence, retain them across blocks and update them after each successfully completed trial, including probes. Basic has no value updates. [Learning rule](normative-agent.md#31-learning)

## 5. Behavioral predictions

| Agent | Object sequence | Location sequence |
|---|---|---|
| Basic | No history-dependent preference on common probes | No history-dependent preference on common probes |
| Object-oriented | Preference shifts between Package and Batch | Unchanged first-pickup distribution on common probes at $B=1$ |
| Location-oriented | Possible indirect changes in object patterns | First-pickup preference follows the rewarded region |

Compare trial-by-trial execution sequences and responses to common probes with predictions from the three candidate program libraries. [System identification](system-identification.md)

**Related reading**

- **Reversal learning.** Hampton, Bossaerts & O’Doherty (2006) used choices around probabilistic reward reversals to compare simple reinforcement learning with inference about which option was currently more rewarding. [The role of the ventromedial prefrontal cortex in abstract state-based inference during decision making in humans, *Journal of Neuroscience*](https://doi.org/10.1523/JNEUROSCI.1010-06.2006)
- **Value learning at the task-set level.** Eckstein & Collins (2020) provide the closest precedent for our manipulation. Figure 2B shows how mean reward varied across task sets while each stimulus and each action had the same marginal mean reward as its peers. Figure 1 links the hierarchical model to the observed learning curves. [Computational evidence for hierarchically structured reinforcement learning in humans, *PNAS*](https://doi.org/10.1073/pnas.1912330117)
- **Inferring reusable representations.** Collins & Frank (2013) tested whether participants reused abstract rules by predicting which new contexts would produce positive or negative transfer. This illustrates how distinct behavioral predictions can provide evidence for a latent representation. [Cognitive control over learning: Creating, clustering, and generalizing task-set structure, *Psychological Review*](https://doi.org/10.1037/a0030852)

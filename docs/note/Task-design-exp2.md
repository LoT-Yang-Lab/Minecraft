# Task 2 — Constructing cognitive maps for resource-limited planning

[Task design overview](task-design.md) · [Normative agent](normative-agent.md) · [Task 1](Task-design-exp1.md)

## 1. Experimental rationale

**How do people organize knowledge to reduce the computational demands of planning?**

In Task 1, we infer participants' program libraries from their learning and execution behavior. In Task 2, participants construct their own programs from basic action schemas and use the resulting cognitive map to plan a solution. We test whether structured knowledge enables people to find good solutions with limited search resources.

The task rules and physical map are shared across participants. A program library determines how actions are grouped, which alternatives remain available, and where choices occur in the cognitive graph. Different libraries can therefore reduce the computational demands of search, but may also exclude useful solutions.

## 2. Experimental procedure

### 2.1 Task environment

Use the same fixed ten-room map as in Task 1. The agent starts in $L_0$, and rooms $L_1$–$L_9$ form three regions $\Lambda_1,\Lambda_2,\Lambda_3$, each containing three rooms. Four items $A,B,C,D$ and their four matched destinations occupy eight distinct task rooms, leaving one room empty. Each task room has one designated interaction cell. The backpack holds all four items.

The action schemas, spatial MDP, navigation policy and task costs follow the [Normative agent](normative-agent.md), with the goal and capacity extended to four items. A complete plan earns eight interaction points, so its predicted task reward is $8-J$, where $J$ is the total movement, interaction and carrying cost.

### 2.2 Experimental stages

| Stage | Participant's task | Information available |
|---|---|---|
| Tutorial | Learn the action schemas, program-building tools and planning interface. | Fixed map, task rules and example layouts. |
| Program construction | Drag action-schema blocks into programs; add variable bindings, loops and spatial constraints. Inspect the induced search graph on practice layouts. | Practice layouts only; test layouts remain hidden. |
| Planning probes | Lock the library, reveal a new layout, and manually explore the search tree. Submit a complete delivery plan. | Full initial layout, revealed successor states and simulated costs. |

Keep the library fixed across a block of novel probe layouts. A later construction block may allow revision. Participants receive no trial-end reward feedback during the probe block; the simulated costs remain available for planning. Use separate practice and test layouts.

## 3. Constructing a program library

### 3.1 Program-building grammar

The builder provides the three PDDL action schemas as draggable blocks. Participants combine these blocks into reusable programs rather than select named strategies such as Package or Batch.

| Action block | Meaning |
|---|---|
| `Navigate` | Move to the interaction target. The target is determined by the following Collect or Deliver block. |
| `Collect(x)` | Collect an uncollected item bound to variable `x`. |
| `Deliver(x)` | Deliver a carried item bound to `x` to its matched destination. |

Three construction tools organize these blocks:

| Tool | Meaning |
|---|---|
| **Bind** | The same variable denotes the same item within its scope; a new binding is selected from feasible items. |
| **Repeat** | Repeat an ordered sequence until a specified task condition holds. Variables local to the loop are rebound on each iteration. |
| **Spatial Scope** | Restrict a set of alternative interaction programs to a region, completing available work one room at a time before returning. |

The loop conditions are provided by the interface: all items collected, all items delivered, or task completed. A sequence terminates after its final block unless enclosed in a loop. The compiler checks action preconditions, bindings and termination conditions. A program with no feasible refinement is unavailable; a partial plan with no legal continuation before the goal is a dead end. Loops cannot generate empty, non-progressing calls.

These tools provide a restricted grammar over the existing HTN refinements, not new primitive actions or unrestricted code generation. In the first implementation, a Spatial Scope contains alternative Navigate–Collect or Navigate–Deliver sequences. More general nested programs can be introduced later.

### 3.2 Object-oriented programs

For compactness, let `C(x)` denote `[Navigate, Collect(x)]` and `D(x)` denote `[Navigate, Deliver(x)]`. Participants assemble the underlying blocks in the interface.

| Reference library | Programs constructed from the blocks | Call boundary |
|---|---|---|
| Basic | `C(x)`; `D(x)` | Return after each interaction. |
| Package | `Repeat until task completed { C(x); D(x) }` | Select at trial onset; return at the task goal. |
| Batch | `Repeat until all collected { C(x) }; Repeat until all delivered { D(x) }` | Select at trial onset; return at the task goal. |

Package binds the same item across collection and delivery, and binds a new item on each iteration. Batch uses independent item choices in its two phases. The Object-oriented reference library contains both Package and Batch; only one is selected at the start of a trial, consistent with the normative agent.

### 3.3 Location-oriented programs

Participants construct spatial programs by dragging a region from the map (or a generic region block) into the editor, creating a Spatial Scope. They then place alternative interaction programs inside the scope.

```text
Region(r) — until no available work
┌─────────────────────────────────────────┐
│ Room(l) — clear one room at a time      │
│ ┌─────────────────────────────────────┐ │
│ │ Navigate → Collect(x)               │ │
│ │               OR                    │ │
│ │ Navigate → Deliver(x)               │ │
│ └─────────────────────────────────────┘ │
└─────────────────────────────────────────┘
```

The interface automatically supplies the room-first organization and return conditions of `WorkInRegion` and `WorkInRoom` in the normative agent (§2.1.3). The two enclosed sequences are alternatives, not consecutive steps. For the complete regional program, the applicable work in room $L$ is defined by the existing predicate

$$
\mathrm{HasWork}(L;s).
$$

A room has work if it contains an uncollected item or the destination of an item currently carried by the agent. Within a regional call:

1. Bind a room with available work in the selected region.
2. Perform an applicable interaction in that room, retaining the room binding until no work remains there.
3. Choose another room with available work in the same region.
4. Return when the region has no remaining applicable work, or the task goal holds.

Recompute available work after every interaction. An unmatched destination is not available merely because it lies in the selected region; its item must already have been collected. A previously cleared region may become available again following a collection elsewhere.

Navigation inherits the regional constraint: the agent may approach the selected region from outside, but after entering it may not leave before the regional program returns. This restriction concerns physical movement as well as interaction targets.

A generic `Region(r)` scope generates the three callable programs `WorkInRegion(Λ₁)`, `WorkInRegion(Λ₂)` and `WorkInRegion(Λ₃)`. The complete Location-oriented reference library contains these three instances. Participants can also construct scopes containing only Collect or only Deliver; in these extensions, the return condition considers only the included interactions. Such restricted scopes are not equivalent to the normative Location-oriented library.

In the present one-target-per-room task, the room-level commitment is usually trivial; we retain it to match the normative definition and permit future multi-target rooms.

### 3.4 Library construction and program selection

Only programs explicitly added to the library $\mathcal L$ are independently callable. The basic schemas remain available as construction materials, not as automatic fallback actions during search. Otherwise, a structured program would not necessarily restrict the set of reachable plans.

Participants may combine object and spatial programs. Each call commits to its refinement until return; another library entry cannot interrupt an active call. For the canonical reference programs, retain the call boundaries in §§3.2–3.3. In a mixed library, Basic calls, finite sequences and eligible spatial calls may be selected at a free call boundary; the canonical trial-level Package and Batch calls remain onset-only. Analyze mixed libraries as extensions of the three reference models. Validate their syntax before locking, but do not guarantee that every test layout is solvable: failure to construct a sufficient library is itself informative.

## 4. Interactive planning

### 4.1 Interface

```text
┌────────────────────────────────────────────────────────────────┐
│ PROGRAM LIBRARY                                                │
│ Navigate | Collect(x) | Deliver(x) | Bind | Repeat | Scope      │
│ P1 [ ... ]       P2 [ ... ]       P3 [ ... ]       Lock library │
├───────────────────────────────┬────────────────────────────────┤
│ PHYSICAL WORLD                │ SEARCH TREE                    │
│ Fixed map and item placements │ Progress states (A, B, C, D)   │
│ Agent cell and room           │ Program, binding and edge cost │
│ Backpack and delivery status  │ Open branches and total costs  │
│ Physical trajectory / Replay  │ Selected state path / Submit   │
└───────────────────────────────┴────────────────────────────────┘
```

**Program library.** Editing the blocks updates the practice graph. During probes the library is locked. Selecting an edge highlights its generating program and the executed schema blocks. The color and name follow the edge even when the program returns at the destination node. The selected-state detail shows which program, if any, remains active there.

**Left — Physical world.** Display the fixed map, all initial interaction targets, and the physical state associated with the selected search node: agent position, remaining items, backpack and completed deliveries. Overlay the simulated route from the trial start to that node and allow replay of the physical movements. Selecting another node changes the hypothetical state and route; it does not execute the plan in the real environment.

**Search tree.** Each circle shows four progress digits in A, B, C, D order. Read 0 as uncollected, 1 as carrying and 2 as delivered. Each colored edge names the generating program and grounded refinement. Its weight (+) gives this transition's execution cost. The total (Σ) at a state gives its root-to-state cost. The local view shows all revealed immediate successors, using a scrollable list for wide forks. Open branches lists every revealed, unexpanded, undiscarded non-goal node in reveal order, with its ID, progress, room, program context and total cost.

Selecting a state in the path restores its hypothetical position, backpack, deliveries and physical trajectory. History also gives access to siblings, discarded branches and complete plans by node ID. Previewing or replaying an existing state costs no expansion. A participant can submit any revealed goal on an available branch.

### 4.2 Program-induced successors

Following the normative agent (§2.3), a search node records the physical and logical state $s$, the active program $g$, its remaining refinement $\rho$, and bound variables $b$:

$$
v=(s,g,\rho,b).
$$

The library determines the successor function

$$
\operatorname{Succ}_{\mathcal L}(v).
$$

At a free call boundary, the available successors arise from eligible library calls and their feasible bindings. Within a call, they arise only from refinements of the active program. The system applies the PDDL preconditions and effects, advances the refinement and evaluates navigation and interaction costs under the shared model. Call and return markers incur no physical cost. The displayed search tree unfolds the induced cognitive graph from the trial's initial state; distinct paths can reach the same progress state with different positions, bindings or costs.

The same successor units define the interactive tree and its offline search models. Each interaction below includes navigation to its target.

| Program | One revealed transition | When expansion resumes |
|---|---|---|
| CollectItem / DeliverItem | One grounded collection or delivery | At the next free call boundary |
| Package | Collect and deliver the same bound item | After every completed item, within the original Package call until goal |
| Batch | One interaction in CollectAll or DeliverAll | After each interaction, including the last collection before delivery |
| WorkInRegion | One eligible interaction in the current WorkInRoom refinement | Within the room while work remains, then within the region while work remains, then at a free call boundary |

For a participant-built sequence, consecutive interactions share an edge only when the next operation is forced and reuses the same bound variable and item within the same sequence or repeat iteration. A fresh binding (including `*`), a new iteration or phase, a room interaction, a call return or a goal closes the edge. Program entry, phase changes and returns add no physical cost or extra search nodes. The trace retains every constituent interaction and grid movement.

With Package, the state path for A–B–C–D is `0000 → 2000 → 2200 → 2220 → 2222`. The participant can leave `2220` open while comparing other paths and return to expand it. That expansion reveals one transition for collecting and delivering D, with the cost of both navigation segments and both interactions. In Batch, reaching `1000` allows collection of B, C or D. Delivery of A becomes eligible after all four items have been collected.

### 4.3 Search operations and plan submission

An expansion reveals all legal immediate successors of the selected node in the chosen display representation, together with their costs. Only the revealed portion of the tree is shown. On practice layouts the editor can preview the first layer immediately; in test trials start from the root and use the same reveal rule for every library. The computer generates feasible alternatives but does not automatically choose which branch to expand, prune the frontier, or recommend a solution.

For example, suppose $\Lambda_1$ contains $A,B,\mathrm{goalC}$ and the backpack is empty. After selecting `WorkInRegion(Λ₁)`, two possible first interactions are Collect(A) and Collect(B). The destination of C is not yet eligible. Both branches must finish the currently available regional work before another region can be selected. The selected ordering determines the physical endpoint and cost, even if both paths collect the same items.

On the practice layout, both orders in Region 3 reach a free call boundary with progress `0011`. Collecting C then D ends in L8 at total cost 0.90. Collecting D then C ends in L7 at total cost 1.20. The two nodes retain separate histories. Starting WorkInRegion in Region 1 and collecting A next costs 0.60 from the first endpoint and 1.05 from the second.

Participants may revisit previously revealed alternatives, including earlier call boundaries, until they submit a root-to-goal path. Program commitment is enforced along each hypothetical path, not by forbidding exploration of other paths. The final plan is replayed in the physical map; no physical execution or value update occurs during the search.

The normative Location-oriented model searches to a regional return before selecting another region. Compare this call-wise search with a global search over the induced tree if participants reconsider earlier regional choices. The two models have the same library but different planning algorithms.

## 5. Task space and probe selection

### 5.1 Task space

As in Task 1, a world is specified by the initial room assignments:

$$
\omega=(l_A,l_B,l_C,l_D,l_{\mathrm{goalA}},l_{\mathrm{goalB}},l_{\mathrm{goalC}},l_{\mathrm{goalD}}).
$$

The eight targets occupy distinct rooms in $\{1,\ldots,9\}$. The task space $\Omega_4$ contains

$$
|\Omega_4|=\frac{9!}{(9-8)!}=362{,}880
$$

labeled worlds. Regional occupancies are always a permutation of $(3,3,2)$.

Define a regional matching matrix $M(\omega)$ with entries

$$
M_{jk}(\omega)=\#\{i:l_i\in\Lambda_j,\ l_{\mathrm{goal}i}\in\Lambda_k\}.
$$

The diagonal counts matched pairs within each region; the off-diagonal entries count cross-region delivery requirements. A region contains only unmatched targets when $M_{jj}=0$. As in Task 1, separate relational structure from spatial assignment: worlds with the same matrix may have different room placements and navigation costs.

| Candidate layout | $\Lambda_1$ | $\Lambda_2$ | $\Lambda_3$ |
|---|---|---|---|
| Mostly matched | A, goalA, B | C, goalC, goalB | D, goalD |
| Fully unmatched | A, B, goalC | C, goalA, goalD | D, goalB |

The second layout contains cross-region dependencies and may require revisiting a region under the regional program. These are candidate difficult layouts, not yet validated probes. Sample multiple room assignments for each relational structure.

### 5.2 Select informative probes

Simulate the canonical libraries using the cost-ordered beam search of the normative agent, with different beam widths $B$ (e.g., $1,2,4,8,\infty$). For Object-oriented search, evaluate Package and Batch separately; for Location-oriented search, specify the regional dispatch policy and distinguish call selection from search within a call. Hold program values fixed. Evaluate concrete layouts rather than infer difficulty from matching structure alone.

For each library and search configuration, record predicted execution cost, search trace, node expansions and completion. Obtain the best attainable cost within each library by enumerating feasible complete plans under the same cost and navigation model. For reference, the four-item task admits $8!/2^4=2{,}520$ unrestricted legal interaction orders, of which 24 are pure Package orders and 576 are pure Batch orders.

| Probe type | Selection criterion |
|---|---|
| Control | Different libraries and search widths yield similarly good solutions with little search. |
| Representation-sensitive | Libraries differ in reachable plans or attainable execution cost even with sufficient search. |
| Search-sensitive | Different widths or search strategies within the same library yield distinguishable traces or solution costs. |
| Representation × search | One library attains a common solution quality with less search than another. |

Balance regional structure, spatial assignment and baseline difficulty where possible. Use held-out layouts for prediction. The final probe set should be selected by simulation and model recovery, not simply by the number of unmatched targets.

## 6. Behavioral analysis

Record the constructed library (including its edit history and construction time), program calls and bindings, node expansion order, revealed successors, branch inspections and discards, final plan, physical route, predicted execution cost and planning time.

In the [demo](Task2-demo.html), each manual expansion records the current fork, selected node, display format and visible node IDs in the fork, open list and history immediately before expansion. Visibility requires the centre of a node label or list row to lie inside both its scrollable container and the browser viewport. It measures an opportunity to see a choice. The log distinguishes an explicit jump to an earlier branch from a change in which rows are visible while scrolling.

The library is observed rather than inferred. Conditional on this representation, fit candidate search strategies and effective beam widths to the expansion trace and submitted plan. Compare cost-ordered beam search with alternative search rules. The number of visible nodes is not itself the participant's beam width; the interface supplies external memory and simulated costs.

The [offline comparison](analyze-task2-search.cjs) checks which policies support the observed expansions and submitted endpoint. From the project root, run `node note/analyze-task2-search.cjs TRACE.json` on an exported session, or `node note/analyze-task2-search.cjs --simulate` to locate illustrative decisions where the policies diverge. The comparison uses beam widths 1, 2, 4, 8 and unbounded search, plus depth-first search. It retains admissible cost ties and flags unresolved computations. A model must take a terminal node from its frontier to finish, whereas the participant can submit a revealed goal by selecting it. The output reports these two decisions separately and gives within-call comparisons for trial-level and regional programs.

For example, on the Basic practice layout, suppose the first two expansions are the root and `1000` (collect A). Width 1 can next expand `1001` or `2000` under that branch, each at total cost 0.90. Width 2 returns to a root sibling, `0100` or `0010`, each at total cost 0.40. Both models see the same four successors when `1000` is expanded. Their predictions differ because they retained different paths at the previous expansion.

For each library, distinguish its best attainable execution cost from the additional cost due to limited search. At matched solution quality, report manual expansions with zero, one and multiple legal successors separately. A single-successor expansion is still a choice of which global frontier node to expand. Count the revealed transitions and all their constituent interactions, including alternatives outside the submitted path. Report submitted path length, underlying interactions and physical execution cost separately. When regional navigation changes edge costs, distinguish that effect from restrictions on interaction order.

Export v6 records `program-unit-v1`, the legal successor count and constituent interaction count per expansion, and the submitted state path with node IDs. The analyzer replays v4/v5 using their original deterministic-chain boundaries. Consequently, an old edge that crossed an item boundary contributes only the expansions that the participant actually made. The practice editor's automatic preview is separate from probe behavior.

The free-construction condition measures preferences for organizing knowledge. To test whether representation causally improves planning, include a counterbalanced assigned-library comparison with the same interface and matched probe layouts. Pilot data and model recovery will determine the final trial counts, search limits and identifiable model parameters.

## Related work

- Zhao et al. (2025), *Discovering Hidden Laws in Innovation by Recombination*, Fig. 1: a discovery-game interface separates the physical environment from an automatically maintained record of recipes. Here the external representation is instead constructed by the participant and directly determines the available planning successors.
- Correa et al. (2025), [Exploring the hierarchical structure of human plans via program generation](https://doi.org/10.1016/j.cognition.2024.105990): program construction and reuse as observable aspects of hierarchical planning.
- Zylberberg (2021), [Decision prioritization and causal reasoning in decision hierarchies](https://doi.org/10.1371/journal.pcbi.1009688): active query sequences as evidence about search strategies in decision hierarchies.

**Implementation status.** The offline demo implements the restricted grammar in §3, including Repeat and Spatial Scope. It supports manual expansion and branch revisits, route replay and JSON trace export. The sample layouts illustrate planning choices. The room and doorway geometry, navigation parameters, probe selection, model recovery and experimental timing still require validation before data collection.

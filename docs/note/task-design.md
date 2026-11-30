# Task design: Knowledge representation and search in human problem solving

[Experiment 1 · Interactive delivery](Task-design-exp1.md) · [Experiment 2 · Interactive planning](Task-design-exp2.md)

## 1. Scientific questions

**How does the structure of human knowledge shape the computational efficiency of problem solving?**

We hypothesize that people organize task knowledge into reusable programs, learn when to use them, and search over the alternatives permitted by those programs.

| Cognitive function | Scientific question                                         | Computational hypothesis |
| ------------------ | ----------------------------------------------------------- | ------------------------ |
| Representation     | How is problem-solving knowledge organized?                 | Program library          |
| Learning           | How does experience shape program selection?                | Program value learning   |
| Planning           | How do people search under limited computational resources? | Resource-limited search  |

The two experiments are designed to distinguish the contributions of knowledge representation and search to problem solving.

## 2. Task environment

Both experiments use a ten-room delivery task. Rooms $L_1$–$L_3$, $L_4$–$L_6$ and $L_7$–$L_9$ form regions $\Lambda_1$, $\Lambda_2$ and $\Lambda_3$, respectively. The agent starts in $L_0$ with an empty backpack and must collect items and deliver them to their matched destinations.

We compare three ways of organizing task knowledge: Basic, Object-oriented and Location-oriented. All agents share the task rules and execution costs. [Normative agent](normative-agent.md)

## 3. Experimental paradigms

**[Experiment 1 — Interactive delivery](Task-design-exp1.md).** We vary the relative returns of programs across training blocks and repeat common probe layouts across learning histories to test for program-level value learning and distinguish candidate libraries.

**[Experiment 2 — Interactive planning](Task-design-exp2.md).** With the program specified, participants explore its search tree, inspect simulated action outcomes and costs, and submit a plan. We vary task complexity to distinguish search strategies and resources.

|                  | Experiment 1                           | Experiment 2                                 |
| ---------------- | -------------------------------------- | -------------------------------------------- |
| Program          | Self-selected                          | Specified                                    |
| Information      | Current task state                     | Simulated action outcomes and costs          |
| Reward feedback  | Yes                                    | No                                           |
| Manipulation     | Program returns                        | Task complexity                              |
| Model comparison | Program libraries (fixed search width) | Search strategies and widths (fixed program) |
| Behavioral data  | Execution sequences                    | Action sequences and search traces           |
| Identification   | Program library and learning strategy  | Planning strategy and resources              |

![Experimental framework](figures/task-design-overview.png)

**Figure 1. Experimental framework.** (A) Interactive delivery. (B) Interactive planning with simulated action outcomes and costs. (C) Model-based identification of representation, learning and planning. Costs and trajectories are schematic.

## 4. Knowledge representation and computational efficiency

**Can structured knowledge compensate for limited computational resources?** Programs can constrain search and reduce computational demand, but may exclude useful solutions.

We compare agents on matched worlds with the same goals and execution costs.

| Comparison | Fixed variable | Measurement |
|---|---|---|
| Planning efficiency | Program | Execution cost across search widths |
| Representation advantage | Search width | Execution cost across programs |
| Computational efficiency | Solution quality | Required node expansions |

Equal search widths need not entail equal computational effort. Count all node expansions across regional calls and repeated searches. For a common execution-cost target, compare the fewest expansions among tested widths that attain it within a prespecified tolerance; report failures separately.

Validate library and learning-strategy recovery in Experiment 1 and planning-strategy and resource recovery in Experiment 2. Test whether search width confounds library identification, retain unresolved hypotheses, and assess predictions on held-out worlds. Compare one-shot planning with replanning under matched conditions. Estimates of planning resources are conditional on the instructed program and the external memory available in the planning interface.

[System identification](system-identification.md). Task screening and model recovery remain to be validated.

## 5. Related work

### 5.1 Program-based representation and learning

**Core reference — Correa et al. (2025).** [Exploring the hierarchical structure of human plans via program generation](https://doi.org/10.1016/j.cognition.2024.105990). *Cognition*, 255, 105990. Participants construct hierarchical programs in Lightbot. Their preference for subroutine reuse is better captured by grammar induction than by description length alone. Figures 1–2 distinguish program structure from its execution trace. We extend this experimental logic to the use of candidate program libraries and program-value learning across tasks.

**Eckstein & Collins (2020).** [Computational evidence for hierarchically structured reinforcement learning in humans](https://doi.org/10.1073/pnas.1912330117). *PNAS*, 117, 29381–29389. Manipulating rewards at the task-set level reveals learning and reuse of abstract policies. This motivates the program-level return manipulation in Experiment 1 (Figures 1–2).

### 5.2 Resource-limited search

**Core reference — Zylberberg (2021).** [Decision prioritization and causal reasoning in decision hierarchies](https://doi.org/10.1371/journal.pcbi.1009688). *PLOS Computational Biology*, 17, e1009688. Participants actively query nodes in a decision hierarchy to resolve perceptual uncertainty. Their query sequences reveal heuristic planning strategies (Figures 1, 2 and 8). Experiment 2 adapts this process-tracing approach to search over program-constrained action sequences.

**Callaway et al. (2022).** [Rational use of cognitive resources in human planning](https://doi.org/10.1038/s41562-022-01332-8). *Nature Human Behaviour*, 6, 1112–1125. A process-tracing paradigm tests how people adapt planning strategies to the value and cost of computation. It motivates comparisons between search strategies using exploration records, not only final choices.

**van Opheusden et al. (2023).** [Expertise increases planning depth in human gameplay](https://doi.org/10.1038/s41586-023-06124-2). *Nature*, 618, 1000–1005. A heuristic-search model fitted to board-game behavior links expertise to planning depth. It provides a methodological precedent for estimating effective search resources from human behavior.

**Collins et al. (2026).** [People use fast and flat simulation to reason about new games](https://doi.org/10.1038/s41586-026-10722-1). *Nature*, 655, 598–607. A model of shallow, goal-directed probabilistic simulation accounts for novice reasoning across novel games. It motivates a competing explanation based on limited search without assuming extensive task-specific program knowledge.

### 5.3 The representation–computation trade-off

**Correa et al. (2023).** [Humans decompose tasks by trading off utility and computational cost](https://doi.org/10.1371/journal.pcbi.1011087). *PLOS Computational Biology*, 19, e1011087. A resource-rational account of task decomposition jointly considers task performance and planning cost (Figures 1–2). This provides the theoretical link between our two experiments.

Our proposed contribution is to combine program-level learning and observable search behavior within a common computational framework, separating candidate knowledge representations from the algorithms and resources used to plan over them. We test value learning within candidate libraries rather than the acquisition of new programs.


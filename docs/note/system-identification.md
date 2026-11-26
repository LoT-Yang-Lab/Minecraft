# System identification

## 1. Identification principle

我们将问题解决过程表示为一个输入—输出动力系统。任务序列是系统输入，智能体的行动序列是系统输出，program library 决定内部计算结构，程序价值 Q 构成随经验变化的隐藏状态。

不同 program library 通过不同的程序选择、计划和价值更新过程产生行为。因此，我们利用 normative agent 的计算规则约束系统识别，寻找能够解释完整行为时间序列的程序库与学习参数。

当前固定搜索算法及其参数，主要识别：

- **Program library：** 智能体具备怎样的程序知识。
- **Learning dynamics：** 程序价值如何随经验更新。
- **Program use：** 智能体在何时调用了哪个程序。

程序价值由学习规则约束，而不是为每个 trial 独立拟合。模型的有效性通过仿真恢复及对新任务行为的预测进行检验。

[下节的生成图](#2-generative-model)用同一条试次标出任务输入、隐藏的程序选择和可观测的行动输出。

## 2. Generative model

给定 program library $\mathcal L$ 和任务序列 $\mathcal T_{1:N}$，智能体通过程序选择与执行产生行为，并利用实际回报更新程序价值。

![行为生成示意图，分为局内选择与执行、完成后的回报归属与价值更新两层](figures/system-identification-generative.png)

**行为生成。** 上栏的箭头表示一次调用的先后顺序。每次调用以冻结的 $Q_n$ 选择当前合法程序，再由受该程序约束的搜索和导航产生可记录的行动。Object 每局选择一次，Location 可在区域返回后再次选择。下栏在成功完成后按调用边界累计各程序的回报，用于更新下一局的价值。Basic 直接按成本搜索选择取送片段。

### 2.1 Program selection

在第 $n$ 个 trial 的第 $k$ 次程序选择时，智能体根据当前程序价值及可选程序集合进行选择：

$$
\pi_M(g_{n,k}\mid Q_n,\mathcal A_{n,k})
=
\frac{\exp[\beta_M Q_n(g_{n,k})]}
{\sum_{h\in\mathcal A_{n,k}}\exp[\beta_M Q_n(h)]}.
$$

Object-oriented 在开局选择一次程序，Location-oriented 在开局及每次区域返回后从当前有工作的区域中选择，直至完成任务。Basic 不包含这一价值选择过程。

### 2.2 Program execution

给定当前状态 $s$ 和选定程序 $g$，智能体利用程序约束下的 beam search 和 SR navigation 产生行为。

将一次完整程序调用所生成的行为片段记为 $d$，其概率为

$$
K_{\mathcal L}(d\mid s,g,\mathcal T;B,\theta_O).
$$

其中，$B$ 是 beam width，$\theta_O$ 是导航参数。该执行概率由 normative agent 的搜索、导航及程序返回规则决定。

对于具有 Meta RL 的智能体，一局完整行为与程序调用历史的联合概率为

$$
p(D_n,\xi_n\mid Q_n,\mathcal T_n)
=
\prod_{k=1}^{K_n}
\pi_M(g_{n,k}\mid Q_n,\mathcal A_{n,k})
K_{\mathcal L}(d_{n,k}\mid s_{n,k},g_{n,k},\mathcal T_n).
$$

其中 $\xi_n$ 记录程序身份及调用边界。Basic 的行为概率直接由其成本搜索与导航过程给出。

### 2.3 Value learning

一次完整 trial 结束时，将实际调用期间各物理步的任务奖励归给对应程序。同一程序重复调用的奖励合并计算。逐步反馈的定义见 [Task reward](normative-agent.md#14-task-reward)。

$$
R_n(g)=
\sum_{t:\,g_{n,t}=g}r_{n,t}.
$$

程序价值按照 Rescorla–Wagner 规则更新：

$$
Q_{n+1}(g)
=
Q_n(g)+\alpha_M[R_n(g)-Q_n(g)].
$$

未调用程序的价值保持不变。Q 在 trial 内固定，在连续训练过程中跨 trial 更新。

因此，给定初始 Q、学习参数以及完整的程序调用历史，Q dynamics 由学习规则唯一确定。

## 3. Model inference

### 3.1 Likelihood

给定候选 program library $\mathcal L$ 和模型参数 $\theta=(\alpha_M,\beta_M)$，固定 planning 和 navigation 参数，完整行为序列的 likelihood 为

$$
p(D_{1:N}\mid\mathcal T_{1:N},\mathcal L,\theta)
=
\sum_{\xi_{1:N}}
\prod_{n=1}^{N}
p(D_n,\xi_n\mid Q_n,\mathcal T_n,\mathcal L,\theta).
$$

其中，$\xi_n$ 表示隐藏的程序调用历史。每条候选调用历史对应一条由 RL 更新方程确定的 Q trajectory。

### 3.2 Parameter estimation

对于每个候选 program library，通过最大化行为序列的 likelihood 估计学习参数：

$$
\widehat{\theta}_{\mathcal L}
=
\arg\max_{\theta}
\log p(D_{1:N}\mid\mathcal T_{1:N},\mathcal L,\theta).
$$

在此过程中，同时重建程序调用和相应的 Q dynamics。Basic agent 不包含 Meta RL 参数。

### 3.3 Model comparison

比较不同 program library 对行为序列的解释和预测能力。同时引入固定程序偏好的 non-learning models，检验行为变化是否确实需要 Meta RL 机制解释。

利用未参与参数估计的后续行为及 probe trials 检验模型的预测能力，最终识别最受行为数据支持的 program library 和学习机制。若候选模型无法可靠区分，则保留其不确定性。

![同一条外部记录分别输入三类候选，再用留出行为比较预测](figures/system-identification-inference.png)

**模型推断。** 三条分支使用相同的任务与行为记录。每个学习模型沿相容的调用历史重建 Q，再将各条历史的联合概率相加，得到外部记录的似然。用训练部分估计学习模型的参数，再在同一组留出试次上比较三个候选的预测。

## 4. Model recovery

使用三类 normative agents 完成两套 block sequences，生成具有已知 program library、学习参数及程序调用历史的模拟行为。

仅使用外部行为记录进行系统识别，检验以下三个层面的恢复：

- **Library recovery：** 能否正确识别生成行为的 program library。
- **Parameter recovery：** 能否恢复学习率与程序选择敏感度。
- **Program-use recovery：** 能否恢复实际程序调用及其对应的 Q dynamics。

在不同学习参数及独立任务序列下重复上述过程，检验任务设计的稳健性。

![模型恢复的三个待填模板，分别比较程序库、学习参数与调用时间线](figures/system-identification-recovery.png)

**恢复检验的读图方式。** A 的行是生成程序库，列是推断程序库，B、O、L 分别代表 Basic、Object-oriented、Location-oriented。B 对两个学习模型分别比较参数真值与估计值，虚线表示二者相等。C 将仿真中保存的调用身份与边界和仅凭外部行为推断出的调用沿同一时间轴对齐。空白模板供独立仿真填入，实际恢复率待估计。

如果候选模型不能被可靠区分，则返回 task design，重新调整任务集与 block sequence，直至达到预先规定的恢复标准，或明确当前任务的识别局限。

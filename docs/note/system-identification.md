# 行为生成与价值学习

给定 program library $\mathcal L$ 和任务序列 $\mathcal T_{1:N}$，智能体通过程序选择与执行产生行为，并利用实际回报更新程序价值。

![行为生成示意图，分为局内选择与执行、完成后的回报归属与价值更新两层](figures/system-identification-generative.png)

**行为生成。** 上栏的箭头表示一次调用的先后顺序。每次调用以冻结的 $Q_n$ 选择当前合法程序，再由受该程序约束的搜索和导航产生可记录的行动。Object 每局选择一次，Location 可在区域返回后再次选择。下栏在成功完成后按调用边界累计各程序的回报，用于更新下一局的价值。Basic 直接按成本搜索选择取送片段。

## 程序选择

在第 $n$ 个 trial 的第 $k$ 次程序选择时，智能体根据当前程序价值及可选程序集合进行选择：

$$
\pi_M(g_{n,k}\mid Q_n,\mathcal A_{n,k})
=
\frac{\exp[\beta_M Q_n(g_{n,k})]}
{\sum_{h\in\mathcal A_{n,k}}\exp[\beta_M Q_n(h)]}.
$$

Object-oriented 在开局选择一次程序，Location-oriented 在开局及每次区域返回后从当前有工作的区域中选择，直至完成任务。Basic 不包含这一价值选择过程。

## 程序执行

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

## 价值更新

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

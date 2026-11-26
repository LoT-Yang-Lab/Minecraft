# 图 2：空间收益序列在共同 probe 上的首次 pickup 区域概率

**示意结果，不是真实任务训练或实测数据。** [PNG](task-design-region-probe-illustrative.png) 展示独立的 Region 1 有利 → Region 2 有利序列，每块 100 个训练 trial。横轴是已完成的训练 trial 数 $n$，各检查点使用相应的 $Q_{n+1}$；$n=0$ 为该序列自己的初始状态，不继承图 1 的学习历史。标记每 10 trial 一个，连线只引导阅读。

三个面板依次为 Basic、Object-oriented、Location-oriented，三种颜色及线型表示首次成功 pickup 位于 R1、R2、R3 的概率。每个检查点使用完全相同的假想 probe 集，起点均为 L0、空背包，三个区域均有可取物品。评估时冻结 Q，不更新或扰动主训练。首先经过或进入某区域不等于在该区首次 pickup。

**Basic 与 Object 的重合。** 在当前默认 $B=1$ 下，两类 agent 在同一 probe 的首个 pickup 候选及成本排序一致，Object 的 Package／Batch 偏好不改变首取区域。本图假设固定的 10 张 probe 中，唯一最低预期片段成本的 pickup 分别有 2、3、5 张位于 R1、R2、R3，于是两个面板均为 $(.20,.30,.50)$。这是人为设定的固定 probe 池平均，不是单张无并列盘面上的软选择；这里没有实际生成或核算这 10 张盘面。

**Location 的假设变化。** 为构造一条与局末更新形式一致的连续曲线，令 $Q_1(g_j)=0$，每次完整 trial 后对三个区域各更新一次：

$$
Q_{n+1}(g_j)=Q_n(g_j)+.04\,[R_n(g_j)-Q_n(g_j)].
$$

前 100 trial 的人工区域回报为 $(-1,-3,-3.5)$，后 100 trial 为 $(-3.1,-1,-3.5)$。共同 probe 的概率按三个 Q 的 softmax 计算，作图采用 $\beta_M=1$。因此初始概率均为 $1/3$；第一块末偏向 R1，切换后沿用已有 Q，再逐步转向 R2。$n=100$ 仍表示第一块结束时的学习状态，第二块首次更新发生在第 101 个训练 trial 后。

这只是在手设回报上执行 RW 算术递推，并非 Minecraft、SR 导航或完整候选的执行仿真。回报能否由布局轮转产生、是否符合实际访问历史，以及两块的 Package／Batch 绝对收益能否近似匹配，均未验证。图中反转形状用于表达待检验的预期，不能据此认定空间收益操纵已实现。训练数量、检查点间隔、probe 池、回报、学习率及逆温度均为作图设置，尚不是实验参数。

[当前训练序列](../task-design.md#4-block-design) · [本图的构造与复现记录](../../archive/task-design/two-sequence-illustrations/logistics/README.md)

# 历史 task design：policy 与可观察行为的对齐示意

此图对应 [Full／Free-only 历史基准](../../archive/task-design/full-free-baseline.md)。当前 [task-design note](../task-design.md) 已改为 Basic、Object-oriented、Location-oriented 的两条 block 操纵；本图只保留为旧方案与时间对齐形式的记录。

**示意结果，非实际训练、任务模拟或实验数据。** 本图用手设 policy 和抽样事件序列展示作图方式，不预测 tabular 与 linear learner 的真实学习速度或优劣。

**A–B：两种 agent policy。** 按指定名称展示 Tabular Q learning Agent policy 和 Linear approximate Q learning agent policy。三个程序为 Package（蓝色实线）、Batch（紫色虚线）、Free（灰色点线）。每个 trial 的三项概率归一化为 1；曲线由手设函数生成，未运行 Q learning。

**C：逐 trial 的 pattern。** 三组分别为 tabular full、linear full、共同 Free-only。每组有 Pkg、Bat、Mix 三条位置固定的色带；一个 trial 恰好占据一条色带。Pattern 由抽样得到的合法带身份六事件串计算，不直接使用内部程序标签。Package／Batch 分支只生成对应类别，Free 可生成全部三类。原始示意序列及 policy 保存在 [CSV](../../archive/task-design/illustrative-results/logistics/revisions/draft-v01/build/illustrative-trials.csv)。这里的事件串不是包含物理轨迹的完整任务记录；图中的抽样省略了 Object 的选段和导航。

**D–F：窗口内的行为频率。** 分别展示 Package-like、Batch-like 和 Mixed 的 $\widehat p(b)$；黑色实线为 tabular full、橙色虚线为 linear full、灰色点线为 Free-only。每条曲线直接由 C 中对应序列计数。尾随窗口宽度为 20 trial、步长为 1，在 block 边界截断；至少有 10 trial 才显示，前 9 个位置留空。所有示意序列均合法完成，因此本图没有失败分母问题；只展示每组一条抽样序列，不画跨重复区间。

所有面板横轴一致：Package-favorable 为 trial 1–100，Batch-favorable 为 101–200，Mixed-favorable 为 201–300。300 trial、100-trial block、20-trial 窗口及最低 10 个样本均为展示设置，未确认为正式实验参数。

Free 的三类 pattern 概率在三个 block 分别手设为 $(0.42,0.16,0.42)$、$(0.16,0.43,0.41)$、$(0.10,0.12,0.78)$，只代表固定控制器面对不同布局分布时可能不同的输出；不是由几何、成本或 SR 求得的预测。Full 的 Package／Batch 调用与这一 Free 输出混合生成事件类别，再在该类合法事件串内抽样。

图例展示一种可能的对照关系：前两个 block 中 full 与 Free-only 可出现差异；Mixed block 中，当 full 主要调用 Free，两者可以接近。差异或接近均由示意构造产生，不提供客观优势筛选有效、学习成功或系统识别成功的证据。本图未展示成本、固定检查点热图、policy 经执行后的预测叠加或模型恢复。

图片：[task-design-illustrative.png](task-design-illustrative.png)；正文引用：[task-design note](../task-design.md)。重建入口：[plot.py](../../archive/task-design/illustrative-results/logistics/revisions/draft-v01/scripts/plot.py)；数值核对：[checks.json](../../archive/task-design/illustrative-results/logistics/revisions/draft-v01/build/checks.json)。

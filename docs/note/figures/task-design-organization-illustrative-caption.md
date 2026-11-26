# 图 1：取送组织序列中的逐 trial pattern 与滑动窗口分布

**示意结果，不是真实任务训练或实测数据。** [PNG](task-design-organization-illustrative.png) 展示独立的 Package 有利 → Batch 有利 → Mixed 有利序列，三块各 100 trial；这些数量和块名称用于展示预期读出，不表示布局的收益优势已经验证。

**A，逐 trial pattern。** Basic、Object-oriented 与 Location-oriented 各展示一条人工构造的序列。每个短竖线代表一个 trial 的 $b_n=\operatorname{pat}(D_n)$，落在 Pkg、Bat 或 Mix 子行：Package-like 为 CDCDCD，Batch-like 为 CCCDDD，其余合法交错型为 Mixed。C 表示 Collect，D 表示 Deliver；原构造记录中的 P 对应此处的 C。示意事件串保留三件物品的身份与“先取后送”关系；未生成物理路径，也未验证这些字符串是否符合 Location 的区域和房间约束。它们只演示外部分类的展示方式。

**B–D，滑动窗口 $\widehat p(b;W_n)$。** 三条线分别表示三类 agent，由 A 中对应标签直接计数。使用宽度 20 trial、步长 1 的尾随窗口，在 block 边界截断；少于 10 个观测不绘制，因此每块前 9 个点留空。窗口重叠，不代表独立重复；图中是一组示意样本，没有置信区间。A 的颜色区分 pattern，B–D 的颜色和线型区分 agent。

Object 只有 Package／Batch 两个整局程序，图中 Mixed 严格为零。Basic 在每块内使用固定的人工 pattern 分布，跨块差别表示假设的布局分布差别，不表示 Basic 学习。Location 的比例同样只是人工设置，不能视为当前 Location 模型已产生这些行为或已经表现出学习效应。

**构造参数。** Basic 三块的 $(p_{\rm Pkg},p_{\rm Bat},p_{\rm Mix})$ 分别为 $(.62,.18,.20)$、$(.12,.66,.22)$、$(.07,.10,.83)$；Location 分别为 $(.40,.24,.36)$、$(.16,.44,.40)$、$(.18,.18,.64)$。Object 的 Package 概率从 .5 开始，三块依次向 .91、.08、.46 指数靠近，时间常数为 22、20、25 trial，块间承接前一块末值；Batch 概率为其补数。这是手设概率轨迹，未运行 Object 的学习更新。先按概率采样类别，再从该类先取后送的六事件串中均匀抽样并读回 pattern。随机种子为 20261113，各 agent 使用独立随机流。

本图用于检查时间对齐及读出形式；Mixed 块的成本优势、候选间差异及其可重复性仍须通过实际执行验证。它与图 2 是两条分别初始化的独立序列。全部数值均为作图设置，尚不是实验参数。

本图记录早期三块展示方案。当前取送训练包含 Package 和 Batch 两块。筛选 Object-oriented 布局时，要求 Basic 和六种区域优先级都产生 Mixed。[当前筛选判据](../task-design.md#31-pattern-based-classification)

[当前训练序列](../task-design.md#4-block-design) · [本图的构造与复现记录](../../archive/task-design/two-sequence-illustrations/logistics/README.md)

# Cognitive maps: edges organized by program

[历史三栏 PNG](agent-cognitive-maps-programs.png) 的说明保留如下。当前版本见[合并图及图注](cognitive-map-comparison-caption.md)：中栏已删除灰色背景边，右栏已替换为完整区域调用的任务进度图；本页的物理房间图不再作为当前认知图定义。

三类可选程序库分别为 Basic 的 CollectItem／DeliverItem、Object-oriented 的 Package／Batch，以及 Location-oriented 的三个 WorkInRegion 区域程序。颜色含义按栏定义，各栏附独立图例。

**Basic：27 个进度节点、54 条有向边。** 三位数字依次表示 A/B/C 的进度，0、1、2 对应 Uncollected、Carrying、Delivered。蓝色 27 条边对应 CollectItem，橙色 27 条边对应 DeliverItem；每条边投影一次导航与交互的完成效果。位置被省略，导航不额外画成进度边。灰色节点仍表示恰好携带一件物品，方便与中栏的显示压缩对照。

**Object-oriented：15 个显示节点。** 沿用原图规则，省略恰好携带一件物品的 12 个节点，保留 30 条压缩连接和 6 条原连接。枚举从 000 到 222 的全部合法程序顺序后，Package 的 6 种顺序投影为 12 条橙色边，Batch 的 36 种顺序投影为 12 条绿色边；两者没有重叠边。剩余 12 条浅灰虚线是原任务进度图中的合法连接，但不出现在这两个程序的完整执行中。它们作为背景保留，不属于当前 Object-oriented 的可选后继。边色表示所选整局程序内部允许的进度连接；一条边不等于一次整局程序调用。完整执行仍保留被压缩的中间状态及程序上下文。

**Location-oriented：10 个房间节点、15 条物理连接。** 保留 L0–L9、三个区域三角环、L2–L4／L5–L7／L8–L1，以及 L0–L1／L0–L4／L0–L7。R1、R2、R3 内部的连接分别以绿色、蓝色、橙色表示对应 WorkInRegion 调用的区内导航范围；其余六条连接以灰色虚线保留，表示区域趋近时仍可使用的物理门连接。这些线不表示一次 WorkInRegion 的开始与返回，也不表示房间已完成。区内导航仍遵守房间任务承诺；房间 HasWork 为假时继续当前区域，区域内所有房间均无当前工作时才返回。配对门直接瞬移，没有 corridor。

左、中栏省略位置，右栏省略取送进度；完整执行和成本需要事实、精确格点及调用上下文。边色不表示概率、价值或成本，节点间距只服务于显示。另见[仅由 action schemas 构成的图](action-schema-cognitive-map-caption.md)，其中保留位置，并将导航与交互分开成边。

## 枚举与核验

[当前绘图源文件](../../archive/models/validation/program-colored-cognitive-maps.py)及[核验记录](../../archive/models/validation/program-colored-cognitive-maps.json)保存节点、全部连接、程序顺序及颜色归属；已核对原图节点与边集合不变，并检查生成的 PNG。这里的枚举验证结构，不是训练、规划效率或人类行为结果。

[原三栏 PNG](agent-cognitive-maps.png)、[原绘图源文件](../../archive/models/validation/agent-cognitive-maps.py)与[原核验记录](../../archive/models/validation/agent-cognitive-maps.json)保留。原图中的 Pick／PickAll／Unpicked 分别对应当前 Collect／CollectAll／Uncollected；旧橙色仅表示压缩边，不沿用为当前程序归属。更早的[两栏图](library-cognitive-maps.png)与[三层进度图](delivery-progress-graph.png)保持原样。

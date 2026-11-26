# Cognitive map from action schemas alone

[独立 PNG](action-schema-cognitive-map.png) 展示仅使用 Navigate、Collect、Deliver 的状态转移图。节点对应状态事实，边对应满足前提的 ground action 及其 Result；没有 CollectItem、Package、Batch 或区域程序的组织约束。图只说明可达关系，不指定新的选择策略或学习算法。

**显示范围。** 固定正文示例布局，仅显示 agent 位于 c0、c1、c2 且 A 的进度为 Uncollected、Carrying、Delivered 的九个状态。c0 是起点，A 的取货格为 c1，匹配目的地 goalA 在 c2。B/C 始终未取，所以进度 200 仍非终局。节点的“位置、A/B/C 进度”简写可以在这一固定布局下恢复其余相关事实；并非跨布局的完整状态定义。

**三类边。**

- 蓝色 Navigate 连接同一进度层的不同位置。每条双向线代表两个有向 ground actions；三个位置在连通的全图内两两可导航，因此三层共 18 条有向边。Navigate 可以包含多个物理步，不表示两个格点物理相邻。
- 橙色 Collect(A,c1) 仅从 (c1,000) 到 (c1,100)。交互删除 Uncollected(A) 和 At(A,c1)，添加 Carrying(A)。
- 绿色 Deliver(A,goalA,c2) 仅从 (c2,100) 到 (c2,200)。交互删除 Carrying(A)，添加 Delivered(A) 和 At(A,c2)。

每层 Navigate 的区域输入为 all；携带输入依次为空、仅 A、为空。导航保持物品进度，交互保持 agent 位置。到达交互格时，schema 适用性同时允许继续导航；图没有加入强制交互规则或把导航与交互合成一条 program 边。

这是完整三物品状态图的局部切片：省略其他格点、B/C 的取送边和零步返回的同位置 Navigate 自环。与[当前程序图](cognitive-map-comparison-caption.md)对照时，应同时注意状态投影及边的时间尺度，不能只凭显示节点数断言计算效率。

[枚举与绘图源文件](../../archive/models/validation/action-schema-cognitive-map.py)及[核验记录](../../archive/models/validation/action-schema-cognitive-map.json)保存全部九个状态、20 条有向边、schema 分类与图像哈希。位置前提、取送更新、导航进度不变及非终局状态已核验，PNG 已检查。图中坐标不编码物理距离或成本。

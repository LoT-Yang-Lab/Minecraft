# Cognitive maps organized by program library

PNG 保留原图；旧命名 Pick／PickAll／Unpicked 对应当前 Collect／CollectAll／Uncollected。

[此前两栏 PNG](library-cognitive-maps.png)保留作进度压缩对照；当前[三栏图](agent-cognitive-maps.png)见 [normative agent §2.3](../normative-agent.md#23-cognitive-map)。三位数字依次对应 A、B、C：0 为 Uncollected，1 为 Carrying，2 为 Delivered；`000` 为起点，`222` 为完成，`111` 为三件均在携带。

**Unigram only（历史图内标签；当前为 Basic 选择 CollectItem／DeliverItem）：27 个节点。** 保留全部进度组合与 54 条单次取送边，每条边投影一次 Collect 或 Deliver 的效果。灰色的 12 个节点恰好包含一个 1，即仅携带一件物品。

**Package + Batch：15 个节点。** 省略上述 12 个内部节点，将进入和离开它们的路径合并。例如 `000 → 100 → 200` 成为 `000 → 200`。右图橙色连接概括两次交互，灰色连接保留一次交互；合计 30 条压缩连接与 6 条原连接。压缩不等于删除所有单步边。

连接概括进度路径；具体程序允许的取送次序仍由 §2.1 的 refinement 规定，每条压缩连接不另定义为一次整局 HLA 调用。两图省略的位置与 Navigate 仍用于实际执行和成本计算，节点间距仅为排版。

[枚举与绘图源文件](../../archive/models/validation/library-cognitive-maps.py)及[核验记录](../../archive/models/validation/library-cognitive-maps.json)保留节点、边和各条压缩连接的原路径；此前的[三层进度图](delivery-progress-graph.png)继续保留。

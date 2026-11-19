# Shared task, different action organization

PNG 保留原图；旧命名 Pick／PickAll／Unpicked 对应当前 Collect／CollectAll／Uncollected。

[历史 PNG 草图](hla-search-spaces.png) 保留旧版本中 HLA 分组与基础动作展开的对照。当时 Object-oriented 仍保留自由执行；当前 Basic 的库为 CollectItem／DeliverItem，Object-oriented 为 Package／Batch，Location-oriented 为三个区域程序。当前图示见 [normative agent §2.3](../normative-agent.md#23-cognitive-map)。

左栏显示从 L0 出发、先取到 A 再送达的一条合法前缀。图内房间标签是保留草图的状态投影；当前规范中，A 位于 L1 内的格点 c1，goalA 位于 L2 内的格点 c2。Collect 删除 Uncollected(A) 与 At(A,c1)，添加 Carrying(A)；Deliver 删除 Carrying(A)，添加 Delivered(A) 与 At(A,c2)。Navigate 虚线概括多步运动，Collect／Deliver 实线各占一步，其余事实按 Result 保留。图未规定门格、路径长度或成本数值。

右栏表示任务分组，箭头只表示步骤顺序。橙框内的四个执行叶子在当前规范中对应同一物品的 CollectItem 与 DeliverItem 展开：取货后送达。完成它们后，Package 继续处理剩余物品，直到 G 成立。绿色 Batch 先完成 CollectAll，再执行 DeliverAll。每个单件子任务均展开为 Navigate 与一次交互；导航后满足位置前提才可交互。

图条件于实际取到 A：Basic 随后允许送 A 或取 B/C；Package 要求先送 A；Batch 要求继续取 B/C。送达或取货是相应子任务的交互要求，并不表示当前位置已经满足交互前提。当前搜索选择一个相容的导航与交互片段后，SR 执行其单目标导航；图中的示例次序不意味着任务预先指定 A。

两栏不展示完整搜索树，也不规定搜索算法、分支概率或可控制的随机终点。旧版保留自由执行时，增加 HLA 不保证整个搜索空间更小；图不含搜索规模、效率提升或学习结果。

## 绘图记录

- 内置 image generation 生成并修订 PNG 草图；已核对英文标签、四个 schema 实例、局部事实变化及整局结束条件。尚未进行 Figma 重建。
- 白底；蓝色 #00A2FF 标记基础动作，橙色 #FEAE00 标记 Package 分组，绿色 #00AB8E 标记 Batch 分组；含义同时用文字表达。
- [完整生成与修订提示](../../archive/models/validation/hla-search-spaces-image-prompt.txt)。

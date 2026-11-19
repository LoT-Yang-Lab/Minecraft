# Cognitive maps: program fragments and regional calls

[当前合并 PNG](task-cognitive-maps-horizontal.png) 采用左右 A／B 两个 panel，共 68 个白底圆形节点，使用深灰描边与黑色标签；颜色仅区分边及对应图例。

**Panel B（右侧）：Cognitive maps。** 三位数字依次表示 A/B/C 的进度：0 为 Uncollected，1 为 Carrying，2 为 Delivered。三类图均用单向箭头表示进度转移，方向由低进度指向高进度。

- **Basic：27 个进度节点、54 条边。** 蓝色 CollectItem 与橙色 DeliverItem 各 27 条，每条边包含一次导航与交互。
- **Object-oriented：15 个显示节点、24 条彩色边。** 保留原内部结构：Package 的 12 条橙色边与 Batch 的 12 条绿色边。恰好携带一件物品的 12 个中间节点被压缩，执行仍经过这些状态。原 12 条灰色背景连接已删除；它们不属于这两个程序的完整执行。边表示所选程序内部的进度片段，不表示整局程序返回。
- **Location-oriented：17 个调用边界进度节点、27 条区域调用边。** 每条边表示一次完整 WorkInRegion 调用；R1、R2、R3 分别为绿色、蓝色、橙色，各 9 条。

右栏使用以下示例循环布局，展示从 000 出发的全部合法区域调用分支：

| 物品 | 收集区域 | 送达区域 |
|---|---|---|
| A | R1 | R2 |
| B | R2 | R3 |
| C | R3 | R1 |

右栏节点是初始状态或区域调用返回时的 A/B/C 进度投影。只有当前存在工作的区域才可调用；边包含趋近导航、内部 WorkInRoom 调用，以及区内所有当前工作的完成。区域内不存在 HasWork 为真的房间时才返回；房间内部返回不单独画成节点。后续在别处取货可以重新开放已访问区域的配送任务。例如，000 经 R1 到 100，再经 R2 到 210、R3 到 221，最后返回 R1 到 222。

17／27 是这一布局的枚举结果。进度足以确定这里的符号后继，但一次区域调用中的执行顺序可以产生不同终点、时长和成本；完整状态仍保留位置与调用上下文。右栏没有画物理房间连接，也不需要新增导航程序。实际十房间、十五条配对门连接及片段级搜索算法保持原定义。

**两栏的时间尺度。** 中栏边表示 Package／Batch 内部的进度片段；右栏边跨越一次完整区域调用。它们可以包含不同数量的导航与交互，不能直接比较边数来推断执行时间或计算效率。

**Panel A（左侧）：Task map — Action schemas alone。** 左侧沿用原 schema 局部切片，九个节点组合 c0／c1／c2 与 A 的三个进度阶段，B/C 始终未取，因此 200 非终局。蓝色双向线表示 18 条有向 Navigate 边；橙色 Collect 与绿色 Deliver 分别在 c1、c2 增加一条交互边。Navigate 可以包含多个物理步。这个切片用于分开显示导航和交互，不额外指定右栏循环布局的物理坐标。完整输入和省略范围见 [schema 图图注](action-schema-cognitive-map-caption.md)。

## 生成与检查

本版由内置 imagegen 编辑[上一版上下布局](cognitive-map-regional-calls.png)：将 schema 状态图移至左侧 A，三类认知图移至右侧 B，为进度边添加单向箭头，保留白底圆形节点。[本次实际提示](../../archive/models/validation/task-cognitive-horizontal-prompt.txt)。旧版的[生成核验记录](../../archive/models/validation/cognitive-map-regional-calls-imagegen-review.json)保留其原检查范围。

[区域枚举脚本](../../archive/models/validation/regional-call-progress-graph.py)与[枚举记录](../../archive/models/validation/regional-call-progress-graph.json)验证 17 个可达节点、27 条边、三个区域各 9 条，并逐项核对 81 个状态／区域组合，包括无工作情形。其中 45 个非空组合共有 54 种内部顺序，均达到对应进度；其余 36 个组合为空展开，不构成可调用边。区域返回时无当前工作，222 无后继。

本版已视觉检查左右布局、A／B 标签、白底圆形节点，以及导航双向箭头和进度单向箭头。密集连线未重新逐条进行像素级拓扑核验；精确节点与边的定义仍以[原枚举记录](../../archive/models/validation/program-colored-cognitive-maps.json)及上述区域枚举为依据，不将版式检查视为新的符号或行为验证。

[旧三栏图注](agent-cognitive-maps-caption.md)保留原物理房间图与灰色背景边的历史说明；旧 PNG、脚本及核验记录均保留。

**显示距离。** 若对显示图的边赋单位权重，$d_0$ 表示两个已显示节点之间的有向最短边数；同节点为零，无路径为无穷，省略的内部状态不在定义域内。它只描述显示结构，不进入当前策略或搜索成本；二维间距不代表执行成本。

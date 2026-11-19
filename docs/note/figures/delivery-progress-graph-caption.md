# Delivery progress projection

PNG 保留原图；旧命名 Pick／PickAll／Unpicked 对应当前 Collect／CollectAll／Uncollected。

[早期 PNG 草图](delivery-progress-graph.png) 保留完整的三层进度投影；[normative agent §2.3](../normative-agent.md#23-cognitive-map) 当前使用[三类 agent 地图](agent-cognitive-maps.png)。数字按 A、B、C 排列，每位 0、1、2 分别简记 Uncollected、Carrying、Delivered。它是已有谓词事实的图示投影，不是新增的 inventory 状态变量。

三层分别固定 C 的进度为 0、1、2；每层横轴为 A、纵轴为 B。27 个节点包含 36 条层内箭头与 18 条层间边，共 54 条有向边。两处桥式列表各逐项列出九条对应边，分别为 Collect(C) 与 Deliver(C)。每条边只将一个物品推进一级，无反向边或 0 到 2 的跳跃。`000` 是初始进度，`222` 是完成进度；`111` 表示三件当前均在携带，不代表所有“已取过”的状态。

图省略 agent 的 At、其余位置事实及 Navigate 造成的位置变化。Collect(A) 等标签是现有 schema 的进度投影简写：取送细化绑定物品、匹配目的地和格点，通过 Navigate 建立交互的位置前提。箭头投影一次 Collect 或 Deliver 的效果，不代表包含导航后只需一个物理步。

下方条件于实际取到 A 后的 `100`：自由执行开放送 A、取 B/C，Package 要求先送 A，Batch 要求继续取 B/C。这些是下一交互要求，不是当前位置立即适用的交互动作。Package 的单件取送属于整局调用的内部片段；Batch 的后续仍须先取齐再配送。

此图完整列出任务层的进度组合，不声称特定布局、程序或固定 SR 策略能够产生全部节点和路径。相同进度可由不同顺序到达，因而 agent 位置及后续成本可以不同；实际成本与规划仍需位置及程序上下文。图中几何间距只为排版，不是学得认知距离，也不提供搜索效率或学习结果。

## 绘图与核验

- 数学精确图由[枚举与绘图脚本](../../archive/models/validation/delivery-progress-graph.py)生成；[节点、边与核验记录](../../archive/models/validation/delivery-progress-graph.json)保存全部 27 个节点、54 条边及图像哈希。
- 白底；蓝色 #00A2FF 表示基础进度结构与自由执行，橙色 #FEAE00、绿色 #00AB8E 分别标记 Package、Batch。起点与终点另有明确文字，不仅依靠颜色。
- 历史参考图保留；本图为新生成的 PNG，未修改参考图片，未进行 Figma 重建。

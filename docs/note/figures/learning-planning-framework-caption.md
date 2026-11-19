# Learning and planning on a fixed cognitive graph

本页保留旧 UCS 框架图的来源说明；图已移出当前正文展示，源文件保持不变。当前算法以 normative-agent §3.2 为准。

PNG 保留原图；旧命名 Pick／PickAll／Unpicked 对应当前 Collect／CollectAll／Uncollected。

[保留的 UCS PNG 草图](learning-planning-framework-v5.png) 对应 [normative agent 第三部分](../normative-agent.md#3-agent-computation)。共同任务知识与 HLA refinement 保持固定；Learning 通过实际反馈学习组织程序的调用偏好，当前 Planning 在 UCS 累计成本排序上增加 frontier 宽度 $B$，默认 $B=1$。图内尚未画出宽度限制及新的程序命名；Basic 的基础执行标签现对应 CollectItem／DeliverItem 的导航与交互展开。本轮保留原图。

**Learning.** Basic 通过成本搜索选择 CollectItem／DeliverItem 的可行绑定实例，不学习 Q。Object-oriented 开局从 Package／Batch 中选择一次；Location-oriented 在开局及区域返回后，从当前有取送工作且不是刚结束区域的候选中选择，允许以后重访。Object-oriented 的两个 Q 初始均为零，两程序各以 $1/2$ 概率选择；Location-oriented 保留三个区域 Q。所有学得的程序选择读取局内冻结的 Q，内部子任务不另设 Q。默认 $B=1$ 先选择最低成本导航与交互片段，再以单目标 SR 策略导航；首次进入所选区域后，导航使用受限转移及对应 SR。

左侧选择、反馈归属和 RW 框仅用于 Object-oriented 与 Location-oriented；Basic 的程序库为 CollectItem／DeliverItem，不进入价值学习。每次成功 Collect／Deliver 得 1 分，所有物理步扣除步成本及动作前负载成本。趋近区域与区内执行的反馈归属当前组织程序，同区重访回报相加；局末对每个使用项各更新一次，未使用项保持。WorkInRegion 内部的 WorkInRoom 清空当前房间才返回，但不增加 Q 或顶层重选。完整配送净回报为 $6-J_n$。图中 $Q,Q_{\rm next},\alpha,R(g)$ 简写正文的 $Q_n,Q_{n+1},\alpha_M,R_n(g)$。左侧回路表示下一 trial；区域返回后的重选读取相同 Q，不经过 RW 更新。精确定义见 [Learning](../normative-agent.md#31-learning) 与[认知图定义](../normative-agent.md#23-cognitive-map)。

**Fixed graph and cost.** 紫色跨栏箭头只把已有 Q 传给 HLA 选择。程序及 refinement 规定可展开的动作组合，固定图的示意布局不编码执行成本。规划逐个绑定具体交互目标；SR 产生导航策略，policy evaluation 评价该实际策略完成导航与交互的预期步成本和负载成本，得到[正文 §3.2 定义的 $c(e)$](../normative-agent.md#32-planning)。它不直接评价构造 SR 时的参考策略，也不把局部成功奖励加到成本中。搜索累计片段成本，以从起点到路径节点的累计成本 $C(v)$ 排序。

**Cost-ordered beam search.** 每条搜索边对应一次导航与交互片段。按 $C(v)$ 排序，每次展开后仅保留 $B$ 个最低成本 frontier 节点，并列时均匀选择。Basic／Object-oriented 搜索至 $G$；Location-oriented 搜索至当前 WorkInRegion 返回或 $G$。单件子任务、房间与 Batch 内部阶段返回只推进程序。执行首个片段后重新搜索。$B=1$ 给出局部贪心选择，$B=\infty$ 恢复图中 UCS。搜索不使用 heuristic 或搜索图上的 SR。绿色回路表示下一次搜索展开，不表示实际运动或价值更新。

右栏展示当前 HLA 已由 Q 或题目指定时的规划；Package／Batch 与区域调用的边界沿用正文。若 program nAFC 只报告首个程序，则由冻结 Q 的调用规则读出，与搜索给出的下一交互区分。图中的小型分支图仅示意固定结构，完整搜索节点仍需保留事实、精确位置和调用上下文。详见 [Planning](../normative-agent.md#32-planning) 与 [搜索成本](../normative-agent.md#32-planning)。

## 绘图记录

- 当前 v5 使用内置 imagegen 在 v4 上局部修改：UCS 按累计成本 $C(v)$ 展开，删除 heuristic 模块及其连线，Learning、Q 选择和导航策略成本评价保留。[实际编辑提示](../../archive/models/validation/learning-planning-framework-v5-prompt.txt) · [核验记录](../../archive/models/validation/learning-planning-framework-v5-review.json)。
- [v4 原图](learning-planning-framework-v4.png)保留；其中 A* 与 heuristic 已由累计成本排序取代。[v4 编辑提示](../../archive/models/validation/learning-planning-framework-v4-prompt.txt) · [v4 核验记录](../../archive/models/validation/learning-planning-framework-v4-review.json)。
- [v3 原图](learning-planning-framework-v3.png)保留，其 Basic 旧名称已停用。v3 使用内置 imagegen 生成并作局部箭头精简；[生成提示](../../archive/models/validation/learning-planning-framework-v3-prompt.txt) · [局部修改提示](../../archive/models/validation/learning-planning-framework-v3-edit-prompt.txt) · [核验记录](../../archive/models/validation/learning-planning-framework-v3-review.json)。
- 白底；蓝色表示固定知识与空间信息，橙色表示 Learning，绿色表示 Planning，紫色表示 Q 与调用选择。所有模块同时以文字标识。
- [原版](learning-planning-framework.png)与[上一版](learning-planning-framework-v2.png) PNG 保留；上一版的 Q—距离接口已停用，[原核验记录](../../archive/models/validation/learning-planning-framework-v2-review.json)保留来源。
- 当前为待审阅 PNG 草图，未做 Figma 重建，不代表训练结果、搜索效率或人类策略的证据。

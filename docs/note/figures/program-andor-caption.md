# 程序的 AND/OR 结构

PNG 保留原图；旧命名 Pick／PickAll／Unpicked 对应当前 Collect／CollectAll／Uncollected。

这张历史草图保留 Unigram、Package 和 Batch 三个旧标签。当前 Basic 仅选择 CollectItem／DeliverItem，Object-oriented 仅选择 Package／Batch，Location-oriented 仅选择三个区域程序。本图不再定义当前顶层选择集合。图内旧位置标签是房间级简写；当前执行叶子为 Navigate$(z_{\rm from},z_{\rm to};R,I)$、Collect$(i,z)$、Deliver$(i,h,z)$。取送细化通过 At 绑定目标，并保留物品及配对身份；图中的房间标签不作为当前 ground action 的参数。

图中 Unigram 对应旧版基础自由执行，当前不再定义为模式或 HLA。OR 表示候选方法，AND 表示子任务均须完成，行内箭头对应 Steps 顺序。交互须满足同格点的位置前提；SR 仍逐物理步选择动作。

- **Unigram：**开放所有可取物品与可送达目的地。物品 $i$ 与目的地 $h$ 由 Matched 配对，目标格由 At 绑定到 Collect／Deliver 的位置参数。
- **Package：**显示 fresh trial 中 A/B/C 三个候选方法；同一行必须先取该物品，再完成匹配送达，再继续处理剩余物品。OR 候选可以同时保留；当前搜索先绑定物品，再导航、取货并推进其后续。
- **Batch：**全部取货后才进入送货阶段。阶段内的 AND 是允许交互次序的简图，不表示同时执行。正文用 CollectAll／DeliverAll 的递归 refinement 表达全部 36 种顺序。连续 Navigate 的起点必须衔接前一交互的位置。

图示不规定 OR 分支概率，也不是学习结果。当前候选由各类 agent 的程序库及内部细化产生；搜索选定一个导航与交互片段后，SR 执行其单目标导航。相同绑定及延续不因方法数增加选择权重。历史图中三个模式在三件均 Delivered 时结束；当前 CollectItem／DeliverItem 则在一次成功交互后返回，Basic 随后继续规划至 $G$。空方法和内部返回不产生物理动作或额外成本。程序定义见 [normative agent 第 2.1 节](../normative-agent.md#21-programs-and-program-libraries)。

保留 PNG：[程序结构的房间级草图](program-andor-rooms.png)。

## 绘图记录

- 工具：内置 image generation；本轮在原 PNG 草图上区分房间与格点，并为 Navigate 保留目标对象参数，尚未进行 Figma 重建。
- 配色：白底；蓝 #00A2FF 标记 OR，橙 #FEAE00 标记 AND，绿 #00AB8E 辅助标记有序子任务，所有含义同时用文字标明。
- [完整生成提示](../../archive/models/validation/program-andor-rooms-image-prompt.txt)。
- 图中分支、匹配身份与阶段顺序保留旧版模型来源；图内旧标签仅保留历史来源，不代表当前选择集合或当前程序的定义。

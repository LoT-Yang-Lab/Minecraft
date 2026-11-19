# 配送的局部后继

PNG 保留原图；旧命名 Pick／PickAll／Unpicked 对应当前 Collect／CollectAll／Uncollected。

图从三件均未取、agent 位于中央房间 L0 的初态开始。第一条虚线跟踪实际先到达 A 的例子，不预先指定必须取 A。这张保留草图的 L0、pA、dA 是房间投影；当前规范用格点常量 c0、c1、c2 表示对应的具体起点、取货格和送达格。全图导航实例为 $\mathsf{Navigate}(\mathrm{c0},\mathrm{c1};\mathrm{all},\varnothing)$ 与 $\mathsf{Navigate}(\mathrm{c1},\mathrm{c2};\mathrm{all},\{A\})$，分别属于 CollectItem(A) 与 DeliverItem(A) 的 refinement。

执行 Collect(A,c1) 后删除 Uncollected(A) 与 At(A,c1)，添加 Carrying(A)。执行 Deliver(A,goalA,c2) 后删除 Carrying(A)，添加 Delivered(A) 与 At(A,c2)。agent 在交互时保持格点不变，B/C 与静态事实保留。九个节点展示的房间级信息是这些完整格点状态的投影。

灰色虚线概括多次格点移动，只有到达已绑定的终点格才结束；房间内中间位置未画出。青色边是第一次取货，蓝色边是后续单步 Collect／Deliver。每次物理移动和交互均承担外部成本，导航摘要不增加到达动作。图中末端状态尚未完成整局配送。

图内 Unigram 是历史自由执行标签；当前 Basic 选择 CollectItem／DeliverItem，不调用 Unigram。实际取 A 后，DeliverItem(A) 可送 A，CollectItem(B/C) 可取 B/C；Basic 保留全部三项，Package 保持 A 的绑定并送 A，Batch 继续取 B/C。搜索按当前程序约束选择导航与交互片段，再由 SR 导航至该交互目标；途经其他可交互格不改变选定目标。图中各分支表示允许的后继，并未指定必须先取 A。程序约束交互次序，不禁止经过其他位置。

本图用于解释[学习阶段允许的交互要求](../normative-agent.md#23-cognitive-map)，不是 HTN 分解树、完整规划展开或实测轨迹。

保留 PNG：[配送后继的房间级草图](delivery-successors-rooms.png)。

## 绘图记录

- 工具：内置 image generation；当前为 PNG 草图，未进行 Figma 重建。
- 配色：白底、黑色事实文字；青色 #00AB8E 标记首次取货，蓝色 #00A2FF 标记后续交互，灰色虚线标记导航摘要；线型和文字同时解释含义。
- [完整生成提示](../../archive/models/validation/delivery-successors-rooms-image-prompt.txt)。
- 已逐项核对九组动态事实、八条边、L0 初态、目标对象参数、物品配对、程序标签及多步导航说明。未给出具体移动时长或路径概率。

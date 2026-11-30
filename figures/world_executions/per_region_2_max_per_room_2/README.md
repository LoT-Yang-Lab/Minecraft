# 训练题库 · 三区各 2 个端点，每房最多 2 个

六个取送端点占据六个不同格子。Object 实验分别用全量入选题和高优势子集训练；区域实验要求两项优势均 ≥ 0.1。

| 训练结果 | 题库 | 筛选门槛 | 具体任务数 | 占房布局数 |
|---|---|---:|---:|---:|
| Object 全量入选题 | Package | > 0 | 408 | 265 |
| Object 全量入选题 | Batch | > 0 | 360 | 208 |
| Object 高优势子集 | Package | > 0.4 | 17 | 16 |
| Object 高优势子集 | Batch | > 0.4 | 5 | 5 |
| 区域学习 | R1 | 两项均 ≥ 0.1 | 17 | 9 |
| 区域学习 | R2 | 两项均 ≥ 0.1 | 13 | 6 |

Package、Batch 的优势为目标程序的整局净收益减去 Basic 与另一取送程序中较高的净收益。收益按 0.1 递增，因此高优势子集实际从 0.5 起。R1、R2 的两项指标分别是六种固定优先级下目标区相对最强竞争区的最小归属收益优势，以及目标区优先的最佳整局收益相对 Basic 的优势。

占房布局分别按取件房间和送达房间去重，忽略编号和具体格子，同房的端点保留各自的计数。表中是抽样前的题库大小，高优势子集包含在对应的全量题库中。

| 结果入口 | 对应题单 |
|---|---|
| Object 全量入选题：[30+30](object_learning/) · [60+60](object_learning_60_with_replacement/) | [Package、Batch](../../../data/world_executions/per_region_2_max_per_room_2/object_tasks/) |
| [Object 高优势子集](advantage_gt_0p4/) | [Package、Batch](../../../data/world_executions/per_region_2_max_per_room_2/advantage_gt_0p4/object_tasks/) |
| [区域学习](region_advantage_ge_0p1/) | [R1、R2](../../../data/world_executions/per_region_2_max_per_room_2/region_advantage_ge_0p1/region_tasks/) |

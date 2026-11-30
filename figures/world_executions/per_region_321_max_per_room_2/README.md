# 训练题库 · 三区端点数 3–2–1，每房最多 2 个

六种区域排列均参与筛选，六个端点各占一格。四个训练题库统一使用 **≥ 0.5** 的门槛，恰好等于 0.5 的具体任务保留。[学习结果和布局图](advantage_ge_0p5/)

| 训练题库 | 筛选门槛 | 具体任务数 | 占房布局数 |
|---|---|---:|---:|
| Package | 整局收益优势 ≥ 0.5 | 45 | 43 |
| Batch | 整局收益优势 ≥ 0.5 | 553 | 349 |
| R1 | 两项收益优势均 ≥ 0.5 | 45 | 37 |
| R2 | 两项收益优势均 ≥ 0.5 | 41 | 31 |

Package、Batch 的优势为目标程序的整局净收益减去 Basic 与另一取送程序中较高的净收益。R1、R2 同时要求目标区在六种固定优先级下的最小归属收益优势达标，以及目标区优先的最佳整局收益相对 Basic 达标。[Package、Batch 题单](../../../data/world_executions/per_region_321_max_per_room_2/advantage_ge_0p5/object_tasks/) · [R1、R2 题单](../../../data/world_executions/per_region_321_max_per_room_2/advantage_ge_0p5/region_tasks/)

占房布局分别按取件房间和送达房间去重，忽略编号和具体格子，同房的端点保留各自的计数。表中计数对应抽样前的题库。Batch 与 R1 共享一道具体任务，因此四库合计 684 个条目、683 道不同任务。[每种占房布局一张图](advantage_ge_0p5/structure_members/)

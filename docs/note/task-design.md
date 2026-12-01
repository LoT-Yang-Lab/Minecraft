# 配送任务的实验设计

研究问题是，经历一段有利于某种取送规则的任务后，Agent 在后续任务中会如何选择程序，实际执行的序列又如何变化。三个 Agent 共用地图、取送规则和物理成本。[实验一设计](Task-design-exp1.md) · [Agent 定义](normative-agent.md)

## 任务与认知地图

玩家从中央房间 L0 出发，依次完成三件货物的取送。单题示例记录每个物理动作；批量分析在相同任务上枚举理论认知图，再用实际轨迹重建经验图，比较观测到的状态与边。[单题和批量分析入口](../../script/README.md#六个步骤)

## λ 题库与反转学习

实验一的当前题库固定每区两个取送点，三个区域的入口房间留空，其余六个房间各使用一个中心格。对 Basic 走出 Mixed 的 78 个配对布局，分别计算 11 个负载成本比 λ 下的最优成本。每个 λ 单独按 Batch 最低成本减去 Package 最低成本五等分，作为训练的五个优势档。[题库及字段说明](../../data/exp1_non_entry_centers/lambda_task_dataset/README.md)

反转学习将优势档按两种相反的顺序排成九个区块，每块六题，每种顺序独立重复 200 次。同一训练题序上分别统计 Object 决策前选择 Package 的概率，以及三类 Agent 实际产生的 Package、Batch、Mixed 序列比例。[行为生成与价值学习](system-identification.md) · [学习分析入口](../../script/exp1_non_entry_centers/step8a_analyze_object_learning_timecourse.py)

# 取送组织实验

从[优势 6 步的三类原题](../task_screening/README.md)出发，先验证默认 Agent 执行程序时每题的实际成本优势，再比较 Basic、Object 和 Location 在 Package → Batch → Mixed 三个连续阶段中的行为。三张图均以上行表示束宽 1、下行表示不限宽。[打开已执行的结果 Notebook](results.ipynb)。

## 1. 核验并准备训练题单

原题中，最优序列类别在格子地图上的最短路线比次优类别省 6 步。执行核验与训练共用题库记录的十房间地图和中心起点。两种搜索条件的动作成本均为 0.1，负载成本为 0。完成六次取送交互的回报为 `6 − 0.1 × 总动作数`。

同一题分别指定 Object 执行 Package、Object 执行 Batch，以及 Basic 按其自身规则执行。记三者的期望成本为 `J_P`、`J_B` 和 `J_Basic`。本次实验预设最低优势为 0.2 成本，等价于平均省 2 步。Mixed 还须满足行为概率门槛。

| 原题类别 | 实际执行条件 |
|---|---|
| Package | `J_B − J_P ≥ 0.2` |
| Batch | `J_P − J_B ≥ 0.2` |
| Mixed | `min(J_P, J_B) − J_Basic ≥ 0.2`，且 Basic 产生 Mixed 序列的概率 ≥ 50% |

[执行核验](audit.py)在两种搜索宽度下使用同一套 SR 导航成本。宽度 1 时，每次取当前成本最低的片段，并列时均分。不限宽时，保留每一条可行的完整计划，按总期望成本选最优，并在并列的完整计划中均匀选择。两种设置都只执行首个取送片段，再用新状态重新规划。举例而言，若三条等成本最优计划中两条以取 A 开头，第一步取 A 的概率就是 2/3。不限宽只扩展各 Agent 自己的搜索图；Object 保留选定程序的顺序约束，Location 保留区域与房间的约束。

据此可逐题计算期望成本、行为概率和单次执行成本的标准差。另对每种宽度按其 Basic 并列路径数取每类一题，各条件独立执行 64 次，核对精确计算。

两行核验比较原始的同一批 90 题。[准备题单](prepare.py)沿用宽度 1 的核验结果，保留通过的原题；补入题须通过相同执行条件，与已入选题的房间距离均达到原门槛，并优先取最近格子距离最大者。两个训练条件都用这份最终题单，包含每类 30 题。

## 2. 连续训练与行为指标

[训练入口](train.py)进行 100 次独立重复。每次重复分别打乱三个阶段各自的 30 题，三个 Agent 和两种搜索宽度共享该次重复的 90 题顺序。每次重复初始 Q 为 0，跨块保留。Basic 没有学习参数。Object 和 Location 使用当前默认参数 `α=0.1`、`β=1`，成功局末更新实际调用程序的 Q。两种宽度都使用项目当前 Agent 的搜索、目标绑定和逐格执行接口。

每局根据六次实际取送事件分类。成对连续取送为 Package，全部取完再送为 Batch，其余合法交错为 Mixed。每次重复沿 90 局连续计算最近 10 局的行为比例与平均成本，开头不足 10 局时使用已有局数。阶段交界处沿用前一阶段的记录，例如第 31 局的窗口涵盖第 22–31 局。实线、虚线等曲线样式区分指标，竖虚线标出任务类别切换的位置。图中每个时间点报告 100 次独立重复的均值与逐点 95% t 区间。Object 的开局选择概率直接取自当局 Q。训练曲线描述这套固定题单上的行为，未见布局的泛化需另作留出评估。

[训练行为图](../../figures/organization_experiment/training_behaviors.png)的第四列显示三个区域均可选时，Location 首选 R1、R2、R3 的概率。第 0 局取初始 Q，此后取每局反馈更新后的 Q。每次重复先独立计算 `softmax(βQ)`，再跨重复求当局均值与 95% t 区间。实际执行时，Agent 只在当时可选的区域中归一化，其余区域的概率为零。

## 3. 查看和复现

在项目根目录使用 CogMap 环境运行下列命令。已有共用训练题单和两种宽度的核验数据时，直接运行两条训练命令，再执行 Notebook 即可刷新比较图。

```bash
python -m script.organization_experiment.audit --check-repeats 64
python -m script.organization_experiment.prepare
python -m script.organization_experiment.train --workers 8
python -m script.organization_experiment.audit --beam-width unlimited --check-repeats 64
python -m script.organization_experiment.train --beam-width unlimited --workers 8
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=cogmap script/organization_experiment/results.ipynb
```

| 数据或图 | 查看内容 |
|---|---|
| [原题核验表](../../data/organization_experiment/selected_audit.csv) · [独立真实执行抽查](../../data/organization_experiment/selected_audit_crosscheck.csv) | 初始 90 题各条件的成本与行为，以及 3 道抽查题的实测结果 |
| [补题核验](../../data/organization_experiment/replacement_audit.csv) · [最终题单](../../data/organization_experiment/training_tasks.csv) | 补查的全部候选、是否入选、每块实际使用的 30 道题 |
| [逐局训练记录](../../data/organization_experiment/training_trials.csv) · [压缩轨迹](../../data/organization_experiment/training_traces.jsonl.gz) | 各 Agent 程序概率、成本、区域及完整物理步骤 |
| [不限宽核验与训练数据](../../data/organization_experiment/unlimited/) | 与宽度 1 采用相同的记录格式，包含逐题成本、实际行为和完整轨迹 |
| [结果 Notebook](results.ipynb) · [图目录](../../figures/organization_experiment/) | 原题是否达标、训练阶段内真实行为与实际成本的变化 |

区域有利实验提供同名的执行核验、训练行为及成本与程序选择三张图，两套实验的训练图共用统计与绘图代码。[区域实验图表对照](../spatial_experiment/README.md#两套实验的图如何对应)

## 4. 这套题单上的对照结果

| 指标 | 宽度 1 | 不限宽 |
|---|---:|---:|
| 原始 Package／Batch／Mixed 题执行核验通过数（各 30 题） | 30／30／24 | 30／30／30 |
| 共同训练题单上 Basic 走出对应行为的比例（Package／Batch／Mixed 阶段） | 98.6%／76.6%／98.2% | 100%／100%／100% |
| Package 块结束后 Object 选择 Package 的平均概率 | 76.1% | 80.2% |
| Batch 块结束后 Object 选择 Batch 的平均概率 | 72.0% | 67.9% |
| Mixed 块中 Basic 比 Object 平均节省的步数 | 7.08 | 7.03 |

不限宽时，原题单中 30 道 Mixed 题的 Basic 都以概率 1 产生 Mixed 序列，每道题相对较省的固定程序均节省 0.6 成本（6 步）。核验图的这两列因此各自落在同一水平线上。宽度 1 的 6 道补题在两组训练中相同；共同训练题单在不限宽的执行条件下也全部通过。阶段末的程序概率取最后一局反馈更新后的 Q，在图上对应下一块首局的开局概率。

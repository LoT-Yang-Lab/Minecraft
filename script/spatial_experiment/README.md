# R1、R2、R3 有利任务的筛选与选题

当前题单共 90 题。首先清理 R1、R2 或 R3 各有 30 题，每题都只有一条全局最优取送顺序，相对其他首区类别的优势恰为 6 步，每组包含匹配取送和双取件各 15 题。[查看可视化](step4_visualize_tasks.ipynb) · [查看题单](../../data/spatial_experiment/advantage_6/selected_30_per_region.csv)

## 四步流程

与 [Package／Batch／Mixed 的选题流程](../task_screening/README.md) 共用具体格子任务库、距离特征和多样性选题算法。这里按最优路线首次清理的区域分组。

| 步骤 | 入口 | 输入与输出 |
|---|---|---|
| 1. 区域分类 | [step1_screen_tasks.py](step1_screen_tasks.py) | 从完整任务库筛出符合空间模板的任务，计算各类路线最短步数和达到全局最短值的取送顺序数。保存所有入池题、各优势步数的频数和筛选计数。 |
| 2. 提取特征 | [step2_task_features.py](step2_task_features.py) | 按指定区域优势提取全局最优顺序唯一的 R1、R2、R3 候选，每区保存一个 NPZ，含任务位置、模板、房间与格子的两套 21 维特征。 |
| 3. 选题 | [step3_select_tasks.py](step3_select_tasks.py) | 从每区候选中选出相同数量的题，区内两种模板各半。题单记录每题的入选顺序和到最近另一道入选题的距离。 |
| 4. 可视化 | [step4_visualize_tasks.ipynb](step4_visualize_tasks.ipynb) | 读取前三步的结果，展示优势密度、配额、可旋转的格子 MDS 和入选题的实际布局。 |

在项目根目录的 CogMap 环境中运行。第 1 步复用 `data/task_screening/tasks.npz`，首次建立该母库时运行 [任务生成脚本](../task_screening/step1_generate_tasks.py)。

```bash
python script/spatial_experiment/step1_screen_tasks.py
python script/spatial_experiment/step2_task_features.py --advantage 6
python script/spatial_experiment/step3_select_tasks.py --advantage 6 --n 30
jupyter lab script/spatial_experiment/step4_visualize_tasks.ipynb
```

更换优势时从第 2 步开始，更换每区题数或房间距离门槛时从第 3 步开始。在 notebook 首个代码单元设置相同参数。数据在 `data/spatial_experiment/`，图片在 `figures/spatial_experiment/`。

## 区域分类与步数优势

每个区域恰好放两个取送点。下表给出两种模板的代表布局，允许三个区域互换，也允许三对物品整体重编号。模板目标区由物品摆放决定。

| 模板 | 模板目标区 | 第二区 | 第三区 |
|---|---|---|---|
| Matched（匹配取送） | A1、B1 | A2、B3 | A3、B2 |
| Double（双取件） | A1、A2 | A3、B1 | B2、B3 |

逐题枚举 90 条合法取送顺序。首次跨区交互时，若初始交互区域当时能做的取送已经全部完成，就把这条顺序标为首先清理该区。之后允许回访。若离区时仍有工作可做，归入 Other。移动与交互各计一步，负载成本为零。

令 $J_g$ 为第 $g$ 类顺序的最少动作数。全局最优顺序中恰好出现一个区域标签 $r$ 时，该题归入 $r$，优势为 $\Delta_r=\min_{g\ne r}J_g-J_r$，其中竞争类包括 Other。若 Other 也达到最优，优势为零。多个区域并列或仅有 Other 最优的题在母表中分别标记为 `Region_tie` 和 `Other_only`。

正式选题还要求 90 条合法取送顺序中恰好一条达到全局最短步数。等长格子走法按同一条取送顺序计。区域优势比较不同首次清理类别；同一区域内的次优顺序与最优顺序可以相差不到 6 步。母表保留并列情况供核查。131,220 道符合模板的题中，77,558 题的全局最优顺序唯一，其中 75,200 题具有 R1、R2 或 R3 首清标签。固定优势为 6 步时，三区各有 2,093、2,114、2,123 道候选。

## 在同一优势下挑选差异较大的题

每题用起点及六个取送点之间的 21 个两两距离表示，分别按房间跳数和实际格子步数计算。比较两题时枚举三对物品的六种整体重编号，取最小均方根距离（RMS）。

每个有利区域内，入选题之间的房间 RMS 均须达到门槛（默认 $\sqrt{1/3}$）。先在满足约束的候选对中取格子 RMS 最大的一对，再从有剩余模板配额的候选中，逐次选择距已选集合最近格子 RMS 最大的题。三维 MDS 用于查看结果，选题使用原始 21 维距离。

## 收益核验与连续学习（步骤 5–8）

[结果 notebook](step8_results.ipynb) 在这份最优取送顺序唯一的题单上检验两个问题。首先清理某区能使全局最短路线节省 6 步，执行该区域程序时实际分得多少回报？训练中切换有利区域后，在同一盘面首次取件的位置会怎样变化？分别以束宽 1 和不限宽执行；两组使用相同地图、题单、各重复的题序和独立测试盘面。动作成本 0.1，负载成本 0。每次取送成功的环境奖励为 1。

| 步骤 | 入口 | 分析单位与结果 |
|---|---|---|
| 5. 执行收益核验 | [step5_execution_audit.py](step5_execution_audit.py) | 全部 90 题。每题在四种冻结区域 Q（无偏或偏向 R1、R2、R3） 下各完整执行 100 局，统计每次区域调用所获的净回报，同区重访合并。对每题分别计算 Object 固定执行 Package、Batch 的精确期望成本。 |
| 6. 连续训练 | [step6_train.py](step6_train.py) | 每次独立重复依次执行 R1、R2、R3 三段，每段的 30 道题各出现一次，段内随机打乱。三个 Agent 共享题序，100 次重复。每次重复以零 Q 开始，跨块保留，学习率 0.1，逆温度 1。保存逐局行为、物理轨迹、区域回报和局末 Q。 |
| 7. 固定盘面测试 | [step7_evaluate_probes.py](step7_evaluate_probes.py) | 排除全部 90 道入选题涉及的房间布局。从有合格题的留出布局中随机取 30 个，每个布局取一道三区均有可取物品且全局最优顺序唯一的题。初始、其后每 5 局及两次切换后的第 31、61 局分别复制 Q，在全部盘面上实际执行至首次成功取件。 |
| 8. 汇总与作图 | [step8_results.ipynb](step8_results.ipynb) | 用三张主图与取送组织实验对照，附表汇总固定测试首取和训练反馈。在同一重复内配对比较检查点，同时列出模型期望。 |

每种搜索宽度各执行 36,000 局冻结区域 Q 核验、27,000 局连续训练，以及 189,000 次固定盘面的首次成功取件测试。测试覆盖 21 个检查点，每个 Agent 在每个重复和检查点执行相同的 30 道留出题。宽度 1 的记录位于 [experiment](../../data/spatial_experiment/experiment/)，不限宽的记录位于 [unlimited](../../data/spatial_experiment/experiment/unlimited/)。

在项目根目录的 CogMap 环境中运行以下命令可复现两种宽度的结果。

```bash
for width in 1 unlimited; do
    python -m script.spatial_experiment.step5_execution_audit --beam-width "$width" --workers 24
    python -m script.spatial_experiment.step6_train --beam-width "$width" --workers 24
    python -m script.spatial_experiment.step7_evaluate_probes --beam-width "$width" --workers 16
done
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=cogmap script/spatial_experiment/step8_results.ipynb
```

### 两套实验的图如何对应

| 图 | 区域有利实验 | 取送组织实验 |
|---|---|---|
| 执行核验 | 目标区域实际归属回报、三组任务两两配对时固定执行 Package 和 Batch 的成本匹配。[区域核验图](../../figures/spatial_experiment/experiment/execution_audit.png) | 各类任务的固定程序成本与行为核验。[组织核验图](../../figures/organization_experiment/execution_audit.png) |
| 训练行为 | 训练的有利区域依次为 R1、R2、R3。[区域行为图](../../figures/spatial_experiment/experiment/training_behaviors.png) | 训练的取送结构从 Package 切换到 Batch、Mixed。[组织行为图](../../figures/organization_experiment/training_behaviors.png) |
| 执行成本与程序选择 | 三类 Agent 的实际成本、Object 的开局程序概率。[区域成本图](../../figures/spatial_experiment/experiment/training_cost_policy.png) | 相同的 Agent 和统计口径。[组织成本图](../../figures/organization_experiment/training_cost_policy.png) |

三图上排为束宽 1，下排为不限宽。训练行为图的前三列按完整取送序列分类，第四列把 Location 局末的区域 Q 转为三区均可选时的选择概率。实际成本与序列比例均先在每次重复内取最近 10 局的均值，跨阶段保持连续，再对 100 次独立重复计算均值和逐点 95% t 区间。

### 当前题单的结果

| 指标 | 束宽 1 | 不限宽 |
|---|---:|---:|
| 冻结无偏 Q 时，R1 题的目标区相对最佳竞争区的平均回报差 | +0.054 | +0.055 |
| 同一指标，R2 题 | +0.013 | +0.013 |
| 同一指标，R3 题 | +0.074 | +0.074 |
| 两种程序成本差均在 0.2 以内的配对数（R1/R2、R1/R3、R2/R3，各 30 对） | 16、18、18 | 16、22、17 |
| R3 训练前后，Location 实际首取 R3 的比例变化（百分点，95% 配对区间） | −0.80 [−3.32, 1.72] | −1.40 [−3.92, 1.12] |
| 同一阶段，Location 从 Q 算出的 R3 选择概率变化（百分点，95% 配对区间） | +1.78 [1.26, 2.29] | +1.59 [1.05, 2.12] |

三个阶段依次结束时，不限宽 Location 在固定盘面实际首取 R1／R2／R3 的比例分别为 35.37%／32.40%／32.23%、30.73%／33.83%／35.43%、32.57%／33.40%／34.03%。从第 60 局到第 90 局，两种宽度的 R3 模型概率均上升。固定测试每个检查点、每次重复在 30 题上各执行一次首取，实际比例的变化区间均跨零。[首取与训练回报附表](step8_results.ipynb)

固定测试按实际成功取件计数。为了对照抽样结果，notebook 另列各 Agent 的模型期望。不限宽时，Basic 在全部合法计划中搜索，Object 分别在 Package 和 Batch 允许的计划中搜索，再按开局程序概率加权。首取区间以当前固定题单和留出盘面为条件，抽样单位是独立训练重复。[任务设计](../../docs/note/task-design.md#4-空间收益操纵region-1--region-2)

# 允许同房、六个端点各占一格

取送组织和区域组织分别使用各自的题库。两项实验均比较正反两种训练顺序及 α=0.1、0.2、0.3。[取送组织学习结果](learning_rate_comparison.md) · [区域顺序学习](#区域顺序学习)

三个取件点和三个送达点在开局分别占六个不同的格子。R1、R2、R3 每区恰好两个端点，玩家从 L0 中心出发。六个端点互不共房时，各取所在房间的中心格。同房的两个端点从房间九格中无放回抽两个，按端点身份保存。每种有编号的房间分配只采样一次，摆放种子为 20261126。各执行条件共用坐标，后续学习、21 维格距和布局图也读取这些坐标。[静态数据库](../../data/world_executions/per_region_2_max_per_room_2/runs.sqlite3) · [图目录](../../figures/world_executions/per_region_2_max_per_room_2/)

这里的 65,610 道题覆盖了所有符合条件的有编号房间分配。对同一房间分配换一组格子，筛选结果可能变化。每个房间只有一个端点的旧实验可作对照。[旧条件结果](results_per_region_2_max_per_room_1.md)

## 筛选结果

65,610 道题各执行九种条件，共 590,490 局全部完成，合计 20,885,811 个物理动作。逐局检查六次交互的物品身份与格子，均与该题保存的位置一致。旧条件中的 19,440 道题也从头运行，按六个房号对应后，174,960 条轨迹和收益全部复现。

| 题库 | 每房最多一个：题数 / 占房布局 | 允许同房且不同格：题数 / 占房布局 | 新条件的 21 维格距结构 |
|---|---:|---:|---:|
| Package | 42 / 42 | 408 / 265 | 358 |
| Batch | 114 / 54 | 360 / 208 | 228 |
| R1 | 8 / 2 | 17 / 9 | 11 |
| R2 | 8 / 2 | 13 / 6 | 7 |

占房布局只记录哪些房间放取件点、哪些放送达点，同一房间出现两次就计两个端点。格距结构还记录具体摆放产生的距离，因此同一占房布局可以对应多个格距结构。[四库结构明细](../../data/world_executions/per_region_2_max_per_room_2/task_structures/tasks.csv) · [逐题图册](../../figures/world_executions/per_region_2_max_per_room_2/raw_layouts/) · [按占房布局看图](../../figures/world_executions/per_region_2_max_per_room_2/structure_members/)

Object 行为筛选通过 7,305 题，再要求目标程序的收益严格超过 Basic 和另一程序，保留 408 道 Package 和 360 道 Batch。区域行为筛选通过 1,613 题，1,067 题至少有一种固定区域优先级整局收益高于 Basic。再检验目标区开局配置、六种固定优先级下的区域回报和目标区优先的整局优势，得到 R1 和 R2 题库。[Object 题单](../../data/world_executions/per_region_2_max_per_room_2/object_tasks/) · [区域题单](../../data/world_executions/per_region_2_max_per_room_2/region_tasks/)

**新增区域题中，R1 和 R2 各有 3 题需要在目标区的两个不同房间取件。** R1 另外新增 6 题、R2 另外新增 2 题，在目标区同房不同格取件。所有区域题的目标区都是两个取件点。新增 R1 题的最小区域收益优势均为 0.1，新增 R2 题为 0.1 至 0.3，旧题均为 0.3。两库题数有所增加，新增题的优势幅度以较小值为主。

### 入选题的相对收益优势分布

每道具体题等权，每条曲线单独归一。优势的实测值是 0.1 的整数倍，短刻线标出这些取值；曲线使用带宽 0.045 的高斯核，在零处作边界反射。

![Package、Batch 相对最强竞争者的整局收益优势密度](../../figures/world_executions/per_region_2_max_per_room_2/object_advantage_density.png)

Package 和 Batch 分别用本程序收益减去 Basic 与另一程序收益的较大值。Package 中 151/408 题的优势是 0.1，Batch 中 159/360 题的优势是 0.3，分别是两库最常见的取值。

![R1、R2 的区域归属回报优势和目标区优先的整局收益优势密度](../../figures/world_executions/per_region_2_max_per_room_2/region_advantage_density.png)

左图比较目标区与另两区中较高的归属回报，取六种优先级下的最小差。右图比较目标区排第一的两种优先级中较高的整局收益与 Basic 的整局收益。R1 的 17 题与 R2 的 13 题在两个指标下各自使用同一批具体题。

## 顺序学习结果

| 训练设计 | Package 段末选 Package 的概率 | Batch 段末选 Batch 的概率（均值与逐点 95% 区间） | 整个 Package 段实际 Package 序列比例 | 整个 Batch 段实际 Batch 序列比例 |
|---|---:|---:|---:|---:|
| 30 + 30 局 | 64.60% | 49.41%（48.06%–50.76%） | 59.97% | 41.92% |
| 60 + 60 局 | 64.57% | 56.73%（56.41%–57.04%） | 61.66% | 50.25% |

表中四列均针对 Object agent。前两列读取本阶段最后一局更新后的程序选择概率，后两列计数整个阶段实际执行的六事件序列。两次训练的题数和抽样是否放回同时变化。学习使用已保存的题库格子，36,000 个排程题次均已与静态库逐一对应。30+30 与 60+60 两组的区域回报核验中，六个优先级下单个区域的 Batch 段减 Package 段的均值范围分别为 −0.0387 至 0.0616 和 −0.0367 至 0.0595。

| 训练设计 | 逐局结果图 | 原始数值 |
|---|---|---|
| 30 + 30 | [程序偏好](../../figures/world_executions/per_region_2_max_per_room_2/object_learning/program_preferences.png) · [三类 agent 的实际行为](../../figures/world_executions/per_region_2_max_per_room_2/object_learning/training_behaviors.png) | [逐局数据与区域核验](../../data/world_executions/per_region_2_max_per_room_2/object_learning/) |
| 60 + 60 | [程序偏好](../../figures/world_executions/per_region_2_max_per_room_2/object_learning_60_with_replacement/program_preferences.png) · [三类 agent 的实际行为](../../figures/world_executions/per_region_2_max_per_room_2/object_learning_60_with_replacement/training_behaviors.png) | [逐局数据与区域核验](../../data/world_executions/per_region_2_max_per_room_2/object_learning_60_with_replacement/) |

## Object 收益优势严格大于 0.4 的子实验

沿用相同的行为筛选，将目标程序相对 Basic 与另一 Object 程序的最小净收益优势阈值从 0 提高到 0.4，严格排除等于阈值的题。Package 剩下 17 道具体题、16 种占房布局；Batch 剩下 5 道、5 种占房布局。优势取值为 0.5、0.6、0.7、0.8 的 Package 题分别有 9、6、1、1 道；Batch 题有 4 道为 0.5、1 道为 0.6。[优势密度](../../figures/world_executions/per_region_2_max_per_room_2/advantage_gt_0p4/object_advantage_density.png) · [每题地图、占房布局编号与优势](../../figures/world_executions/per_region_2_max_per_room_2/advantage_gt_0p4/layouts/) · [入选题单](../../data/world_executions/per_region_2_max_per_room_2/advantage_gt_0p4/object_tasks/)

两种训练长度均采用块内有放回抽样，以便从 5 种 Batch 布局中抽足 30 或 60 局。每次先均匀抽占房布局，再均匀抽具体题；三个 agent 共用排程，200 次独立重复，每次从初始参数开始。下表报告 Object 的块末程序概率（逐点 95% t 区间）与整块真实行为比例。

| 每段局数 | 第一段末选 Package | 第二段末选 Batch | 第一段实际 Package | 第二段实际 Batch | 图 |
|---|---:|---:|---:|---:|---|
| 30 | 69.2%（67.1–71.3%） | 53.3%（51.9–54.7%） | 61.1% | 42.3% | [程序概率](../../figures/world_executions/per_region_2_max_per_room_2/advantage_gt_0p4/object_learning_30_with_replacement/program_preferences.png) · [实际行为](../../figures/world_executions/per_region_2_max_per_room_2/advantage_gt_0p4/object_learning_30_with_replacement/training_behaviors.png) |
| 60 | 71.5%（70.5–72.6%） | 61.8%（61.6–62.1%） | 66.3% | 51.1% | [程序概率](../../figures/world_executions/per_region_2_max_per_room_2/advantage_gt_0p4/object_learning_60_with_replacement/program_preferences.png) · [实际行为](../../figures/world_executions/per_region_2_max_per_room_2/advantage_gt_0p4/object_learning_60_with_replacement/training_behaviors.png) |

在相同的 60+60 局有放回设计下，原题库的两个块末概率分别为 64.6% 和 56.7%。高优势子集的两个概率都更高。筛选也大幅缩小了题库，所有概率都由训练排程得到，区间反映固定题库下各重复之间的差异。原 30+30 实验采用无放回抽样，与本轮的抽样设计不同。逐局数据目录还包含排程、训练参数和六种区域优先级的回报核验。[30+30 数据](../../data/world_executions/per_region_2_max_per_room_2/advantage_gt_0p4/object_learning_30_with_replacement/) · [60+60 数据](../../data/world_executions/per_region_2_max_per_room_2/advantage_gt_0p4/object_learning_60_with_replacement/)

## 区域顺序学习

要求目标区在六种固定优先级下的最小归属收益优势 ≥ 0.1，同时要求目标区排第一的两种优先级中，最好的整局收益比 Basic 至少高 0.1。原区域题库的全部 30 道题均入选。R1 有 17 题、9 种占房布局，R2 有 13 题、6 种布局。两项优势取较小值后恰好等于 0.1 的分别有 9 题和 3 题。[布局图册](../../figures/world_executions/per_region_2_max_per_room_2/region_advantage_ge_0p1/layouts/) · [优势分布](../../figures/world_executions/per_region_2_max_per_room_2/region_advantage_ge_0p1/region_advantage_density.png)

每个训练块有放回均匀抽取占房布局，每次在布局内均匀抽取一道具体题。每种组合独立重复 200 次，每次从零 Q 开始，两块间保留 Q。三类 agent 共用题序，反序条件交换同一重复的两个整块。全部 12 种组合共有 648,000 次 agent 执行。以下为 α=0.1 时的阶段末结果。每个数均为对当前阶段目标区的偏好，在三个区域均可选的条件下对更新后的 Q 取 softmax，再对 200 次重复求平均。

| 每块题数 | 顺序 | 第一块结束 | 第二块结束 |
|---:|---|---:|---:|
| 30 | R1 → R2 | 40.83% | 40.98% |
| 30 | R2 → R1 | 41.22% | 40.63% |
| 60 | R1 → R2 | 41.04% | 41.50% |
| 60 | R2 → R1 | 41.48% | 41.07% |

各条件的三区初始偏好均为 33.33%。以 30+30、α=0.1、R1 → R2 为例，R2 偏好从第一块结束时的 29.42% 升到第二块结束时的 40.98%。三种学习率、两种长度下，当期目标区的块末偏好均在 40.6%–41.6%。[30+30 区域偏好](../../figures/world_executions/per_region_2_max_per_room_2/region_advantage_ge_0p1/region_learning_30_with_replacement/program_preferences.png) · [60+60 区域偏好](../../figures/world_executions/per_region_2_max_per_room_2/region_advantage_ge_0p1/region_learning_60_with_replacement/program_preferences.png)

实际题目开局恰有两个区域可以取件。上述 30+30 正序训练的两个阶段中，Location 首次取件落在当期有利区的比例分别为 56.32% 和 54.75%。在全部实验中，Basic 和 Object 每局也都先在当期有利区取件，但之后每局恰有一次在该区仍有可做的工作时离开。Location 每局的提前离区次数均为零。这些比例衡量训练题上的表现，置信区间反映同一题库内独立重复的差异。[30+30 实际首次取件](../../figures/world_executions/per_region_2_max_per_room_2/region_advantage_ge_0p1/region_learning_30_with_replacement/training_behaviors.png) · [60+60 实际首次取件](../../figures/world_executions/per_region_2_max_per_room_2/region_advantage_ge_0p1/region_learning_60_with_replacement/training_behaviors.png)

固定程序的整局收益也随题库变化。以 60+60 的实际排程为例，固定 Package 在 R1、R2 题库的平均收益分别为 2.055 和 2.286，固定 Batch 分别为 2.755 和 2.883。因此区域训练块还伴随取送程序收益的差异。两个训练顺序及各学习率复用了相同的块内题目，完整收益分布按块长各保存一份。[30+30 收益分布](../../data/world_executions/per_region_2_max_per_room_2/region_advantage_ge_0p1/region_learning_30_with_replacement/object_reward_audit.csv) · [60+60 收益分布](../../data/world_executions/per_region_2_max_per_room_2/region_advantage_ge_0p1/region_learning_60_with_replacement/object_reward_audit.csv)

在仓库根目录运行以下命令即可复现区域实验。

```bash
python -m script.world_executions.prepare_region_subset
python -m script.world_executions.train_region_learning
python -m script.world_executions.plot_region_learning
condition_dir=data/world_executions/per_region_2_max_per_room_2
for n in 30 60; do
  run_dir="$condition_dir/region_advantage_ge_0p1/region_learning_${n}_with_replacement"
  python -m script.world_executions.audit_region_blocks --schedule "$run_dir/schedule.csv" --database "$condition_dir/runs.sqlite3"
done
```

## 复现

从仓库根目录依次运行。两组学习都先 Package、后 Batch，各独立重复 200 次。第一组每个阶段抽 30 种占房布局，块内无放回。第二组每个阶段抽 60 次，布局有放回。抽中布局后，在其中均匀抽一道已入选的具体题。

```bash
condition=per_region_2_max_per_room_2
data_dir=data/world_executions/$condition
fig_dir=figures/world_executions/$condition
python -m script.world_executions.step1_run --max-per-room 2 --workers 112
python -m script.world_executions.step2_select_object_tasks --database "$data_dir/runs.sqlite3" --output-dir "$data_dir/object_tasks"
python -m script.world_executions.step4_select_region_tasks --database "$data_dir/runs.sqlite3" --output-dir "$data_dir/region_tasks"
python -m script.world_executions.plot_task_advantage_densities --data-dir "$data_dir" --figure-dir "$fig_dir"
python -m script.world_executions.step6_rank_task_structures --data-dir "$data_dir" --output-dir "$data_dir/task_structures"
python -m script.world_executions.step7_plot_raw_layouts --data-dir "$data_dir" --output-dir "$fig_dir/raw_layouts"
python -m script.world_executions.step8_plot_structure_members --data-dir "$data_dir" --output-dir "$fig_dir/structure_members"
python -m script.world_executions.step9_train_object_sequence --data-dir "$data_dir" --per-block 30
python -m script.world_executions.step9_train_object_sequence --data-dir "$data_dir" --per-block 60 --with-replacement
for design in object_learning object_learning_60_with_replacement; do
  python -m script.world_executions.step10_plot_object_learning --data-dir "$data_dir/$design" --figure-dir "$fig_dir/$design"
  python -m script.world_executions.audit_object_blocks --database "$data_dir/runs.sqlite3" --schedule "$data_dir/$design/schedule.csv" --output "$data_dir/$design/regional_reward_audit.csv"
done
```

### 复现严格阈值子实验

使用上面的 `data_dir`、`fig_dir` 和同一静态库重新筛题，然后训练并出图。

```bash
subset_dir=$data_dir/advantage_gt_0p4
subset_fig=$fig_dir/advantage_gt_0p4
python -m script.world_executions.step2_select_object_tasks --database "$data_dir/runs.sqlite3" --threshold 0.4 --output-dir "$subset_dir/object_tasks"
python -m script.world_executions.plot_object_subset --data-dir "$subset_dir" --figure-dir "$subset_fig"
for n in 30 60; do
  design=object_learning_${n}_with_replacement
  python -m script.world_executions.step9_train_object_sequence --data-dir "$subset_dir" --per-block "$n" --with-replacement --repeats 200
  python -m script.world_executions.step10_plot_object_learning --data-dir "$subset_dir/$design" --figure-dir "$subset_fig/$design"
  python -m script.world_executions.audit_object_blocks --database "$data_dir/runs.sqlite3" --schedule "$subset_dir/$design/schedule.csv" --output "$subset_dir/$design/regional_reward_audit.csv"
done
```

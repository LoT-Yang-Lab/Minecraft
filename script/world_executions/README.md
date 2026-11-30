# 配送任务筛选与顺序学习

[两种训练顺序与三个学习率的逐局对照图与结果](learning_rate_comparison.md)

**按房间条件查看结果**：[每房最多一个端点](results_per_region_2_max_per_room_1.md) · [允许同房且六个端点各占一格](results_per_region_2_max_per_room_2.md)。**复现分析**可从下面的步骤表进入对应脚本。实验先用固定执行条件筛出程序在行为和收益上都有区分度的任务，再观察三类 agent 在相同题序上怎样学习。[任务设计](../../docs/note/task-design.md) · [Agent 定义](../../docs/note/normative-agent.md)

| 步骤 | 输入与操作 | 产出 |
|---|---|---|
| [1 枚举并执行](step1_run.py) | 固定地图，枚举有编号任务，逐题运行九个条件 | 每局状态、动作、取送事件、回报 |
| [2 筛 Object 题](step2_select_object_tasks.py) | 根据九条件轨迹筛选行为和收益 | Package、Batch 题单及逐题收益优势 |
| [4 筛区域题](step4_select_region_tasks.py) | 根据提前离区、区域回报和整局收益筛选 | R1、R2 题单及逐题区域优势 |
| [6 计算结构距离](step6_rank_task_structures.py) | 四个题库各自构造并比较 21 维距离向量 | 全部候选的结构编号、代表与排序 |
| [7 按相似度看题](step7_plot_raw_layouts.py) · [8 按占房布局看题](step8_plot_structure_members.py) | 读取四份原始入选题单 | 逐题图册、同一占房布局下的具体题目 |
| [9 顺序学习](step9_train_object_sequence.py) | 从 Package、Batch 题单按第 8 步的占房定义抽样 | 两种训练设计各自的题序、逐局行为和 Q |
| [10 画学习曲线](step10_plot_object_learning.py) | 分别统计更新后的程序概率与当局实际序列 | 每组各自的程序偏好图与实际行为图 |
| [核验区域回报](audit_object_blocks.py) | 把真实训练排程关联回第 1 步的六种固定区域优先级 | 按优先级、区域、block 的配对核验表 |

第 6 步是选题后的几何描述。训练先抽占房布局，再在布局内抽题。允许同房且六格互异的条件下，还完成了两项优势都 ≥ 0.1 的区域顺序学习。[R1、R2 学习结果与复现命令](results_per_region_2_max_per_room_2.md#区域顺序学习)

### 3–2–1 区域题库

将三个区域的端点数设为 3、2、1，包含六种排列，每房最多两个端点。每种有编号的房间分配生成一个具体任务，单端点置于房间中心，双端点随机占两个不同格子。全部 233,280 题均执行九个静态条件。选题要求开局至少两个区域可取件，且目标区包含至少两个取件点，或包含至少一对匹配的取件点和送达点。随后按提前离区、目标区的归属收益、目标区优先相对 Basic 的整局收益逐题筛选。两项收益优势都达到阈值才计入该档。

在仓库根目录运行以下命令。第一步保存九条件执行摘要及 R1、R2 的具体题单；第二步生成优势分布和逐档计数表。图按具体题等权。占房布局把取件和送达的房间分别排序后去重，保留同一房间出现的次数。

```bash
python -m script.world_executions.screen_region_321 --workers 12
python -m script.world_executions.summarize_region_321
```

[题单及执行摘要](../../data/world_executions/per_region_321_max_per_room_2/) · [优势分布图](../../figures/world_executions/per_region_321_max_per_room_2/) · [双门槛计数](../../data/world_executions/per_region_321_max_per_room_2/threshold_counts.csv) · [按目标区端点数分层的计数](../../data/world_executions/per_region_321_max_per_room_2/threshold_counts_by_target_size.csv)

九条件共完成 2,099,520 局。双门槛 ≥ 0.1 时，R1 保留 754 题、346 种占房布局，R2 保留 706 题、308 种布局；双门槛 ≥ 0.5 时，分别剩 45 题、37 种布局和 41 题、31 种布局。所有入选题的有利区均有三个端点。各取送交互奖励相同，因此此题库中目标区域的工作量也为识别有利区提供了线索。

在同一批 3–2–1 任务上运行 `python -m script.world_executions.screen_object_321` 可得到 Package、Batch 的阈值表。用静态摘要选出目标程序收益同时超过 Basic 和另一取送程序的候选题，再重放 Basic 和六种区域优先级，要求七种实际序列全部为 Mixed。表中优势为目标程序相对这两个竞争者的较小收益差，包含恰好达到门槛的任务。[Package、Batch 题单](../../data/world_executions/per_region_321_max_per_room_2/object_tasks/) · [阈值表](../../data/world_executions/per_region_321_max_per_room_2/object_threshold_counts.csv)

#### 优势 ≥ 0.5 的顺序学习

四库依次保留 Package 45 题、Batch 553 题、R1 45 题、R2 41 题，分别来自 43、349、37、31 种占房布局。Batch 与 R1 共享一道具体题；两种实验分别从零开始学习。运行 `python -m script.world_executions.prepare_321_subset` 可重建题单和按布局排列的图册。[每种占房布局一张图](../../figures/world_executions/per_region_321_max_per_room_2/advantage_ge_0p5/structure_members/) · [题单与逐局记录](../../data/world_executions/per_region_321_max_per_room_2/advantage_ge_0p5/)

每块 30 题时，从对应库无放回抽 30 种布局；每块 60 题时有放回抽布局。每抽到一种布局，在其中均匀抽一题。每种配置有 200 个独立重复，同一重复内三个 agent 共用题序。反序训练交换两个完整块，块间保留 Q。所有条件取 β=1、束宽 1，比较 α=0.1、0.2、0.3。两种块长也改变了抽样方式，单独的块长效应需另作对照。

下表为 α=0.1 时每块最后一次更新后，对当期目标程序或目标区域的平均偏好。区域偏好统一按三区均可选计算，初始值为 1/3；实际区域题开局恰有两个可取区。各目录含 `program_preferences.png` 和 `training_behaviors.png`；后者使用训练局的实际序列（取送实验）或首次取件区域（区域实验）。

| 实验 | 顺序 | 每块 30 题（第一块末 → 第二块末） | 每块 60 题（第一块末 → 第二块末） |
|---|---|---|---|
| Object | Package → Batch | 69.34% → 62.42% | 72.57% → 71.08% |
| Object | Batch → Package | 76.89% → 48.57% | 79.31% → 63.30% |
| Location | R1 → R2 | 58.72% → 57.56% | 59.77% → 59.23% |
| Location | R2 → R1 | 58.19% → 58.14% | 59.05% → 59.76% |

[Object 30+30](../../figures/world_executions/per_region_321_max_per_room_2/advantage_ge_0p5/object_learning_30_without_replacement/) · [Object 60+60](../../figures/world_executions/per_region_321_max_per_room_2/advantage_ge_0p5/object_learning_60_with_replacement/) · [Location 30+30](../../figures/world_executions/per_region_321_max_per_room_2/advantage_ge_0p5/region_learning_30_without_replacement/) · [Location 60+60](../../figures/world_executions/per_region_321_max_per_room_2/advantage_ge_0p5/region_learning_60_with_replacement/)

实际排程的收益核验按块长各保存一次。60+60 取送实验中，六种固定优先级下三区归属收益的跨块均值差介于 −0.0683 和 0.0684。区域实验中，固定 Package 在 R1、R2 两块的平均收益分别为 2.264、2.242，固定 Batch 分别为 2.612、2.602。所有区域题的有利区都含三个端点，因此区域偏好与盘面工作量线索同时存在。[取送块的区域回报核验](../../data/world_executions/per_region_321_max_per_room_2/advantage_ge_0p5/object_learning_60_with_replacement/regional_reward_audit.csv) · [区域块的取送回报核验](../../data/world_executions/per_region_321_max_per_room_2/advantage_ge_0p5/region_learning_60_with_replacement/object_reward_audit.csv)

## 房间布局条件与结果目录

本页默认命令对应每房最多一个端点的实验。R1、R2、R3 每区恰好 2 个元素，每个外围房间最多 1 个元素。元素包括 3 个取件点和 3 个送达点，均固定在对应房间的中心格，玩家从 L0 中心出发。该条件的所有图保存在 [本条件结果目录](../../figures/world_executions/per_region_2_max_per_room_1/)，其中分别保留任务布局及两组学习结果。其他布局条件可在同一上级目录下使用独立子目录。

## 第一步 · 枚举任务并记录九条件执行

在项目根目录使用 CogMap 环境运行：

```bash
python -m script.world_executions.step1_run --workers 48
```

默认输出为 [runs.sqlite3](../../data/world_executions/runs.sqlite3)。如需先查看少量轨迹，添加 `--limit-worlds 4`，样本会独立保存为 `first_4_worlds.sqlite3`。正式运行按批次写入临时数据库，所有布局的记录齐全后一次替换输出文件。

- **布局。** 六个有身份的取送点占用六个不同房间，每区恰好两个点。一共 19,440 个布局，编号从 0 开始，房间元组按取 A、取 B、取 C、送 A、送 B、送 C 排列。本实现选各房间中心格为固定交互格，所有条件从 L0 中心空背包开始。
- **条件。** 每个布局执行 `Basic`、`Package`、`Batch`、`123`、`132`、`213`、`231`、`312`、`321`。例如 `123` 在每次区域调用开始时，从有合法工作的区域中按 R1、R2、R3 的顺序选第一个，允许回访。
- **搜索与收益。** 统一使用束宽 1、SR 折扣 0.9、导航到达奖励 1；并列方向优先级为上、下、左、右，等成本搜索候选按生成顺序取首项。边成本采用相同的导航规则。所有试次关闭学习。每成功取或送一次得 1，每个物理步扣 0.1，负载成本为 0，完成整局时总奖励为 6 减总成本。
- **执行终点。** 在第三件物品送达时结束。若达到步数上限（默认 512），则保留动作、状态和收益前缀，标记 `completed=0` 和 `stop_reason=step_limit`。

本次全量采集含 174,960 条完成记录、6,041,070 个物理步，单局 24–51 步。九种执行条件各有 19,440 局，步数上限未触发。

### 数据表

| 表 | 每行代表 | 可直接读取的内容 |
|---|---|---|
| `worlds` | 一个布局 | `world_id` 与六个有身份的房间 `p_a,p_b,p_c,d_a,d_b,d_c` |
| `executions` | 同一布局的一个执行条件 | `condition, completed, stop_reason, n_steps, total_cost, total_reward` |
| `trajectories` | 同一布局、同一条件的逐步轨迹 | `trace` 为 JSON 文本，含状态、物理动作、绑定动作、成功取送事件和区域回报 |
| `metadata` | 一项运行设置 | 完整地图、地图校验值、各房间中心格、参数、列顺序及条件列表；值以 JSON 存储 |

一局执行 (T) 步，会保存 (T+1) 个状态。每个状态按 `[玩家格子, A进度, B进度, C进度]` 排列，进度 0、1、2 分别表示待取、携带中、已送达。将它与布局结合即可恢复完整盘面，见 [decode_state](recording.py)。每个物理步保存 `[动作, 物品, 成本, 奖励, 绑定动作索引]`。逻辑动作表 `ground_actions` 保存该步所执行的绑定，例如同一段移动共享一个 Navigate 的起终点、区域和初始背包；代码中的 `Pickup` 对应文档的 Collect。

`interactions` 给出每次成功取送的物品、步号、格子、房间及区域。Location 的 `region_calls` 保存每次调用的区域、起止步号和净回报，`region_returns` 按三区合计，包括同一区的多次访问。步号从 0 开始，调用区间左闭右开。

### 读取一道题

```python
import json
import sqlite3

with sqlite3.connect("data/world_executions/runs.sqlite3") as db:
    for row in db.execute("""
        SELECT condition, completed, n_steps, round(total_cost, 2), round(total_reward, 2)
        FROM executions WHERE world_id = ? ORDER BY condition
    """, (0,)):
        print(row)

    raw = db.execute(
        "SELECT trace FROM trajectories WHERE world_id = ? AND condition = ?", (0, "123")
    ).fetchone()[0]
    trajectory = json.loads(raw)
    t = 0
    step = trajectory["steps"][t]
    print(trajectory["states"][t], step, trajectory["states"][t + 1])
    print(trajectory["ground_actions"][step[-1]])
```

## 第二步 · 筛选 Object 训练集

[选题脚本](step2_select_object_tasks.py) 读取上述数据库。只考虑九种执行都已完成的布局，要求 Basic 和全部六种区域优先级的实际取送序列均为 Mixed，再比较同一布局上 Basic、Package、Batch 的实际整局收益。

```bash
python -m script.world_executions.step2_select_object_tasks --threshold 0
```

Package 的优势为 $V_P-\max(V_{\rm Basic}, V_B)$，Batch 的优势为 $V_B-\max(V_{\rm Basic}, V_P)$。两者均须**严格大于**指定阈值。脚本依照实际步数和数据库中的成本参数精确恢复收益，并核对原始回报，以排除浮点累加造成的假优势。

默认阈值为 0。19,440 个布局中有 2,196 个通过行为筛选，其中 [Package 题单](../../data/world_executions/object_tasks/package_tasks.csv) 42 题，[Batch 题单](../../data/world_executions/object_tasks/batch_tasks.csv) 114 题。每行包含布局编号、六个取送点的房间、三种执行收益、分别相对 Basic 和另一程序的收益差，以及两项差值的较小者。筛选保留所有合格的有标签布局。

两库所有入选题的收益优势均为 0.3，对应少用 3 个物理动作。

## 第四步 · 挑选 R1、R2 训练任务

```bash
python -m script.world_executions.step4_select_region_tasks
```

[区域筛选脚本](step4_select_region_tasks.py) 对每个完整布局检查以下条件。

1. 回放实际取送事件。若下一次交互转到别区，而刚完成交互的区域仍有合法取件或送件，计一次提前离区。六种 Location 优先级须全部为零，Basic、Package、Batch 各至少一次。
2. 六种优先级中至少一局整局收益高于 Basic。目标区开局须有两个取件点，或有一对匹配的取送点。
3. 每种优先级下，用目标区域的累计回报减去另外两区回报的最大值，取六种优先级下的最小差值。该差值须严格大于零。
4. 比较两种目标区排第一的优先级。取两者中较好的整局收益，要求严格高于同一布局的 Basic。

全量记录中 840 个布局通过行为判定，492 个至少有一种区域优先级胜过 Basic。最终 [R1 题单](../../data/world_executions/region_tasks/r1_tasks.csv) 和 [R2 题单](../../data/world_executions/region_tasks/r2_tasks.csv) 各含 8 个有标签布局。两张表均保留六个房间、目标区模板、六种优先级下的最小区域优势、Basic 整局收益、目标区优先的最佳顺序与收益，以及相对 Basic 的整局优势。16 题的两项优势均为 0.3。

## 第六步 · 在四个题库内给布局分组、排序

```bash
python -m script.world_executions.step6_rank_task_structures
```

[结构处理脚本](step6_rank_task_structures.py) 分别读取 Package、Batch、R1 和 R2 的完整题单。各库共用以下步骤，分组编号和排序在每个库内独立计算。

1. 固定玩家起点和三个取送对，计算七个点的 21 个两两距离，分别以房间跳数、实际格子移动步数表示。保留每道题的原始房间和有编号的特征。
2. 实际布局按三个「取件房间、送达房间」对分组，允许整对换名。距离结构按 21 维格子向量分组，允许同样的六种重命名，取组内最小题号为代表。不同物理布局可以有相同的距离结构；这一分组只描述几何关系，原题的区域身份和收益仍以原始题单为准。
3. 对各结构的代表排序。首先在满足房间距离门槛的题对中选择格子距离最远的一对，然后逐次选与已选集合的最小格子距离最大的结构；每次优先选择与所有已选结构的房间距离都达标的候选。若没有合格的起始题对，直接从格子距离最远的一对开始。门槛用尽后继续排完其他结构。默认门槛为旧版的 $\sqrt{1/3}$，可通过 `--min-room-distance` 更改。

[任务与结构对应表](../../data/world_executions/task_structures/tasks.csv) 每道题一行，含房间、实际布局编号、结构编号、代表题号和结构排序。读取代表时取 `world_id == representative_world_id`，在本库内按 `structure_rank` 排序。`within_room_threshold=1` 标记满足门槛的连续前缀。首个结构没有前序，两个最近距离留空。[特征文件](../../data/world_executions/task_structures/features.npz) 保存两套原始特征、列名、题库、题号和门槛；行序与 CSV 一致。

当前四库按 Package、Batch、R1、R2 排列分别有 7、12、2、2 种几何结构，默认门槛下的排序前缀长度分别为 3、4、2、2。本步骤不设选题数，也不编排训练顺序。

## 第七步 · 按物理摆法展示全部原始候选

```bash
python -m script.world_executions.step7_plot_raw_layouts
```

[绘图脚本](step7_plot_raw_layouts.py) 直接读取第二、四步的四份原始 CSV，独立于第六步的结构排序。每道候选都占一个面板，保留原题号及配对编号。按同一题库内的物理摆法排序，每页 2 行 5 列，从左到右逐行读，分页承接上一页。

比较两题时固定实际房间位置，将三对物品整对匹配。两题的距离为六个对应取送点在实际地图上位移步数之和，取六种匹配中的最小值。距离为零的题共享图中的 Layout 编号并连续展示。不同摆法按平均连接层次聚类及最优叶序排列，使树内相近的摆法尽量相邻；Layout 编号只在本题库中使用。蓝色圆点为取件位置，橙色方块为送达位置，星号为起点。[四库原始布局图](../../figures/world_executions/per_region_2_max_per_room_1/raw_layouts/)

## 第八步 · 每张图展示一种实际房间布局下的全部原始题目

```bash
python -m script.world_executions.step8_plot_structure_members
```

[绘图脚本](step8_plot_structure_members.py) 默认直接读取第二、四步的四份已选题单，各库独立作图。布局由两组房间决定：三个取件点占哪些房间、三个送达点占哪些房间；两组内部都忽略物品编号。因此只交换两个送达点编号也属于同一布局，即使取送配对关系改变。每个布局一张图，每个面板对应本库实际入选的一道题，保留原题号和六个端点的实际编号。标题列出两组房间，布局序号按组内最小题号排列。Package、Batch、R1、R2 各有 42、54、2、2 张图。[各库布局图](../../figures/world_executions/per_region_2_max_per_room_1/structure_members/)

## 第九、十步 · Package → Batch 顺序学习

```bash
python -m script.world_executions.step9_train_object_sequence --repeats 200 --per-block 30 --workers 40
python -m script.world_executions.step10_plot_object_learning
python -m script.world_executions.audit_object_blocks
```

[训练](step9_train_object_sequence.py) 每次重复先在 42 种 Package 占房布局中等概率、不放回抽 30 种，再在 54 种 Batch 占房布局中用同样方法抽 30 种。每种布局从本题库实际入选的具体题中均匀取一道，按抽到的随机顺序呈现。占房布局编号与第八步一致。Basic、Object、Location 三个 agent 共用每次重复的 60 道题；题序和各模型的随机流彼此独立，默认种子 20261126。

每次重复从零初始化 Q。Object 每局开始用 softmax 选择一个程序，Location 每次区域工作结束后在当时有工作的候选区域中重新选择。二者在终局以学习率 0.1 更新已用程序的 Q，逆温度为 1，跨 block 保留参数。Basic 固定执行。底层沿用筛选的固定并列顺序、搜索宽度 1、单步成本 0.1 和负载成本 0。逐局记录真实执行产生的六次取送事件、序列类别、步数、净收益、程序调用和 Q 值。[抽样顺序](../../data/world_executions/object_learning/schedule.csv) · [逐局记录](../../data/world_executions/object_learning/trials.csv) · [运行参数](../../data/world_executions/object_learning/settings.json)

[程序偏好图](../../figures/world_executions/per_region_2_max_per_room_1/object_learning/program_preferences.png) 逐点绘出 Object 在每局更新后的两项 softmax 概率，0 为初始状态，阴影为跨独立重复的逐点 95% t 区间。[行为图](../../figures/world_executions/per_region_2_max_per_room_1/object_learning/training_behaviors.png) 根据本局真实六事件序列分类，逐局统计 200 次重复中的出现比例及 Wilson 95% 区间。两图均保留每个 trial，程序概率变化与真实行为发生的时间点分别标在各自横轴。[曲线数值](../../data/world_executions/object_learning/learning_curves.csv)

本次 Object 在 Package block 结束后选择 Package 的平均概率为 67.46%。经过 Batch block，选择 Batch 的平均概率从 32.54% 升至 49.15%；第 30 到 60 局的配对增幅为 16.61 个百分点（95% t 区间 15.53–17.68）。Basic 的两段序列均为 Mixed。Location 的 Mixed 比例分别为 89.25% 和 99.05%。这些数值对应当前题库、30+30 局和上述学习参数。

[区域回报核验](audit_object_blocks.py) 使用排程中的实际题目，对每一种固定优先级分别按重复计算各区域的平均归属回报，以及区域之间、两个 block 之间的配对差异。各“固定优先级 × 区域”条件下，Batch 减 Package 的平均区域回报差在 −0.033 至 +0.033 之间；区间描述固定题库中独立抽样重复的均值精度。[核验结果](../../data/world_executions/object_learning/regional_reward_audit.csv)

### 两个 60 局 block，布局有放回

```bash
python -m script.world_executions.step9_train_object_sequence --repeats 200 --per-block 60 --with-replacement --workers 48
python -m script.world_executions.step10_plot_object_learning --data-dir data/world_executions/object_learning_60_with_replacement --figure-dir figures/world_executions/per_region_2_max_per_room_1/object_learning_60_with_replacement
python -m script.world_executions.audit_object_blocks --schedule data/world_executions/object_learning_60_with_replacement/schedule.csv --output data/world_executions/object_learning_60_with_replacement/regional_reward_audit.csv
```

每次重复先经历 60 个 Package trial，再经历 60 个 Batch trial。每局独立等概率抽一种占房布局，从该布局内独立等概率抽一道入选题；同一 block 内可重复遇到同一布局及同一题。三个 agent 共享排程，学习参数、随机种子及统计口径沿用 30+30 实验。[程序偏好图](../../figures/world_executions/per_region_2_max_per_room_1/object_learning_60_with_replacement/program_preferences.png) · [实际行为图](../../figures/world_executions/per_region_2_max_per_room_1/object_learning_60_with_replacement/training_behaviors.png) · [逐局记录](../../data/world_executions/object_learning_60_with_replacement/trials.csv)

有放回时，每个 60 局 block 平均覆盖 Package 的 32.09 种布局、Batch 的 36.67 种布局。Object 的 Package 概率在第 60 局更新后为 70.06%；第 120 局更新后 Batch 概率为 56.36%（跨 200 次重复的逐点 95% t 区间 56.15%–56.57%）。Batch 阶段配对增幅为 26.42 个百分点，整个 Batch block 的实际 Batch 序列占比为 47.90%。与 30+30 组相比，本组同时改变了 block 长度和布局抽样方式。

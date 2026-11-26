# 每区两个元素、每房最多一个元素的任务筛选与学习结果

本页的训练结果数值对应先 Package 后 Batch、α=0.1。链接中的学习图还包含两个训练顺序与 α=0.1、0.2、0.3 的结果。[逐局对照图与结果](learning_rate_comparison.md)

**Object agent 在两组实验中都先提高了选择 Package 的概率，换到 Batch 题库后又提高了选择 Batch 的概率。** 30+30 局实验结束时，选择 Batch 的平均概率为 49.15%；60+60 局实验结束时为 56.36%。下文给出这两组训练使用的任务、两种概率的读法和各图的来源。[完整运行流程](README.md) · [本条件图目录][figdir]

## 1. 从同一地图生成四个题库

玩家从 L0 中心格出发。三个外围区域各有三个房间，每区恰好放两个元素，每个房间最多放一个。元素为三件物品及其三个目的地，交互格固定在房间中心。共有 $\binom{3}{2}^3\,6!=19{,}440$ 道有编号任务。每题都执行 Basic、固定 Package、固定 Batch 和六种固定区域优先级，各一次，共 174,960 局。静态执行阶段关闭学习，使用同一套并列处理和束宽 1 的搜索。[原始记录](../../data/world_executions/runs.sqlite3)

- **Package、Batch 题库。** 先要求 Basic 和六种区域优先级的实际序列全为 Mixed，得到 2,196 道行为可区分的题。再要求目标程序的整局收益严格超过 Basic 和另一 Object 程序。每局收益为 $6-0.1N$，$N$ 为包括取送交互在内的总动作数。两库所有入选题的优势都为 0.3，即目标程序比最强竞争者少用 3 个动作。[Package 题单](../../data/world_executions/object_tasks/package_tasks.csv) · [Batch 题单](../../data/world_executions/object_tasks/batch_tasks.csv)
- **R1、R2 题库。** 要求六种区域优先级均把本区可做的工作清完才转区，Basic 和两个固定 Object 程序则各至少提前离区一次。840 题通过行为条件，其中 492 题至少有一种区域优先级的整局收益超过 Basic。再筛目标区的开局配置、六种优先级下的区域归属回报优势，以及目标区优先的整局优势。最终 R1、R2 各保留 8 题，后两项收益优势在每题上均为 0.3。区域回报包括为本次区域指令赶路和执行交互的全部奖惩。[R1 题单](../../data/world_executions/region_tasks/r1_tasks.csv) · [R2 题单](../../data/world_executions/region_tasks/r2_tasks.csv)

## 2. 同一题库可以怎样数布局

| 题库 | 有编号的具体题 | 占房布局（训练抽样单位） | 保留取送配对的房间摆法 | 21 维格子距离结构 |
|---|---:|---:|---:|---:|
| Package | 42 | 42 | 42 | 7 |
| Batch | 114 | 54 | 72 | 12 |
| R1 | 8 | 2 | 4 | 2 |
| R2 | 8 | 2 | 4 | 2 |

**占房布局**只记哪三个房间有取件点、哪三个房间有送达点；两个集合分别忽略编号。**保留配对的摆法**还记每个取件房间对应哪个送达房间。**距离结构**比较起点和六个端点的 21 个两两最短距离，并允许三整对物品重编号；镜像摆法可以得到相同的距离结构。第六步给这些结构排序，学习实验则从全部合格的占房布局中等概率抽样。[逐题结构与距离特征](../../data/world_executions/task_structures/)

例如，下图的四个面板都在 L1、L2、L5 取件，在 L6、L7、L9 送达。每个面板的数字显示该具体题的物品与目的地配对，题号可以追溯到原始执行。每张图恰好包含这一占房布局下实际入选的题。[全部占房布局图][occupancy]

![R1 的第一种占房布局及其四道入选题][samplefig]

## 3. 用相同的题序运行三类 agent

每次独立重复先给 Package 有利题，再给 Batch 有利题。每局先抽占房布局，再从该布局的入选题中均匀抽一道。三个 agent 经历相同的具体题和顺序。Basic 不学习；Object 在开局用 softmax 选择 Package 或 Batch，终局只用本局净收益更新选中的程序；Location 在区域工作结束后重新选择，终局按各区归属的回报更新区域 Q。两种学习模型每次重复从 $Q=0$ 开始，保持 $\alpha=0.1,\ \beta=1$，跨 block 保留 Q。

| 训练设计 | 每个 block 抽布局的方式 | 独立重复 | 三个 agent 的已完成局数 |
|---|---|---:|---:|
| 30 个 Package → 30 个 Batch | 块内无放回，各覆盖 30 种布局 | 200 | 36,000 |
| 60 个 Package → 60 个 Batch | 每局独立有放回，平均覆盖 32.09 种 Package 布局、36.67 种 Batch 布局 | 200 | 72,000 |

### 更新后的程序偏好

横轴是已完成的训练局数，0 是首次学习前。每个点对 200 次重复的 Object agent 分别读取当前 Q，计算下一局的程序选择概率，再取平均。每个时间点的 Package 和 Batch 概率之和为 1。阴影为均值的逐点 95% t 区间，虚线切换点在各自的第 30 或 60 局。[30+30 曲线数值][curves30] · [60+60 曲线数值][curves60]

两组程序偏好图可分别查看。[30+30 局][pref30] · [60+60 局][pref60]

| 训练设计 | 首段末选 Package | 首段末选 Batch | 次段末选 Batch（95% 区间） | 次段配对增幅 |
|---|---:|---:|---:|---:|
| 30+30，无放回 | 67.46% | 32.54% | 49.15%（47.92%–50.37%） | +16.61 个百分点 |
| 60+60，有放回 | 70.06% | 29.94% | 56.36%（56.15%–56.57%） | +26.42 个百分点 |

### 训练中实际执行的取送序列

每个点用当局真实的六次取送事件归类。三次“取一件、送该件”为 Package；先取完三件再依次送达为 Batch；其余合法顺序为 Mixed。每个时间点的分母是 200 次重复，阴影为逐点 Wilson 95% 区间。下面两幅图按实际训练 trial 展示，没有另外抽测试题。[30+30 逐局记录][trials30] · [60+60 逐局记录][trials60]

![30+30 局无放回实验中三个 agent 的实际行为][behavior30]

![60+60 局有放回实验中三个 agent 的实际行为][behavior60]

按完整 block 汇总，30+30 实验中 Object 在首段产生 Package 序列的比例为 60.20%，在次段产生 Batch 序列的比例为 42.00%；60+60 实验对应为 65.52% 和 47.90%。整段比例包含刚切换题库、仍带着上一阶段偏好的那些局，因此可与块末一次更新后的概率有明显差距。Basic 在两组、两段均为 100% Mixed。Location 在两组的首段以 Mixed 为主（89.25%、89.85%），次段均约为 99%。

**结果的解释范围。** 两组同时改变了 block 长度及抽样是否放回，组间差异只能作描述性比较。文档要求的区域回报核验也已完成：对每种固定优先级分别计算 R1、R2、R3 的平均归属回报，两组实验中各项“Batch 段减 Package 段”的绝对差均小于 0.034。R1、R2 题库已完成筛选和可视化；本条件的独立 R1 → R2 训练序列仍待执行。[30+30 区域回报核验][audit30] · [60+60 区域回报核验][audit60]

## 图表索引

| 想查看的内容 | 图表入口 |
|---|---|
| 所有 172 道具体题，按物理相似度阅读 | [19 页原始题图册][raw] |
| 固定两类端点占用的房间，只看已入选的具体配对 | [按占房布局汇总的 100 张图][occupancy] |
| 30+30 局学习 | [程序偏好][pref30] · [实际行为][behavior30] |
| 60+60 局学习 | [程序偏好][pref60] · [实际行为][behavior60] |

[figdir]: ../../figures/world_executions/per_region_2_max_per_room_1/
[samplefig]: ../../figures/world_executions/per_region_2_max_per_room_1/structure_members/R1/Layout_01.png
[raw]: ../../figures/world_executions/per_region_2_max_per_room_1/raw_layouts/
[occupancy]: ../../figures/world_executions/per_region_2_max_per_room_1/structure_members/
[behavior30]: ../../figures/world_executions/per_region_2_max_per_room_1/object_learning/training_behaviors.png
[pref30]: ../../figures/world_executions/per_region_2_max_per_room_1/object_learning/program_preferences.png
[curves30]: ../../data/world_executions/object_learning/learning_curves.csv
[audit30]: ../../data/world_executions/object_learning/regional_reward_audit.csv
[trials30]: ../../data/world_executions/object_learning/trials.csv
[behavior60]: ../../figures/world_executions/per_region_2_max_per_room_1/object_learning_60_with_replacement/training_behaviors.png
[pref60]: ../../figures/world_executions/per_region_2_max_per_room_1/object_learning_60_with_replacement/program_preferences.png
[curves60]: ../../data/world_executions/object_learning_60_with_replacement/learning_curves.csv
[audit60]: ../../data/world_executions/object_learning_60_with_replacement/regional_reward_audit.csv
[trials60]: ../../data/world_executions/object_learning_60_with_replacement/trials.csv

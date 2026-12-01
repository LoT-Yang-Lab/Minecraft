# 配送任务与 Agent 认知地图

## 分析入口

| 处理流程 | 脚本 | 主要结果 |
|---|---|---|
| 单题执行 | [Basic](script/basic_agent/step1_example.py)、[Object](script/object_agent/step1_example.py)、[Location](script/location_agent/step1_example.py) | 同一题的任务图、真实执行轨迹与逐步日志 |
| 批量重建认知地图 | 上述三个目录中依次运行第 3、2、4、5、6 步。[各步说明](script/README.md#六个步骤) | 从执行数据重建的认知图与同题理论图的比较 |
| 构建 λ 题库 | [枚举任务](script/exp1_non_entry_centers/step1_count_tasks.py) → [计算成本](script/exp1_non_entry_centers/step2_optimal_costs.py) → [筛选 Basic 序列](script/exp1_non_entry_centers/step3_screen_basic_mixed.py) → [生成题库](script/exp1_non_entry_centers/step4_build_lambda_datasets.py) | 11 份任务表，每份含同一批 78 个配对布局及其优势档位 |
| 反转学习与行为比较 | [按优势档训练](script/exp1_non_entry_centers/step6a_train_object_lambda_learning.py) → [汇总学习过程](script/exp1_non_entry_centers/step8a_analyze_object_learning_timecourse.py) | Object 的程序选择概率与三种 Agent 的实际取送序列比例 |

只执行环境、不使用Agent的入门示例：

```bash
python script/run_task.py
```

脚本手写取送顺序和方向键，直接执行六种物理动作，逐步显示状态、奖励和任务完成情况。

## 独立的配送任务、环境与Agent

实现位于 [`cognitivemap`](src/cognitivemap/README.md)，按环境与Agent表征分工组织：

| 目录或模块 | 职责 |
|---|---|
| [environment](src/cognitivemap/environment/) | `RoomMap` 地图与移动、`Problem` 任务、`DeliveryEnv` 物理执行及轨迹绘图 |
| [agents/representation.py](src/cognitivemap/agents/representation.py) | `Representation`：组合 PDDL 符号表征 `Domain` 与空间 `SpatialMDP`；`ActionSchema` 定义规则模板，`GroundAction` 表示绑定动作 |
| [agents/base.py](src/cognitivemap/agents/base.py) | `BaseAgent`：持有表征、随机流与成本，执行绑定后的 Navigate／Pickup／Deliver 并接收真实反馈 |
| [agents/basic.py](src/cognitivemap/agents/basic.py) | `BasicAgent`：定义 CollectItem／DeliverItem，组织取送目标并按 B=1 选择下一段工作 |
| [agents/object.py](src/cognitivemap/agents/object.py) | `ObjectAgent`：Package／Batch 程序 |
| [agents/location.py](src/cognitivemap/agents/location.py) | `LocationAgent`：区域／房间程序 |

```bash
/home/zzh/anaconda3/envs/CogMap/bin/python script/basic_agent/step1_example.py
```

默认读取[实验一地图](data/environment/grid_layout.json)。Basic 和 Object 共用不对称任务，玩家位于 L0 中心格 40，三个取件点为 38、11、61，投放点为 73、83、35。
使用 `--problem PATH` 指定其他任务。下面的 Python 代码读取 [PDDL 配套的参考任务](data/environment/problem.json)。
任务与日志输出到 `data/basic_agent/example/`，其中 `search_graph.json` 保存完整搜索图的原始节点、边成本和路径，
`comparison_trials.json` 保存同题、同种子下 B=1 与 B=10 的真实逐步执行日志。
搜索图自动布局需要本机 Graphviz `dot` 可执行程序位于 PATH 中，无需增加 Python 包。

```python
import json
from cognitivemap.environment import DEFAULT_MAP_PATH, DeliveryEnv, Problem, RoomMap
from cognitivemap.agents import BasicAgent

room_map = RoomMap(json.loads(DEFAULT_MAP_PATH.read_text()))
problem = Problem.from_file(DEFAULT_MAP_PATH.with_name("problem.json"))
env = DeliveryEnv(room_map)
state = env.reset(problem)
# state包含player_pos、item_positions、target_positions、progress。
agent = BasicAgent(room_map, gamma=0.9, arrival_reward=1.0, seed=0)
agent.reset(problem)
# 三类 Agent 通过 BaseAgent 各自持有自己的 Representation。
# 任务、符号模型与空间模型统一从 representation 读取。
representation = agent.representation
initial_state = representation.problem.initial_state
domain = representation.domain
mdp = representation.mdp
while not env.terminated:
    state, reward, terminated, info = env.step(agent.act(state))
    agent.observe(info["record"])
agent.finish_trial(learn=False)
```

Problem不持有地图；地图归属只保存在RoomMap，配对保存在Problem。环境state明确包含当前玩家、物品、目标点位置和进度；取件后物品的地图位置设为`None`，由进度1表示在背包中。两份`.pddl`文件保留为形式化参考，环境不加载它们。

`BasicAgent` 继承 `BaseAgent`，`ObjectAgent`、`LocationAgent` 再继承 `BasicAgent` 复用内部取送子程序；
每个实例持有自己的 `self.representation`。
`Representation(room_map, gamma, arrival_reward)` 组合 PDDL 符号表征与 MDP：初始化时任务和 Domain 未绑定，
`agent.reset(problem)` 通过 `representation.set_problem(problem)` 绑定初态、目标、配对并创建 Domain，复用已有 MDP／SR 缓存。
Domain 给出基础 Pickup／Deliver 候选；BasicAgent 把候选组织成 CollectItem／DeliverItem 目标，负责搜索图和程序展开。
BaseAgent 只执行子类提供的基础绑定动作，不定义取送程序，也不自动将 Navigate 与交互组合。
Object／Location 覆盖顶层选择，分别使用 Package／Batch 和 WorkInRegion 程序；继承内部子程序不增加其顶层可选项。
三类 Agent 均构建带位置与 SR 边成本的图，调用 BaseAgent 的同一按层束搜索；差异由建图约束和搜索终点表达。
Representation 不保存执行日志、随机流或 Q；程序 Q 更新仍由 Object／Location 实现。

Domain 用 `At`、`Matched`、`In` 和三个进度谓词显式描述符号状态。`facts(state)` 从观察生成不可变事实集合；
`schemas` 保存三个规则模板，`ground()` 绑定为具体动作，`is_applicable()` 检查前提，`result()` 计算理论后继。
符号状态由当前观察派生，真实盘面始终由环境执行物理动作推进。详见[表征与谓词说明](src/cognitivemap/README.md#显式谓词规则模板与绑定动作)。

默认地图十个3×3房间、十五对一步门传送；每步成本0.1、成功交互得1分。Basic在每次交互后比较下一段“导航＋交互”的期望成本，采用默认B=1局部选择，并用单目标SR逐步导航。Basic没有Q或学习更新。入口输出实际程序、事件、动作、步数与收益，并保存环境轨迹和`agent_trace.json`决策记录。完整中文说明见[模块文档](src/cognitivemap/README.md)。

`figures/basic_agent/` 只保留三张 PNG：`step1_example.py` 生成完整带权搜索图 `example_search_graph.png`
与同题真实轨迹 `task_trajectory.png`，`step6_plot.py` 生成汇总进度认知图 `cognitive_map.png`；`data/`只保存数据。
搜索图包含默认任务完整可达的55个节点、102条宏边，每边以 `C(a)`／`D(a)` 标注程序与物品，并显示成本，
保留所有合法分支。绿色路径是在同一 SR 带权图上以不剪枝搜索求得的最优路径；
紫红色和深蓝色路径分别为 B=1、B=10 的实际执行，从各自 `env.history` 的成功取送边界恢复；共用边画为多色并行线。
搜索图标题包含任务名称，轨迹来自同一个 Problem、同一次 CLI 主运行，默认 B=1 为 42 步。
`search_graph.json` 的 `paths` 保存 `optimal`、`beam_1`、`beam_10` 和主 CLI 运行 `agent` 的节点、动作与期望成本；
实际运行另有真实成本，`same_path` 表示主运行是否与最优路径相同。
默认种子下，Basic 的 B=1 实际执行 42 步，B=10 与不剪枝均为 37 步。默认每步成本 0.1，完成全部取送获得 6 分，对应净收益为 1.8 和 2.3。
搜索采用标准按层束搜索：当前层候选全部展开后，才从下一层候选中按累计成本保留 B 条；不混合不同深度剪枝。
目标路径单独保留、不再扩展；`all` 在当前有限图上逐层不剪枝，最终选择全局最低成本的目标路径。
任务轨迹图沿用 λ 题库的四行三角布局，将每个房间展开成 3×3 格。同字母、同颜色的实心方块与圆环分别表示取件和投放，灰色棋子标出起点。虚线箭头连接实际经过的两端门格，每次跨门计一步。

### Object-oriented Agent

`ObjectAgent`开局按两个共享Q的softmax选择Package或Batch，保持到整局结束；Package逐件取送，Batch先全部取件再全部配送。
两种程序分别建立带位置、带SR成本的图，再用同一按层束搜索规划到任务目标，支持`beam_width`。
两种图的每条边统一为一次CollectItem或DeliverItem，成本为该段SR导航加一次交互；每次成功交互后重新搜索。
Package有携带物品时只允许送件，无携带物品时才允许取新件，因此标准初态下取到一件后下一步必送同件，不额外保存上一动作。
默认B=1比较下一次交互的成本；要让Package在选取件对象时考虑后续送达成本，需增大束宽或关闭剪枝。
成功结束后可用`finish_trial(learn=True)`对所选程序做一次真实整局回报更新；重置保留Q。

```bash
/home/zzh/anaconda3/envs/CogMap/bin/python script/object_agent/step1_example.py
/home/zzh/anaconda3/envs/CogMap/bin/python script/object_agent/step1_example.py --seed 2
/home/zzh/anaconda3/envs/CogMap/bin/python script/object_agent/step1_example.py --beam-width 10
/home/zzh/anaconda3/envs/CogMap/bin/python script/object_agent/step1_example.py --learn
```

示例在同一个不对称任务上分别固定 Package、Batch，保持任务、成本和种子相同，真实执行 B=1、B=10 与不剪枝方案。
默认任务与 Basic 的 `asymmetric-example` 相同；`--problem PATH` 可覆盖，主轨迹由 `--beam-width` 指定，默认1。
固定策略对照通过设置相应Q使softmax概率为1，要求`beta>0`；默认不学习，`--learn`才在成功终局更新一次，`--verbose`显示逐步执行。
两种程序的日志、比较数据和原始带权图分别保存在`data/object_agent/example/package/`和`batch/`；
图片分别保存在`figures/object_agent/package/`和`batch/`，每个目录三张PNG。完整参数和接口见[模块说明](src/cognitivemap/README.md#objectagent)。
同题同种子下，Package 的 B=1 执行 49 步，B=10 与不剪枝都是 45 步。Batch 的对应结果是 43、37、37 步。

### Location-oriented Agent

`LocationAgent`按三个共享Q的softmax选择当前有工作的区域，区域内逐房间完成取送，再选择其他区域。
导航在进入所选区域前使用全图SR，进入后使用该区域SR；房间清空后继续处理本区域，区域清空才返回顶层。
区域内同样以 `(进度, 玩家位置)` 为搜索节点，每条边为一次 C／D 和已计算的 SR 成本，
复用 BaseAgent 的按层束搜索，`beam_width` 默认1。调用开始时不承诺房间，首次成功交互后先清空该房间，才可换房间。
只搜索本区域内的目标，终点为任务目标或区域无动态 HasWork；每次成功交互后重搜并只执行首边，区域未清空不重新选择区域。
Q整局冻结，成功终局将每个区域本局所有调用的真实反馈相加，各更新一次。

```bash
/home/zzh/anaconda3/envs/CogMap/bin/python script/location_agent/step1_example.py
/home/zzh/anaconda3/envs/CogMap/bin/python script/location_agent/step1_example.py --learn
```

默认使用房间承诺示例：R1 的 L1、L3 开局同时有工作，先完成 L1，再转向 L3；三个 Q 从0开始且不学习。
数据保存在`data/location_agent/example/`，包括单任务交互与区域调用图`region_cognitive_map.json`。
第1步生成同题的`figures/location_agent/task_trajectory.png`和`cognitive_map.png`。
认知图为一行三列：左列在27节点／54边的浅灰基础进度图上突出本题全部合法区域／房间约束下的C／D子图，Collect为蓝色、Deliver为橙色；
中列与左列的节点、边、坐标及浅灰背景完全相同，仅将活跃边按动作交互目标所属区域着色，R1绿色、R2蓝色、R3橙色；
右列显示完整WorkInRegion区域调用理论图，使用相同区域配色。合法边均为等宽实线，主图不读取实际路径。
完整定义见[模块说明](src/cognitivemap/README.md#locationagent)。

## 三个Agent的认知地图分析

脚本按Agent集中保存，完整索引与阶段输入输出见[`script/README.md`](script/README.md)。
每个目录包含同样的六个编号脚本：固定参数示例、理论图、任务生成、真实执行、经验图重建与比较、画图。
单例入口是`step1_example.py`。批量首次运行按 **3 → 2 → 4 → 5 → 6** 执行，
因为完整理论图包含具体位置，必须先有生成的任务。各阶段独立，不会隐式重新执行Agent。

| Agent目录 | 默认任务与执行次数 | 共同进度投影理论结构 | 数据目录 |
|---|---|---|---|
| [basic_agent](script/basic_agent/README.md) | 1,000题×3次 | 27节点、54边 | `data/basic_agent/cognitive_map/` |
| [object_agent](script/object_agent/README.md) | 1,000题×3次 | Package显示压缩8/12、运行投影20/24；Batch15/24；单次交互视图均有27/54基础背景（节点/边） | `data/object_agent/cognitive_map/` |
| [location_agent](script/location_agent/README.md) | 100题×10次 | 交互27节点/48边；区域调用17节点/27边 | `data/location_agent/cognitive_map/` |

Basic在外围格子随机放置六个不同对象，固定玩家在L0中心，允许同房间。
Basic搜索图以`(进度, 玩家位置)`为节点，每条边直接保存SR期望执行成本；
默认完整初态任务的具体图为55节点、102边，上表27节点、54边是忽略位置后的共同进度投影。
Object使用相同采样规则和任务种子独立生成任务，不依赖Basic的执行记录；固定两个零Q、不学习。
Location独立生成循环区域任务`a:R1→R2、b:R2→R3、c:R3→R1`，
每区随机两个不同格子放物品与目的地；任务与执行种子均为20261119，固定三个零Q、不学习。

以Location完整分析为例：

```bash
python script/location_agent/step3_generate_tasks.py
python script/location_agent/step2_theory.py
python script/location_agent/step4_collect_trials.py
python script/location_agent/step5_reconstruct_map.py
python script/location_agent/step6_plot.py --figure-dir figures/location_agent/batch
```

仅从已保存日志重建运行第5步，仅重画图运行第6步；无需重新采集行为。
经验图只读取真实物理日志，不从理论图补边。不同任务的完整状态分别保存、分别比较；
图中进度投影汇总同一批任务，不等同于某一个具体任务的完整状态图。

批量运行的完成数、物理步数和图覆盖情况见[结果核对](src/cognitivemap/README.md#7-结果核对)。覆盖率分别以跨任务共同进度图和逐题带位置完整图为分母。
当前运行图统一为单次交互边；Package标准位置图25节点／27边、进度投影20节点／24边，合法完整顺序6种；
Batch标准位置图25节点／36边、进度投影15节点／24边，合法完整顺序36种。两者每条完整计划均含6条搜索边。

Basic 第6步只读取 `data/basic_agent/cognitive_map/summary.json`，绘制进度投影的 Theory／Observed／Diff 三列。
Basic 第1步更新同题搜索图与主运行轨迹，第6步只更新认知图，两者互不覆盖。
Object 第6步调用 `plot_theory`，只读取 `display_projections.json` 中已保存的 `theoretical_edges` 绘制理论图。
Package为一行两列：左侧Paired显示压缩8节点／12条橙色边；右侧Expanded面板在27节点／54边的完整基础规则背景上突出20个活跃节点／24条合法边。
Batch为单面板，在相同基础背景上突出15个活跃节点／24条合法边。单次交互边用蓝色表示CollectItem（0→1）、橙色表示DeliverItem（1→2）。
浅灰表示基础规则允许、当前程序未启用的节点或边；观察与差异分析数据保留，主图不画，也不重新执行或分析行为。
Object 第1步为同一任务生成两种程序各自的完整带权搜索图和真实轨迹，第6步不覆盖这些示例图。
搜索图的最优路径只在对应程序约束内比较；B=1／B=10路径来自真实闭环执行，不以开局计划替代。
这两张认知图使用批量分析已保存的理论投影，搜索图和轨迹则来自单题示例，数据范围不同。
Location 第1步绘制同题轨迹与单任务交互／区域调用认知图；第6步仍绘制批量汇总图。
两入口默认图片同名；批量结果可用`--figure-dir figures/location_agent/batch`单独保存，避免覆盖当前例子。

各分析的结果图如下。

| 目录 | 任务与真实轨迹 | 搜索图 | 认知地图 |
|---|---|---|---|
| `figures/basic_agent/` | `task_trajectory.png` | `example_search_graph.png` | `cognitive_map.png` |
| `figures/object_agent/package/` | `task_trajectory.png` | `example_search_graph.png` | `cognitive_map.png` |
| `figures/object_agent/batch/` | `task_trajectory.png` | `example_search_graph.png` | `cognitive_map.png` |
| `figures/location_agent/` | `task_trajectory.png` | — | `cognitive_map.png` |
| `figures/location_agent/batch/` | `task_trajectory.png` | — | `cognitive_map.png` |

图片采用简洁的科学期刊版式：300 dpi、统一无衬线字体、细线与白底，只保留简短英文面板标签、必要计数和图例。
任务图用实心方块表示取件点、同色圆环表示配对的投放点，箭头表示真实轨迹。

## 实验一任务挑选

[入口房间留空的分析](script/exp1_non_entry_centers/)使用三区各两个取送点的中心格任务。在 Basic 走出 Mixed 的 78 个布局上，比较 11 个负载成本比 λ 下的序列成本，并按 Package 与 Batch 的成本差分档。[运行顺序](script/README.md#实验一--入口房间留空的-λ-题库) · [任务表和数据说明](data/exp1_non_entry_centers/lambda_task_dataset/README.md)

## 数据和图片位置

共享环境输入放在 `data/environment/`。四个分析模块分别将结果写入与 `script/` 同名的目录。各文件的用途和重建顺序见[数据目录说明](data/README.md)。

| 数据目录 | 内容 | 结果图 |
|---|---|---|
| [environment/](data/environment/) | 地图、参考任务 JSON 和两份 PDDL。纯环境执行日志在 `example/` | — |
| `data/basic_agent/` | `example/` 单题轨迹；`cognitive_map/` 批量任务、理论图、执行日志和经验图 | `figures/basic_agent/` |
| `data/object_agent/` | `example/` 下按 Package、Batch 保存单题；`cognitive_map/` 保存批量结果 | `figures/object_agent/` |
| `data/location_agent/` | `example/` 保存单题；`cognitive_map/` 保存循环任务批量结果 | `figures/location_agent/` |
| [exp1_non_entry_centers/](data/exp1_non_entry_centers/) | λ 任务生成与筛选、运行题库、[发布题库](data/exp1_non_entry_centers/lambda_task_dataset/README.md)及反转学习结果 | `figures/exp1_non_entry_centers/` |

实验一的发布题库、配送地图示例与分析代码保存在版本库中。

## 验证

```bash
/home/zzh/anaconda3/envs/CogMap/bin/python -m pytest
```

`tests/delivery/`验证配送环境、三个 Agent 的执行与认知图、轨迹可视化，以及从空目录重建 λ 题库的结果。
`docs/note/`保留研究定义与参考材料。

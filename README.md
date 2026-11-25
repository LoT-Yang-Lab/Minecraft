# 配送任务与 Agent 认知地图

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

入口可以直接运行：地图读取 `data/maps/rooms_pddl_001/grid_layout.json`，
默认任务使用脚本内置的不对称布局，玩家位于 40，物品 a／b／c 位于 87／63／45，
目的地 goala／goalb／goalc 位于 62／20／17，进度均为 0。
使用 `--problem PATH` 指定其他任务；原目录中的 `problem.json` 保留为参考单例，下面的 Python 代码演示显式读取它。
任务与日志输出到 `data/delivery_run/`，其中 `search_graph.json` 保存完整搜索图的原始节点、边成本和路径，
`comparison_trials.json` 保存同题、同种子下 B=1 与 B=10 的真实逐步执行日志。
搜索图自动布局需要本机 Graphviz `dot` 可执行程序位于 PATH 中，无需增加 Python 包。

```python
import json
from pathlib import Path
from cognitivemap.environment import DeliveryEnv, Problem, RoomMap
from cognitivemap.agents import BasicAgent

folder = Path("data/maps/rooms_pddl_001")
room_map = RoomMap(json.loads((folder / "grid_layout.json").read_text()))
problem = Problem.from_file(folder / "problem.json")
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
搜索图标题包含任务名称，轨迹来自同一个 Problem、同一次 CLI 主运行，默认 B=1 为49步。
`search_graph.json` 的 `paths` 保存 `optimal`、`beam_1`、`beam_10` 和主 CLI 运行 `agent` 的节点、动作与期望成本；
实际运行另有真实成本，`same_path` 表示主运行是否与最优路径相同。
默认 seed=0 的唯一最优与 B=10 实际顺序均为 `C(a) → C(b) → C(c) → D(a) → D(b) → D(c)`，
33步、成本3.3、收益2.7；B=1 实际顺序为 `C(b) → C(c) → D(b) → D(c) → C(a) → D(a)`，
49步、成本4.9、收益1.1，相比最优多16步、成本高48.5%。这三条开局计划在本例与闭环执行一致，一般任务需分别核对。
最优性以 SR 宏边累计期望成本为准；边成本包含末尾交互、不包含奖励。默认束宽1，仍支持 `--beam-width all`。
搜索采用标准按层束搜索：当前层候选全部展开后，才从下一层候选中按累计成本保留 B 条；不混合不同深度剪枝。
目标路径单独保留、不再扩展；`all` 在当前有限图上逐层不剪枝，最终选择全局最低成本的目标路径。
任务轨迹图中虚线表示配对门的一步传送，取送编号对应实际交互顺序。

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
两种程序的日志、比较数据和原始带权图分别保存在`data/object_delivery_run/package/`和`batch/`；
图片分别保存在`figures/object_agent/package/`和`batch/`，每个目录三张PNG。完整参数和接口见[模块说明](src/cognitivemap/README.md#objectagent)。
默认seed=0时，Package的B=1实际56步、成本5.6，B=10与策略内最优均52步、成本5.2；
Batch的B=1实际43步、成本4.3，B=10与策略内最优均33步、成本3.3。
该单例的步数恰好未随Package搜索粒度调整而变化，不表示两种规则等价；示例图与批量结果仍需按单次交互规则重新生成。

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
数据保存在`data/location_delivery_run/`，包括单任务交互与区域调用图`region_cognitive_map.json`。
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
| [basic_agent](script/basic_agent/README.md) | 1,000题×3次 | 27节点、54边 | `data/basic_cognitive_map/` |
| [object_agent](script/object_agent/README.md) | 1,000题×3次 | Package显示压缩8/12、运行投影20/24；Batch15/24；单次交互视图均有27/54基础背景（节点/边） | `data/object_cognitive_map/` |
| [location_agent](script/location_agent/README.md) | 100题×10次 | 交互27节点/48边；区域调用17节点/27边 | `data/location_cognitive_map/cyclic/` |

Basic在外围格子随机放置六个不同对象，固定玩家在L0中心，允许同房间。
Basic搜索图以`(进度, 玩家位置)`为节点，每条边直接保存SR期望执行成本；
默认完整初态任务的具体图为55节点、102边，上表27节点、54边是忽略位置后的共同进度投影。
Object使用相同采样规则和任务种子独立生成任务，不依赖Basic的执行记录；固定两个零Q、不学习。
Location独立生成循环区域任务`a:R1→R2、b:R2→R3、c:R3→R1`，
每区随机两个不同格子放物品与目的地；任务与执行种子均为20261119，固定三个零Q、不学习。
上表 Location 数量来自既有分析：区域调用投影的一边跨越完整 WorkInRegion，
与当前单次 C／D 搜索图的时间尺度不同。本轮未重新计算 Location 批量认知图或重绘图片。

以Location完整分析为例：

```bash
python script/location_agent/step3_generate_tasks.py
python script/location_agent/step2_theory.py
python script/location_agent/step4_collect_trials.py
python script/location_agent/step5_reconstruct_map.py
python script/location_agent/step6_plot.py
```

仅从已保存日志重建运行第5步，仅重画图运行第6步；无需重新采集行为。
经验图只读取真实物理日志，不从理论图补边。不同任务的完整状态分别保存、分别比较；
图中进度投影汇总同一批任务，不等同于某一个具体任务的完整状态图。

既有 Location 默认1,000局全部完成，共同投影恢复27节点/48边和17节点/27边，缺失、额外及非法元素均为0；
这是本次共用搜索改动前的分析记录，不代表新实现已完成批量重算。
其逐题策略可达完整状态边覆盖率另为64.46%和62.18%。
现存Basic 3,000局全部完成，18,000次宏动作的SR成本选择审计全部通过；
进度投影恢复27/27节点、54/54边。逐题完整位置图观察到8,585/55,000个节点、7,829/102,000条边；
每题3次执行只观察到完整规划图的部分分支。
Object已按统一单次交互搜索在原1,000个任务上重跑3,000局，全部完成，共120,537个物理步；
18,000次取送决策的程序约束与策略支持审计全部通过，非法边为0。
当前运行图统一为单次交互边；Package标准位置图25节点／27边、进度投影20节点／24边，合法完整顺序6种；
Batch标准位置图25节点／36边、进度投影15节点／24边，合法完整顺序36种。两者每条完整计划均含6条搜索边。

Basic 第6步只读取 `data/basic_cognitive_map/summary.json`，绘制进度投影的 Theory／Observed／Diff 三列。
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
Location额外覆盖诊断归入`script/bak/`。

当前保留的图片如下；Basic 共三张，Object 每种程序各三张，Location 两张：

| 目录 | 任务与真实轨迹 | 搜索图 | 认知地图 |
|---|---|---|---|
| `figures/basic_agent/` | `task_trajectory.png` | `example_search_graph.png` | `cognitive_map.png` |
| `figures/object_agent/package/` | `task_trajectory.png` | `example_search_graph.png` | `cognitive_map.png` |
| `figures/object_agent/batch/` | `task_trajectory.png` | `example_search_graph.png` | `cognitive_map.png` |
| `figures/location_agent/` | `task_trajectory.png` | — | `cognitive_map.png` |

图片采用简洁的科学期刊版式：300 dpi、统一无衬线字体、细线与白底，只保留简短英文面板标签、必要计数和图例。
任务图中蓝色为取件点、橙色为送达点，深灰箭头为真实轨迹；数学定义与详细读图说明保留在文档中。

## 历史任务分析方法存档

[分析9 Notebook](notebooks/9_fixed_center_task_advantages.ipynb)和[分析10 Notebook](notebooks/10_room_topology_task_advantages.ipynb)仅保留原代码与分析思路，输出已清空。旧连续格子地图、任务分析实现、测试、数据和图片已移除，**两份Notebook不能直接运行，需先迁移到当前地图与环境**。

- 分析9：按真实格子距离比较Package、Batch、Mixed三类事件顺序的最短移动步数，保留唯一最优类别，以其相对次优类别的优势筛选任务，再用距离特征、PCA、MDS及覆盖半径选择代表任务。
- 分析10：用房间拓扑距离比较相同三类事件顺序，忽略走廊长度，分析类别与优势的离散频数和密度。

两份分析都要求每个物品先取后送，并剔除跨类别并列最优的任务；格子步与拓扑步单位不同。以上是历史方法说明，不代表当前配送地图的分析结果。

## 数据和图片位置

`data/`只放数据，`figures/`放静态图片。

| 内容 | 数据目录 | 图片目录 |
|---|---|---|
| 配送地图与PDDL参考 | `data/maps/rooms_pddl_001/` | — |
| Basic演示和认知地图 | `data/delivery_run/`、`data/basic_cognitive_map/` | `figures/basic_agent/` |
| Object演示和认知地图 | `data/object_delivery_run/`、`data/object_cognitive_map/` | `figures/object_agent/` |
| Location演示和专用循环任务认知地图 | `data/location_delivery_run/`、`data/location_cognitive_map/cyclic/` | `figures/location_agent/` |

生成结果不纳入Git；当前配送地图示例与分析代码保留在版本管理中。

## 验证

```bash
/home/zzh/anaconda3/envs/CogMap/bin/python -m pytest
```

`tests/delivery/`验证配送环境、表征、BaseAgent、三个具体Agent及认知地图。
此前 Representation 重构曾以同任务、参数和随机种子对照 108 局、3,564 个物理步，包含学习与后续任务，执行与更新结果与当时基线一致。
本次将基础动作执行与 Basic 取送程序分层后，190 项测试通过；同样的 108 局、3,564 个物理步与整理前逐项一致，包含轨迹、决策、程序／区域承诺、回报及 Q 更新。
`docs/note/`保留研究定义与参考材料。

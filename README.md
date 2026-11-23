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

入口可以直接运行，默认输入为 `data/maps/rooms_pddl_001/grid_layout.json` 与 `problem.json`，输出到 `data/delivery_run/`。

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
Domain 给出基础 Pickup／Deliver 候选；BasicAgent 把候选组织成 CollectItem／DeliverItem 目标，负责 B=1 比较和程序展开。
BaseAgent 只执行子类提供的基础绑定动作，不定义取送程序，也不自动将 Navigate 与交互组合。
Object／Location 覆盖顶层选择，分别使用 Package／Batch 和 WorkInRegion 程序；继承内部子程序不增加其顶层可选项。
Representation 不保存执行日志、随机流或 Q；程序 Q 更新仍由 Object／Location 实现。

Domain 用 `At`、`Matched`、`In` 和三个进度谓词显式描述符号状态。`facts(state)` 从观察生成不可变事实集合；
`schemas` 保存三个规则模板，`ground()` 绑定为具体动作，`is_applicable()` 检查前提，`result()` 计算理论后继。
符号状态由当前观察派生，真实盘面始终由环境执行物理动作推进。详见[表征与谓词说明](src/cognitivemap/README.md#显式谓词规则模板与绑定动作)。

默认地图十个3×3房间、十五对一步门传送；每步成本0.1、成功交互得1分。Basic在每次交互后比较下一段“导航＋交互”的期望成本，采用默认B=1局部选择，并用单目标SR逐步导航。Basic没有Q或学习更新。入口输出实际程序、事件、动作、步数与收益，并保存环境轨迹和`agent_trace.json`决策记录。完整中文说明见[模块文档](src/cognitivemap/README.md)。

初始任务与真实轨迹图单独保存到`figures/basic_agent/task_trajectory.png`，`data/`只保存数据。图中虚线表示配对门的一步传送，取送编号对应实际交互顺序。

### Object-oriented Agent

`ObjectAgent`开局按两个共享Q的softmax选择Package或Batch，保持到整局结束；Package逐件取送，Batch先全部取件再全部配送。
内部使用相同的单目标SR和B=1期望成本选择。成功结束后可用`finish_trial(learn=True)`对所选程序做一次真实整局回报更新；重置保留Q。

```bash
/home/zzh/anaconda3/envs/CogMap/bin/python script/object_agent/step1_example.py
/home/zzh/anaconda3/envs/CogMap/bin/python script/object_agent/step1_example.py --seed 2
/home/zzh/anaconda3/envs/CogMap/bin/python script/object_agent/step1_example.py --learn
```

固定参数演示默认Q从0开始且不学习，seed=0选择Batch，36步、收益2.4；seed=2选择Package，24步、收益3.6。
`--learn`仅在终局更新一次。日志保存在`data/object_delivery_run/`，任务轨迹图保存在`figures/object_agent/task_trajectory.png`；完整参数和接口见[模块说明](src/cognitivemap/README.md#objectagent)。

### Location-oriented Agent

`LocationAgent`按三个共享Q的softmax选择当前有工作的区域，区域内逐房间完成取送，再选择其他区域。
导航在进入所选区域前使用全图SR，进入后使用该区域SR；房间清空后继续处理本区域，区域清空才返回顶层。
Q整局冻结，成功终局将每个区域本局所有调用的真实反馈相加，各更新一次。

```bash
/home/zzh/anaconda3/envs/CogMap/bin/python script/location_agent/step1_example.py
/home/zzh/anaconda3/envs/CogMap/bin/python script/location_agent/step1_example.py --learn
```

默认复用同一示例任务，三个Q从0开始且不学习。数据保存在`data/location_delivery_run/`，
任务轨迹图保存在`figures/location_agent/task_trajectory.png`；完整定义见[模块说明](src/cognitivemap/README.md#locationagent)。

## 三个Agent的认知地图分析

脚本按Agent集中保存，完整索引与阶段输入输出见[`script/README.md`](script/README.md)。
每个目录包含同样的六个编号脚本：固定参数示例、理论图、任务生成、真实执行、经验图重建与比较、画图。
单例入口是`step1_example.py`。批量首次运行按 **3 → 2 → 4 → 5 → 6** 执行，
因为完整理论图包含具体位置，必须先有生成的任务。各阶段独立，不会隐式重新执行Agent。

| Agent目录 | 默认任务与执行次数 | 共同进度投影理论结构 | 数据目录 |
|---|---|---|---|
| [basic_agent](script/basic_agent/README.md) | 1,000题×3次 | 27节点、54边 | `data/basic_cognitive_map/` |
| [object_agent](script/object_agent/README.md) | 1,000题×3次 | 交互27节点/48边；压缩15节点/24边 | `data/object_cognitive_map/` |
| [location_agent](script/location_agent/README.md) | 100题×10次 | 交互27节点/48边；区域调用17节点/27边 | `data/location_cognitive_map/cyclic/` |

Basic在外围格子随机放置六个不同对象，固定玩家在L0中心，允许同房间。
Object使用相同采样规则和任务种子独立生成任务，不依赖Basic的执行记录；固定两个零Q、不学习。
Location独立生成循环区域任务`a:R1→R2、b:R2→R3、c:R3→R1`，
每区随机两个不同格子放物品与目的地；任务与执行种子均为20261119，固定三个零Q、不学习。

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

已有Location默认1,000局全部完成，共同投影恢复27节点/48边和17节点/27边，缺失、额外及非法元素均为0。
其逐题策略可达完整状态边覆盖率另为64.46%和62.18%。
现存Basic 3,000局全部完成，进度投影恢复27/27节点、54/54边，策略可达完整状态边覆盖率87.19%。

各目录第6步绘制汇总认知图与首题首局的真实轨迹；第1步可独立显示固定地图示例。
Location额外覆盖诊断归入`script/bak/`。

三个Agent的结果图片统一为以下六个PNG，各目录仅保留两张：

| 目录 | 任务与真实轨迹 | 认知地图 |
|---|---|---|
| `figures/basic_agent/` | `task_trajectory.png` | `cognitive_map.png` |
| `figures/object_agent/` | `task_trajectory.png` | `cognitive_map.png` |
| `figures/location_agent/` | `task_trajectory.png` | `cognitive_map.png` |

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

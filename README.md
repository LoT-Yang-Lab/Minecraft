# 配送任务、认知地图与任务类型分析

只执行环境、不使用Agent的入门示例：

```bash
python script/run_task.py
```

脚本手写取送顺序和方向键，直接执行六种物理动作，逐步显示状态、奖励和任务完成情况。

## 独立的配送任务、环境与Agent

实现位于 [`cognitivemap.delivery`](src/cognitivemap/delivery/README.md)，按环境与Agent表征分工组织：

| 目录 | 职责 |
|---|---|
| [environment](src/cognitivemap/delivery/environment/) | `RoomMap` 地图与移动、`Problem` 任务、`DeliveryEnv` 物理执行及轨迹绘图 |
| [agents/base](src/cognitivemap/delivery/agents/base/) | `BaseAgent` 共同执行器；`ActionSchema`、`Domain`、`SpatialMDP` 内部表征 |
| [agents/basic](src/cognitivemap/delivery/agents/basic/) | `BasicAgent`：每次交互后选择取送工作 |
| [agents/object](src/cognitivemap/delivery/agents/object/) | `ObjectAgent`：Package／Batch 程序 |
| [agents/location](src/cognitivemap/delivery/agents/location/) | `LocationAgent`：区域／房间程序 |

```bash
/home/zzh/anaconda3/envs/CogMap/bin/python script/basic_agent/step1_example.py
```

入口可以直接运行，默认输入为 `data/maps/rooms_pddl_001/grid_layout.json` 与 `problem.json`，输出到 `data/delivery_run/`。

```python
import json
from pathlib import Path
from cognitivemap.delivery.environment import DeliveryEnv, Problem, RoomMap
from cognitivemap.delivery.agents import BasicAgent

folder = Path("data/maps/rooms_pddl_001")
room_map = RoomMap(json.loads((folder / "grid_layout.json").read_text()))
problem = Problem.from_file(folder / "problem.json")
env = DeliveryEnv(room_map)
state = env.reset(problem)
# state包含player_pos、item_positions、target_positions、progress。
agent = BasicAgent(room_map, gamma=0.9, arrival_reward=1.0, seed=0)
agent.reset(problem)
while not env.terminated:
    state, reward, terminated, info = env.step(agent.act(state))
    agent.observe(info["record"])
agent.finish_trial(learn=False)
```

Problem不持有地图；地图归属只保存在RoomMap，配对保存在Problem。环境state明确包含当前玩家、物品、目标点位置和进度；取件后物品的地图位置设为`None`，由进度1表示在背包中。PDDL组合类与运行时事实集合已移除，两份`.pddl`文件保留为形式化参考。

默认地图十个3×3房间、十五对一步门传送；每步成本0.1、成功交互得1分。Basic在每次交互后比较下一段“导航＋交互”的期望成本，采用默认B=1局部选择，并用单目标SR逐步导航。Basic没有Q或学习更新。入口输出实际程序、事件、动作、步数与收益，并保存环境轨迹和`agent_trace.json`决策记录。完整中文说明见[模块文档](src/cognitivemap/delivery/README.md)。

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
`--learn`仅在终局更新一次。日志保存在`data/object_delivery_run/`，任务轨迹图保存在`figures/object_agent/task_trajectory.png`；完整参数和接口见[模块说明](src/cognitivemap/delivery/README.md#objectagent)。

### Location-oriented Agent

`LocationAgent`按三个共享Q的softmax选择当前有工作的区域，区域内逐房间完成取送，再选择其他区域。
导航在进入所选区域前使用全图SR，进入后使用该区域SR；房间清空后继续处理本区域，区域清空才返回顶层。
Q整局冻结，成功终局将每个区域本局所有调用的真实反馈相加，各更新一次。

```bash
/home/zzh/anaconda3/envs/CogMap/bin/python script/location_agent/step1_example.py
/home/zzh/anaconda3/envs/CogMap/bin/python script/location_agent/step1_example.py --learn
```

默认复用同一示例任务，三个Q从0开始且不学习。数据保存在`data/location_delivery_run/`，
任务轨迹图保存在`figures/location_agent/task_trajectory.png`；完整定义见[模块说明](src/cognitivemap/delivery/README.md#locationagent)。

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
历史任务筛选、特征和MDS脚本集中到`script/task_analysis/`，Location额外覆盖诊断归入`script/bak/`。

三个Agent的结果图片统一为以下六个PNG，各目录仅保留两张：

| 目录 | 任务与真实轨迹 | 认知地图 |
|---|---|---|
| `figures/basic_agent/` | `task_trajectory.png` | `cognitive_map.png` |
| `figures/object_agent/` | `task_trajectory.png` | `cognitive_map.png` |
| `figures/location_agent/` | `task_trajectory.png` | `cognitive_map.png` |

图片采用简洁的科学期刊版式：300 dpi、统一无衬线字体、细线与白底，只保留简短英文面板标签、必要计数和图例。
任务图中蓝色为取件点、橙色为送达点，深灰箭头为真实轨迹；数学定义与详细读图说明保留在文档中。

## 保留的任务类型分析

当前保留两条独立工作线：上面的PDDL参考、配送环境和三个Agent的认知地图；下面的分析9、10用于任务分类与代表任务选择。两条工作线使用不同地图，数据不混用。旧Agent训练实验及分析1–8已经移除。

### 分析9：真实格子距离、任务优势与代表任务

打开[分析9 Notebook](notebooks/9_fixed_center_task_advantages.ipynb)，可从头完成以下流程：

1. 使用十房间连续格子地图，player固定在中央L10的中心格。外围九房间每房最多一个目标，枚举1,680个占位布局及每个布局的6种配对，共10,080个具体房间布局。
2. 每个具体布局无放回采样600个格子任务，seed=0，共6,048,000个候选；分别计算三类事件顺序的最短移动步数。
3. 剔除跨类别并列最优的任务，保留唯一最优类别及相对次优类别的优势，展示数量、标签例子与概率密度。
4. 对优势恰为18步的全部任务分析21维距离特征/PCA与486维地图特征/MDS，显示二维和可交互旋转的三维分布。
5. 在原始地图任务距离上按r=1、2、3、4选出覆盖中心与代表任务，在二维/三维显示成员范围；三维滑条可切换r，不单独保存HTML。

**三种事件结构互斥**，且每个Ai必须先于其Bi：

| 类别 | 顺序规则 | 合法顺序数 |
|---|---|---:|
| Package | 三个连续的匹配Ai→Bi对，包裹间任意排列 | 6 |
| Batch | 三个A全部完成后再完成三个B，阶段内任意排列 | 36 |
| Mixed | 其余合法交错顺序 | 48 |

设三类最短移动步数为J_P、J_B、J_M。只有某一类严格最小时才归类；类内允许多条顺序并列。优势为：

\[
\Delta=\text{次优类别最短步数}-\text{最优类别最短步数}>0.
\]

分类比较几何移动步数，不加入SR、认知成本或终局奖励。每条顺序都有六次交互，因此是否统一加六次交互不改变类别或优势。

本次保留结果：Package **478,168**题、Batch **1,421,212**题、Mixed **3,728,933**题，跨类别并列剔除419,687题。优势18步子集分别为20,034、32,904、54,323题，共107,261题。

地图MDS使用最优整对换号后的六目标平均移动距离；每类2,048个地标，其余任务外推。PCA与MDS分别拟合各类任务，三类坐标系独立。r表示原任务距离的覆盖半径，投影凸包只显示成员范围，不是低维空间中的半径球；中心数量也不表示自然类别数。

独立生成入口（均有默认参数）：

```bash
python script/task_analysis/build_fixed_center_tasks.py
python script/task_analysis/analyze_fixed_center_features.py
python script/task_analysis/analyze_fixed_center_mds.py
python script/task_analysis/select_fixed_center_radius.py
```

### 分析10：房间拓扑距离的任务优势

[分析10 Notebook](notebooks/10_room_topology_task_advantages.ipynb)沿用分析9的10,080个具体房间布局，但不采样格子位置。保留10个房间与4个岔路节点，19条无向连接各记1步，忽略走廊长度。player固定L10，三类顺序及并列处理与分析9一致。

结果为Package **514**个、Batch **2,298**个、Mixed **5,530**个，跨类并列1,738个。优势3拓扑步时，三类分别有6、170、836个布局。Notebook展示拓扑、距离矩阵、分类例子、精确频数与概率密度。

```bash
python script/task_analysis/analyze_room_topology_advantages.py
```

分析9的格子步和分析10的拓扑步是不同单位。两份分析均保留原始离散频数；密度图仅做平滑展示，每类曲线面积为1。

## 数据和图片位置

`data/`只放数据，`figures/`放静态图片；三维交互图直接嵌入Notebook。

| 内容 | 数据目录 | 图片目录 |
|---|---|---|
| 新配送地图与PDDL参考 | `data/maps/rooms_pddl_001/` | — |
| Basic演示和认知地图 | `data/delivery_run/`、`data/basic_cognitive_map/` | `figures/basic_agent/` |
| Object演示和认知地图 | `data/object_delivery_run/`、`data/object_cognitive_map/` | `figures/object_agent/` |
| Location演示和专用循环任务认知地图 | `data/location_delivery_run/`、`data/location_cognitive_map/cyclic/` | `figures/location_agent/` |
| 分析9地图与任务池 | `data/maps/rooms_center_001/`（仅地图）、`data/maps/rooms_fixed_center_candidates_001/` | `figures/fixed_center_task_candidates/` |
| 分析9特征、MDS和代表任务 | `data/fixed_center_features_delta18/`、`data/fixed_center_mds_delta18/`、`data/fixed_center_radius_delta18/` | 同上目录下的`delta18_*`子目录 |
| 分析10拓扑与类别结果 | `data/room_topology_task_advantages/` | `figures/room_topology_task_advantages/` |

生成结果不纳入Git；两套地图示例和分析代码保留在版本管理中。任务池生成会核对参数和源码摘要，参数或算法改变时需要显式重新生成。

## 验证

```bash
/home/zzh/anaconda3/envs/CogMap/bin/python -m pytest
```

`tests/delivery/`验证新环境、三个Agent及认知地图；`tests/task/`验证分析9、10的任务成本、特征、投影、覆盖范围和绘图。`docs/note/`保留研究定义与参考材料。

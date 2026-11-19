# 配送任务、认知地图与任务类型分析

## 独立的配送任务、环境与Agent

实现位于 [`cognitivemap.delivery`](src/cognitivemap/delivery/README.md)，直接按四部分组织：

| 部分 | 职责 |
|---|---|
| RoomMap | 地图、格子归属、门传送与移动 |
| Problem | 本局初态与逻辑目标 |
| Domain | 配对及导航、收集、交付规则 |
| DeliveryEnv | 当前完整盘面、逐步奖励与执行记录 |

```bash
/home/zzh/anaconda3/envs/CogMap/bin/python script/run_delivery.py
```

入口可以直接运行，默认输入为 `data/maps/rooms_pddl_001/grid_layout.json` 与 `problem.json`，输出到 `data/delivery_run/`。

```python
import json
from pathlib import Path
from cognitivemap.delivery import BasicAgent, DeliveryEnv, Domain, Problem, RoomMap

folder = Path("data/maps/rooms_pddl_001")
room_map = RoomMap(json.loads((folder / "grid_layout.json").read_text()))
problem = Problem.from_file(folder / "problem.json")
env = DeliveryEnv(room_map, Domain(), problem)
state = env.reset()
# state包含player_pos、item_positions、target_positions、progress。
agent = BasicAgent(room_map, gamma=0.9, arrival_reward=1.0, seed=0)
while not env.terminated:
    state, reward, terminated, info = env.step(agent.act(env))
```

Problem不持有地图；地图归属只保存在RoomMap，配对保存在Domain。环境state明确包含当前玩家、物品、目标点位置和进度；取件后物品的地图位置设为`None`，由进度1表示在背包中。PDDL组合类与运行时事实集合已移除，两份`.pddl`文件保留为形式化参考。

默认地图十个3×3房间、十五对一步门传送；每步成本0.1、成功交互得1分。Basic在每次交互后比较下一段“导航＋交互”的期望成本，采用默认B=1局部选择，并用单目标SR逐步导航。Basic没有Q或学习更新。入口输出实际程序、事件、动作、步数与收益，并保存环境轨迹和`agent_trace.json`决策记录。完整中文说明见[模块文档](src/cognitivemap/delivery/README.md)。

初始任务与真实轨迹图单独保存到`figures/basic_agent/task_trajectory.png`，`data/`只保存数据。图中虚线表示配对门的一步传送，取送编号对应实际交互顺序。

### Object-oriented Agent

`ObjectAgent`开局按两个共享Q的softmax选择Package或Batch，保持到整局结束；Package逐件取送，Batch先全部取件再全部配送。
内部使用相同的单目标SR和B=1期望成本选择。成功结束后可用`finish_trial(env, learn=True)`对所选程序做一次真实整局回报更新；重置保留Q。

```bash
/home/zzh/anaconda3/envs/CogMap/bin/python script/run_object_delivery.py
/home/zzh/anaconda3/envs/CogMap/bin/python script/run_object_delivery.py --seed 2
/home/zzh/anaconda3/envs/CogMap/bin/python script/run_object_delivery.py --learn
```

固定参数演示默认Q从0开始且不学习，seed=0选择Batch，36步、收益2.4；seed=2选择Package，24步、收益3.6。
`--learn`仅在终局更新一次。日志保存在`data/object_delivery_run/`，任务轨迹图保存在`figures/object_agent/task_trajectory.png`；完整参数和接口见[模块说明](src/cognitivemap/delivery/README.md#7-object-oriented-agent)。

## Basic认知地图分析

独立分析入口与中文方法说明位于[`script/analyze_basic_cognitive_map/`](script/analyze_basic_cognitive_map/README.md)。直接运行：

```bash
/home/zzh/anaconda3/envs/CogMap/bin/python script/analyze_basic_cognitive_map/run_analysis.py
```

流程为理论完整图展开、随机任务真实执行、从保存的日志重建经验图，再分别比较完整状态与进度投影。
默认1,000个不同任务、每任务3个执行种子；固定玩家在L0中心，六个物品/目的地选择外围不同格子，允许房间重复。
理论进度图有27个节点、54条边和90种合法完整事件顺序。数据保存在`data/basic_cognitive_map/`，
认知地图保存为`figures/basic_agent/cognitive_map.png`，按1行3列显示理论、数据与差异。
`--rebuild-only`只读已有任务和日志，重新生成经验图和对照结果，不重跑Agent。

本次3,000局全部成功，进度投影覆盖27/27节点、54/54边，非法转移为0；按具体任务计的策略可达完整状态边覆盖率为87.19%。
经验图只统计实际执行；不同任务的完整状态分开保存。

## Object认知地图分析

独立入口与中文说明位于[`script/analyze_object_cognitive_map/`](script/analyze_object_cognitive_map/README.md)。直接运行：

```bash
/home/zzh/anaconda3/envs/CogMap/bin/python script/analyze_object_cognitive_map/run_analysis.py
```

复用Basic分析的1,000个任务与地图，以默认固定Q重新执行ObjectAgent三次，共3,000局。
Package、Batch分别展开受约束理论图；经验图仅从新采集的真实取送序列重建，然后比较合法性、策略一致性与覆盖率。
数据独立保存在`data/object_cognitive_map/`；`--rebuild-only`可从已有日志重新计算和绘图，不重跑Agent。
认知地图保存为`figures/object_agent/cognitive_map.png`，按2行3列显示：上行为保留全部取送交互的合并进度图，
理论图有27节点、48条按程序区分的边；下行为文档压缩图，理论图有15节点、24边；三列均为理论、数据与差异。
压缩只用于显示，逐任务的完整状态计算图、执行日志与比较数据继续保留。

两个Agent的结果图片统一为以下四个PNG，各目录仅保留两张：

| 目录 | 任务与真实轨迹 | 认知地图 |
|---|---|---|
| `figures/basic_agent/` | `task_trajectory.png` | `cognitive_map.png` |
| `figures/object_agent/` | `task_trajectory.png` | `cognitive_map.png` |

四图采用简洁的科学期刊版式：300 dpi、统一无衬线字体、细线与白底，只保留简短英文面板标签、必要计数和图例。
任务图中蓝色为取件点、橙色为送达点，深灰箭头为真实轨迹；数学定义与详细读图说明保留在文档中。

## 保留的任务类型分析

当前保留两条独立工作线：上面的PDDL参考、配送环境和Basic/Object认知地图；下面的分析9、10用于任务分类与代表任务选择。两条工作线使用不同地图，数据不混用。旧Agent训练实验及分析1–8已经移除。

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
python script/build_fixed_center_tasks.py
python script/analyze_fixed_center_features.py
python script/analyze_fixed_center_mds.py
python script/select_fixed_center_radius.py
```

### 分析10：房间拓扑距离的任务优势

[分析10 Notebook](notebooks/10_room_topology_task_advantages.ipynb)沿用分析9的10,080个具体房间布局，但不采样格子位置。保留10个房间与4个岔路节点，19条无向连接各记1步，忽略走廊长度。player固定L10，三类顺序及并列处理与分析9一致。

结果为Package **514**个、Batch **2,298**个、Mixed **5,530**个，跨类并列1,738个。优势3拓扑步时，三类分别有6、170、836个布局。Notebook展示拓扑、距离矩阵、分类例子、精确频数与概率密度。

```bash
python script/analyze_room_topology_advantages.py
```

分析9的格子步和分析10的拓扑步是不同单位。两份分析均保留原始离散频数；密度图仅做平滑展示，每类曲线面积为1。

## 数据和图片位置

`data/`只放数据，`figures/`放静态图片；三维交互图直接嵌入Notebook。

| 内容 | 数据目录 | 图片目录 |
|---|---|---|
| 新配送地图与PDDL参考 | `data/maps/rooms_pddl_001/` | — |
| Basic/Object演示和认知地图 | `data/delivery_run/`、`data/object_delivery_run/`、`data/basic_cognitive_map/`、`data/object_cognitive_map/` | `figures/basic_agent/`、`figures/object_agent/` |
| 分析9地图与任务池 | `data/maps/rooms_center_001/`（仅地图）、`data/maps/rooms_fixed_center_candidates_001/` | `figures/fixed_center_task_candidates/` |
| 分析9特征、MDS和代表任务 | `data/fixed_center_features_delta18/`、`data/fixed_center_mds_delta18/`、`data/fixed_center_radius_delta18/` | 同上目录下的`delta18_*`子目录 |
| 分析10拓扑与类别结果 | `data/room_topology_task_advantages/` | `figures/room_topology_task_advantages/` |

生成结果不纳入Git；两套地图示例和分析代码保留在版本管理中。任务池生成会核对参数和源码摘要，参数或算法改变时需要显式重新生成。

## 验证

```bash
/home/zzh/anaconda3/envs/CogMap/bin/python -m pytest
```

`tests/delivery/`验证新环境、Basic/Object及认知地图；`tests/task/`验证分析9、10的任务成本、特征、投影、覆盖范围和绘图。`docs/note/`保留研究定义与参考材料。

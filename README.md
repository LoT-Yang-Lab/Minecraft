# 任务结构分类与在线Agent学习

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

## 已有 Agent 与实验

当前 Agent 支持 **Direct-Q full、Linear full 与共同 Unigram 基线**。线性模型使用三个房间距离加 bias，共12个参数；直接Q使用三个跨布局共享值。下层统一用完整可执行前沿的多目标SR，动作采用有限逆温度softmax，实际交互后推进程序。接口和数学公式见[Agent说明](docs/agent_comparison.md)。

新版回报为每基本动作−0.1（包括交互），不另加认知成本或终局奖金。分析6已迁移新接口，先做小规模验收，旧训练曲线不代表新模型。分析1—4通过 `cognitivemap.legacy_agent` 显式使用历史模型。

## 当前规范实验

[分析7：Normative Agent完整实验](notebooks/7_normative_agent_experiment.ipynb)从九房间地图和任务生成开始，完成几何优势筛选、独立运动校准、30P→30B→30M连续学习与图表。主比较为Abstract（共享三个Q）与Grounded（固定Unigram），Linear距离＋bias作为扩展对照。

主结果统计训练期间真实事件序列的阶段内窗口比例，并与Grounded配对比较；固定留出评估仅作补充。每局回报为 `R=-0.1T`，包括六次交互，跨阶段保留价值；20次独立重复。保存完整外部轨迹与内部学习日志，图表内嵌Notebook。

- 九房间任务与几何成本：`data/maps/rooms_normative_001/`。
- 校准、训练、模型及轨迹：`data/normative_agent_experiment/`。
- 图片：`figures/normative_agent_experiment/`。

## 分析8：每房最多两个目标

[分析8：双目标房间与程序学习](notebooks/8_two_item_agent_experiment.ipynb)枚举18,648个占位布局及73,584个去重配对布局，允许AA、AB或BB同房，具体任务中同房目标占据不同格子。地图与Agent沿用分析7。

`d_PP`、`d_DD`的近／远分别为≤4/3、≥7/3；`d_PD`分别为≤2/3、≥7/3，中间值排除八类条件。Package来源再要求`d_PD≤1/3`，Batch和Mixed分别从近近远与远远远条件采样。以实际格子路线优势≥2步筛选三类各1,200题，按占位布局隔离校准／训练／测试。

Notebook从完整特征分布和阈值开始，执行独立SR校准，比较六种任务结构：30P→30B、30P→60B、30P→30B→30M、30P→30B→90M、30P→60B→90M、30M→30P→30B。每结构20次独立重复，从零参数重新开始；结构内部跨阶段保留参数，同repeat各结构共用每类任务顺序及随机数初值。

Abstract和Linear各一张主结果图，每张以六个子图展示不同任务结构；每个子图包含Package、Batch、Mixed三条实际序列比例及95% t区间。每次更新后均评估同一个固定测试集：三来源各60题，每题3次程序抽样，分母540。按当前模型抽选程序后，以真实执行序列分类计数；冻结SR的条件轨迹采用共同随机数复用，不做时间平滑、不反馈学习。Grounded保持固定Unigram，继续保存基线数值。

- 新任务：`data/maps/rooms_normative_max2_001/`。
- 多结构校准、训练、模型及轨迹：`data/normative_agent_max2_schedules/`。
- 多结构图片：`figures/normative_agent_max2_schedules/`。

默认仅显示5张核心图：八条件覆盖率、筛后路线优势、两模型各一张多结构固定测试行为图、固定程序执行成本。全部结构的逐trial结果、阶段末比例及逐repeat数据另存CSV。不同长度结构的终点差异同时包含训练次数和任务组成差异；相同前缀之后的轨迹用于检查延长阶段的影响。几何路线优势和固定SR执行优势分别报告，同房配对也可能让Grounded自然产生Package行为。上一版单结构结果保留于`data/normative_agent_max2_experiment/`供审计。

六种结构已完整执行，共39,600局真实训练。延长Batch阶段后，两模型终点Batch比例的均值均上升；延长Mixed阶段的效果不一致。Mixed先训练的结构终点Mixed比例高于Mixed最后训练的结构，说明训练顺序值得进一步检验。Notebook给出逐repeat配对差与95%区间；这些探索性对照不能证明单一原因。

分析8第八节补充单一来源持续训练：Package、Batch、Mixed分别训练Abstract与Linear，每组20次独立重复、1,000个trial。每类480道原训练题按轮打乱后重复呈现，Agent参数与固定测试集沿用多结构实验。每个模型一张图，三行对应三种来源，两列分别为精确程序概率与实际序列比例。以100局滚动均值持续落在最终200局均值±3个百分点内、且至少保留200局后续观察，估计经验稳定时间；固定学习率下不保证严格收敛。数据在`data/normative_agent_single_source_learning/`，图在`figures/normative_agent_single_source_learning/`。

单来源测试已完成120,000局真实训练。Abstract三组在1,000次反馈内均未满足预设的完整稳定判据；Linear三组行为比例分别在约601、386、606局达到窗口稳定，顶层程序概率仅Batch组约750局达标。偏好形成、行为比例趋稳和程序概率趋稳是不同指标，不能互相替代。

## 分析9：固定中央起点的任务优势分布

[分析9：固定中央起点、任务分类与优势分布](notebooks/9_fixed_center_task_advantages.ipynb)重新从任务选择开始：使用保留中央L10的原十房间地图，player固定在L10中心；外围九房间各最多一个目标。枚举全部10,080种AB配对房间布局，每种无放回采样600个房内格子任务，共6,048,000个候选，seed=0。

逐题精确枚举Package／Batch／Mixed三类的6／36／48条合法事件顺序，取各类最短移动成本。跨类别并列第一的任务剔除，类内顺序并列允许；优势为第二名类别最短成本减第一名成本。保留全部正优势任务，不设置近远条件、额外优势门槛或SR执行筛选。主图横轴为优势步数，纵轴为概率密度：三类使用统一1.5步带宽的高斯核平滑，在零处反射，每条曲线下面积为1；图内仅保留必要坐标和类别图例。原始离散频数保存在`distribution.csv`。Notebook同时显示真实地图、固定起点、标签例子和数量统计。

- 三类任务池、地图快照、逐布局审计及分布数值：`data/maps/rooms_fixed_center_candidates_001/`。
- 图片：`figures/fixed_center_task_candidates/`。
- 独立生成入口：`python script/build_fixed_center_tasks.py`，默认每布局600题；参数和来源一致时复用数据。

前四节生成候选池和统计分布，第五节分析优势18步任务的21维特征与PCA，第六节构造地图特征并为全部任务进行MDS投影，第七节比较不同原始距离半径下的中心代表任务和范围；后续再匹配三类优势、数量与布局覆盖。固定中央起点与分析8的九房间随机空房起点不同，两者的成本和标签分别计算。

默认采样已执行：Package 478,168题、Batch 1,421,212题、Mixed 3,728,933题；跨类并列剔除419,687题。三类优势中位数分别为6、8、8步，最大值分别为29、46、30步。原始采样部分显示地图与优势密度，特征部分显示PCA图；14项相关测试通过。

分析9第五节进一步保留优势恰好18步的全部任务，以固定起点和六目标之间的21条真实格子距离构造特征。三类分别标准化、分别拟合PCA，保留每题和原始重复频率；规范编号后完全相同的21维整数向量只在去重计数和展示中合并。Package、Batch、Mixed分别有20,034／32,904／54,323题，对应19,976／32,809／54,130个不同特征向量；保留90%方差分别需要9／10／13维。Notebook追加累计方差曲线、二维投影和可拖动三维图；三维默认每类显示10,000个唯一向量代表点，全部任务仍参与PCA。各类坐标系独立，点数和向量数均不是聚类数。

- 分析入口：`python script/analyze_fixed_center_features.py`；完整特征、主成分坐标和映射保存在`data/fixed_center_features_delta18/`。
- 静态图：`figures/fixed_center_task_candidates/delta18_features/`；三维图仅内嵌Notebook，不另存HTML。

分析9第六节将同一批优势18步的全部107,261题编码为六个物品通道×81个外围房间格子，共486维地图。任务间差异按实际通路上的最小配对移动距离计算，允许整对换号，不使用独热像素的欧氏距离。三类分别选择2,048个布局均衡地标进行经典MDS，再用Gower／Nyström公式为全部任务计算二维和三维坐标。这是地标MDS近似，不是全距离矩阵的SMACOF优化；二维和可旋转三维图均绘制全部任务，不抽样、不合并重合点。Batch低维距离保留较好；三类三维Stress分别约0.287／0.113／0.463，三维距离相关分别约0.814／0.988／0.733。误差是在每类固定50,000对随机任务上估计，不报告PCA解释方差。相关21项测试通过，求解器改用NumPy后新增7项测试再次通过，Notebook完整执行成功。

- 地图与MDS入口：`python script/analyze_fixed_center_mds.py`；数据：`data/fixed_center_mds_delta18/`，包含全部任务地图、坐标、地标拟合参数及评估任务对。
- 静态图：`figures/fixed_center_task_candidates/delta18_mds/mds_2d.png`；全量三维图只内嵌Notebook。

分析9第七节使用原始地图任务距离比较半径r=1／2／3／4。每类全部任务参与最远点半径覆盖，再在各固定组内精确选择满足覆盖半径的medoid真实任务；r是六目标最优配对后平均移动距离，不是任务路线成本。组数表示该半径下本算法的覆盖数量，不是自然类别数或全局最少中心数。二维图沿用全部MDS散点，叠加每个中心和组成员的投影凸包；凸包只表示投影范围，不表示MDS中的半径圆，重叠需结合原距离理解。

四个半径的中心数（Package／Batch／Mixed）分别为：r=1时4,211／8,633／16,309；r=2时413／1,007／2,167；r=3时133／409／946；r=4时55／198／505。全部任务重新核算后均满足覆盖半径；另用独立Python枚举验证31个正式小组的精确中心，6项新增测试通过，Notebook从头执行成功。

- 半径分析入口：`python script/select_fixed_center_radius.py`；完整分组、真实中心和覆盖统计：`data/fixed_center_radius_delta18/`。
- 四张半径图：`figures/fixed_center_task_candidates/delta18_radius/`；Notebook同时独立核对全部任务到中心的距离不超过r。

第七节末尾追加可旋转三维半径图，沿用全部107,261题和同一套原距离分组。滑条切换r=1／2／3／4（默认4），三列同步更新所有中心与组成员投影包络，保留各自旋转视角；中心悬停显示真实任务编号、组大小和原距离实际半径。灰线框为三维投影凸包，不是MDS空间的半径r球面。交互图直接内嵌Notebook，不另存HTML。

三维新增4项测试及原2项二维绘图测试通过；浏览器已验证三列旋转、实际拖动滑条和切换后视角保留，全部107,261个背景点及各半径的全部中心均保留。

## 分析10：房间拓扑的三类任务优势

[分析10：房间拓扑的任务分类与优势分布](notebooks/10_room_topology_task_advantages.ipynb)保留当前地图的10个房间和4个岔路节点，19条无向拓扑连接各记1步，忽略格子坐标与走廊长度。player固定L10，外围九房间各最多一个目标；全部1,680个占位布局各枚举6种AB配对，共10,080个具体布局，每个计算一次。

Package／Batch／Mixed分别使用6／36／48条互斥合法事件顺序，逐类取最短拓扑长度。仅保留唯一最优类别，优势为次优类别最短长度减最优类别长度；类内并列允许，跨类别并列单列保存。结果为Package 514个、Batch 2,298个、Mixed 5,530个，跨类并列1,738个；三类优势中位数均为2步，最大优势分别为3／5／4步。

Notebook展示拓扑图、房间距离矩阵、分类数量、标签例子及概率密度主图。密度沿用分析9的零点反射高斯核，每类独立归一化，统一带宽0.4拓扑步；精确整数频数另行保存。4项测试通过，分别独立核对BFS距离、布局覆盖与并列处理、事件序列成本及密度归一化。拓扑步与分析9的格子步具有不同单位。

- 入口：`python script/analyze_room_topology_advantages.py`，具有可直接运行的默认参数。
- 数据：`data/room_topology_task_advantages/`，包含全部布局、90条逐序列成本、三类任务池、完整14节点距离、并列记录及分布。
- 图片：`figures/room_topology_task_advantages/`，图表同时保存在Notebook输出。

## 其他六个分析

1. [分析1：任务构建与特征分类](notebooks/1_task_classification.ipynb)：构建基础池、高优势池和训练block；展示标签过程，并仅从基础池抽样检查特征的分类效果。
2. [分析2：独立block的策略学习](notebooks/2_agent_sequential_learning.ipynb)：三模式Agent逐trial学习；比较四种训练结构、五种学习率，显示固定验证集上的策略比例、block均值及95%置信区间。
3. [分析3：九维特征与固定RBF](notebooks/3_agent_rbf_learning.ipynb)：沿用分析2的block流程和策略比例主图；补充九维线性对照、命中率与收益损失。
4. [分析4：九维特征与小型神经网络](notebooks/4_agent_neural_learning.ipynb)：沿用分析2的流程，每trial用实际收益直接更新9→4→1网络的全部层，补充线性对照与隐藏层变化。
5. [分析5：八类条件的客观成本优势覆盖率](notebooks/5_task_advantage_coverage.ipynb)：每类均匀有放回抽取3,000个具体格子任务，精确求Package-like／Batch-like／Mixed最小移动成本。主图暂用最低优势2步；1、2、3、5、10步各自单独画一张覆盖率图，不自动选择阈值。
6. [分析6：优势任务构建与三组Agent学习](notebooks/6_agent_learning_comparison.ipynb)：在一个Notebook中完成房间布局划分、每布局1,000次格子采样、布局内高优势筛选和完整学习对照。三类各1,200题；比较四种阶段结构、20次独立重复。展示优势筛选分布、理论结构优势图、独立的SR实际执行步数图、最终行为序列曲线和阶段程序概率热图。新任务在`data/maps/rooms_center_001/top_gap_task_datasets/`，新版训练结果在`data/agent_learning_comparison_multigoal/`，图在`figures/agent_learning_comparison_multigoal/`；原目录保留历史结果。

分析5依据[任务设计](docs/task-design.md)，单独使用room距离的近／远条件与实际格子移动成本；不使用分析1—4的奖励、认知成本或SR筛选。数据在`data/maps/rooms_center_001/room_task_advantage/`，图片在`figures/room_task_advantage/`。当前仍采用十房间地图，主阈值为探索性设置。

分析5末节使用固定优势门槛2步，从近近远／远远近／远远远分别筛出Batch-like／Package-like／Mixed有利任务，再随机无放回各取1,200题。三个任务池在`data/maps/rooms_center_001/advantage_task_datasets/`；也可直接运行`python script/build_advantage_datasets.py`构建，暂未划分训练／测试。

分析6独立生成新的高优势任务：沿用上述三个房间条件，在每个具体布局内部按目标结构相对另两种结构的最短移动优势排序，再在布局之间轮询均衡取题。Package、Batch、Mixed分别比较6、36、48条互斥事件序列；Mixed不是可选择全部90条序列的Free程序。占位布局在生成时全局隔离为校准／训练／测试，三个池不依赖分析5的随机任务文件。直接运行`python script/build_top_gap_datasets.py`也可构建；筛选不使用SR执行结果或学习表现。

**历史分析2—4分别使用标准线性、固定RBF映射和可学习小网络。** 均只用实际执行模式的奖励逐trial更新。分析1中的逻辑回归、SVM和MLP用于独立的监督特征检查，不属于Agent的Meta模型。

以上三种Meta设定仅对应历史分析2—4。当前 `cognitivemap.agent` 只提供带 bias 的线性近似与三个共享直接Q，不提供旧RBF、神经网络、按特征建表或UCB配置。分析6采用集合首达SR与整局实际动作回报 `R=-0.1T`，不使用旧认知成本。正式设置及解释边界见[Agent说明](docs/agent_comparison.md)。

图片保存在 `figures/`；任务、模型和数值结果保存在 `data/`。

## 分析1：三层数据与特征检查

数据位于 `data/maps/rooms_center_001/task_datasets/`：

| 目录 | 用途 |
|---|---|
| `base/` | 1,680个占位布局×6种配对×200格子变体，通过全局结构稳定和固定SR执行一致检查的基础任务 |
| `high_gain/` | 最佳SR期望收益为正，且相对第二名优势严格大于20%的基础任务 |
| `blocks/` | 20个独立block，每个准备P30、B60、F90；四种结构使用相应前缀，共用固定验证集 |
| `classification/` | 仅从base每类抽取1,600训练、200验证、200测试，不按收益优势筛选 |
| `classification_models/` | 五组特征与三个监督分类模型的结果 |

三类事件顺序的定义：Package为三个完整的匹配Ai→Bi块；Batch为先全部A、再全部B；Free为其余合法顺序。类内顺序可以并列，跨类别并列的任务不进入对应基础类。基础池要求认知单位成本在[0,0.1]内全局类别稳定，并与认知成本0.1下固定SR执行的唯一收益最佳模式及其事件结构一致。

固定收益为 `100 − 0.5×动作数 − 0.1×认知单元数`。高优势条件比较最佳模式与第二名模式的精确SR期望收益。同一占位布局的全部配对和格子变体属于同一划分，避免跨训练和验证泄漏。

当前2,016,000个候选筛选后的数量：

| 类别 | 基础池 | 高优势池 |
|---|---:|---:|
| Package | 129,563 | 2,189 |
| Batch | 437,942 | 56,133 |
| Free | 622,035 | 93,757 |

验证集从高优势池取三类各200题，共600题，与训练占位布局隔离。分类分析单独使用基础池的6,000题，不能将监督分类成绩当作Agent学习成绩。

分析1直接调用任务生成、优势筛选和block构建函数。参数一致时复用已生成结果；`rebuild_base=True`、`refit_classifiers=True`分别显式重建基础池和重拟合分类模型。三维图直接嵌入Notebook，可拖动旋转。

## 分析2：标准线性Meta

每局开始选择一次Package、Batch或Free，执行到任务结束。输入为偏置与三个空间特征，三模式各有四个参数：

\[
Q_C(x)=w_C^\top z(x),\qquad
w_C\leftarrow w_C+\alpha\big(R-w_C^\top z\big)z.
\]

每局只更新实际执行模式的参数，不使用类别标签或未执行模式的收益。中层按模式约束与SR价值选择目标，底层使用SR导航，二者均不学习。

| 设置 | 当前值 |
|---|---|
| 四种训练结构 | 30P→30B；30P→60B；30P→30B→30F；30P→60B→90F |
| 独立重复 | 每种结构20个block，各自重置参数 |
| 输入处理 | 从3,086个去重训练盘面计算固定均值和标准差；偏置保持1 |
| 初始化与探索 | 三模式初始Q=30，ε=0.5；每阶段前6局三模式各执行两次，其后ε-greedy |
| 学习率 | 0.01、0.03、0.05、0.1、0.2分别运行 |

同一block的各结构共用任务前缀与随机流；各学习率共用任务、验证集、标准化和种子。每个学习率共8,400次真实反馈。

每trial更新后在同一600题验证集读取Q，最大值并列均分，关闭学习和探索。每个block及跨block均值的三种策略比例之和都是100%。π是模式使用比例，不是正确率。

曲线显示block均值，阴影和阶段末误差条为逐时刻95% t置信区间：`mean ± t(.975,19) × SD / sqrt(20)`。误差以block为单位；CSV保留原始区间，图中限制到0—100%。Notebook包含基线逐block轨迹、各学习率主图和同结构学习率对照。

```bash
python script/compare_block_learning_rates.py
```

单个学习率也可运行：

```bash
python script/train_block_learning.py --alpha 0.01
python script/plot_block_learning.py
```

Notebook在结果缺失或参数、代码来源变化时训练；`retrain=True`强制重训。所有预设学习率均展示，不按验证表现自动选参。

| 产物 | 位置 |
|---|---|
| 0.01基线 | `task_datasets/block_learning/` |
| 其他学习率 | `task_datasets/block_learning_rates/alpha_*/` |
| 图表 | `figures/block_learning/` |
| 逐trial记录 | 各结果目录的`history.csv`、`samples.csv` |
| 均值与区间 | `summary.csv` |
| 权重、特征与模型 | `weights.npz`、`inputs.npz`、`models.joblib` |

## 分析3：九维线性与固定RBF对照

两模型输入都是九项实际格子关系：匹配AB三项、AA三项、BB三项。九维线性有30个可学习参数；固定RBF保留原输入与偏置，再追加8个高斯激活，共54个参数。每trial仍只根据实际所选模式的收益更新该行，中心和宽度不学习。

8个中心只用去重训练盘面的标准化特征做KMeans确定（n_init=10、seed=0）；宽度为各中心最近邻距离的中位数，当前为2.589。所有block、结构、模式和学习率共用映射。任务、种子、初始化、探索和评估规则与分析2一致；对照只在九维线性与九维固定RBF之间解释，不能把相对三维模型的变化全部归因于RBF。

```bash
python script/train_rbf_blocks.py
```

结果保存到 `task_datasets/rbf_block_learning/`，每模型每学习率共8,400次反馈，总84,000次。图在 `figures/rbf_block_learning/`，Notebook直接展示；配对终点差值及95% t区间在 `paired_final.csv`。主图与分析2相同：五种学习率各一张2×2策略曲线图、四张同结构学习率对照图、四张α=0.01逐block图，以及阶段末比例表。线性对照和固定中心诊断放在补充部分，不按验证表现挑选学习率。

本次α=0.01下，四种结构的九维线性／固定RBF最终最优命中率依次为61.95%／58.65%、63.25%／48.22%、64.13%／57.31%、56.83%／53.81%。当前固定映射未改善混合验证集的最终选择；较大α也没有带来一致优势。追加RBF同时改变了输入范数和跨任务更新耦合，不能单凭这次结果把差异全部归因于表达能力。

## 分析4：小型神经网络逐trial学习

三个模式各有一个独立的9→4 Tanh→1网络，每模式45个参数、共135个参数。输入与分析3相同，是用训练盘面固定标准化的九项实际格子接近度。初始隐藏权重随机、输出权重为0、输出偏置为30，故所有任务的初始三模式Q均为30。

每trial执行所选模式，得到真实整局收益R后，对平方预测误差做一步普通SGD：只更新所选模式的全部网络参数。首次体验某模式时输出权重为0，因此首次隐藏层梯度为0；后续反馈更新隐藏层。没有固定RBF、经验回放、批量拟合、Adam、奖励改写或反事实收益。

```bash
python script/train_neural_blocks.py
```

任务、四种结构、20个独立block、600题固定验证集、五种学习率与探索规则均与分析2一致。分析4的主图、学习率对照、逐block轨迹和阶段表也采用分析2的格式；补充九维线性对照和隐藏层参数相对初始化的变化图。相同学习率不代表不同模型的实际更新幅度相同。

结果在 `task_datasets/neural_block_learning/`，图在 `figures/neural_block_learning/`。全部五种学习率均已执行，共84,000次实际反馈。本次α=0.01下，小网络四种结构的最终命中率分别为57.75%、49.90%、54.48%、50.08%，均低于九维线性对照；本次设定未显示小网络的终点优势。

## 代码与说明

- [MetaController](src/cognitivemap/agent/meta_controller.py)：线性预测、模式选择、在线更新。
- [历史NeuralMetaController](src/cognitivemap/legacy_agent/neural_meta_controller.py)：各模式独立的小网络与逐trial梯度更新。
- [HRLAgent](src/cognitivemap/agent/hrl_agent.py)：组织程序前沿、物品绑定与实际交互。
- [SRController](src/cognitivemap/agent/sr_controller.py)：整个目标集合的首达评分与softmax导航。
- [执行工具](script/agent_execution.py)：任务读取、逐动作真实执行与完整轨迹记录。
- [模型数学说明](docs/current_model.md)与[任务分类说明](docs/room_task_classification.md)。

分析2—4及其非线性模型是历史实验，使用显式legacy导入；当前Agent入口为分析6。

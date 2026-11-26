# 配送任务与认知地图脚本

## 从环境开始：不使用 Agent

先运行外层的[`run_task.py`](run_task.py)：

```bash
python script/run_task.py
```

脚本直接读取默认地图和任务，按手写的取送顺序及方向键执行。
通过`env.step(Action(...))`直接执行上下左右、PICKUP、DELIVER六种物理动作；
逐步打印位置、物品进度、reward和完成状态，日志保存到`data/task_example/`。
没有Agent、SR或学习；`PLAN`中的按键仅对应这份固定任务。

## 配送任务筛选与顺序学习

每区恰好两个端点，按每房容量分别保存实验。流程涵盖九条件执行、四库筛选、布局可视化及 Package → Batch 逐局学习。[完整流程与运行命令](world_executions/README.md) · [每房最多一个端点](world_executions/results_per_region_2_max_per_room_1.md) · [允许同房且六点不同格](world_executions/results_per_region_2_max_per_room_2.md)

## Agent目录

三个 Agent 各使用一个目录，目录内采用相同的六个编号脚本：

- [basic_agent](basic_agent/README.md)：每次交互后重新选择取送目标。
- [object_agent](object_agent/README.md)：整局选择 Package 或 Batch。
- [location_agent](location_agent/README.md)：按区域、房间完成当前工作。

环境实现集中在 [`environment`](../src/cognitivemap/environment/)，
Agent 实现集中在 [`agents`](../src/cognitivemap/agents/)：
[`representation.py`](../src/cognitivemap/agents/representation.py) 定义 PDDL 符号表征、空间 MDP 与组合类 `Representation`；
[`base.py`](../src/cognitivemap/agents/base.py) 定义基础动作执行类 `BaseAgent`。
`BasicAgent` 继承它加入取送程序；`ObjectAgent`／`LocationAgent` 继承 BasicAgent 复用内部子程序，并各自定义顶层规则。
脚本从 `cognitivemap.environment` 导入环境与任务，从 `cognitivemap.agents` 导入 Agent 及 `Representation` 等表征类。
每个 Agent 通过 `agent.representation` 访问本局任务、Domain 与 MDP；重置只重新绑定任务，空间缓存跨任务保留。
Domain 给出基础 Pickup／Deliver 候选，BasicAgent 组织 CollectItem／DeliverItem 目标、建图并展开；
BaseAgent 只执行 Navigate／Pickup／Deliver 绑定动作、输出物理动作并接收反馈，不定义取送程序。
`ActionSchema` 是规则模板，`GroundAction` 是 `domain.ground()` 生成的绑定动作；
`domain.facts(state)` 提供显式谓词视图，理论图使用 `domain.result()`，真实执行只读取环境反馈。
表征、日志与随机流各实例独立；子类定义程序约束，Object／Location 另外实现程序学习。
Object／Location 的顶层程序库不因继承内部取送程序而增加可选项。
完整职责见[模块说明](../src/cognitivemap/README.md)。

Object 的 Package／Batch 分别建图并调用共用按层束搜索，支持 `beam_width`。
Package／Batch均以单次CollectItem／DeliverItem为搜索边，每次成功交互后重搜。
Package在携带物品时只允许送件，否则才允许取件；标准初态下取后必送同件，约束直接由进度确定。
默认B=1比较下一次交互的SR成本；Package若需考虑后续送达成本，应增大束宽。
顶层仍只在开局选择一次程序，终局更新选中程序的共享 Q。
Package原成对搜索版本的理论支持、执行日志和分析结果需要按单次交互搜索重跑，不能混用。

Location 也以 `(进度, 玩家位置)` 为节点、单次 CollectItem／DeliverItem 为边，建边时保存 SR 成本，
调用同一 BaseAgent 按层束搜索，`beam_width` 默认1。候选目标只能位于当前区域；调用开始时没有房间承诺，
首次成功交互后必须先清空该房间的动态工作，再选本区域其他房间。
搜索到任务目标或区域无动态 HasWork；每次成功交互后重搜，只执行首边，区域未清空不重新按 Q 选择区域。
区域外接近、区域内导航与终局 Q 更新规则保持原定义。

## 六个步骤

| 脚本 | 职责 | 主要输出 |
|---|---|---|
| `step1_example.py` | 用固定参数执行一个简单任务，显示执行过程 | 单次执行与轨迹示例 |
| `step2_theory.py` | 对已保存任务枚举规则允许的完整理论图 | `theoretical_graphs.jsonl.gz` |
| `step3_generate_tasks.py` | 生成分析任务，保存地图、参数与随机种子 | `configuration.json`、`tasks.jsonl` |
| `step4_collect_trials.py` | 读取任务，用 Agent 真实执行并记录物理步骤 | `trials.jsonl.gz` |
| `step5_reconstruct_map.py` | 从真实日志重建认知地图，与同批理论图比较 | 经验图、比较结果与汇总 JSON |
| `step6_plot.py` | 只读取已保存结果；Basic／Object只画认知图，Location另画真实轨迹 | `cognitive_map.png`；Location另有 `task_trajectory.png` |

第1步是独立示例。批量分析首次执行顺序为 **3 → 2 → 4 → 5 → 6**：
理论完整状态包含具体格子和物品布局，因此第2步必须先有第3步保存的任务。
文件编号按上述功能清单保留，脚本不会隐式执行其他步骤。

以 Location 为例：

```bash
python script/location_agent/step3_generate_tasks.py
python script/location_agent/step2_theory.py
python script/location_agent/step4_collect_trials.py
python script/location_agent/step5_reconstruct_map.py
python script/location_agent/step6_plot.py
```

每个入口都有默认参数，可以在编辑器直接运行。重新采集行为只运行第4步；
从原始日志重新分析只运行第5步；调整批量认知图画法只运行第6步。
更换任务或执行参数后，应依次重新生成对应理论、日志及分析结果。

Basic 的第1步另生成同一 Problem 的 `example_search_graph.png` 与 `task_trajectory.png`：
搜索图显示默认任务完整的55节点、102条加权边及最优／B=1／B=10路径，标题包含任务名称；
任务轨迹图固定为三列：初始任务、B=1真实轨迹、B=10真实轨迹，下方分别显示两次执行的事件时间线。
两种束宽使用同一任务、种子与成本；CLI主束宽仍控制主日志，具体步数读取各自保存的记录。
Basic 第6步只读取 `data/basic_cognitive_map/summary.json`，生成一排三列 Theory／Observed／Diff 的进度认知图。
更新这张认知图只运行第6步，更新同题搜索图与轨迹则运行第1步；两入口互不覆盖。

Object 第1步在同一个不对称任务上分别固定 Package、Batch，使用相同成本和种子真实执行 B=1、B=10及不剪枝方案。
每种程序保存独立的比较日志、完整带权搜索图和三列任务轨迹图；最优路径在各自程序约束内比较。
默认任务与Basic相同，`--problem`可覆盖；`--beam-width`默认为1，`--verbose`显示步骤，默认不学习。
第6步调用 `plot_theory`，只读取 `display_projections.json` 中已保存的 `theoretical_edges`，不重新执行或分析行为。
Package为一行两列：左侧Paired保持8节点／12条橙色边；右侧Expanded在完整基础规则27节点／54边背景上突出20个活跃节点／24条合法边。
Batch为单面板，使用相同基础背景并突出15个活跃节点／24条合法边；两种单次交互视图均以蓝色表示CollectItem（0→1）、橙色表示DeliverItem（1→2）。
浅灰表示基础规则允许、当前程序未启用的节点或边，不表示观察匹配或缺失。观察与差异分析数据保留，主图只画理论。
输出仍为 `figures/object_agent/{package,batch}/cognitive_map.png`，不覆盖第1步的示例图。
认知图使用批量分析已保存的理论投影，示例搜索图和轨迹来自单题，不能视为同一批数据。

## 数据与图片

`script/`只保存代码及中文说明；任务和数值结果仍保存在`data/`，图片保存在`figures/`。
当前流程使用`data/maps/rooms_pddl_001/`中的配送地图与任务示例。
固定地图为29×35展示网格中的十个3×3房间，共90个可行走格子。L0中心为(row=14,col=17)、格子34；
每区内部三房间互连，L0连接L1／L4／L7，跨区连接为L2—L6、L3—L8、L5—L9，每个房间恰有三个邻居。
十五对门一步传送，图中用同色外侧门边线配对，细虚线不代表走廊。
格子编号随房间坐标排序改变；旧地图下保存的位置数字和成本不能直接用在新图。
更换地图时，三个目录均须从第3步开始重跑3→2→4→5→6，再运行第1步更新独立示例。
`figures/basic_agent/` 只保留 `cognitive_map.png`、`example_search_graph.png`、`task_trajectory.png` 三张PNG；
Object 在 `figures/object_agent/package/`、`batch/` 各保留同名三张PNG：`cognitive_map.png`、`example_search_graph.png`、`task_trajectory.png`。
Location 仍保留认知图与轨迹图两张PNG。原始执行日志、`comparison_trials.json` 与 `search_graph.json` 继续保留在数据目录；
Object 示例数据按程序写入 `data/object_delivery_run/package/`、`batch/`。
三个 Agent 的第1步任务轨迹图统一显示初始任务、B=1和B=10，轨迹与时间线分别读取各自真实执行。
Location额外保存同题的`comparison_trials.json`，两种束宽使用相同Q初值且随机流独立；`--no-plot`只执行CLI主运行。
Location 第1步认知图为一行三列：左列以27节点／54边的共同基础进度图为浅灰背景，突出本题全部合法区域／房间约束下的单次C／D子图，Collect蓝色、Deliver橙色；
中列与左列的节点、边、坐标及浅灰背景完全相同，仅将活跃边按动作交互目标所属区域着色，R1绿色、R2蓝色、R3橙色；
右列显示完整WorkInRegion区域调用理论图，使用相同区域配色。合法边均为等宽实线，主图不读取实际路径。
图数据保存在`data/location_delivery_run/region_cognitive_map.json`，交互与区域调用投影同时保存，实际调用边保留用于诊断。
Location 批量认知图仍由第6步生成；建议用`--figure-dir figures/location_agent/batch`保存批量图，避免覆盖单任务图片。

## 历史方法与额外诊断

[分析9 Notebook](../notebooks/9_fixed_center_task_advantages.ipynb)保留格子距离分类、特征分析与代表任务选择的方法；[分析10 Notebook](../notebooks/10_room_topology_task_advantages.ipynb)保留房间拓扑距离分类方法。两份Notebook仅作历史参考，输出已清空；其旧实现、地图、数据和图片已移除，不能直接运行，需迁移到当前地图与环境后执行。

`bak/location_coverage/`保存Location额外覆盖诊断，不属于六步主流程。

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
Domain 给出基础 Pickup／Deliver 候选，BasicAgent 组织 CollectItem／DeliverItem 目标并处理 B=1 比较与展开；
BaseAgent 只执行 Navigate／Pickup／Deliver 绑定动作、输出物理动作并接收反馈，不定义取送程序。
`ActionSchema` 是规则模板，`GroundAction` 是 `domain.ground()` 生成的绑定动作；
`domain.facts(state)` 提供显式谓词视图，理论图使用 `domain.result()`，真实执行只读取环境反馈。
表征、日志与随机流各实例独立；子类定义程序约束，Object／Location 另外实现程序学习。
Object／Location 的顶层程序库不因继承内部取送程序而增加可选项。
完整职责见[模块说明](../src/cognitivemap/README.md)。

## 六个步骤

| 脚本 | 职责 | 主要输出 |
|---|---|---|
| `step1_example.py` | 用固定参数执行一个简单任务，显示执行过程 | 单次执行与轨迹示例 |
| `step2_theory.py` | 对已保存任务枚举规则允许的完整理论图 | `theoretical_graphs.jsonl.gz` |
| `step3_generate_tasks.py` | 生成分析任务，保存地图、参数与随机种子 | `configuration.json`、`tasks.jsonl` |
| `step4_collect_trials.py` | 读取任务，用 Agent 真实执行并记录物理步骤 | `trials.jsonl.gz` |
| `step5_reconstruct_map.py` | 从真实日志重建认知地图，与同批理论图比较 | 经验图、比较结果与汇总 JSON |
| `step6_plot.py` | 只读取已保存结果；Basic只画认知图，Object／Location另画真实轨迹 | `cognitive_map.png`；Object／Location另有 `task_trajectory.png` |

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
轨迹使用 CLI 主束宽的真实执行，默认 B=1 为49步。
Basic 第6步只读取 `data/basic_cognitive_map/summary.json`，生成一排三列 Theory／Observed／Diff 的进度认知图。
更新这张认知图只运行第6步，更新同题搜索图与轨迹则运行第1步；两入口互不覆盖。

## 数据与图片

`script/`只保存代码及中文说明；任务和数值结果仍保存在`data/`，图片保存在`figures/`。
当前流程使用`data/maps/rooms_pddl_001/`中的配送地图与任务示例。
`figures/basic_agent/` 只保留 `cognitive_map.png`、`example_search_graph.png`、`task_trajectory.png` 三张PNG；
Object／Location 仍各保留认知图与轨迹图两张PNG。原始执行日志、`comparison_trials.json` 与 `search_graph.json` 继续保留在数据目录。

## 历史方法与额外诊断

[分析9 Notebook](../notebooks/9_fixed_center_task_advantages.ipynb)保留格子距离分类、特征分析与代表任务选择的方法；[分析10 Notebook](../notebooks/10_room_topology_task_advantages.ipynb)保留房间拓扑距离分类方法。两份Notebook仅作历史参考，输出已清空；其旧实现、地图、数据和图片已移除，不能直接运行，需迁移到当前地图与环境后执行。

`bak/location_coverage/`保存Location额外覆盖诊断，不属于六步主流程。

# LocationAgent：示例、理论图与数据认知地图

本目录仅保留六个按职责编号的脚本。默认使用固定地图、固定参数和专用循环任务；生成的数据不混入其他 Agent 分析。

Location 子类位于 [`agents/location.py`](../../src/cognitivemap/agents/location.py)，共同执行基类位于 [`agents/base.py`](../../src/cognitivemap/agents/base.py)，PDDL＋MDP 表征位于 [`agents/representation.py`](../../src/cognitivemap/agents/representation.py)。
使用 `from cognitivemap.agents import LocationAgent`；环境与任务从 `cognitivemap.environment` 导入。
Location 继承 `BasicAgent` 复用取送内部子程序，再通过 `BaseAgent` 执行基础动作；
通过 `self.representation` 访问 `problem`、`domain` 与 `mdp`；
每个实例独立保存表征、日志与随机流。`reset(problem)` 复用基类的任务绑定和空间缓存，
Location 自己管理区域／房间承诺、区域调用及 Q 更新。

## 脚本职责

| 脚本 | 输入与功能 | 保存内容 |
|---|---|---|
| `step1_example.py` | 固定任务与参数执行主运行；绘图时额外比较B=1与B=10 | 主运行日志、逐次搜索、区域调用图数据；双束宽比较日志与可选结果图 |
| `step2_theory.py` | 读取已保存的任务与参数，枚举全部合法细化 | 完整理论图与区域调用压缩图 |
| `step3_generate_tasks.py` | 随机生成独立循环任务，保存全部后续参数 | `configuration.json`、`tasks.jsonl` |
| `step4_collect_trials.py` | 读取任务，固定 Q、关闭学习，实际执行 Agent | 实际执行配置、`trials.jsonl.gz`，包含每个物理步与逐次搜索 |
| `step5_reconstruct_map.py` | 用物理反馈与实际调用区间恢复经验图，再与同题理论比较 | 经验图、比较、覆盖曲线与绘图数据 |
| `step6_plot.py` | 仅读取第五步保存的结果 | 认知地图与代表任务轨迹两张图 |

第 1 步是独立演示，随运行生成本题的交互与区域调用图数据。批量分析的完整理论文件由第 2 步生成，首次执行的顺序是 **3 → 2 → 4 → 5 → 6**。各脚本只负责自身阶段，不隐式调用其他阶段。

## 直接运行

使用项目 Python 环境，从项目根目录执行：

```bash
python script/location_agent/step1_example.py
```

默认例子使用 `data/environment/grid_layout.json`。玩家从 L0 中心格 40 出发，A／B／C 位于 24／13／17，
目的地分别为 14／64／61。R1 的两个房间开局同时有工作。L1 放 A、B 及 A 的目的地，C 在 L3 通向 L1 的门格。
只有R1初始可选；取A后，去L3取C的SR成本为0.3，留在L1取B为0.4，
但房间承诺要求先完成L1当前可做的工作，再去L3。
默认seed=0、B=1的真实顺序为取A → 取B → 送A → 取C → 送C → 送B，共28个物理步，区域依次为R1→R3→R2。
B=10为取A → 送A → 取B → 取C → 送B → 送C，共34步，区域依次为R1→R2→R3。
区域顺序也受随机选择影响，较宽的区域内搜索不保证这次整局实际步数更少。
第 1 步默认生成 `figures/location_agent/task_trajectory.png` 和 `figures/location_agent/cognitive_map.png`。
任务轨迹图为三列：初始任务、B=1真实轨迹、B=10真实轨迹；下方分别显示两次执行的事件时间线。
区域边界与首个房间分别按对应运行记录标注；两种束宽使用相同任务、种子、成本与Q初值，随机流独立。
`comparison_trials.json`保存两次真实执行，主日志与认知图仍对应CLI主束宽。
认知图为一行三列，均显示本题完整的理论合法结构：
左列以共同基础 Collect／Deliver 进度图的 27 节点、54 边为浅灰背景，突出本题全部合法区域／房间约束下的单次交互子图，蓝色为 CollectItem、橙色为 DeliverItem。
中列与左列的节点、边、坐标及浅灰背景完全相同，仅将活跃边按动作交互目标所属区域着色：R1 绿色、R2 蓝色、R3 橙色。
右列以一次完整的 `WorkInRegion` 调用为边，使用相同区域配色；所有合法边均为等宽实线。
主图不读取实际路径，不汇总其他任务。

进度按 `(a, b, c)` 记录：`0` 未取、`1` 携带、`2` 已送达。当前例子的区域调用投影为 5 节点、5 边：
`000 —R1→ 211`，之后可走 `211 —R2→ 221 —R3→ 222`，
或 `211 —R3→ 212 —R2→ 222`。
`data/location_agent/example/region_cognitive_map.json` 同时保存含位置的理论区域调用图及其进度投影，
以及含位置的 `interaction_edges` 与忽略位置的 `interaction_projection`。
`observed_edges` 保留本次实际调用用于诊断，主图不读取。
需要其他任务时通过 `--problem` 指定文件；任务的格子编号必须属于同一份地图。

设置 `--no-plot` 只执行CLI主运行并保存其数据，包括 `region_cognitive_map.json`，不额外采集双束宽对照，也不生成或更新两张图。
区域内束搜索默认 `B=1`，
`--beam-width 10` 指定更大束宽，`--beam-width none` 关闭剪枝（也接受 `all`）：

```bash
python script/location_agent/step1_example.py --beam-width 10 --no-plot
python script/location_agent/step1_example.py --beam-width none --no-plot
```

每次成功取送后，Agent 按真实状态重新构建区域内邻接表并调用共同的
`BaseAgent.search`；只执行返回计划的首段。搜索按层比较累计 SR 期望成本，
终点为当前区域没有工作或任务目标 `G` 已满足。`beam_width=None` 表示当前区域内
不剪枝，不表示优化顶层区域调用顺序。顶层仍以三个区域 Q 做 softmax，
房间承诺、区域承诺、区域导航和 trial 结束时的 Q 更新规则不变。

批量分析依次执行：

```bash
python script/location_agent/step3_generate_tasks.py
python script/location_agent/step2_theory.py
python script/location_agent/step4_collect_trials.py
python script/location_agent/step5_reconstruct_map.py
python script/location_agent/step6_plot.py
```

所有脚本均有默认路径，可以直接点击运行。批量数据默认保存在 `data/location_agent/cognitive_map/`，两张结果图保存在 `figures/location_agent/`。第 1 步的独立例子数据保存在 `data/location_agent/example/`。
第 1、6 步的两张图默认同名，以最近一次生成图的运行来源为准。若要分别保留单任务和批量图，将批量第 6 步改为：

```bash
python script/location_agent/step6_plot.py --figure-dir figures/location_agent/batch
```

若修改任务数、重复次数或 Agent 参数，通常在第 3 步设置；后续阶段读取保存的配置。例如小规模检查：

```bash
python script/location_agent/step3_generate_tasks.py --tasks 3 --repeats 2 --data-dir /tmp/location-analysis/data
python script/location_agent/step2_theory.py --data-dir /tmp/location-analysis/data
python script/location_agent/step4_collect_trials.py --data-dir /tmp/location-analysis/data
python script/location_agent/step5_reconstruct_map.py --data-dir /tmp/location-analysis/data
python script/location_agent/step6_plot.py --data-dir /tmp/location-analysis/data --figure-dir /tmp/location-analysis/figures
```

重建已有结果只需第 5 步；重新绘图只需第 6 步，两者均不会重新执行 Agent。

第 3 步也接受 `--beam-width`；第 4 步默认使用保存的束宽，缺省为 `1`，
也可用同名参数覆盖。第 4 步将实际参数保存到 `execution_configuration.json`，
每局日志还记录实际 `beam_width`；不会改写第 3 步的 `configuration.json`。
第 1 步的 `agent_trace.json` 与第 4 步的每局日志均保存 `searches`，
包括每次规划的物理步索引、区域、房间、完整 `path` 和累计期望 `cost`。
候选中的 `cost` 仍只表示单段成本。

**当前第 2、5 步的策略支持分析只适用于 `B=1`。** 更大束宽和无剪枝执行
可以使用第 1、3、4 步保存数据；第 2、5 步会明确拒绝这些配置或日志，
不会把局部贪心概率当作更大束宽搜索的策略概率。第 6 步仅读取已有分析结果。

## 专用任务和执行设置

地图的房间与门连接见[公共地图说明](../README.md#数据与图片)。格子编号按当前二维坐标排序；
更换地图后必须从第3步重新生成配置内嵌地图和任务，再运行2→4→5→6，旧格子编号、SR成本与日志不直接沿用。
默认独立生成100个任务，每题执行10次。任务种子与Agent基础种子均为 `20261119`。

- `a` 在 R1 取、R2 送；`b` 在 R2 取、R3 送；`c` 在 R3 取、R1 送。
- 每区从 27 格无放回抽两格，放本区物品和上一区物品的目的地；玩家固定中央 L0 中心。
- 仅排除完全重复布局，不按理论覆盖、收益或采样结果筛选任务。
- Q 初值为 `[0, 0, 0]`，`alpha=0.1`、`beta=1`、导航折扣 `0.9`、到达奖励 `1`、每步成本 `0.1`、负载成本 `0`；分析关闭学习。

B=1 理论图保留合法但局部贪心策略不会选择的边，并单独标注策略支持。真实执行只读取任务和参数，不读取理论图。取送事件由真实 `steps` 的物理动作与前后进度变化恢复；实际 `region_calls` 提供区域身份及 `[start_step, end_step)` 调用区间，进入区域前的接近移动也计入本次调用。候选、选择和搜索记录只用于诊断，不能补出未发生的经验边。

## 结果范围

以下范围指第 3 → 2 → 4 → 5 → 6 步的批量分析，与第 1 步的单任务区域调用图区分。

第 6 步的 `cognitive_map.png` 汇总本批全部任务，比较跨任务共同的“进度＋区域”投影。上排为逐取送交互，下排为区域调用；三列依次是理论、观察、差异。完整状态图仍按具体任务独立保存和比较。

`task_trajectory.png` 只显示首任务的第一条真实执行，作为具体例子。它不代表全部 trial 的路线。

exp1 默认批次 100 题各执行 10 次，1,000 局全部完成，共 42,898 个物理步。非法边为 0，真实选择均符合区域／房间约束与策略支持。
跨任务合并后，交互投影观测到全部 27 个节点、48 条边，区域调用投影观测到全部 17 个节点、27 条边。
保留位置和任务身份时，交互合法边的覆盖为 3,009／7,200（41.79%），区域调用合法边的覆盖为 2,251／5,400（41.69%）。统计见 `summary.json`。

批量分析的主要中间结果如下：

| 文件 | 内容 |
|---|---|
| `theoretical_graphs.jsonl.gz` | 每道任务的完整理论图与压缩图 |
| `trials.jsonl.gz` | 物理动作、前后状态、成本与收益，以及独立的实际 schema/区域调用记录 |
| `execution_configuration.json` | 第 4 步实际使用的参数，包含 CLI 覆盖后的束宽 |
| `empirical_graphs.jsonl.gz` | 每道任务由物理反馈与实际区域调用区间恢复的经验图 |
| `summary.json`、`comparisons.json` | 汇总及同任务完整态比较 |
| `coverage.json`、`projection_differences.json` | 固定理论全集分母的覆盖进程、缺失与额外集合 |
| `display_projections.json`、`aggregate_projections.json` | 共同投影与绘图数据；经验边包含来源 trial |
| `reference_trial.json` | 代表轨迹的具体任务与原始执行 |

## 环境与 Agent 的边界

`DeliveryEnv(room_map, step_cost, item_cost)` 只处理 `Action(kind, item=None)`：
`UP`、`DOWN`、`LEFT`、`RIGHT`、`PICKUP` 和 `DELIVER`。任务通过 `reset(problem)` 传入，
物品与目的地的配对属于 `Problem.matches`；环境不保存导航目标、区域约束或程序阶段。

每局分别调用 `env.reset(problem)` 与 `agent.reset(problem)`。循环中由
`agent.act(env.state)` 产生物理动作，执行 `env.step(action)` 后，把返回的 `info["record"]`
交给 `agent.observe(...)`。最后调用 `agent.finish_trial(learn=False)` 关闭末次区域调用。
Agent 的成本参数应与环境一致。

基础候选来自 `agent.representation.domain.candidate_interactions(state)`，只包含 Pickup／Deliver。
BasicAgent 提供 CollectItem／DeliverItem 内部展开，BaseAgent 提供共同搜索、基础动作执行和反馈处理；
Location 自己决定区域／房间程序约束及其学习，Representation 只提供符号规则与空间模型。
顶层仍仅选择 WorkInRegion 的区域绑定；继承的取送程序只在区域／房间内部使用，不增加顶层可选项。
`build_cognitive_map(state, region=None)` 返回与 Basic 相同格式的邻接表：
节点为 `(progress, position)`，边为 `(program, item, next_node, cost)`。
当前房间中的工作必须先完成，再考虑本区域其他房间；图中不复制持久化的目标表。

`ActionSchema` 是规则模板；`domain.ground()` 生成 Agent 内部使用的 `GroundAction`：
`Navigate(cSource,cTarget)`、`Pickup(item,cTarget)`、`Deliver(item,cTarget)`。
`domain.facts(state)` 从观察派生显式谓词，不保存另一份可变状态。
区域与负载由执行上下文提供，不加入 Navigate 的位置参数；区域限制由候选与区域 SR 共同落实。
实际调用单独保存在 `action_schemas`，
每条包含 `name`、`args`、`start_step`、`end_step`、`region`，步骤区间为半开区间；
同格导航可占零个物理步。环境 `steps` 只包含 `index`、`state`、`action`、`next_state`、
`cost`、`reward`、`terminated`，其中 `action` 保存为 `{"kind": ..., "item": ...}`。

# ObjectAgent：按步骤生成、执行和重建认知地图

本目录只包含六个有编号的脚本。固定参数例子可以单独运行；批量分析第一次按 **3 → 2 → 4 → 5 → 6** 运行。编号对应分析环节，任务生成必须先于理论枚举。

Object 子类位于 [`agents/object.py`](../../src/cognitivemap/agents/object.py)，共同执行基类位于 [`agents/base.py`](../../src/cognitivemap/agents/base.py)，PDDL＋MDP 表征位于 [`agents/representation.py`](../../src/cognitivemap/agents/representation.py)。
使用 `from cognitivemap.agents import ObjectAgent`；环境与任务从 `cognitivemap.environment` 导入。
Object 继承 `BasicAgent` 复用取送内部子程序，再通过 `BaseAgent` 执行基础动作；
通过 `self.representation` 访问 `problem`、`domain` 与 `mdp`；
每个实例独立保存表征、日志与随机流。`reset(problem)` 复用基类的任务绑定和空间缓存，
Object 自己管理 Package／Batch 承诺和 Q 更新。

## 一、脚本与输入输出

| 脚本 | 功能 | 输入 | 输出 |
|---|---|---|---|
| `step1_example.py` | 同题分别固定Package／Batch，真实比较B=1、B=10与不剪枝方案 | 默认地图和示例问题 | 每程序独立的日志、搜索图与三列任务轨迹图 |
| `step2_theory.py` | 枚举每题 Package／Batch 完整理论认知地图 | 配置、任务 | `theoretical_graphs.jsonl.gz` |
| `step3_generate_tasks.py` | 生成任务、保存全程参数 | 默认地图、任务种子和执行参数 | `configuration.json`、`tasks.jsonl` |
| `step4_collect_trials.py` | 真实执行 Agent，保存逐物理步日志 | 配置、任务 | `trials.jsonl.gz` |
| `step5_reconstruct_map.py` | 从真实序列重建，再与理论图比较 | 配置、任务、日志、理论图 | `empirical_graphs.jsonl.gz`、`comparisons.json`、`summary.json`、`display_projections.json` |
| `step6_plot.py` | 调用 `plot_theory`，按程序分别绘制理论认知图 | `display_projections.json` 的 `theoretical_edges` | `package/cognitive_map.png`、`batch/cognitive_map.png` |

步骤2与4互相独立：理论图枚举程序允许的展开，并按当前带权搜索规则计算策略支持；真实执行不读取离线理论图。
步骤5只根据真实动作与前后 `progress` 差分识别成功的 Pickup / Deliver，并从事件顺序推断程序；内部选择标签只用于另行核对。

## 二、运行方式

每个脚本均可直接点击运行，批量默认数据目录为 `data/object_agent/cognitive_map/`，图片为 `figures/object_agent/`。批量分析首次运行：

```bash
python script/object_agent/step3_generate_tasks.py
python script/object_agent/step2_theory.py
python script/object_agent/step4_collect_trials.py
python script/object_agent/step5_reconstruct_map.py
python script/object_agent/step6_plot.py
```

只查看固定参数单题例子，运行 `python script/object_agent/step1_example.py`。
默认读取 `data/environment/grid_layout.json`，使用与 Basic 相同的 `asymmetric-example` 任务。
玩家从 L0 中心格 40 出发，物品 a／b／c 在 38／11／61，目的地在 73／83／35，初始进度均为 0。
`--problem PATH`可覆盖；`--beam-width 10`或`--beam-width all`改变主日志对应的束宽，默认1；三种束宽仍分别真实运行供比较。
任务轨迹图始终并列显示初始任务、B=1和B=10，不随主日志束宽改变对照列。
`--verbose`显示逐步执行，`--learn`仅在成功终局更新一次，默认关闭。
本示例固定程序作对照，要求`beta>0`，将所选程序Q设为`1000/beta`、另一项为0，使softmax在浮点计算中确定选择该程序；正常Agent的开局程序选择与学习规则不变。

已保存完整数据时，只重新计算认知地图并更新图片，运行步骤5、6。只调整认知图的样式，运行步骤6即可；不会重新执行 Agent。
步骤1更新两种程序各自的示例搜索图与轨迹；步骤6只更新两张认知图，互不覆盖。

所有批量脚本支持 `--data-dir`。小规模验证时，步骤3可增加 `--tasks 3 --repeats 2 --data-dir /tmp/object_check`，步骤2、4、5、6使用相同数据目录；步骤6增加 `--figure-dir /tmp/object_check_figures`，避免覆盖正式图片。重新生成任务后，应按完整流程更新后续文件，避免混用旧任务与旧结果。
地图的房间与门连接见[公共地图说明](../README.md#数据与图片)。格子编号按当前二维坐标排序；
更换地图必须从步骤3重新生成配置与任务，再运行2→4→5→6，不能沿用旧任务数字、SR成本和日志。
Package原成对搜索版本的结果也不能与当前单次交互搜索混用。

## 三、任务与模型保持的设定

默认生成1,000题，每题执行3次。玩家固定在L0中心；六个物品／目的地均匀放在外围六个不同格子，允许同房间，不按类别、收益或覆盖率挑选。任务种子42，与 Basic 使用同一个生成函数；Object 独立生成、保存任务和行为记录，**不依赖 Basic 已运行的数据**。

| 参数 | 默认值 |
|---|---|
| 顶层程序 | Package、Batch |
| 共享Q | `[0, 0]`，批量分析不学习 |
| 程序选择 | `softmax(beta × Q)`，`beta=1` |
| SR | `gamma=0.9`，导航到达奖励1 |
| 束搜索 | `beam_width=1`，按图边深度分层；`None` 不剪枝 |
| 实际成本 | 每步0.1、负载成本0；成功取送每次奖励1 |
| 执行种子 | `SeedSequence([0, task_index, repeat])` |

步骤3保存所有批量执行参数；步骤2、4读取该配置，避免各步骤参数不一致。每局重置执行上下文与环境，Q始终冻结。单题例子的 `--learn` 可以展示一次终局更新，不影响批量分析设定。

Package／Batch 各自建立完整的带权认知图，再调用 BaseAgent 的按层束搜索到任务目标。
节点统一是 `(进度元组, 玩家位置)`，边直接保存 SR 期望成本；两种程序均以单次取送交互为一条边：

| 建图入口 | 搜索边与默认 B=1 的含义 |
|---|---|
| `build_package_cognitive_map(state)` | 一边为一次CollectItem或DeliverItem；有携带物品时只允许送件，否则才允许取新件 |
| `build_batch_cognitive_map(state)` | 一边是一次 CollectItem 或 DeliverItem，严格先全取后全送；B=1比较单次取／送成本 |
| `build_cognitive_map(state, schema=None)` | 只分派到上述两个独立实现之一 |

建图是纯查询，不选择顶层程序、不修改状态、Q 或日志，也不消耗执行随机流。
两种图统一使用单段SR成本：源位置到目标的导航加一次交互，负载取源进度中1的个数。
Package有携带物品时只生成这些物品的送件边；无携带物品时才允许取件。
标准全未取初态至多携带一件，故取i后只能送i，无需额外保存上一动作；初态已携带多件时先全部送完。
Package／Batch都只执行搜索首边，开局及每次尚未终止的真实交互后重新搜索，标准任务共搜索6次；阶段切换不重新选择顶层程序。
任一交互达到整个部分目标时即结束，目标节点不再展开。
默认B=1比较最近的下一次交互，不提前把送达段加到Package取件候选上；要考虑后续成本需增大束宽或不剪枝。
标准三物品任务中，Package位置图25节点／27边、进度投影20节点／24边，共6种合法完整顺序；
Batch位置图25节点／36边、进度投影15节点／24边，共36种完整顺序。每条完整搜索计划均为6条边。

基础候选来自 `agent.representation.domain.candidate_interactions(state)`，只包含 Pickup／Deliver；
BasicAgent 提供 CollectItem／DeliverItem 的内部展开，Object 定义两种建图规则与执行承诺，BaseAgent 提供共用束搜索并执行 Navigate／Pickup／Deliver。
Object 覆盖顶层选择，施加 Package／Batch 约束并完成程序学习；继承的取送程序只作为内部子程序，不增加顶层可选项。

环境只执行 `UP`、`DOWN`、`LEFT`、`RIGHT`、`PICKUP(item)`、`DELIVER(item)` 六种真实动作。
环境和 Agent 分别通过 `reset(problem)` 接收任务，随后按 `act(state)`、`step(action)`、
`observe(record)` 执行，终局调用 `finish_trial(learn=False)`。每步只记录真实状态与反馈；
`ActionSchema` 表示 Navigate／Pickup／Deliver 规则模板，`domain.ground()` 将它们绑定为 `GroundAction`。
`domain.facts(state)` 从观察生成显式谓词；绑定动作调用及候选决策分别保存为
`action_schemas` 与 `decisions`，环境无需这些规划字段。
`decisions`按真实CollectItem／DeliverItem分别记录：候选`cost`是该搜索边的单段SR成本，不重复保存`search_cost`。
每次决策均进行新搜索，保留`replanned=True`；`planning`保存最近完整搜索计划。

## 四、每种程序的三张图

图片分别保存在 `figures/object_agent/package/`、`figures/object_agent/batch/`，每个目录只保留以下三张PNG：

| 文件 | 生成入口 | 内容 |
|---|---|---|
| `cognitive_map.png` | 步骤6 | 只画理论：Package为一行两列，左Paired、右Expanded，Batch为单面板 |
| `example_search_graph.png` | 步骤1 | 本程序在示例任务上的完整位置带权搜索图、SR边成本与最优／B=1／B=10路径 |
| `task_trajectory.png` | 步骤1 | 三列：初始任务、B=1真实轨迹、B=10真实轨迹；下方为各自事件时间线 |

Package为一行两列：左侧Paired显示压缩8节点／12条橙色边，每边跨越同件取送，不作为运行搜索边。
右侧Expanded面板在完整基础规则的27节点／54条单次交互边上，突出Package合法的20个活跃节点／24条边。
Batch为单面板，使用相同27节点／54边背景，突出Batch合法的15个活跃节点／24条边。
两种单次交互视图均以蓝色表示CollectItem（0→1）、橙色表示DeliverItem（1→2）。
基础背景枚举三个物品各为0／1／2的全部进度组合，仅连接单个物品的0→1或1→2；
浅灰节点与边表示基础规则允许、当前程序未启用的部分，不表示观察匹配或缺失。
步骤6通过 `plot_theory`，仅以 `data/object_agent/cognitive_map/display_projections.json` 中已保存的 `theoretical_edges` 作为程序图输入；
不重算训练、真实执行或经验分析，输出仍为 `figures/object_agent/{package,batch}/cognitive_map.png`。
观察图与差异数据继续保存在分析文件中，主图不展示；经验边仍只来自真实序列，不拼接不同trial的片段。

步骤1在同一个不对称任务上分别固定Package与Batch，保持Problem、成本和种子相同；
各自真实执行B=1、B=10与不剪枝方案，每次宏动作后按程序规则继续或重新规划。
完整搜索图保留当前程序的所有合法分支。最优路径只在对应程序约束内求取；B=1／B=10路径从真实成功交互恢复，
不把开局计划当作执行轨迹。`task_trajectory.png`使用同题的B=1与B=10真实记录，分别绘制轨迹和事件时间线；
两次执行独立初始化，使用相同程序、Q初值、随机种子与成本。CLI主束宽继续决定主运行日志。
绿色最优线来自真实不剪枝执行，并独立核对同图最低成本；紫红与深蓝线分别为B=1与B=10实际路径，共用边多色并行。
两种程序的示例搜索图均用`C(a)`／`D(a)`表示单次取／送，边标出SR成本；Package搜索图不再使用整对`P(a)`边。
每种程序的数据保存在 `data/object_agent/example/package/` 或 `batch/`，包含环境日志、决策、比较JSON和 `search_graph.json`。

以下是 exp1 上 seed=0、每步成本 0.1、负载成本 0 时的同题真实执行结果。

| 程序与束宽 | 步数 | 成本 | 外部收益 |
|---|---:|---:|---:|
| Package B=1 | 49 | 4.9 | 1.1 |
| Package B=10 | 45 | 4.5 | 1.5 |
| Batch B=1 | 43 | 4.3 | 1.7 |
| Batch B=10 | 37 | 3.7 | 2.3 |

Package 的 B=1 比 B=10 多走 4 步，Batch 多走 6 步。两种程序中，B=10 的实际取送顺序均与该程序的不剪枝最优路径一致。
两张认知图读取批量分析中已保存的程序理论投影；其余四张图来自上述单题，数据范围不同。

在 exp1 地图上，默认 1,000 题各执行 3 次，全部 3,000 局完成，共 120,537 个物理步。非法边为 0，真实选择均符合程序约束与策略支持。
其中Package为1,520局，观察到全部6种合法顺序；Batch为1,480局，观察到全部36种合法顺序，两种程序的共同进度投影均100%恢复。
进度图完整覆盖，不代表每个具体任务的完整状态图完整覆盖。`summary.json` 同时保留逐任务完整状态覆盖、策略支持边覆盖、非法边及真实事件顺序频数。经验图不从理论补边。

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
| `step1_example.py` | 固定参数执行一个例子，显示实际选择和每步反馈 | 默认地图和示例问题 | `data/object_delivery_run/`；`figures/object_agent/task_trajectory.png` |
| `step2_theory.py` | 枚举每题 Package／Batch 完整理论认知地图 | 配置、任务 | `theoretical_graphs.jsonl.gz` |
| `step3_generate_tasks.py` | 生成任务、保存全程参数 | 默认地图、任务种子和执行参数 | `configuration.json`、`tasks.jsonl` |
| `step4_collect_trials.py` | 真实执行 Agent，保存逐物理步日志 | 配置、任务 | `trials.jsonl.gz` |
| `step5_reconstruct_map.py` | 从真实序列重建，再与理论图比较 | 配置、任务、日志、理论图 | `empirical_graphs.jsonl.gz`、`comparisons.json`、`summary.json`、`display_projections.json` |
| `step6_plot.py` | 只读取保存结果画图，不运行 Agent | 显示投影、配置、任务、日志 | `cognitive_map.png`、`task_trajectory.png` |

步骤2与4互相独立：理论图使用 `Domain.result` 展开，真实执行不读取理论图。步骤5只根据真实动作与前后 `progress` 差分识别成功的 Pickup / Deliver，并从事件顺序推断程序；内部选择标签只用于另行核对。

## 二、运行方式

每个脚本均可直接点击运行，批量默认数据目录为 `data/object_cognitive_map/`，图片为 `figures/object_agent/`。批量分析首次运行：

```bash
python script/object_agent/step3_generate_tasks.py
python script/object_agent/step2_theory.py
python script/object_agent/step4_collect_trials.py
python script/object_agent/step5_reconstruct_map.py
python script/object_agent/step6_plot.py
```

只查看固定参数单题例子，运行 `python script/object_agent/step1_example.py`。

已保存完整数据时，只重新计算认知地图并更新图片，运行步骤5、6。只调整图的样式，运行步骤6即可；不会重新执行 Agent。

所有批量脚本支持 `--data-dir`。小规模验证时，步骤3可增加 `--tasks 3 --repeats 2 --data-dir /tmp/object_check`，步骤2、4、5、6使用相同数据目录；步骤6增加 `--figure-dir /tmp/object_check_figures`，避免覆盖正式图片。重新生成任务后，应按完整流程更新后续文件，避免混用旧任务与旧结果。

## 三、任务与模型保持的设定

默认生成1,000题，每题执行3次。玩家固定在L0中心；六个物品／目的地均匀放在外围六个不同格子，允许同房间，不按类别、收益或覆盖率挑选。任务种子42，与 Basic 使用同一个生成函数；Object 独立生成、保存任务和行为记录，**不依赖 Basic 已运行的数据**。

| 参数 | 默认值 |
|---|---|
| 顶层程序 | Package、Batch |
| 共享Q | `[0, 0]`，批量分析不学习 |
| 程序选择 | `softmax(beta × Q)`，`beta=1` |
| SR | `gamma=0.9`，导航到达奖励1，`B=1` |
| 实际成本 | 每步0.1、负载成本0；成功取送每次奖励1 |
| 执行种子 | `SeedSequence([0, task_index, repeat])` |

步骤3保存所有批量执行参数；步骤2、4读取该配置，避免各步骤参数不一致。每局重置执行上下文与环境，Q始终冻结。单题例子的 `--learn` 可以展示一次终局更新，不影响批量分析设定。

Package 取一件后必须送完该件，再选下一件；Batch 先取完再送。程序内部仍根据当前受约束候选的 SR 期望成本贪心选择，并列均分，不提前优化整局顺序。
基础候选来自 `agent.representation.domain.candidate_interactions(state)`，只包含 Pickup／Deliver；
BasicAgent 将其组织成 CollectItem／DeliverItem 目标并负责 B=1 比较和内部展开，BaseAgent 执行 Navigate／Pickup／Deliver 并处理反馈。
Object 覆盖顶层选择，施加 Package／Batch 约束并完成程序学习；继承的取送程序只作为内部子程序，不增加顶层可选项。

环境只执行 `UP`、`DOWN`、`LEFT`、`RIGHT`、`PICKUP(item)`、`DELIVER(item)` 六种真实动作。
环境和 Agent 分别通过 `reset(problem)` 接收任务，随后按 `act(state)`、`step(action)`、
`observe(record)` 执行，终局调用 `finish_trial(learn=False)`。每步只记录真实状态与反馈；
`ActionSchema` 表示 Navigate／Pickup／Deliver 规则模板，`domain.ground()` 将它们绑定为 `GroundAction`。
`domain.facts(state)` 从观察生成显式谓词；绑定动作调用及候选决策分别保存为
`action_schemas` 与 `decisions`，环境无需这些规划字段。

## 四、两张图的范围

`cognitive_map.png` 为两行三列：行分别是完整交互进度图、文档压缩进度图；列分别是理论、数据、差异。两程序分别保留上下文，显示时共享同进度节点；不能跨颜色拼接成一条合法程序路径。

| 显示层级 | 理论节点 | 按程序区分的理论边 |
|---|---:|---:|
| 完整交互进度图 | 27 | 48 |
| 文档压缩进度图 | 15 | 24 |

压缩仅跳过进度中恰好含一个 `1` 的状态。理论从各程序合法图推导，经验从每条真实完整事件序列分别压缩，不拼接不同 trial 的片段。

`task_trajectory.png` 展示**保存数据中的首题首局**。绘图只还原记录，不重新执行；它与认知图使用同一批数据，但不是跨任务轨迹汇总。运行步骤1也会更新同名轨迹图为独立例子；运行步骤6可恢复为批量数据的首题首局。

进度图完整覆盖，不代表每个具体任务的完整状态图完整覆盖。`summary.json` 同时保留逐任务完整状态覆盖、策略支持边覆盖、非法边及真实事件顺序频数。经验图不从理论补边。

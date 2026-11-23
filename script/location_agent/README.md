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
| `step1_example.py` | 固定任务与参数，运行一次 LocationAgent | 单次任务、逐步记录、内部选择与轨迹图 |
| `step2_theory.py` | 读取已保存的任务与参数，枚举全部合法细化 | 完整理论图与区域调用压缩图 |
| `step3_generate_tasks.py` | 随机生成独立循环任务，保存全部后续参数 | `configuration.json`、`tasks.jsonl` |
| `step4_collect_trials.py` | 读取任务，固定 Q、关闭学习，实际执行 Agent | `trials.jsonl.gz`，包含每个物理步 |
| `step5_reconstruct_map.py` | 用物理反馈与实际调用区间恢复经验图，再与同题理论比较 | 经验图、比较、覆盖曲线与绘图数据 |
| `step6_plot.py` | 仅读取第五步保存的结果 | 认知地图与代表任务轨迹两张图 |

第 1 步是独立演示。理论生成需要任务，因此批量分析首次执行的顺序是 **3 → 2 → 4 → 5 → 6**。各脚本只负责自身阶段，不隐式调用其他阶段。

## 直接运行

使用项目 Python 环境，从项目根目录执行：

```bash
python script/location_agent/step1_example.py
```

批量分析依次执行：

```bash
python script/location_agent/step3_generate_tasks.py
python script/location_agent/step2_theory.py
python script/location_agent/step4_collect_trials.py
python script/location_agent/step5_reconstruct_map.py
python script/location_agent/step6_plot.py
```

所有脚本均有默认路径，可以直接点击运行。批量数据默认保存在 `data/location_cognitive_map/cyclic/`，两张结果图保存在 `figures/location_agent/`。第 1 步的独立例子数据仍保存在 `data/location_delivery_run/`。

若修改任务数、重复次数或 Agent 参数，只在第 3 步设置；后续阶段统一从保存的配置读取。例如小规模检查：

```bash
python script/location_agent/step3_generate_tasks.py --tasks 3 --repeats 2 --data-dir /tmp/location-analysis/data
python script/location_agent/step2_theory.py --data-dir /tmp/location-analysis/data
python script/location_agent/step4_collect_trials.py --data-dir /tmp/location-analysis/data
python script/location_agent/step5_reconstruct_map.py --data-dir /tmp/location-analysis/data
python script/location_agent/step6_plot.py --data-dir /tmp/location-analysis/data --figure-dir /tmp/location-analysis/figures
```

重建已有结果只需第 5 步；重新绘图只需第 6 步，两者均不会重新执行 Agent。

## 专用任务和执行设置

默认独立生成 100 个任务，每题执行 10 次。任务种子与 Agent 基础种子均为 `20261119`。

- `a` 在 R1 取、R2 送；`b` 在 R2 取、R3 送；`c` 在 R3 取、R1 送。
- 每区从 27 格无放回抽两格，放本区物品和上一区物品的目的地；玩家固定中央 L0 中心。
- 仅排除完全重复布局，不按理论覆盖、收益或采样结果筛选任务。
- Q 初值为 `[0, 0, 0]`，`alpha=0.1`、`beta=1`、导航折扣 `0.9`、到达奖励 `1`、每步成本 `0.1`、负载成本 `0`；分析关闭学习。

理论图保留合法但当前贪心策略不会选择的边，并单独标注当前策略支持。真实执行只读取任务和参数，不读取理论图。取送事件由真实 `steps` 的物理动作与前后进度变化恢复；实际 `region_calls` 提供区域身份及 `[start_step, end_step)` 调用区间，进入区域前的接近移动也计入本次调用。候选和选择记录只用于诊断，不能补出未发生的经验边。

## 结果范围

`cognitive_map.png` 汇总本批全部任务，比较跨任务共同的“进度＋区域”投影。上排为逐取送交互，下排为区域调用；三列依次是理论、观察、差异。完整状态图仍按具体任务独立保存和比较。

`task_trajectory.png` 只显示首任务的第一条真实执行，作为具体例子。它不代表全部 trial 的路线。

默认 100 题 × 10 次的已验证结果中，共同交互投影为 27 节点、48 边，区域调用投影为 17 节点、27 边，数据均全部恢复。这个结论不表示每道任务的所有完整状态都被观察到；小样本应如实保留缺失边。

主要中间结果如下：

| 文件 | 内容 |
|---|---|
| `theoretical_graphs.jsonl.gz` | 每道任务的完整理论图与压缩图 |
| `trials.jsonl.gz` | 物理动作、前后状态、成本与收益，以及独立的实际 schema/区域调用记录 |
| `empirical_graphs.jsonl.gz` | 每道任务由物理反馈与实际区域调用区间恢复的经验图 |
| `summary.json`、`comparisons.json` | 汇总及同任务完整态比较 |
| `coverage.json`、`projection_differences.json` | 固定理论全集分母的覆盖进程、缺失与额外集合 |
| `display_projections.json`、`aggregate_projections.json` | 共同投影与绘图数据；经验边包含来源 trial |
| `reference_trial.json` | 代表轨迹的具体任务与原始执行 |

原覆盖诊断工具已归档到 `script/bak/location_coverage/diagnose_coverage.py`，不属于常规六步流程。

## 环境与 Agent 的边界

`DeliveryEnv(room_map, step_cost, item_cost)` 只处理 `Action(kind, item=None)`：
`UP`、`DOWN`、`LEFT`、`RIGHT`、`PICKUP` 和 `DELIVER`。任务通过 `reset(problem)` 传入，
物品与目的地的配对属于 `Problem.matches`；环境不保存导航目标、区域约束或程序阶段。

每局分别调用 `env.reset(problem)` 与 `agent.reset(problem)`。循环中由
`agent.act(env.state)` 产生物理动作，执行 `env.step(action)` 后，把返回的 `info["record"]`
交给 `agent.observe(...)`。最后调用 `agent.finish_trial(learn=False)` 关闭末次区域调用。
Agent 的成本参数应与环境一致。

基础候选来自 `agent.representation.domain.candidate_interactions(state)`，只包含 Pickup／Deliver。
BasicAgent 组织 CollectItem／DeliverItem 目标并处理 B=1 比较与内部展开，BaseAgent 执行基础动作和处理反馈；
Location 自己决定区域／房间程序约束及其学习，Representation 只提供符号规则与空间模型。
顶层仍仅选择 WorkInRegion 的区域绑定；继承的取送程序只在区域／房间内部使用，不增加顶层可选项。

`ActionSchema` 是规则模板；`domain.ground()` 生成 Agent 内部使用的 `GroundAction`：
`Navigate(cSource,cTarget)`、`Pickup(item,cTarget)`、`Deliver(item,cTarget)`。
`domain.facts(state)` 从观察派生显式谓词，不保存另一份可变状态。
区域与负载由执行上下文提供，不加入 Navigate 的位置参数；区域限制由候选与区域 SR 共同落实。
实际调用单独保存在 `action_schemas`，
每条包含 `name`、`args`、`start_step`、`end_step`、`region`，步骤区间为半开区间；
同格导航可占零个物理步。环境 `steps` 只包含 `index`、`state`、`action`、`next_state`、
`cost`、`reward`、`terminated`，其中 `action` 保存为 `{"kind": ..., "item": ...}`。

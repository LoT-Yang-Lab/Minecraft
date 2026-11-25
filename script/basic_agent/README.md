# Basic Agent：按步骤执行认知地图分析

每个脚本只负责一个阶段，可以在编辑器中直接运行，默认路径相对于项目根目录确定。
固定参数单例与批量分析分开；批量步骤不会隐式调用前后阶段。

Basic 子类位于 [`agents/basic.py`](../../src/cognitivemap/agents/basic.py)，共同执行基类位于 [`agents/base.py`](../../src/cognitivemap/agents/base.py)，PDDL＋MDP 表征位于 [`agents/representation.py`](../../src/cognitivemap/agents/representation.py)。
使用 `from cognitivemap.agents import BasicAgent`；环境与任务从 `cognitivemap.environment` 导入。
Basic 继承 `BaseAgent`，通过 `self.representation` 访问 `problem`、`domain` 与 `mdp`；
基类的 `reset(problem)` 绑定本局任务并保留空间缓存，每个实例独立保存执行日志与随机流。
Basic 加入 CollectItem／DeliverItem、取送目标组织、带权认知地图与合法展开，
调用 BaseAgent 的通用搜索后执行首边，继承基础动作执行和无学习终局结算。
BaseAgent 执行 Navigate／Pickup／Deliver，也能搜索给定的图；它不预设取送程序、默认任务图或目标。

## 一、固定参数运行示例

运行 `step1_example.py`，读取 `data/maps/rooms_pddl_001/grid_layout.json`，
使用新固定地图上的内置不对称任务：玩家位于L0中心格34，物品 a／b／c 位于80／2／40，
目的地 goala／goalb／goalc 位于52／47／56，初始进度均为0。
房间与门连接见[公共地图说明](../README.md#数据与图片)，格子编号按当前二维坐标生成。
脚本使用固定 SR 参数执行主运行，并在同题、同种子、同成本下分别真实执行 B=1 与 B=10，打印程序、交互、成本与最终进度。
首次规划还会打印完整高层动作序列及其期望总成本，实际仍只执行首边并在交互后重规划。

- `data/delivery_run/` 保存任务配置、真实轨迹、Agent 决策、绑定动作调用，以及原始节点和边成本 `search_graph.json`。
- `comparison_trials.json` 保存 B=1 与 B=10 的真实逐步日志；主运行的环境轨迹仍按原格式保存。
- 第1步在 `figures/basic_agent/` 保存完整带权搜索图 `example_search_graph.png` 与三列任务轨迹图 `task_trajectory.png`；两图使用同一个 Problem，搜索图标题带任务名称以便核对。
- 该目录只保留上述两图和第6步的 `cognitive_map.png`，共三张 PNG；第1、6步互不覆盖对方输出。
- 使用 `--problem PATH` 覆盖内置任务；原 `data/maps/rooms_pddl_001/problem.json` 保留为参考单例。其他参数及目录通过 `--help` 查看。

```bash
python script/basic_agent/step1_example.py
python script/basic_agent/step1_example.py --beam-width 10
python script/basic_agent/step1_example.py --problem data/maps/rooms_pddl_001/problem.json
```

默认束宽为 1；`--beam-width 4` 保留四个搜索候选，`--beam-width all` 关闭剪枝。
搜索按宏动作深度分层：当前层候选全部展开，再从下一层合并候选中保留累计成本最低的 B 条。
`all` 在当前有限图上按层不剪枝，最后选取所有目标路径中累计成本最低者。
搜索图使用本机 Graphviz `dot` 自动布局，运行时需能在 PATH 中找到 `dot`，无需新增 Python 包。
图展示默认任务完整可达的 55 个位置节点和 102 条宏边，包含未被束搜索保留或实际执行的合法分支。
每条边以 `C(a)`／`D(a)` 简写 CollectItem／DeliverItem，并标出 SR 期望成本；
该成本包括末尾交互一步，不包括取送奖励或内部到达奖励。图中保留两位小数，原始数值见 `search_graph.json`。
绿色标出同一 SR 带权图上以 `beam_width=None` 求得的最优路径，最优性以宏边累计期望成本为准。
紫红色、深蓝色分别标出 B=1、B=10 的实际路径，从各自 `env.history` 的成功 Pickup／Deliver 边界恢复；
共用边用多色并行线表示。`task_trajectory.png` 固定为初始任务、B=1真实轨迹、B=10真实轨迹三列，
下方各有一条对应的事件时间线；新示例分别为41步、38步。两次执行使用相同任务、种子与成本，各自独立初始化。
CLI束宽仍决定主运行日志；图中的两条对照轨迹始终分别读取B=1与B=10的实际记录，不以开局计划代替执行。
`search_graph.json` 的 `paths` 保存 `optimal`、`beam_1`、`beam_10` 和主 CLI 运行 `agent` 的
`nodes`、`actions`、`expected_cost`；实际运行另有 `realized_cost`、`physical_steps` 和开局计划，
`same_path` 表示主运行的实际路径是否与最优相同。开局计划与宏动作后重规划得到的真实路径分别记录。

默认 seed=0 的新地图真实执行结果如下，成本参数为每步0.1、负载成本0：

| 束宽 | 实际取送顺序 | 步数 | 成本 | 外部收益 |
|---|---|---:|---:|---:|
| B=1 | C(c) → C(a) → D(a) → C(b) → D(b) → D(c) | 41 | 4.1 | 1.9 |
| B=10 | C(a) → D(a) → C(c) → C(b) → D(b) → D(c) | 38 | 3.8 | 2.2 |

本例B=1实际比B=10多3步。搜索图中的“Optimal”以同图累计SR期望成本最小为准；
表格统计真实闭环执行，不能仅由步数相同推断其路径或期望成本与最优完全相同。
开局计划与每次交互后重新规划得到的真实路径分别记录，图中B=1与B=10使用后者。

## 二、批量分析顺序

首次运行采用 **3 → 2 → 4 → 5 → 6**。第2步理论图需要一个具体问题作为输入，
因此先在第3步生成任务；编号表示脚本功能，首次批量执行需遵守这个依赖。
第1步是独立例子，不是批量分析的前置步骤。

| 脚本 | 输入 | 写出的内容 |
|---|---|---|
| `step2_theory.py` | 已保存的配置与任务 | 各任务的带位置、带 SR 边成本理论图 `theoretical_graphs.jsonl.gz` |
| `step3_generate_tasks.py` | 地图、采样种子、执行参数 | `configuration.json`、`tasks.jsonl` |
| `step4_collect_trials.py` | 已保存的配置与任务 | 真实执行日志 `trials.jsonl.gz` |
| `step5_reconstruct_map.py` | 配置、任务、真实日志、理论图 | `empirical_graphs.jsonl.gz`、`summary.json`、`comparisons.json` |
| `step6_plot.py` | `summary.json` | 进度投影认知图 `cognitive_map.png` |

```bash
python script/basic_agent/step3_generate_tasks.py
python script/basic_agent/step2_theory.py
python script/basic_agent/step4_collect_trials.py
python script/basic_agent/step5_reconstruct_map.py
python script/basic_agent/step6_plot.py
```

默认批量数据目录为 `data/basic_cognitive_map/`，图片目录为 `figures/basic_agent/`。
每个阶段都支持 `--data-dir`；第6步另外支持 `--figure-dir`。
只修改认知图画法时直接运行第6步；只重新计算认知图时运行第5、6步，不重复执行 Agent。
第6步只读取 `data/basic_cognitive_map/summary.json`，不读取具体任务或真实轨迹，也不重新执行 Agent。
运行第1步更新同题搜索图与真实轨迹；运行第6步只更新认知图，两者互不覆盖。

## 三、任务和执行规则

第3步按正式地图重新生成任务并保存配置内嵌地图，不能直接沿用旧布局的格子编号或理论成本。
更换地图后执行完整3→2→4→5→6流程。默认1,000个任务、每题3次；任务种子42、
执行种子0；导航折扣0.9、到达奖励1、单步成本0.1、负载成本0。

玩家固定在中央房间 L0 的中心格。三个物品和三个目的地从外围81格中无放回抽取，
六个对象格子互异，允许同房间不同格；只排除完全相同的布局，不按路径、收益或观察结果筛选。
第2、4步只读取第3步落盘的参数，避免理论和真实执行采用不同设置。

Basic 的实际执行流程如下：

1. `agent.reset(problem)` 绑定任务并清空本局执行状态；环境由调用方单独重置。
2. `act(state)` 在队列为空时调用 `_plan`：由 `graph = build_cognitive_map(state)` 从当前进度与位置建立带权图，再调用 `search(graph, start, goals, beam_width=1)`。SR 成本已保存在边上。
3. `_plan` 将搜索首边交给 `_start_work(state, candidates, selected)`；统一绑定具体目标、用 `refine` 展开 Navigate＋交互并记录决策，不再进行第二次贪心选择。
4. Base 的 `act` 依次执行两个绑定动作，每次返回一个移动或取送物理动作，由 `env.step` 真正执行。
5. `observe(record)` 接收真实反馈。导航完成后继续交互；交互完成、队列清空后，下一次 `act` 根据新状态重新规划。

`BasicAgent(..., beam_width=1)` 默认使用束宽 1，每层全部展开后只保留一个最低累计成本的下一层候选，
因此默认下一步选择规则与局部贪心一致；较大正整数保留更多同层候选。
`None` 表示按层不剪枝遍历当前有限有向无环图，收集各深度已完成路径后选取最低累计成本。
`agent.planning` 保存最近完整计划的 `path` 与总 `cost`；`decisions` 只记录实际执行的首边。
Object／Location 分别按程序或区域／房间约束构图，也调用共同束搜索并通过 `_start_work` 开始执行；
BaseAgent 不知道 CollectItem／DeliverItem 的含义，只负责共用搜索和基础绑定动作的执行反馈。

基础候选来自 `agent.representation.domain.candidate_interactions(state)`，只包含 Pickup／Deliver；
BasicAgent 将其组织成 CollectItem／DeliverItem 并构建搜索图，BaseAgent 搜索并执行基础动作、处理反馈；Basic 不学习程序 Q。
单个目标的 Navigate＋交互展开统一由静态方法 `BasicAgent.refine(domain, state, target)` 构造；
实际选择后的执行计划、Basic／Object／Location 的合法展开查询均复用它。
调用时显式传入 Domain，无需为这次展开创建 Agent 或 SR；该方法只查询，不抽样、不修改状态或日志。
运行时认知图采用邻接表，节点是 `(进度元组, 玩家位置)`，
边是 `(程序名, 物品名, 后继节点, 成本)`，物品顺序按名称排序。
同一进度在不同位置可能具有不同的下一步成本，因此在搜索图中是不同节点。
`build_cognitive_map(state)` 从本次真实初态展开可达状态，目标节点保留但不再展开；
每条边生成后立即调用 `mdp.expected_cost(..., interaction_steps=1)` 保存 SR 期望成本：

\[
c(e)=\bigl(c_{\mathrm{step}}+c_{\mathrm{item}}\operatorname{load}(x)\bigr)
\left(\mathbb E_{\pi_{\mathrm{SR}}}[T_{\mathrm{导航}}]+1\right).
\]

其中 x 与玩家位置都来自源节点；任务提供物品位置与配对目的地，后继位置是本条宏动作的目标格子。
负载是源进度中 1 的个数，成本不包含取送奖励或内部导航到达奖励。
搜索器只读取图的后继与成本，无须另外传入成本表、SR 回调或位置上下文。
堆只用于同一深度候选的前 B 条选择，不跨深度混合剪枝，也不用 visited 按节点合并路径。
刚到达目标的候选也先参与所在层筛选；只有被保留的目标路径才单独保存，不再扩展或混入后续层的活跃 beam。
结果的 `path` 保存四元边，`cost` 保存这些边的成本总和。

实际搜索图大小取决于本次任务中可达的“进度＋位置”组合。
只按进度合并后，标准三物品全未取到全送达任务仍有 27 个节点、54 条宏边、90 条合法事件顺序；
这是用于跨任务汇总的进度投影，不是每道任务实际搜索图的固定规模。

三类 Agent 均已使用完整建图和同一按层束搜索，区别是各自允许的边与目标节点集合。

环境只接收六种真实 `Action`：`UP`、`DOWN`、`LEFT`、`RIGHT`、`PICKUP(item)`、
`DELIVER(item)`。任务的初态、目标和配对来自 `Problem`；环境通过 `reset(problem)`
开始一局。Agent 单独接收任务，读取 `state` 输出动作，再通过 `observe(record)`
接收实际反馈。`ActionSchema` 表示 Navigate／Pickup／Deliver 规则模板，
`domain.ground()` 生成带具体对象的 `GroundAction`；绑定动作调用区间与决策保存在独立日志中。
`domain.facts(state)` 从观察生成显式谓词，环境不执行这些规划描述。

## 四、从日志恢复和比较

第2步复用 `BasicAgent.build_cognitive_map()` 导出当前任务的带权搜索图，保留全部合法取送顺序；
导出时才将元组邻接表转换成可读的节点／边字典与标识，便于后续保存、比较和绘图。
第4步真实执行当前 BasicAgent 并保存逐步反馈。
第5步先以任务初态与真实物理步骤重建经验图，再读取理论图作比较。
重建仅使用真实动作及前后 `progress` 差分识别成功的 Pickup / Deliver，
不从 Agent 的绑定动作、候选、SR 或理论图补边。逐步日志只含动作、
前后状态、成本、奖励和终止标志。理论图按进度和位置保留节点，SR 成本直接附在宏边上；
实际状态变化仍只来自环境，建图不会修改环境。

经验图也按“进度＋位置”识别节点，只保留真实出现的状态与宏边；
每次执行的步数、成本和奖励由原始日志累计，理论数据不参与补边。
跨任务汇总另将位置合并为纯进度投影，不把不同任务的格子编号当成同一空间状态。
第6步的 `cognitive_map.png` 只显示所有任务的纯进度投影，三列依次为 Theory、Observed、Diff；
边均为 CollectItem／DeliverItem，图中不再另画单个任务的位置状态。
单题有限重复的完整图覆盖率与跨任务投影覆盖率统计范围不同，不能直接等同。
未观察到的合法边表示真实执行覆盖不足；理论图不能补入观察图。
认知图绘制只读取已有摘要，不重新运行 Agent，也不把理论边补入观察图。
具体任务的完整带权搜索图和同题双束宽轨迹由第1步单独生成，第6步不会覆盖它们。

新固定地图的默认批次为1,000题×3次，共3,000局、104,451个物理步，全部完成；非法边为0。
共同进度投影27节点／54边全部恢复。此覆盖率不表示每题含位置的完整图均被观察。

完整搜索中的并列选择也会消耗随机数。默认束宽 1 的选择规则保持，
不代表相同种子下的全部轨迹与原局部选择实现逐步相同；更新算法后需从第2步重新执行，
让理论图、真实日志、比较摘要与图片对应同一版本。

以下为旧地图下的历史核验记录，不能作为当前固定布局的执行步数或覆盖结果。
当时按层束搜索通过 219 项测试，包含同层全部展开、同层目标剪枝和跨深度最低成本目标的反例核验。
默认束宽 1 的 108 局、3,556 个物理步与算法调整前完全一致；这些是更换上述默认反例前的回归记录。

以下是本次按层束搜索调整前的“进度＋位置”带权图版本核对，有 216 项测试通过。测试独立枚举 90 条合法事件顺序，
核对标准任务的 55 个位置节点、102 条加权边，以及不剪枝搜索的最小累计成本。
原 1,000 个任务的位置、配对与目标保持一致，重新执行的 3,000 局全部完成，
共 110,202 个物理步，真实日志与改动前逐局一致；18,000 次宏动作审计全部通过，非法节点和边均为 0。
共同进度投影覆盖全部 27 个节点、54 条边和 90 种事件顺序。
逐题完整位置图则观察到 8,585/55,000 个节点、7,829/102,000 条边；
每题 3 次执行只覆盖完整规划图的部分分支。理论、经验数据和两张图已按当前接口重新生成。

## 五、小规模运行

下面只在临时目录保存3题×2次的结果，不覆盖正式数据和图片：

```bash
python script/basic_agent/step3_generate_tasks.py --tasks 3 --repeats 2 --data-dir /tmp/basic_agent_demo
python script/basic_agent/step2_theory.py --data-dir /tmp/basic_agent_demo
python script/basic_agent/step4_collect_trials.py --data-dir /tmp/basic_agent_demo
python script/basic_agent/step5_reconstruct_map.py --data-dir /tmp/basic_agent_demo
python script/basic_agent/step6_plot.py --data-dir /tmp/basic_agent_demo --figure-dir /tmp/basic_agent_demo_figures
```

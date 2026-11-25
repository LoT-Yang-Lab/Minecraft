# 配送环境、基础表征与三类 Agent

## 1. 职责与依赖

环境直接接受物理动作。BasicAgent 继承 BaseAgent，ObjectAgent／LocationAgent 继承 BasicAgent，
每个实例各持有自己的 `Representation`，
由它组合 PDDL 符号表征与 MDP 空间模型；Agent 根据表征决定目标、程序和行动。

| 模块 | 内容 |
|---|---|
| [environment/env.py](environment/env.py) | `Action`、`State`、`StepRecord`：动作、状态与记录；`RoomMap`：地图；`Problem`：任务；`DeliveryEnv`：物理执行、奖励与终止。`State` 为普通字典 |
| [environment/visualization.py](environment/visualization.py) | `plot_delivery`：读取真实记录绘制任务和轨迹 |
| [agents/representation.py](agents/representation.py) | `ActionSchema`、`GroundAction`、`Domain`、`SpatialMDP`、`Representation`：显式符号规则、SR 与任务表征组合 |
| [agents/base.py](agents/base.py) | `BaseAgent`：持有表征、成本与随机流，提供通用束搜索，执行基础绑定动作并处理物理反馈 |
| [agents/basic.py](agents/basic.py) | `BasicAgent`：按进度和玩家位置构建带 SR 边成本的认知图，搜索后执行首边 |
| [agents/object.py](agents/object.py) | `ObjectAgent`：Package／Batch 程序 |
| [agents/location.py](agents/location.py) | `LocationAgent`：区域／房间程序 |

`cognitivemap.environment` 导出 `Action`、`Problem`、`State`、`StepRecord`、`RoomMap`、`DeliveryEnv`、`plot_delivery`。
`cognitivemap.agents` 导出 `ActionSchema`、`GroundAction`、`Domain`、`SpatialMDP`、`Representation`、`BaseAgent` 和三个具体 Agent。
根包 `cognitivemap` 仅保留说明，不汇总公共导出；按环境与 Agent 分别导入，不提供旧模块路径的兼容层。

`DeliveryEnv` 不导入 Agent 或 Domain，也不保存导航目标、程序、区域承诺。
三个 Agent 通过共同基类 `BaseAgent` 复用执行过程；表征、随机流和记录均属于各自实例。
Agent 与 Representation 均不持有环境对象；`act(state)` 返回动作，`observe(record)` 接收真实反馈。

## 2. 任务与物理动作

`Problem` 保存独立的 `initial_state`、`goal`、`matches`。配对属于任务事实，默认
`a→goala、b→goalb、c→goalc`；`matches` 可指定其他配对。RoomMap 单独描述空间。

```python
{
    "player_pos": 34,
    "item_positions": {"a": 22, "b": 64, "c": 61},
    "target_positions": {"goala": 10, "goalb": 82, "goalc": 40},
    "progress": {"a": 0, "b": 0, "c": 0},
}
```

进度 0／1／2 表示未取、背包中、送达。取件后地图位置为 `None`，移动只改变玩家位置；
交付后物品位置写回匹配目的地。目标位置在单局内固定，但仍包含在观察中。
房间归属、区域归属与地图连接不重复写入动态状态。

`DeliveryEnv.reset(problem)` 检查配对字段、格子有效性和物品进度一致性，再复制初态并清空记录与累计反馈。
环境允许玩家、物品和目的地位于任意地图格子，也能用合法的中途状态开始任务。
当前实验的“玩家固定 L0 中心、对象位于外围”由各 Agent 的任务生成脚本规定。

物理动作类型只有六种：`UP、DOWN、LEFT、RIGHT、PICKUP、DELIVER`。
同格可能有多个物品，因此取送动作带明确的 `item`：

```python
from cognitivemap.environment import Action

env.step(Action("UP"))
env.step(Action("PICKUP", item="a"))
env.step(Action("DELIVER", item="a"))
```

不需要先启动任何逻辑操作。环境检查当步物理合法性；非法动作抛错且不提交状态或计费。
固定地图使用 29×35 的二维展示网格，十个 3×3 房间共 90 个可行走格子；其余格子不可通行。
中央 L0 位于 `(row=14, col=17)`，中心格编号为 34。三个区域内各有三个互相连接的房间；
L0 分别连接 L1、L4、L7，跨区域连接为 L2—L6、L3—L8、L5—L9，每个房间恰有三个相邻房间。
十五对门按指定方向键一步传送，展示坐标跨度不计入步数；图中同色外侧门边线表示一对门。
RoomMap 的 `actions(position)` 返回合法方向字符串，`move(position, direction)` 返回落点。
地图保存实际的一步移动关系；测试需要的最短路线由测试目录独立计算。
区域只作为静态归属信息，环境不会阻止玩家离开 Agent 选中的区域。

格子编号按二维行列排序生成。更换房间坐标或门连接后，旧任务、SR 成本、日志和图片均不能直接沿用：
固定任务应按房间与房内相对位置迁移，批量分析应从各目录的第3步重新生成，再依次运行2→4→5→6。

每步按动作前负载计费，成功拾取或交付各给 1 分：

\[
\ell_t=\sum_i\mathbf1\{p_t(i)=1\},\qquad
r_t=\mathbf1\{\text{成功取件或送件}\}-c_{\rm step}-c_{\rm item}\ell_t.
\]

默认每步成本 0.1、每件负载成本 0。导航到达本身不额外给奖。
`step()` 返回 `(state, reward, terminated, info)`，`info["record"]` 是独立的真实物理步快照。
完成判断由环境根据 `Problem.goal` 执行，默认全部物品进度为 2。

## 3. Representation：PDDL 符号表征与空间 MDP

`Representation(room_map, gamma=0.9, arrival_reward=1.0)` 将任务、符号规则与空间模型放在同一个明确入口下：

| 字段或方法 | 职责 |
|---|---|
| `problem` | 初始化为 `None`；绑定后通过 `Problem` 读取初态 `initial_state`、目标 `goal` 与配对 `matches` |
| `domain` | 初始化为 `None`；绑定任务时按其配对与地图创建 `Domain` |
| `mdp` | 初始化时创建 `SpatialMDP`，保存地图与空间计算缓存 |
| `set_problem(problem)` | 绑定本局任务并创建对应 Domain，保留已有 MDP／SR 缓存 |

Representation 不选择程序或目标，不保存执行日志、随机数生成器或程序 Q，也不接收环境引用。
同一 Agent 更换任务时复用其 Representation；执行上下文与学习参数由 Agent 自己管理。

```python
from cognitivemap.agents import Representation

representation = Representation(room_map, gamma=0.9, arrival_reward=1.0)
assert representation.problem is None
assert representation.domain is None
representation.set_problem(problem)
# 任务事实来自绑定的 Problem；基础候选不含高层程序名。
initial_state = representation.problem.initial_state
goal = representation.problem.goal
interactions = representation.domain.candidate_interactions(initial_state)
```

### 显式谓词、规则模板与绑定动作

`Domain(problem.matches, room_map)` 保存三个基础规则。`domain.schemas` 中的 `ActionSchema`
是尚未绑定对象的规则模板，字段为 `name`、`parameters`、`preconditions`、`add_effects`、`delete_effects`。
`domain.ground()` 代入具体对象后生成 `GroundAction`，它保存 `name`、`args` 及绑定后的前提和效果。

```python
domain = representation.domain
pickup_schema = domain.schemas["Pickup"]  # 含变量的规则模板。
pickup = domain.ground("Pickup", "a", "c22")  # 绑定动作 Pickup(a,c22)。
navigate = domain.ground("Navigate", "c34", "c22")
delivery = domain.ground("Deliver", "a", "c10")

facts = domain.facts(initial_state)
assert ("At", "agent", "c34") in facts
assert ("Uncollected", "a") in facts
assert domain.is_applicable(initial_state, navigate)
at_item = domain.result(initial_state, navigate)
assert domain.is_applicable(at_item, pickup)
carrying = domain.result(at_item, pickup)
assert ("Carrying", "a") in domain.facts(carrying)
```

`facts(state)` 从观察字典生成不可变的 `frozenset`，每个事实都是元组：

| 谓词 | 表示方式 | 来源 |
|---|---|---|
| `At` | `("At", "agent", "c34")`；物品与目的地同理 | 当前状态中的位置；背包中的物品没有地图位置 |
| `Matched` | `("Matched", "a", "goala")` | 本局任务配对 |
| `In` | `("In", "c22", "L1")`、`("In", "L1", "R1")`、`("In", "c22", "R1")` | 固定地图的房间与区域归属 |
| 进度 | `("Uncollected", "a")`／`("Carrying", "a")`／`("Delivered", "a")` | 每件物品的进度 0／1／2，三者互斥 |

事实集合是状态的符号视图，不额外维护一份可变世界。未出现的事实按封闭世界假设视为假。
独立使用 `Domain(matches)` 时可以省略地图，此时事实中不包含 `In`；Agent 的 Representation 会传入地图。

| 方法 | 功能 |
|---|---|
| `ground(name, *args)` | 绑定规则参数与效果；不检查当前状态，也不执行动作 |
| `is_applicable(state, action)` | 检查绑定动作的全部前提是否成立 |
| `result(state, action)` | 按 $(s\setminus\mathrm{Del})\cup\mathrm{Add}$ 计算符号后继，返回独立状态字典供规划与理论分析；调用方保证前提成立 |
| `candidate_interactions(state)` | 列出基础 Pickup／Deliver 绑定候选；远处候选仍需导航，不表示当前即可执行 |
| `is_goal(state, goal)` | 判断当前或预测状态是否达到任务目标 |

前提检查与后继计算都使用同一份规则定义。Python 的 `Deliver(item,cell)` 根据 `matches[item]`
确定目的地，再将 `Matched(item,destination)` 与 `At(destination,cell)` 绑定进前提；
这是文档 `Deliver(i,h,z)` 的任务特化，不搜索目的地，也不省略配对检查。
Navigate 只绑定起点、终点；区域与负载由执行上下文提供，区域候选约束和区域 SR 负责区域执行限制。

BasicAgent 根据基础候选组织 CollectItem／DeliverItem 目标；高层程序名保留，基础取件动作统一叫 Pickup。
真实执行在绑定动作开始时检查一次符号前提，不调用 `result()` 修改盘面。
Navigate 由多个方向动作实现，Agent 观察到真实位置到达后结束；Pickup／Deliver 各对应一次真实交互，
只有环境反馈确认成功才推进程序。同格 Navigate 零步结束。

### 空间 MDP 与 SR

`SpatialMDP` 直接承接原有空间 SR 数值计算。参考策略在合法移动方向上均匀随机：

\[
M=(I-\gamma T)^{-1},\qquad h(z',g)=M(z',g)/M(g,g).
\]

`action_values(position, target, step_cost, item_cost, load, region="all")` 用于查询文档中的单目标 Q 分数。
在正到达奖励、非负成本下，该分数随 h 严格递增，所以实际方向选择直接比较 h，最大值并列均分。
`action_probabilities(position, target, region="all")` 无需接收成本或负载；相对容差为 `1e-12`，避免远目标数值抵消。
内部到达奖励不会加入环境 reward 或程序 Q 的学习。

`expected_steps(target, region="all")` 按实际执行策略解吸收链：

\[
d_g(g)=0,\qquad d_g(z)=1+\sum_a\pi(a\mid z,g)d_g(z_a).
\]

`expected_cost(position, target, step_cost, item_cost, load, region="all", interaction_steps=0)`
把这份策略期望步数换算成成本；`interaction_steps` 默认是 0，Basic 构建每条取送边时传 1。
因此在给定任务下，每条取送边的期望成本为

\[
c(e)=(c_{\rm step}+c_{\rm item}\ell)\,[d_g(z)+1].
\]

末尾 1 是交互一步，不包含成功交互奖励或内部到达奖励。
每条边使用源节点中的玩家位置和背包负载，在建边时立即计算并保存成本。
相同物品进度若对应不同玩家位置，就属于不同搜索节点；不同任务可以生成不同的带权图。
不以地图最短距离替代 SR 策略期望步数。
全图与区域矩阵跨任务复用；期望步数仅按 `(target, region)` 缓存。
成本和负载在上述工作成本公式中使用，不重复计算相同的导航步数。

## 4. BaseAgent 与三个具体 Agent

`agents/base.py` 定义共同基类 `BaseAgent`。它创建 `Representation`，保存成本参数、随机流、当前 `ground_action`、
待执行绑定动作队列、反馈与调用日志。它只识别 Navigate／Pickup／Deliver：Navigate 用 SR 逐步输出方向，
Pickup／Deliver 各输出一次对应的物理交互，再依据真实反馈判断完成。
BaseAgent 不定义 CollectItem／DeliverItem，不筛选取送目标，也不默认将 Navigate 与某个交互组合。
表征描述任务与空间知识，基类负责使用这些知识执行子类给出的绑定动作。
基类另提供 `search(graph, start, goals, beam_width=1)`：
调用方传入带权邻接表、起点和目标节点集合，搜索直接读取边中的后继与成本，
不接收回调、独立成本表或路径位置上下文，也不计算 SR。
基类不定义取送程序，也不替子类生成默认任务图、目标或成本。

继承关系是 `BaseAgent → BasicAgent → ObjectAgent／LocationAgent`。
BasicAgent 加入 CollectItem／DeliverItem、带权认知地图构建和 Navigate＋交互展开，
在开局及每次成功交互后调用共用搜索。
Object／Location 复用这些内部取送子程序，并覆盖自己的顶层 `_plan()` 和合法展开；
其独立可选程序仍分别只有 Package／Batch 和 WorkInRegion，继承不增加顶层 CollectItem／DeliverItem 选项。
三类 Agent 均用各自的带权图调用同一共用搜索；差异由合法建图规则和目标节点集合表达。

三个子类通过 `refinements(state, context)` 枚举允许的展开，通过 `_plan(state)` 选择一段绑定动作列表，保留自身程序约束。
BaseAgent 不默认选择具体程序；`_plan()` 必须由子类实现。Basic 直接使用基类的无学习终局结算，
Object／Location 分别管理程序选择、Q 和学习上下文，并实现自己的终局更新。
`refinements` 不抽样，也不把贪心偏好当成合法性约束。

表征统一通过 `agent.representation.problem`、`agent.representation.domain`、`agent.representation.mdp` 访问。

公共入口：

| 方法 | 功能 |
|---|---|
| `reset(problem)` | 调用 `representation.set_problem(problem)` 绑定本局任务，清执行上下文，保留空间缓存、已学参数与随机流 |
| `act(state)` | 返回一个物理动作；同一步尚未反馈时重复调用返回同一动作 |
| `observe(record)` | 消费一次真实反馈，确认 schema 完成，包含最后交付 |
| `search(graph, start, goals, beam_width=1)` | 按宏动作深度逐层束搜索，累加 SR 边成本，返回 `path` 四元边元组列表和总 `cost`，不执行动作 |
| `finish_trial(learn=True)` | 基类只做无学习终局结算；Object／Location 按各自规则更新，重复调用不重复学习 |

搜索按图边数分层：Basic／Package／Batch／Location 的一边均是一次 CollectItem 或 DeliverItem。
一轮展开当前层全部非目标候选路径，合并下一层的所有候选，
再按累计 SR 成本保留最低的 `beam_width` 条路径，不混合不同深度剪枝。
`heapq` 只用于同层选取前 B 条；并列按相对容差 `1e-12`、绝对容差 0 判定并均匀随机。
刚到达目标的候选也须先通过所在层的束宽筛选；被保留后单独保存，不再扩展，也不占后续层的活跃束宽。
搜索结束后返回已找到的最低成本目标路径。
正整数指定束宽。`None` 表示在当前有限有向无环图中按层不剪枝，收集各深度的目标路径后选取全局最低累计成本。
默认束宽 1 在当前图边尺度上做局部成本比较；更大有限束宽仍不保证全局最优。
前沿保留候选路径，不用 visited 集合按节点合并；不同的到达路径仍可分别参与束宽剪枝和并列选择。

### BasicAgent

Basic 的程序是 CollectItem／DeliverItem，每个程序展开为 Navigate＋Pickup／Deliver。
开局和每次成功交互后，调用 `graph = build_cognitive_map(state)`，
从真实当前进度与位置展开可达的宏动作边界状态；满足任务目标的节点不再扩展。
建边时立即由 SR 计算源位置至目标位置的期望成本，搜索随后直接使用这张带权图规划完整序列。
实际只执行序列的首边，目标在导航途中保持；交互完成并收到真实反馈后重新建图与搜索。
Basic 继承基础动作执行方法与无学习结算；取送目标和程序的合法展开、选择由 Basic 定义。
它没有程序 Q，也不学习。构造参数 `beam_width=1` 设置执行时的搜索束宽；
`agent.planning` 保存最近一次搜索得到的完整 `path` 和总 `cost`，`decisions` 仅记录实际选择执行的首边。

执行流程按以下顺序推进：

1. `reset(problem)` 绑定任务，清空本局队列、反馈与决策记录，保留表征和空间缓存。
2. `act(state)` 在绑定动作队列为空时调用 Basic 的 `_plan(state)`；后者调用 `build_cognitive_map` 得到带权图，再搜索完整计划。
3. `_plan` 取搜索首边，交给 `_start_work(state, candidates, selected)` 绑定目标、展开 Navigate＋交互并记录决策；不会再用局部贪心覆盖搜索结果。
4. Base 的 `act` 依次执行这两个 `GroundAction`，每次只返回一个真实物理动作。
5. `observe(record)` 读取真实反馈确认完成。导航完成后继续交互；交互完成、队列清空后，下一次 `act` 再调用 `_plan`。

| BasicAgent 方法 | 功能 |
|---|---|
| `work_targets(state)` | 根据 Domain 的基础候选组织 CollectItem／DeliverItem 目标；Location 另附加房间与区域 |
| `refine(domain, state, target)` | 静态方法：将一个取送目标展开为 Navigate＋Pickup／Deliver 的绑定动作列表；只查询，不抽样、不修改状态或日志 |
| `build_cognitive_map(state)` | 从实际当前状态展开可达的“进度＋玩家位置”节点；每条宏边构建时立即计算 SR 成本，返回带权邻接表 |
| `_start_work(state, candidates, selected)` | 私有共同入口：接收已经选定的目标，统一设置执行上下文、调用 `refine` 并记录 `decisions`，不重新选择目标 |

运行时认知地图采用邻接表，节点是 `(进度元组, 玩家位置)`，
边是 `(程序名, 物品名, 后继节点, 成本)`。物品顺序按名称排序：

```python
graph = agent.build_cognitive_map(state)
items = sorted(state["progress"])
start = (tuple(state["progress"][item] for item in items), state["player_pos"])
program, item, successor, cost = graph[start][0]
# successor 是 (更新后的进度元组, 物品或目的地所在格子)。
```

同一物品进度在不同位置可能有不同后续成本，因此这些情况在图中分别保存。
只展开当前初态可达且目标尚未完成的状态，不枚举与本局无关的格子组合。
每条边成本直接通过 `SpatialMDP.expected_cost` 计算，负载取源进度中 1 的个数；
后继位置是对应物品或目的地的格子，目标节点的邻接表为空。

三个物品且目标为全部送达时，搜索可以直接写为：

```python
goals = {node for node in graph if node[0] == (2, 2, 2)}
plan = agent.search(graph, start, goals, beam_width=agent.beam_width)
```

结果的 `path` 保存图中的四元边，`cost` 是这些边成本的总和。
将搜索图只按进度合并，才得到用于跨任务汇总的纯进度投影。
标准三物品、全未取到全送达的投影有 27 个节点、54 条边、90 条合法事件顺序；
这些数值不代表带位置搜索图在任意布局下的规模。

`BasicAgent.refine(domain, state, target)` 是取送程序展开的统一入口，调用时显式传入 Domain，
无需为这次展开创建 Agent 或 SR。实际选择后的执行计划、三个 Agent 的 `refinements()` 合法展开查询，
都调用同一定义。只有选定具体宏动作、准备执行时才绑定导航起终点；
Basic 建图只记录宏动作、后继和 SR 成本，不预先构造待执行的导航动作。
`step2_theory.py` 复用返回的带权图导出理论图，不独立定义另一套连接或成本。
程序约束和目标选择仍由各 Agent 决定。
分析导出层将邻接表转换为便于保存和绘图的 `id`、`nodes`、`edges` 等字段；
这些可读描述只属于分析文件，不进入运行时认知图或搜索路径。

### ObjectAgent

开局一次 softmax 选择 Package／Batch。Package 完成同一物品取送后换下一件；Batch 全取完再全送。
两个共享 Q 跨任务保留、整局冻结。两种程序各自建立 `(进度元组, 玩家位置)` 带权图，
调用 `BaseAgent.search` 搜索到任务目标，构造参数 `beam_width=1` 控制束宽；`None` 表示不剪枝。

| ObjectAgent 方法 | 功能 |
|---|---|
| `build_package_cognitive_map(state)` | 单独构建 Package 图：每边一次CollectItem或DeliverItem；有携带物品时只允许送件，否则才允许取新件 |
| `build_batch_cognitive_map(state)` | 单独构建 Batch 图：每边完成一次 CollectItem 或 DeliverItem；仍有未取物品时只允许取件 |
| `build_cognitive_map(state, schema=None)` | 只分派到指定或本局已选程序的建图方法，不合并两种建图规则 |

三个建图入口均为纯查询：不选择顶层程序、不抽样、不修改执行状态、Q 或日志。
所有边使用同一单段SR成本：源位置到目标的导航加一次交互，负载取源进度中1的个数。
Package有携带物品时只生成这些物品的DeliverItem边；没有携带物品时才生成CollectItem边。
标准全未取初态至多携带一件，故取i后只能送i，约束由进度表达，不额外记录上一动作。
初态已有多件携带物品时先送完它们；若任一交互后已满足整个任务目标，后继节点不再展开。
默认B=1比较下一次交互成本，Package取件选择不会提前计入送件段；更大束宽可保留后续成本更低的候选。

实际执行只采用搜索首边；开局及每次尚未终止的真实交互后重搜，标准六次交互任务共调用搜索6次，
导航和交互从当前反馈状态重新绑定。
`planning`保存最近完整搜索计划；`decisions`每次CollectItem／DeliverItem记一条，候选`cost`就是对应搜索边的单段成本，
不重复保存`search_cost`；新搜索决策保留`replanned=True`。
标准六对象格子互异且全未取到全送达时，Package位置图25节点／27边、进度投影20节点／24边，共6种合法顺序；
Batch位置图25节点／36边、进度投影15节点／24边，共36种合法顺序。两种程序的完整搜索计划均有6条边。

终局仅更新选中程序：

\[
Q_{n+1}(g)=Q_n(g)+\alpha\left[\sum_t r_t-Q_n(g)\right].
\]

这里用真实反馈总和，不做时长平均，没有 bootstrap。测试 `learn=False` 不更新。
Package原成对搜索版本的执行与策略支持结果须按单次交互规则重跑；下文既有回归数值仅说明当时版本。

### LocationAgent

顶层在有当前工作的 R1／R2／R3 中按冻结 Q 选择区域。区域外接近使用全图导航；
进入后由空间模型过滤区域外方向。房间承诺只限制交互目标，不改变物理地图。

首目标决定目标房间，第一次成功交互才建立房间承诺。房间当前工作清空后才能换房间；
区域工作清空后返回顶层。新取件可以重新激活旧房间／旧区域的送件工作。

构造参数 `beam_width=1` 设置束宽；Location 与 Basic／Object 复用 `BaseAgent.search`。
运行图节点为 `(进度元组, 玩家位置)`，每条边为一次 CollectItem 或 DeliverItem，
并在建边时保存按当前区域导航规则计算的 SR 单段成本，包含导航和末尾一次交互。
图只允许区域内的交互目标；区域调用开始时没有房间承诺，首次交互后沿其目标房间展开，
该房间仍有动态 HasWork 时必须先清空，再选择本区域其他房间。
实际承诺由首次成功交互建立，导航途中不提前改变房间承诺。

搜索终点为任务目标或当前区域无动态 HasWork；后继进度决定当前可取件与可送件工作，
取件新启用的区域内送件也必须处理，不能仅把建图起点的候选当作固定完成清单。
初始物品位置、目的地位置和进度足以推得本次调用内可产生的工作，终点仍用动态 HasWork 表达。
每次成功交互后从真实状态重新建图与搜索，`planning` 保存完整计划，只执行首边；
区域未清空时保留当前区域，不重新按 Q 选择。候选日志的 `cost` 是对应单条搜索边的成本。

`region_calls` 保存每次调用的 `[start_step,end_step)` 区间，从接近区域前开始。
终局按这些区间累计真实反馈，同区域回访先累加、每个使用过的区域只更新一次：

\[
R_n(R)=\sum_{t\text{属于R的调用}}r_t,\qquad
Q_{n+1}(R)=Q_n(R)+\alpha[R_n(R)-Q_n(R)].
\]

每个物理步归属一次，内部基础 schema 不重复累计。最后一次交付先 observe，finish_trial 再关闭末调用。

## 5. 运行与日志

```python
import json
from pathlib import Path
from cognitivemap.environment import DeliveryEnv, Problem, RoomMap
from cognitivemap.agents import BasicAgent

folder = Path("data/maps/rooms_pddl_001")
room_map = RoomMap(json.loads((folder / "grid_layout.json").read_text()))
problem = Problem.from_file(folder / "problem.json")
env = DeliveryEnv(room_map, step_cost=0.1, item_cost=0.0)
agent = BasicAgent(room_map, step_cost=0.1, item_cost=0.0, seed=0, beam_width=1)
state = env.reset(problem)
agent.reset(problem)
# 显式访问 Agent 的任务、符号规则与空间模型。
representation = agent.representation
domain = representation.domain
mdp = representation.mdp
while not env.terminated:
    state, reward, done, info = env.step(agent.act(state))
    agent.observe(info["record"])
agent.finish_trial(learn=False)
```

环境与 Agent 的成本参数显式传入；当前分析两者一致。更换任务同时 reset 两者。
`env.save(directory)` 保存地图、问题、真实 trace。StepRecord 只有 index、state、action、next_state、cost、reward、terminated；
action 序列化为 `{"kind":...,"item":...}`。

Agent 独立保存 `decisions`、`action_schemas`，学习型 Agent 另存顶层选择及学习结果，Location 另存 `region_calls`。
基础 schema 调用记录为 name、args、start_step、end_step、region，区间也是半开区间；同格导航可为零长度。
这些标签用于解释真实行为，不能用于补出未执行的经验边。

## 6. 示例与认知地图分析

无 Agent 的直接动作示例：`script/run_task.py`。三类 Agent 各保留六个编号脚本：

| 编号 | 功能 |
|---|---|
| 1 | 固定参数真实执行与轨迹 |
| 2 | 独立枚举理论图 |
| 3 | 任务生成 |
| 4 | 真实执行与记录 |
| 5 | 从日志重建并比较 |
| 6 | 只读取分析结果画图 |

批量首次顺序仍为 **3→2→4→5→6**，已有任务可直接从 2 开始重算。
理论图保留全部合法展开，经验图用物理动作与进度变化恢复交互。Object 的经验程序仍按真实完整事件序列辨认。
Object主图只画理论：Package为一行两列，左侧Paired为8节点／12条橙色边，只在显示时合并同件取送；
右侧Expanded在完整基础规则27节点／54边背景上突出Package的20个活跃节点／24条合法边。
Batch为单面板，在相同背景上突出15个活跃节点／24条合法边。Expanded与Batch均用蓝色CollectItem（0→1）、橙色DeliverItem（1→2）；
浅灰节点与边表示基础规则允许、当前程序未启用的部分，不表示观察匹配或缺失。
Location 从真实调用日志读取区域身份和边界，并用该区间的物理转移与反馈恢复经验边。
离线理论文件不参与行为采样，也不能填补经验图中的缺失边。

Basic 分析中，第2步复用 `BasicAgent.build_cognitive_map()` 导出当前任务的带权理论图；
第4步实际执行当前 BasicAgent；第5步只用真实日志重建经验图，再与理论比较；
第6步只读取 `data/basic_cognitive_map/summary.json` 画进度认知图，不读取具体任务或轨迹，不额外运行 Agent。

任务数据保存在 `data/basic_cognitive_map/`、`data/object_cognitive_map/`、`data/location_cognitive_map/cyclic/`。
`figures/basic_agent/` 只保留三张 PNG：第1步生成同题的 `example_search_graph.png` 和 `task_trajectory.png`，
第6步生成 `cognitive_map.png`；两入口互不覆盖。
搜索图保留默认任务完整的55节点、102条加权边及最优／B=1／B=10路径，标题含任务名称；
任务轨迹图固定为三列：初始任务、B=1真实轨迹、B=10真实轨迹，下方分别显示两次执行的事件时间线。
新示例B=1为41步、B=10为38步；两次执行使用相同任务、种子与成本，路径和成本读取各自真实日志。
CLI主束宽仍控制主运行日志，不改变轨迹图中固定的双束宽对照。
Basic 的认知图只画所有任务的纯进度投影，三列为 Theory、Observed、Diff。
边均为 CollectItem／DeliverItem，经验图只统计真实执行出现的节点与宏边；
物理步数、实际成本和收益由原始日志累计，不用理论边补充经验记录。
Object 图片分别写入 `figures/object_agent/package/`、`batch/`，每个目录三张PNG：
`cognitive_map.png`、`example_search_graph.png`、`task_trajectory.png`。
第1步在同一个任务上分别固定两种程序、保持成本和种子相同，真实执行 B=1／B=10／不剪枝方案，
保存各自完整位置带权图及三列任务轨迹图；最优性限于对应程序约束。
轨迹图并列显示同题B=1与B=10，两次执行使用相同程序、Q初值、种子和成本，各有独立事件时间线。
默认任务与Basic的不对称示例相同，主束宽默认1；固定程序对照要求beta>0，默认不学习。
示例数据分别保存在 `data/object_delivery_run/package/`、`batch/`，包括执行日志、比较JSON和 `search_graph.json`。
第6步调用 `plot_theory`，仅以 `display_projections.json` 中已保存的 `theoretical_edges` 作为程序图输入；
不重算训练、真实执行或经验分析，也不覆盖第1步的搜索图与轨迹。
观察与差异分析数据继续保留，主图不展示。认知图使用批量分析已保存的理论投影；搜索图与轨迹属于单题示例，两种数据范围分开。
Location 图片目录仍保留 `task_trajectory.png` 与 `cognitive_map.png`。第1步任务轨迹图同样为初始任务、B=1与B=10三列，
区域和首个房间按各自真实运行标注；双束宽记录写入`comparison_trials.json`，主日志与认知图仍对应CLI主运行。
`--no-plot`只执行主运行，不额外采集双束宽对照。第1步单题认知图为一行三列：
左列在27节点／54边的浅灰基础背景上突出本题全部合法C／D子图，Collect蓝色、Deliver橙色；
中列与左列的节点、边、坐标及浅灰背景完全相同，仅将活跃边按动作交互目标所属区域着色，R1绿色、R2蓝色、R3橙色；
右列为完整WorkInRegion区域调用理论图，使用相同区域配色。三列均显示全部合法理论边，不读取实际路径。
第6步批量认知图仍以两行分别显示完整交互投影与区域调用投影。
区域调用投影的一条边跨越完整 WorkInRegion，时间尺度不同于当前运行图的一次 C／D 搜索边。
当前三个 Agent 的批量任务均应从新地图重新生成并执行；最新覆盖数值读取各自数据目录的 `summary.json`。

研究定义见 `docs/note/normative-agent.md`，其中说明了当前 Python 的谓词、动作绑定及执行上下文对应关系。
程序选择、SR公式、奖励与学习规则仍按该文档执行。`.pddl` 文件仅保留为形式化参考，不由环境加载。

## 7. 结果核对

当前固定地图的批量分析已从任务生成开始完整重跑，默认束宽为1，分析关闭学习：

| Agent | 独立任务与重复 | 完成局数 | 真实物理步数 |
|---|---|---:|---:|
| Basic | 1,000题 × 3次 | 3,000 | 104,451 |
| Object | 1,000题 × 3次 | 3,000 | 115,194 |
| Location | 100题 × 10次 | 1,000 | 41,949 |

全部任务完成，非法边均为0，真实选择均符合对应策略支持。
Basic共同进度投影恢复27节点／54边；Object两种程序的共同进度投影与Location两个层次的共同投影均达到100%覆盖。
Object实际选择Package共1,520局、Batch共1,480局，分别观察到全部6种与36种合法事件顺序。
上述100%指跨任务共同投影；各题含具体位置的完整图仍有未观察分支，不能称为完整位置图全覆盖。

### 历史核对

以下为旧地图与此前实现的历史核对记录，不能作为当前固定地图的执行结果。
当前任务、理论成本与真实执行已按新地图重建，最新统计读取各 Agent 数据目录的 `summary.json`。
当时配送流程通过257项测试。Object的独立枚举核对了Package的6种取送顺序、
Batch 的36种先取后送顺序，以及分段负载成本、部分初态与目标、重新规划边界。
保持原1,000个任务的布局、配对和起点不变，按新 Object 规则重跑的3,000局全部完成，
共120,537个物理步；18,000次取送决策的程序约束与策略支持审计全部通过，非法边为0。
Package的运行进度投影恢复20节点／24边、显示压缩8节点／12边，Batch恢复15节点／24边，均无缺失或额外边。
这些汇总覆盖不代表每个具体任务的完整位置图都被观察到。

此前 Basic 按层束搜索的新增反例验证必须先展开同层全部候选再筛选，
并覆盖目标候选的本层剪枝、已完成路径不再扩展及跨深度最低成本终点选择。
当时默认束宽 1 的 108 局、3,556 个物理步的执行与学习记录与算法修改前完全一致；
当时的 Basic 默认反例中，束宽 1 实际为 49 步、成本 4.9；束宽 10 实际为 33 步、成本 3.3，
与同图不剪枝穷举得到的唯一最优序列一致。示例图同时标出最优、束宽 1 与束宽 10 的路径。

以下是本次按层束搜索调整前的“进度＋位置”带权图版本核对，配送流程有 216 项测试通过。
测试独立枚举 90 条合法顺序，核对标准任务的 55 个位置节点、102 条 SR 加权边，
以及不剪枝搜索的最小总成本；另覆盖同进度不同位置、源状态负载、部分初态与目标、
堆并列与束宽截断、真实日志重建和完整图／进度投影的显示边界。
三类 Agent 共 108 局、3,556 个物理步的动作、状态、成本、奖励、候选与选择日志、
程序／区域承诺和 Q 更新均与改动前完全一致。
原 1,000 个任务保持相同位置、配对和目标，重新执行的 3,000 局全部完成，
共 110,202 个物理步，真实日志与改动前逐局一致；18,000 次宏动作审计全部通过，非法节点和边均为 0。
共同进度投影覆盖全部 27 个节点、54 条边和 90 种事件顺序；
逐题完整位置图只观察到 8,585/55,000 个节点、7,829/102,000 条边。
每题 3 次执行并不覆盖完整图的所有分支，分析数据与两张图均已按当前接口重新生成。

下表记录既有职责拆分的历史核对：以提交 `967bf62` 的代码与当时保存的数据为基线，使用同一批任务、参数和随机种子重跑：

| Agent | 执行局数 | 物理动作数 | 与重构前比较 |
|---|---:|---:|---|
| Basic | 3,000 | 110,314 | 全部一致 |
| Object | 3,000 | 120,588 | 全部一致 |
| Location | 1,000 | 42,898 | 全部一致 |

比较包含逐步动作、前后状态、成本、奖励、理论图、经验图和覆盖率。
旧 `Collect` 对应新 `Pickup`；交付目的地改从任务配对读取；这些表示变化经过明确映射后比较。
另有 72 组对照覆盖不同随机种子、负载成本、非零初始 Q 和连续学习，执行与更新结果全部一致。
此前 Representation 重构另用同任务、参数和随机种子对照 108 局、3,564 个物理步，包含学习与后续任务，执行与更新结果与当时基线全部一致。
此前将基础动作执行与 Basic 取送程序分层后，190 项测试通过；108 局、3,564 个物理步的轨迹、决策、程序／区域承诺、回报和 Q 更新与当时基线全部一致。
配送流程的测试位于 `tests/delivery`，覆盖环境、表征、BaseAgent、三个具体 Agent 及认知地图；旧任务分类分析及其测试已清理。

“一致”指重构前后结果一致，不表示每个具体任务的有限采样已覆盖全部理论状态。
新日志只使用物理动作与独立的 Agent 调用记录；主流程脚本已迁移，旧格式日志需重新采集。
Basic 加入完整搜索后，搜索中的并列选择也会消耗随机数。默认束宽 1 的下一步选择规则保持，
但不能据此断言相同种子下的全部轨迹与旧实现逐步相同；以后修改搜索规则或日志格式时仍须重新执行批量分析。

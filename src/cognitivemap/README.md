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
| [agents/base.py](agents/base.py) | `BaseAgent`：持有表征、成本与随机流，执行基础绑定动作并处理物理反馈 |
| [agents/basic.py](agents/basic.py) | `BasicAgent`：定义取送程序、组织目标、B=1 比较与展开 |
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
    "player_pos": 40,
    "item_positions": {"a": 19, "b": 43, "c": 79},
    "target_positions": {"goala": 4, "goalb": 64, "goalc": 61},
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
十个 3×3 房间共 90 格，十五对门按指定方向键一步传送，展示坐标跨度不计入步数。
RoomMap 的 `actions(position)` 返回合法方向字符串，`move(position, direction)` 返回落点。
地图保存实际的一步移动关系；测试需要的最短路线由测试目录独立计算。
区域只作为静态归属信息，环境不会阻止玩家离开 Agent 选中的区域。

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
pickup = domain.ground("Pickup", "a", "c19")  # 绑定动作 Pickup(a,c19)。
navigate = domain.ground("Navigate", "c40", "c19")
delivery = domain.ground("Deliver", "a", "c4")

facts = domain.facts(initial_state)
assert ("At", "agent", "c40") in facts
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
| `At` | `("At", "agent", "c40")`；物品与目的地同理 | 当前状态中的位置；背包中的物品没有地图位置 |
| `Matched` | `("Matched", "a", "goala")` | 本局任务配对 |
| `In` | `("In", "c19", "L1")`、`("In", "L1", "R1")`、`("In", "c19", "R1")` | 固定地图的房间与区域归属 |
| 进度 | `("Uncollected", "a")`／`("Carrying", "a")`／`("Delivered", "a")` | 每件物品的进度 0／1／2，三者互斥 |

事实集合是状态的符号视图，不额外维护一份可变世界。未出现的事实按封闭世界假设视为假。
独立使用 `Domain(matches)` 时可以省略地图，此时事实中不包含 `In`；Agent 的 Representation 会传入地图。

| 方法 | 功能 |
|---|---|
| `ground(name, *args)` | 绑定规则参数与效果；不检查当前状态，也不执行动作 |
| `is_applicable(state, action)` | 检查绑定动作的全部前提是否成立 |
| `result(state, action)` | 按 $(s\setminus\mathrm{Del})\cup\mathrm{Add}$ 计算符号后继，返回独立状态字典供理论分析；调用方保证前提成立 |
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

每个候选下一段工作的期望成本为

\[
c(e)=(c_{\rm step}+c_{\rm item}\ell)\,[d_g(z)+1].
\]

末尾 1 是交互一步。默认 B=1 比较下一段成本，平手随机，不以地图最短距离替代 SR 策略期望步数。
全图与区域矩阵跨任务复用；期望步数仅按 `(target, region)` 缓存。
成本和负载在上述工作成本公式中使用，不重复计算相同的导航步数。

## 4. BaseAgent 与三个具体 Agent

`agents/base.py` 定义共同基类 `BaseAgent`。它创建 `Representation`，保存成本参数、随机流、当前 `ground_action`、
待执行绑定动作队列、反馈与调用日志。它只识别 Navigate／Pickup／Deliver：Navigate 用 SR 逐步输出方向，
Pickup／Deliver 各输出一次对应的物理交互，再依据真实反馈判断完成。
BaseAgent 不定义 CollectItem／DeliverItem，不筛选取送目标，也不默认将 Navigate 与某个交互组合。
表征描述任务与空间知识，基类负责使用这些知识执行子类给出的绑定动作。

继承关系是 `BaseAgent → BasicAgent → ObjectAgent／LocationAgent`。
BasicAgent 加入 CollectItem／DeliverItem、目标组织、B=1 目标比较和 Navigate＋交互展开。
Object／Location 复用这些内部取送子程序，并覆盖自己的顶层 `_plan()` 和合法展开；
其独立可选程序仍分别只有 Package／Batch 和 WorkInRegion，继承不增加顶层 CollectItem／DeliverItem 选项。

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
| `finish_trial(learn=True)` | 基类只做无学习终局结算；Object／Location 按各自规则更新，重复调用不重复学习 |

### BasicAgent

Basic 的程序是 CollectItem／DeliverItem，每个程序展开为 Navigate＋Pickup／Deliver。
开局和每次成功交互后比较全部合法目标的期望成本，目标在导航途中保持。
Basic 继承基础动作执行方法与无学习结算；取送目标和程序的合法展开、选择由 Basic 定义。
它没有程序 Q，也不学习。Object／Location 通过继承复用以下取送辅助方法：

| BasicAgent 方法 | 功能 |
|---|---|
| `work_targets(state)` | 根据 Domain 的基础候选组织 CollectItem／DeliverItem 目标；Location 另附加房间与区域 |
| `choose_target(state, candidates, region="all")` | 比较下一段 SR 期望成本，记录选择，返回 Navigate＋交互的绑定动作列表 |

### ObjectAgent

开局一次 softmax 选择 Package／Batch。Package 完成同一物品取送后换下一件；Batch 全取完再全送。
内部排序仍按下一段期望成本决定。两个共享 Q 跨任务保留、整局冻结。
终局仅更新选中程序：

\[
Q_{n+1}(g)=Q_n(g)+\alpha\left[\sum_t r_t-Q_n(g)\right].
\]

这里用真实反馈总和，不做时长平均，没有 bootstrap。测试 `learn=False` 不更新。

### LocationAgent

顶层在有当前工作的 R1／R2／R3 中按冻结 Q 选择区域。区域外接近使用全图导航；
进入后由空间模型过滤区域外方向。房间承诺只限制交互目标，不改变物理地图。

首目标决定目标房间，第一次成功交互才建立房间承诺。房间当前工作清空后才能换房间；
区域工作清空后返回顶层。新取件可以重新激活旧房间／旧区域的送件工作。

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
agent = BasicAgent(room_map, step_cost=0.1, item_cost=0.0, seed=0)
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
Location 从真实调用日志读取区域身份和边界，并用该区间的物理转移与反馈恢复经验边。
理论没有参与行为采样，也不能填补经验图中的缺失边。

任务数据保存在 `data/basic_cognitive_map/`、`data/object_cognitive_map/`、`data/location_cognitive_map/cyclic/`。
每个 `figures/{basic,object,location}_agent/` 只保留 `task_trajectory.png` 与 `cognitive_map.png`。
三列是理论、观察、差异；Object／Location 的两行分别是完整交互投影与文档压缩／区域调用投影。

研究定义见 `docs/note/normative-agent.md`，其中说明了当前 Python 的谓词、动作绑定及执行上下文对应关系。
程序选择、SR公式、奖励与学习规则仍按该文档执行。`.pddl` 文件仅保留为形式化参考，不由环境加载。

## 7. 结果核对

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
本次将基础动作执行与 Basic 取送程序分层后，190 项测试通过；108 局、3,564 个物理步的轨迹、决策、程序／区域承诺、回报和 Q 更新与整理前全部一致。
配送流程的测试位于 `tests/delivery`，覆盖环境、表征、BaseAgent、三个具体 Agent 及认知地图；旧任务分类分析及其测试已清理。

“一致”指重构前后结果一致，不表示每个具体任务的有限采样已覆盖全部理论状态。
新日志只使用物理动作与独立的 Agent 调用记录；主流程脚本已迁移，旧格式日志需重新采集。

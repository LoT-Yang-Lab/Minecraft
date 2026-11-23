# 配送环境、基础表征与三类 Agent

## 1. 职责与依赖

环境直接接受物理动作。Agent 持有自己的符号表征与空间模型，决定目标、程序和行动。

| 模块 | 内容 |
|---|---|
| [environment/env.py](environment/env.py) | `Action`、`State`、`StepRecord`：动作、状态与记录；`RoomMap`：地图；`Problem`：任务；`DeliveryEnv`：物理执行、奖励与终止。`State` 为普通字典 |
| [environment/visualization.py](environment/visualization.py) | `plot_delivery`：读取真实记录绘制任务和轨迹 |
| [agents/model.py](agents/model.py) | `ActionSchema`、`Domain`、`SpatialMDP`：Agent 内部的符号预测与 SR |
| [agents/base.py](agents/base.py) | `BaseAgent`：共同执行器 |
| [agents/basic.py](agents/basic.py) | `BasicAgent`：取送工作选择 |
| [agents/object.py](agents/object.py) | `ObjectAgent`：Package／Batch 程序 |
| [agents/location.py](agents/location.py) | `LocationAgent`：区域／房间程序 |

`cognitivemap.environment` 导出 `Action`、`Problem`、`State`、`StepRecord`、`RoomMap`、`DeliveryEnv`、`plot_delivery`。
`cognitivemap.agents` 导出 `ActionSchema`、`Domain`、`SpatialMDP`、`BaseAgent` 和三个具体 Agent。
根包 `cognitivemap` 仅保留说明，不汇总公共导出；按环境与 Agent 分别导入，不提供旧模块路径的兼容层。

`DeliveryEnv` 不导入 Agent 或 Domain，也不保存导航目标、程序、区域承诺。
`BaseAgent` 不持有环境对象；`act(state)` 返回动作，`observe(record)` 接收真实反馈。
三个具体 Agent 均继承 BaseAgent，复用基础 schema 执行、SR 与下一段成本比较。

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

## 3. 三个基础 action schema 与空间表征

`ActionSchema` 表示已绑定的符号动作：

```python
ActionSchema("Navigate", ("c40", "c19"))
ActionSchema("Pickup", ("a", "c19"))
ActionSchema("Deliver", ("a", "c4"))
```

`Domain(problem.matches)` 描述前提与预测效果：

- `applicable(state, action_schema)`：检查符号前提。
- `predict(state, action_schema)`：在副本上预测成功后的状态，用于规划及理论图。
- `targets(state)`：列出未取物品或已携带物品的取送目标，远处目标仍需导航。
- `is_goal(state, goal)`：判断内部预测是否达到目标。

真实执行不调用 `predict()` 修改盘面。Navigate 由多个方向动作实现，Agent 观察到真实位置到达后结束；
Pickup／Deliver 各对应一次真实交互，只有环境反馈确认成功才推进程序。同格 Navigate 零步结束。

`SpatialMDP` 直接承接原有空间 SR 数值计算。参考策略在合法移动方向上均匀随机：

\[
M=(I-\gamma T)^{-1},\qquad h(z',g)=M(z',g)/M(g,g).
\]

实际方向选择使用文档的单目标评分，最大值并列均分。内部到达奖励只用于导航读出，
不会加入环境 reward 或程序 Q 的学习。导航评分在首次到达值上使用相对容差 `1e-12`，避免远目标数值抵消。

`expected_steps()` 按实际执行策略解吸收链：

\[
d_g(g)=0,\qquad d_g(z)=1+\sum_a\pi(a\mid z,g)d_g(z_a).
\]

每个候选下一段工作的期望成本为

\[
c(e)=(c_{\rm step}+c_{\rm item}\ell)\,[d_g(z)+1].
\]

末尾 1 是交互一步。默认 B=1 比较下一段成本，平手随机，不以地图最短距离替代 SR 策略期望步数。
全图与区域矩阵和期望成本缓存跨任务复用。

## 4. 公共基类与程序扩展

BaseAgent 保存 `domain、mdp、action_schema`、待执行展开、反馈和调用日志，不规定独立的自主选择策略。
子类通过 `refinements(state, context)` 枚举允许的展开，通过 `_plan(state)` 选择一段基础 schema 列表。
`refinements` 不抽样，也不把贪心偏好当成合法性约束。

公共入口：

| 方法 | 功能 |
|---|---|
| `reset(problem)` | 接收本局任务，清执行上下文，保留已学参数与随机流 |
| `act(state)` | 返回一个物理动作；同一步尚未反馈时重复调用返回同一动作 |
| `observe(record)` | 消费一次真实反馈，确认 schema 完成，包含最后交付 |
| `finish_trial(learn=True)` | 成功终局结算，重复调用不重复学习 |

### BasicAgent

Basic 的程序是 CollectItem／DeliverItem，每个程序展开为 Navigate＋Pickup／Deliver。
开局和每次成功交互后比较全部合法目标的期望成本，目标在导航途中保持。
Basic 没有程序 Q，也不学习。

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

研究定义见 `docs/note/normative-agent.md`；其中物理执行与符号动作的旧关联方式由本次职责拆分替代，
程序选择、SR公式、奖励与学习规则仍按该文档执行。`.pddl` 文件仅保留为形式化参考，不由环境加载。

## 7. 本次重构的结果核对

以提交 `967bf62` 的代码与当时保存的数据为基线，使用同一批任务、参数和随机种子重跑：

| Agent | 执行局数 | 物理动作数 | 与重构前比较 |
|---|---:|---:|---|
| Basic | 3,000 | 110,314 | 全部一致 |
| Object | 3,000 | 120,588 | 全部一致 |
| Location | 1,000 | 42,898 | 全部一致 |

比较包含逐步动作、前后状态、成本、奖励、理论图、经验图和覆盖率。
旧 `Collect` 对应新 `Pickup`；交付目的地改从任务配对读取；这些表示变化经过明确映射后比较。
另有 72 组对照覆盖不同随机种子、负载成本、非零初始 Q 和连续学习，执行与更新结果全部一致。
配送流程的测试位于 `tests/delivery`，覆盖环境、三个 Agent 及认知地图；旧任务分类分析及其测试已清理。

“一致”指重构前后结果一致，不表示每个具体任务的有限采样已覆盖全部理论状态。
新日志只使用物理动作与独立的 Agent 调用记录；主流程脚本已迁移，旧格式日志需重新采集。

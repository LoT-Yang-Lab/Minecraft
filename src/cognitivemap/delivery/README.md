# 配送环境：地图、问题、规则与当前状态

## 1. 四部分职责

| 部分 | 保存内容 | 所在模块 |
|---|---|---|
| `RoomMap` | 房间、格子、区域、门连接、移动与最短距离 | `map.py` |
| `Problem` | 一局任务的初始状态和完成条件 | `task.py` |
| `Domain` | 物品与目的地配对，以及导航、收集、交付规则 | `task.py` |
| `DeliveryEnv` | 当前完整盘面、操作与区域上下文、逐步反馈和轨迹 | `environment.py` |

环境直接持有`map`、`domain`和`problem`，没有PDDL组合类。Problem不保存地图引用，也不构造地图或距离表。多个环境可共享同一个地图和规则，每个环境分别保存自己的当前状态。

`.pddl`文件仍是示例配送任务的形式化参考；实际运行规则直接在Domain中实现。Python实现按功能分为三个模块，完整流程有中文注释。

## 2. 状态与目标

`env.state`是当前完整盘面：

```python
{
    "player_pos": 40,
    "item_positions": {"a": 19, "b": 43, "c": 79},
    "target_positions": {"goala": 4, "goalb": 64, "goalc": 61},
    "progress": {"a": 0, "b": 0, "c": 0},
}
```

地图位置使用整数格子编号。进度0表示未收集、1表示在背包中、2表示已送达。未收集物品保留地面格子位置；收集后`item_positions[item] = None`，表示物品从地图消失，携带身份直接由`progress[item] = 1`表示。导航只移动玩家，不更新背包内物品的位置。交付后物品位置固定在匹配目的地。

例如，取到a后，`progress["a"] == 1`且`item_positions["a"] is None`；后续玩家如何移动，这两项都保持不变，直到交付。保存为JSON时，Python的`None`写作`null`。目标点的位置在每局内不变，但明确包含在盘面中，便于Agent直接读取。

地图归属不进入state。格子属于哪个房间、房间属于哪个区域，统一从RoomMap查询。固定配对属于Domain，默认a→goala、b→goalb、c→goalc；可用`Domain(matches=...)`设置其他配对。

`Problem.initial_state`是供重置使用的独立初态。`Problem.goal`是进度条件，例如`{"a": 2, "b": 2, "c": 2}`要求全部送达，`{"a": 2}`只要求a送达；不指定时默认全部送达，空字典表示目标已满足。

**目标点位置与逻辑目标含义不同**：`target_positions`说明送到哪里，`goal`说明满足什么条件结束。

## 3. 构建与更换问题

```python
import json
from copy import deepcopy
from pathlib import Path
from cognitivemap.delivery import DeliveryEnv, Domain, Problem, RoomMap

folder = Path("data/maps/rooms_pddl_001")
room_map = RoomMap(json.loads((folder / "grid_layout.json").read_text()))
domain = Domain()
problem = Problem.from_file(folder / "problem.json")
env = DeliveryEnv(room_map, domain, problem, step_cost=0.1, item_cost=0.0)

# 同一地图和规则，更换本局初态即可创建另一个任务。
initial_state = deepcopy(problem.initial_state)
initial_state["item_positions"]["a"] = 20
next_env = DeliveryEnv(room_map, domain, Problem(initial_state))
```

Problem只复制初态和目标，不依赖空间模型。环境装配时检查地图相关要求：玩家从L0开始，目的地和地面物品位于外围房间，背包中物品的位置为None，送达物品位于匹配目的地。初态若已携带物品，也使用同一表示。

`reset()`从Problem复制出新的当前状态并清空执行上下文、轨迹和累计反馈。运行过程不修改Problem初态。`reset()`和`step()`返回独立观察，修改返回字典不会影响环境或历史记录。

## 4. 启动操作并逐步执行

```python
from cognitivemap.delivery import Action, Operation

state = env.reset()
target = state["item_positions"]["a"]
env.start(Operation("Navigate", (f"c{state['player_pos']}", f"c{target}")))
while not env.operation_completed:
    position = env.state["player_pos"]
    direction = min(
        room_map.actions(position),
        key=lambda a: room_map.distances[room_map.move(position, a), target],
    )
    state, reward, terminated, info = env.step(direction)

env.start(Operation("Collect", ("a", f"c{state['player_pos']}")))
state, reward, terminated, info = env.step(Action.INTERACT)
```

操作名称固定为Navigate、Collect、Deliver，参数分别为`(source,target)`、`(item,cell)`、`(item,destination,cell)`；操作参数的格子仍用cN标记，与整数位置一一对应。操作直接构造，环境start检查参数和前提；执行期间不能启动另一个操作。

Domain依据盘面检查逻辑规则：收集需要进度0且物品、玩家与指定格子一致；交付需要进度1、配对正确且玩家到达目的地。合法交互各执行一次INTERACT，获得一个成功事件。多个物品或目的地可以同格，交互对象始终明确指定。

执行分为三个时点：

1. `start(operation)`检查逻辑前提，绑定原始操作，不提前应用效果。
2. 导航期间，每个`step(direction)`由RoomMap计算实际落点，环境只更新玩家位置，逐步计费并记录轨迹；中间步不调用`Domain.apply`。
3. 到达终点后，针对原始Navigate调用一次`Domain.apply`；Collect和Deliver则在执行一次合法INTERACT后各调用一次。

导航完成时传给Domain的是实际到达后的盘面。原始起点只在start时检查，不在终点重复检查；应用逻辑效果不增加物理步或费用。整段移动的轨迹始终标注同一个原始Navigate，到达目标不自动取送，也不产生额外奖励。同格导航在start时立即应用一次效果，零步、零费用完成。

`available_operations()`在操作边界按当前盘面直接构造候选，不再逐项调用`Domain.applicable`复检。每次操作的正式逻辑前提检查只在`start()`中进行一次；`step()`和`Domain.apply()`不重复检查。物理动作的方向、门连接和区域限制仍由RoomMap判断。

## 5. 区域、成本与记录

RoomMap包含十个3×3房间，共90格，十五对门通过指定方向键一步传送。房内移动和门传送均为真实一步，展示坐标跨度不决定门的距离。地图提供合法移动和距离，方向由Agent或调用方选择。

`begin_region("R1")`开始区域调用：区域外允许全图接近，进入后只允许落点仍在域内的动作，直到`end_region()`。单个导航或交互完成不会解除区域。调用方按`env.movement_region`查询地图动作；环境使用相同范围验证。

每个成功物理步按动作前负载计算反馈：

\[
\ell_t=\sum_i\mathbf1\{\mathrm{progress}_t[i]=1\},\qquad
r_t=\mathbf1\{\text{成功Collect或Deliver}\}-c_{\mathrm{step}}-c_{\mathrm{item}}\ell_t.
\]

默认每步成本0.1、每件负载成本0。非法操作抛错且不提交状态、不计费。`step()`返回`(state, reward, terminated, info)`；`info["operation_completed"]`标记当前操作完成，`info["record"]`对应本步记录。

轨迹的前后状态是独立完整盘面，包含位置、进度、绑定操作、动作前负载、成本与reward，以及区域和完成标记。`env.save(directory)`集中写入地图、Problem配置和trace三份JSON。trace保存Domain名称及配对，无静态事实列表或事实合并步骤。

## 6. Basic Agent

`agent.py`包含`SRNavigator`和`BasicAgent`。Basic在开局及每次取送交互后，选择一个可行的`CollectItem(item)`或`DeliverItem(item)`，绑定物品和目标，完成“导航＋一次交互”后再选择。进度0产生取件候选，进度1产生匹配配送候选，进度2不再参与。

SRNavigator按全图合法方向的均匀随机策略构造转移矩阵，并计算

\[
\Psi=(I-\gamma T)^{-1}.
\]

导航严格使用[规范文档](../../../docs/note/normative-agent.md#22-successor-representation)的单目标评分，每个物理步取最高分方向，并列时均匀选择。经过其他物品或目的地时，保持已绑定目标。Basic使用全图动作域。

候选成本按同一实际导航策略计算。设当前位置为z、目标为g，期望导航步数满足

\[
d_g(g)=0,\qquad d_g(z)=1+\sum_a\pi_{\rm nav}(a\mid z,g)d_g(z_a).
\]

用吸收链线性方程求解后，下一段工作的期望成本为

\[
c(e)=\bigl(c_{\rm step}+c_{\rm item}\ell\bigr)\bigl(d_g(z)+1\bigr).
\]

其中负载\(\ell\)取当前动作前携带数量，末尾的1是一次交互。目标处导航为0步，交互仍计费。按文档默认束宽B=1，每次选择期望成本最小的下一段，并列均匀。导航的局部到达奖励只用于SR动作评分，不加入环境真实奖励或片段成本。

```python
from cognitivemap.delivery import BasicAgent

state = env.reset()
agent = BasicAgent(env.map, gamma=0.9, arrival_reward=1.0, seed=0)
agent.reset()
while not env.terminated:
    action = agent.act(env)
    state, reward, terminated, info = env.step(action)
```

`act(env)`在逻辑边界调用`env.start()`，返回一个物理动作；由调用方执行`env.step()`。环境仍独立负责前提检查、状态转移、计费与逻辑完成。`agent.decisions`保存每次候选、期望成本和选择；`reset()`清空绑定和决策日志，保留固定地图的SR与成本缓存，并继续使用当前随机数流。

Basic没有Q或学习更新。默认导航参数为gamma=0.9、arrival_reward=1.0、seed=0，它们是工程默认值；每步与负载成本读取环境。并列判断统一使用相对容差1e-12、绝对容差0。导航评分q对首次到达读出h严格递增，因此在h的尺度上判断最大项，避免远目标的微小差异被共同成本偏置淹没；动作选择仍与文档的q最大化一致。

## 7. Object-oriented Agent

`ObjectAgent`与Basic共用`SRNavigator`，开局从`Package`和`Batch`中选择一个顶层程序，并保持到整局完成。
两个程序的物品顺序在执行期间按当前状态决定：

| 程序 | 内部约束 |
|---|---|
| Package | 选择未取物品，完成取件与匹配配送后才选择下一件 |
| Batch | 先从未取物品中逐个选择取件，全部取完后从携带物品中逐个选择配送 |

默认B=1时，内部候选仍比较下一条“导航＋一次交互”的SR期望成本；Package选物品时不提前加入后续配送成本。
Package的物品绑定贯穿取送两段；Batch的收集阶段与配送阶段切换不触发顶层程序重选。
目标绑定到本次交互完成，经过其他物品或目的地不会中途改变目标。

学习状态只有两个跨任务共享的标量：`q[0]`对应Package，`q[1]`对应Batch；初值均为0。
顶层选择遵循

\[
\pi(g)=\frac{\exp(\beta Q(g))}{\exp(\beta Q(\mathrm{Package}))+\exp(\beta Q(\mathrm{Batch}))}.
\]

局内Q冻结，成功结束后显式调用`finish_trial`，仅对本局选中的程序执行

\[
Q(g)\leftarrow Q(g)+\alpha\left[\sum_t r_t-Q(g)\right].
\]

使用真实环境逐物理步反馈的总和，不按持续时间平均，不使用SR内部到达奖励，也没有bootstrap。
另一项Q不变。中断时不学习，`learn=False`时不学习，同一局重复结算不重复更新。
`reset()`清空当局程序、阶段、绑定、选择与学习记录，并保留Q、SR缓存和随机数流。
`program_probabilities()`在当局结算前使用冻结Q；结算后使用当前Q，显示下次开局的选择概率。

```python
from cognitivemap.delivery import ObjectAgent

agent = ObjectAgent(env.map, alpha=0.1, beta=1.0, gamma=0.9, seed=0)
env.reset()
agent.reset()
while not env.terminated:
    state, reward, terminated, info = env.step(agent.act(env))
learning = agent.finish_trial(env, learn=True)
# 下一局：env.reset()、agent.reset()；已学到的agent.q继续保留。
```

当前执行范围是文档的完整取送任务，默认从000到222。Object不为Package额外增加“开局已携带物品”的新细化规则。
`selection`记录一次顶层选择的Q快照、softmax概率与结果；`decisions`记录各次内部候选、成本、阶段与选择；
`learning`记录本次终局回报、更新前后Q及是否学习。`act()`仍只启动逻辑操作和返回动作，所有实际执行在`env.step()`中。

默认`alpha=0.1`、`beta=1.0`是演示用工程值；文档规定更新形式和取值条件，没有指定这两个数值。

## 8. Location-oriented Agent

`location_agent.py`中的`LocationAgent`选择`WorkInRegion(R1)`、`WorkInRegion(R2)`或`WorkInRegion(R3)`，
区域内部通过`WorkInRoom`逐房间完成当前工作。地图、Problem、Domain与物理环境和前两个Agent相同。

房间是否有工作直接由盘面计算：存在未取物品，或存在当前携带物品的匹配目的地。
尚未取件的目的地不算当前工作。这个派生判断不写入state；每次交互后重新计算。
在区域内首次选择时，比较该区域所有合法取送事件的下一段期望成本；选中的事件确定目标房间。
第一次成功交互后建立房间承诺，后续仅处理该房间中的合法事件，包含刚取件启用的同房间配送。
房间无工作后再选本区域另一房间，整个区域无工作后调用`end_region()`并重新选择区域。
后来在其他区域取件可能启用旧区域中的配送，因此允许再次访问旧区域。

区域承诺限制移动落点；房间承诺限制交互目标。`SRNavigator`在区域外使用全图SR，进入后使用区域SR，
直到区域调用返回。`reference_matrices(region)`按`map.region_cells[region]`的顺序返回区域的参考转移矩阵与SR，
`action_probabilities(..., region=region)`和`expected_steps(..., region=region)`接收的是绑定区域。
后者评估完整的接近与进入后切换策略，不能以全图导航步数或地图最短距离替代。

顶层学习三个跨任务共享标量`q`，分别对应R1、R2、R3。整局Q冻结；每次只在当前有工作且非刚返回的区域中softmax选择。
三个零值在所有三个区域均可用时产生各1/3概率；可用集合变化后概率重新归一化。
每个物理步按`StepRecord.region`归属到当时的区域程序，包含区域外的接近导航，每步只计一次。
同局重复调用同一区域的反馈先累加，成功终局后每个使用过的区域更新一次：

\[
R_n(R)=\sum_{t:\,\mathrm{region}_t=R}r_t,\qquad
Q_{n+1}(R)=Q_n(R)+\alpha\left[R_n(R)-Q_n(R)\right].
\]

未使用区域保持原值；区域返回不更新Q，没有bootstrap。中断、`learn=False`及重复结算均不产生额外学习。
`reset()`清空本局区域、房间、目标和记录，保留Q、SR缓存和随机数流。

```python
from cognitivemap.delivery import LocationAgent

agent = LocationAgent(env.map, alpha=0.1, beta=1.0, gamma=0.9, seed=0)
env.reset()
agent.reset()
while not env.terminated:
    state, reward, terminated, info = env.step(agent.act(env))
learning = agent.finish_trial(env, learn=True)
```

`selections`记录区域选择，`decisions`记录内部事件候选和成本，`region_calls`记录区域调用区间，
`learning`记录每个区域的本局累计反馈和更新前后Q。实际动作和奖励仍全部由环境执行与记录。

## 9. 直接运行与测试

```bash
/home/zzh/anaconda3/envs/CogMap/bin/python script/basic_agent/step1_example.py
/home/zzh/anaconda3/envs/CogMap/bin/python script/basic_agent/step1_example.py --item-cost 0.03 --seed 1
/home/zzh/anaconda3/envs/CogMap/bin/python script/object_agent/step1_example.py
/home/zzh/anaconda3/envs/CogMap/bin/python script/object_agent/step1_example.py --seed 2
/home/zzh/anaconda3/envs/CogMap/bin/python script/object_agent/step1_example.py --learn
/home/zzh/anaconda3/envs/CogMap/bin/python script/location_agent/step1_example.py
/home/zzh/anaconda3/envs/CogMap/bin/python script/location_agent/step1_example.py --learn
/home/zzh/anaconda3/envs/CogMap/bin/python -m pytest tests/delivery -q
```

入口可直接在编辑器中运行。默认读取`data/maps/rooms_pddl_001/grid_layout.json`和`problem.json`，由Basic自主选择取送顺序，输出到`data/delivery_run/`。

输出包含实际程序、事件、动作及含起点的位置序列，以及总成本与收益。环境继续保存地图、问题和完整`trace.json`；脚本另存`agent_trace.json`，记录Basic参数、每次候选成本与选择。实际步数和收益由执行结果计算。

脚本同时绘制初始任务和Basic的实际执行轨迹，保存为`figures/basic_agent/task_trajectory.png`；`--figure-dir`可更换图片目录。左侧展示初始物品、目的地和玩家，右侧逐步绘制真实移动并编号取送事件，下方按执行顺序列出交互及其物理步编号。虚线连接配对门，一次门传送计一个移动步，空白处没有走廊格。

`figures/basic_agent/`仅保留两个PNG：本入口生成的`task_trajectory.png`，以及`script/basic_agent/step6_plot.py`生成的`cognitive_map.png`。
认知地图按1行3列展示理论、数据与差异，使用27节点、54边的进度投影；逐任务的完整状态计算图保存在`data/basic_cognitive_map/`。
`step5_reconstruct_map.py`从已有日志重建与比较，`step6_plot.py`只读取结果画图，均不重新执行Agent。

绘图函数为`cognitivemap.delivery.visualization.plot_delivery(env)`，读取初态和历史记录并返回Matplotlib Figure；不会重新规划或改变执行状态。
可选`agent_label`用于简短的Agent标识。图内采用`Task`、`Trajectory`、`Events`等英文短标签，蓝色取件、橙色送达、深灰真实路线；详细任务与奖励说明保存在日志和本文中，图片以300 dpi输出。

### Object的固定参数演示

`script/object_agent/step1_example.py`可以直接点击运行，默认使用同一地图和示例任务。
固定`alpha=0.1`、`beta=1.0`、`gamma=0.9`、导航到达奖励1、seed=0，两个初始Q均为0，顶层初始概率各50%。
演示默认关闭学习，整个过程Q保持不变。`--learn`仅在成功结束后开启一次更新；不改变该局执行期间的程序或Q快照。

脚本逐步显示顶层选择、各次合法候选的期望成本、当前物品与阶段、每次实际动作、进度及reward，最后给出完整事件序列与总成本、收益。
数据独立保存在`data/object_delivery_run/`，包括环境的三份JSON以及程序选择与学习的`agent_trace.json`；
任务和真实轨迹图保存在`figures/object_agent/task_trajectory.png`。
通过`--data-dir`、`--figure-dir`可以更换保存目录。

`figures/object_agent/`仅保留两个PNG：本入口生成的`task_trajectory.png`，以及`script/object_agent/step6_plot.py`生成的`cognitive_map.png`。
认知地图按2行3列展示理论、数据与差异；上行为完整取送交互的合并进度图，理论27节点、48条按程序区分的边，下行为文档压缩图，理论15节点、24边。
压缩只用于显示，逐任务的完整状态计算图、执行日志与比较结果继续保存在`data/object_cognitive_map/`；第5步从已有日志重建、第6步只画图，均不重新执行Agent。

默认seed=0选择Batch，实际序列为取B→取A→取C→送B→送C→送A，36物理步，收益2.4。
seed=2选择Package，实际序列为取A→送A→取B→送B→取C→送C，24物理步，收益3.6。
不同种子改变顶层抽样和成本并列时的选择；程序内部规则始终保持。
在两个初始Q为0时开启学习，对应示例只会分别把Batch更新到0.24，或把Package更新到0.36。

### Location的固定参数演示与认知地图

`script/location_agent/step1_example.py`直接运行同一地图与示例任务，默认三个Q为0、学习关闭，参数与Object演示一致。
轨迹与决策保存到`data/location_delivery_run/`，初始任务和真实路径保存到`figures/location_agent/task_trajectory.png`。
`--learn`在成功终局开启一次按区域累计反馈的更新。
默认seed=0的区域顺序为R2→R3→R1，24个物理步、收益3.6；每个区域的累计反馈为1.2。
开启`--learn`时三个Q分别由0更新到0.12，实际本局执行仍使用冻结的零Q。

`script/location_agent/step3_generate_tasks.py`独立生成Location专用循环任务：
`a:R1→R2、b:R2→R3、c:R3→R1`，每区两个不同格子随机放物品与目的地，玩家固定L0中心。
默认100题、每题10次，任务种子和执行基础种子20261119，固定三个零Q且不学习。
任务生成代码仅在本分析目录的`step3_generate_tasks.py`中，不读取Basic或Object的数据，也不按理论或经验覆盖率筛任务。

三个Agent均按六个编号脚本组织，索引见[`script/README.md`](../../../script/README.md)。
第1步是固定参数示例；批量首次执行3生成任务→2理论图→4真实执行→5重建与比较→6画图。
理论图含具体任务位置，因此第2步必须在第3步之后执行，各脚本不会隐式运行其他阶段。
完整状态和比较结果保存到`data/location_cognitive_map/cyclic/`，保留位置以及区域、房间承诺。
主图`figures/location_agent/cognitive_map.png`对同一批任务汇总理论与数据，
上行为逐交互进度投影，下行为完整区域调用进度投影；三列是理论、数据与差异。
该循环任务族对应的理论投影为27节点48交互边、17节点27区域边，计数由枚举得到，经验图仅读真实日志。
节点和边的缺失、多余集合逐项保存，经验边带原始任务和trial来源，完整态覆盖率逐任务另算。

同目录的`task_trajectory.png`使用首任务的第一条真实日志，只是一个具体执行示例；
认知图汇总全部100题、1,000局，标题单独说明其范围。第5步可从已有日志重建，
第6步只读取已保存的结果画图；不会重新生成任务或运行Agent。各Agent目录的README说明阶段输入输出和覆盖率分母。

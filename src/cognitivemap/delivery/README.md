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

## 6. 直接运行与测试

```bash
/home/zzh/anaconda3/envs/CogMap/bin/python script/run_delivery.py
/home/zzh/anaconda3/envs/CogMap/bin/python script/run_delivery.py --order batch --item-cost 0.03
/home/zzh/anaconda3/envs/CogMap/bin/python -m pytest tests/delivery -q
```

入口可直接在编辑器中运行。默认读取`data/maps/rooms_pddl_001/grid_layout.json`和`problem.json`，输出到`data/delivery_run/`。示例按固定Package或Batch事件顺序执行，不搜索最优事件顺序。

默认Package示例24步、成本2.4、收益3.6。负载成本为0.03时，同一Package示例成本2.76、收益3.24；Batch示例42步、成本6.36、收益−0.36。

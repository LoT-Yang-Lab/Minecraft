# Basic Agent：按步骤执行认知地图分析

每个脚本只负责一个阶段，可以在编辑器中直接运行，默认路径相对于项目根目录确定。
固定参数单例与批量分析分开；批量步骤不会隐式调用前后阶段。

Basic 子类位于 [`agents/basic.py`](../../src/cognitivemap/agents/basic.py)，共同执行基类位于 [`agents/base.py`](../../src/cognitivemap/agents/base.py)，PDDL＋MDP 表征位于 [`agents/representation.py`](../../src/cognitivemap/agents/representation.py)。
使用 `from cognitivemap.agents import BasicAgent`；环境与任务从 `cognitivemap.environment` 导入。
Basic 继承 `BaseAgent`，通过 `self.representation` 访问 `problem`、`domain` 与 `mdp`；
基类的 `reset(problem)` 绑定本局任务并保留空间缓存，每个实例独立保存执行日志与随机流。
Basic 加入 CollectItem／DeliverItem、取送目标组织、B=1 比较与合法展开，继承基础动作执行和无学习终局结算。
BaseAgent 只执行 Navigate／Pickup／Deliver，不预设取送程序。

## 一、固定参数运行示例

运行 `step1_example.py`，读取 `data/maps/rooms_pddl_001/` 的默认地图和问题，
使用固定 SR 参数执行一局任务，打印程序、交互、动作、成本与最终进度。

- 记录保存到 `data/delivery_run/`：任务配置、真实动作轨迹、Agent 决策和绑定动作调用。
- 任务与轨迹图保存到 `figures/basic_agent/task_trajectory.png`。
- 参数及输入输出目录可以通过 `--help` 查看并修改。

```bash
python script/basic_agent/step1_example.py
```

## 二、批量分析顺序

首次运行采用 **3 → 2 → 4 → 5 → 6**。第2步理论图需要一个具体问题作为输入，
因此先在第3步生成任务；编号表示脚本功能，首次批量执行需遵守这个依赖。
第1步是独立例子，不是批量分析的前置步骤。

| 脚本 | 输入 | 写出的内容 |
|---|---|---|
| `step2_theory.py` | 已保存的配置与任务 | 每题完整理论图 `theoretical_graphs.jsonl.gz` |
| `step3_generate_tasks.py` | 地图、采样种子、执行参数 | `configuration.json`、`tasks.jsonl` |
| `step4_collect_trials.py` | 已保存的配置与任务 | 真实执行日志 `trials.jsonl.gz` |
| `step5_reconstruct_map.py` | 配置、任务、真实日志、理论图 | `empirical_graphs.jsonl.gz`、`summary.json`、`comparisons.json` |
| `step6_plot.py` | 已保存的摘要、配置、任务与真实日志 | `cognitive_map.png`、`task_trajectory.png` |

```bash
python script/basic_agent/step3_generate_tasks.py
python script/basic_agent/step2_theory.py
python script/basic_agent/step4_collect_trials.py
python script/basic_agent/step5_reconstruct_map.py
python script/basic_agent/step6_plot.py
```

默认批量数据目录为 `data/basic_cognitive_map/`，图片目录为 `figures/basic_agent/`。
每个阶段都支持 `--data-dir`；第6步另外支持 `--figure-dir`。
只修改画法时直接运行第6步；只重新计算认知图时运行第5、6步，不重复执行 Agent。
第6步始终读取首题首局已经保存的轨迹，不重新调用 Agent 或执行环境动作。

## 三、任务和执行规则

第3步统一保存批量执行参数：默认1,000个任务、每题3次；任务种子42、
执行种子0；导航折扣0.9、到达奖励1、单步成本0.1、负载成本0。

玩家固定在中央房间 L0 的中心格。三个物品和三个目的地从外围81格中无放回抽取，
六个对象格子互异，允许同房间不同格；只排除完全相同的布局，不按路径、收益或观察结果筛选。
第2、4步只读取第3步落盘的参数，避免理论和真实执行采用不同设置。

Basic 每次选择 SR 期望成本最小的合法取送程序，并列均匀选择；完成一次交互后再选择。
基础候选来自 `agent.representation.domain.candidate_interactions(state)`，只包含 Pickup／Deliver；
BasicAgent 将其组织成 CollectItem／DeliverItem 目标并负责 B=1 选择与展开，BaseAgent 执行基础动作并处理反馈；Basic 不学习程序 Q。
理论图展开全部合法取送顺序，不仅保留贪心策略支持的边。标准三物品问题的共同进度图
包含27个节点、54条边、90条完整合法事件顺序。

环境只接收六种真实 `Action`：`UP`、`DOWN`、`LEFT`、`RIGHT`、`PICKUP(item)`、
`DELIVER(item)`。任务的初态、目标和配对来自 `Problem`；环境通过 `reset(problem)`
开始一局。Agent 单独接收任务，读取 `state` 输出动作，再通过 `observe(record)`
接收实际反馈。`ActionSchema` 表示 Navigate／Pickup／Deliver 规则模板，
`domain.ground()` 生成带具体对象的 `GroundAction`；绑定动作调用区间与决策保存在独立日志中。
`domain.facts(state)` 从观察生成显式谓词，环境不执行这些规划描述。

## 四、从日志恢复和比较

第5步先以任务初态与真实物理步骤重建经验图，再读取理论图作比较。
重建仅使用真实动作及前后 `progress` 差分识别成功的 Pickup / Deliver，
不从 Agent 的绑定动作、候选、SR 或理论图补边。逐步日志只含动作、
前后状态、成本、奖励和终止标志；理论展开使用 `Domain.result`，不会修改环境。

结果同时保存两种尺度：每题独立的完整位置状态图，以及跨任务汇总的共同进度图。
共同进度覆盖率不是每题完整状态图覆盖率；策略支持覆盖率也不同于全部合法边覆盖率。
第6步的三列依次显示理论、观察、差异；轨迹图只展示首题首局的具体执行。

## 五、小规模运行

下面只在临时目录保存3题×2次的结果，不覆盖正式数据和图片：

```bash
python script/basic_agent/step3_generate_tasks.py --tasks 3 --repeats 2 --data-dir /tmp/basic_agent_demo
python script/basic_agent/step2_theory.py --data-dir /tmp/basic_agent_demo
python script/basic_agent/step4_collect_trials.py --data-dir /tmp/basic_agent_demo
python script/basic_agent/step5_reconstruct_map.py --data-dir /tmp/basic_agent_demo
python script/basic_agent/step6_plot.py --data-dir /tmp/basic_agent_demo --figure-dir /tmp/basic_agent_demo_figures
```

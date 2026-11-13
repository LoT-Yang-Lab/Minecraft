# 两种 Meta 与统一多目标 SR 执行器

当前实现位于 `cognitivemap.agent`，对应 [normative-agent](normative-agent.md) 的程序前沿与集合首达控制。顶层保留两个对照：带 bias 的三维房间特征线性模型，以及不读取空间特征的三个共享 Q。旧分析1—4的模型放在 `cognitivemap.legacy_agent`，不参与新版比较。

## 1．程序与执行状态

每局开局选择一次程序，维持到全部配送完成。程序标签依次为 `Package, Batch, Unigram`。

| 程序 | 当前可执行前沿 | 推进规则 |
|---|---|---|
| Package | 未绑定时为全部剩余 A；绑定物品 i 后只有 Bi | 实际成功取 Ai 后绑定 i，送达 Bi 后解除绑定 |
| Batch | 仍有未取物品时为全部剩余 A，否则为全部剩余 B | 先取完，再送完；阶段内不预定顺序 |
| Unigram | 全部剩余 A 与当前携带物品的 B | 仅受每个 Ai 先于 Bi 的任务前提约束 |

`frontier(program, progress, item)` 用三项进度及 Package 的物品绑定表示程序的残余约束。这个固定配送实例不需要通用的 AND/OR 编译器。

没有独立的目标抽样或途中目标锁定。每步根据完整前沿控制运动；走到任何允许目标，下一步确定性交互。只有成功交互后才推进任务及程序。Package 行走去取件期间尚未绑定物品，不能先依据空间分数选定一个包裹。

程序与外部行为类别分别记录：Package 允许6条事件顺序，Batch允许36条，Unigram允许全部90条。完整事件序列中其余48条称为 **Mixed**；Unigram 也可以产生 Package 或 Batch 行为。

## 2．顶层：两种价值模型

### 线性近似

从初始房间布局读取三个平均距离，顺序为 `d_PP, d_DD, d_PD`：

\[
z=\left[\frac13\sum_{i<j}d_R(A_i,A_j),\quad
\frac13\sum_{i<j}d_R(B_i,B_j),\quad
\frac13\sum_i d_R(A_i,B_i)\right].
\]

`MetaController` 内部补 bias，使用

\[
f=[1,z]^\top,\qquad Q(f,g)=w_g^\top f.
\]

每程序4个参数，权重形状 `(3,4)`，总计12个参数。输入不中心化、不标准化，整局保持初始值。`build_room_distance_features` 仍返回原始3维；调用方不要重复加 bias。房间距离与导航的实际格子距离是两套输入。

### 直接 Q

\[
Q(g)=q_g.
\]

参数 `q_values` 形状 `(3,)`，跨全部布局共享。它不按布局或特征建立表格，也不读取三个距离。同一学习时刻在不同布局上的 Meta 概率完全相同。

### 选择与学习

两模型均使用有限逆温度的 softmax：

\[
\pi_M(g)=\frac{e^{\beta_M Q(g)}}{\sum_h e^{\beta_M Q(h)}}.
\]

权重默认全零，初始概率均为1/3。`beta=0` 为均匀选择。`get_program_probs` 是不消耗随机数的只读查询。

局末使用实际整局回报，只更新执行程序：

\[
\delta=R-Q(g),\qquad
\begin{cases}
w_g\leftarrow w_g+\alpha\delta f,&\text{linear},\\
q_g\leftarrow q_g+\alpha\delta,&\text{direct}.
\end{cases}
\]

不 bootstrap 到下一局，不更新未执行程序，不使用任务标签、最优值或反事实收益。这里是一次程序调用覆盖完整 trial 的终止回报更新。

## 3．下层：整个目标集的 SR 首达评分

参考策略在当前位置的可走邻居间均匀选择。固定地图上预先计算

\[
T_{xy}=\frac{\mathbf1\{y\in N(x)\}}{|N(x)|},\qquad
\Psi=(I-\gamma_O T)^{-1}.
\]

把前沿的交互位置组成集合 \(Y\)，解线性方程

\[
\Psi(Y,Y)b=\mathbf1,\qquad H_Y=\Psi(:,Y)b.
\]

这是参考随机游走首次到达任意允许目标的折扣评分。目标内 \(H_Y=1\)，单目标时退化为 \(\Psi(x,g)/\Psi(g,g)\)。不能用各目标 SR 列直接相加替代。

当前位置不在 \(Y\) 时，对相邻移动计算

\[
q(x,a;Y)=r_*\gamma_O H_Y(x_a),\qquad
\pi_O(a\mid x,Y)\propto e^{\beta_O q(x,a;Y)}.
\]

当前位置在 \(Y\) 时只交互。没有额外一步“选择 goal”。\(r_*\) 仅用于局部评分，不加入外部回报；SR及运动参数不随训练更新。

默认演示参数为 `gamma=.9, beta=10, goal_reward=1`。这些默认值用于接口验证，尚未通过新的完整学习实验校准。这个执行器预测下一次允许交互，不等于整局最短路线规划。

## 4．回报、运行与记录

新版比较将环境设为 `completion_bonus=0, step_cost=.1`。每个移动或交互都返回 \(-c\)，故

\[
R=-cT=-c(L+6).
\]

这里 \(L\) 为移动数，\(T\) 包含六次交互及最后一次配送。Agent不额外扣认知成本，不重写环境回报。`DeliveryEnv` 仍允许其他实验显式指定奖励参数；复现本模型时必须使用上述设置。

```python
import numpy as np
from cognitivemap.agent import HRLAgent, MetaController, SRController
from cognitivemap.task import DeliveryEnv

# layout_path 和 task 分别是当前格子地图路径与任务CSV的一行。
env = DeliveryEnv(layout_path, task, completion_bonus=0, step_cost=.1)
meta = MetaController(value_model="linear", alpha=.01, beta=1.,
                      rng=np.random.default_rng(0))
# 直接Q对照：MetaController(value_model="direct", alpha=.01, beta=1.)
# 共同Unigram基线：HRLAgent(None, sr)
agent = HRLAgent(meta, SRController(gamma=.9, beta=10., goal_reward=1.,
                                   rng=np.random.default_rng(1)))
features = np.array([float(task[name]) for name in ("d_PP", "d_DD", "d_PD")])
obs, _ = env.reset()
agent.reset(env, features=features)  # direct 不需要features
while True:
    action = agent.get_action(obs)
    obs, reward, done, _, info = env.step(action)
    record = agent.update(reward, obs, done, learn=True)
    if done:
        break
assert np.isclose(record["reward"], -.1 * record["steps"])
```

`reset` 清空程序进度、Package绑定、计步和累积回报，保留 Meta 参数。测试也必须逐步调用 `update(..., learn=False)`，推进状态但不学习。

`script.agent_execution.run_episode` 逐步执行同一循环，返回程序、完整事件串、回报、动作数、移动数、开始预测和局末误差，以及动作／位置／进度列表。位置与进度列表包含初态。可选 `max_steps` 仅用于调试：达到上限会报中断，不进行局末学习，也不把部分轨迹算作完整 trial。

## 5．分析入口与结果边界

[分析6](../notebooks/6_agent_learning_comparison.ipynb) 比较 Direct-Q full、Linear full 与共同 Unigram 基线。几何任务筛选仍只比较6／36／48条互斥事件序列的最短移动数，不读取 SR。新版训练、测试和条件热图都使用同一个多目标执行器。

四种训练结构沿用 `30P→30B`、`30P→60B`、`30P→30B→30M`、`30P→60B→90M`。每个重复内部连续学习，阶段切换保留参数；独立重复重置。每次更新后的主曲线按真实六事件序列分类，条件热图显示当前程序 softmax 概率。

比较入口固定 `beta_meta=.1, beta_object=10, gamma_object=.9, goal_reward=1`；直接Q学习率为 `.1`，线性学习率为 `.1 / mean(||[1,z]||²)`，范数只从独立校准任务计算。这里仅匹配典型输入上的更新幅度，尚未校准新的运动参数，不以最终测试表现选参。

几何优势图与实际 SR 执行步数图保持分开：前者对互斥序列类求理论最短成本，后者固定程序真实执行。Unigram允许全部90条，所以不能把其执行成本叫作48条Mixed的最优值。

新结果目录为 `data/agent_learning_comparison_multigoal/`，图放在 `figures/agent_learning_comparison_multigoal/`。旧结果保留在原目录，仅用于历史对照；不能据此推断新模型的学习效果。本次先做核心和小规模端到端验证，完整默认训练需用新版入口重新执行。

当前地图保持十房间、208可走格；研究文档中的九房间描述尚未同步，本轮只修改Agent。历史分析1—4显式导入 `legacy_agent` 与 `legacy_agent_execution`，其认知成本、单目标选择和旧 normative 辅助函数不参与新版Agent。

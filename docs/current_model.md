# 当前模型：模式选择、目标选择与SR导航

当前代码保留四类能力库，共用十房间、208格地图。主实验使用三个独立的全能力 Agent，对照训练数据抽样、真实反馈覆盖与顶层价值函数；三个经历组的模式内部执行规则相同。地图与成本分类见 [任务分类说明](room_task_classification.md)。

本实验的能力是**根据任务特征适当地选择模式**。顶层参数随真实经验更新；模式内部的目标选择和 SR 导航固定。因此，强制使用同一模式执行同一任务时，训练前后的执行规则相同。

## 1．状态与环境

唯一地图为 `data/maps/rooms_center_001/grid_layout.json`，房间与走廊共同组成上下左右相邻的格子图。玩家固定从L10中心开始，六个目标占据外围六个不同房间，具体格子由任务CSV记录给定。

状态记为 $z=(x,s;\ell)$，其中 $x$ 是当前位置，$\ell$ 是固定目标位置，$s=(s_1,s_2,s_3)$ 是进度：0为未取件、1为携带中、2为已送达。初态为000，终态为222。只有在目标格成功交互才推进进度，经过目标不会自动触发。

可走格按行优先编号为 $0,\ldots,n-1$，当前 $n=208$。移动动作表示相邻目的格，非邻接移动保持原地；`DeliveryEnv.Action.INTERACT=-1`，与格子编号不冲突。所有实际动作都计一步。

## 2．实际收益与认知成本

环境默认每步成本0.1、成功奖金100：

$$r_t^{env}=-0.1+100\mathbf1[\text{本步完成全部配送}].$$

模式的认知单元数为：

| 模式 | 执行单元 | $N_C$ |
|---|---|---:|
| Package-all | 分别完成三个取送对 | 3 |
| Batch | 取件、配送两个阶段 | 2 |
| Free | 六个独立事件 | 6 |

认知单位成本 $c$ 可在构造 Agent 或 `agent.reset(env, cognitive_cost=c)` 时给定。类接口的历史默认仍为 0.02，当前主实验从数据元信息显式读取冻结值 **0.16**。入口选定模式时一次扣除，不在换目标时重复扣费：

$$R=\sum_t r_t^{env}-N_Cc=100-0.1T-N_Cc.$$

$T$ 包含移动和交互。认知费用由Agent记账，不改变环境奖励；SR的内部动作评分也不再次进入实际扣款。

## 3．五维入口特征

第一次选择模式时计算一次：

$$f(z_0,c)=[1,C_A,C_B,C_P,c]^\top.$$

令 $d(u,v)$ 为当前完整格子图的最短移动距离，所有任务共享同一地图直径 $L=\max_{u,v}d(u,v)$，接近度定义为：

$$k(d)=\frac{L-d}{L-1}.$$

令 $I_A=\{i:s_i=0\}$、$I_B=\{i:s_i<2\}$，则

$$
\begin{aligned}
C_A&=\underset{i<j,\ i,j\in I_A}{\operatorname{mean}}k(d(A_i,A_j)),\\
C_B&=\underset{i<j,\ i,j\in I_B}{\operatorname{mean}}k(d(B_i,B_j)),\\
C_P&=\underset{i\in I_A}{\operatorname{mean}}k(d(A_i,B_i)).
\end{aligned}
$$

空集合取零。初始000使用全部目标。前三个空间指标基于实际目标格，成本直接作为第五项。特征不包含player位置、完整身份排列或单个距离，因此相同特征具有相同入口预测。

## 4．第一层：模式选择

| `library` | 可用模式与权重行顺序 | 权重形状（线性／RBF） |
|---|---|---|
| `free` | Free | $1\times5$／$1\times32$ |
| `package` | Package-all、Free | $2\times5$／$2\times32$ |
| `batch` | Batch、Free | $2\times5$／$2\times32$ |
| `all` | Package-all、Batch、Free | $3\times5$／$3\times32$ |

每类Agent具有独立参数、样本和计数，不共享权重。入口价值为：

$$\hat Q_C(z_0,c)=w_C^\top\phi(f(z_0,c)).$$

`value_model="linear"` 时 $\phi(f)=f$。`value_model="rbf"` 时，在原始五列后拼接 27 个固定高斯基函数：

$$\phi_j^{RBF}=\exp\!\left(-\frac{\lVert(C_A,C_B,C_P)-\mu_j\rVert^2}{2(0.2)^2}\right),\quad
\mu_j\in\{0.25,0.5,0.75\}^3.$$

RBF 共 32 维，只扩展已有三个空间指标的函数形式，不添加目标身份、player 位置或精确执行成本。所有训练、预测与离线 Q 重算统一调用 `build_value_features`；保存的 `value_model` 与 `value_features` 确定编码和权重列顺序。

每局只选择一次模式，后续保持。权重从零开始，所有列自由学习，预测时不再扣一次认知费。真实执行规则不依赖 $c$，故固定任务的真实价值满足

$$Q_C^{exec}(z,c)=Q_C^{env}(z)-N_Cc,$$

但成本系数仍由实际样本拟合，不固定成 $-N_C$。

默认训练策略使用UCB加分：

$$U_C=\hat Q_C+\beta\sqrt{\frac{\log(1+\sum_{C'}n_{C'})}{1+n_C}},$$

其中 $n_C$ 为模式实际完成的训练局数，默认 $\beta=100$。以默认概率 $\epsilon=0.1$ 在能力库中均匀探索，否则最大化 $U_C$。也支持epsilon-greedy、softmax和argmax。评估使用argmax；并列由 `rtol=0, atol=1e-10` 识别后均匀抽样。探索加分不进入实际收益。

## 5．第二层：按模式和SR价值选目标

在当前格子图上使用邻居均匀随机游走：

$$T_{xy}=\frac{\mathbf1[(x,y)\in E]}{\deg(x)},\qquad\Psi=(I-\gamma T)^{-1},\quad\gamma=0.9.$$

每个候选目标 $g$ 使用独立单目标奖励 $r_g(y)=\mathbf1[y=g]$：

$$V_g=\Psi r_g,\qquad S(x,g)=\Psi_{xg}.$$

| 模式 | 候选与执行承诺 |
|---|---|
| Package-all | 比较剩余包裹的Ai；选中后连续完成Ai→Bi，再选包裹 |
| Batch | 先比较剩余A，全部取完后比较剩余B |
| Free | 比较所有合法Ai与Bi，允许交错取送 |

选择SR价值最大的候选，并列均匀抽样。目标一直保持到成功交互。部分进度入口下，Package对已携带包裹以Bi为下一事件，仍承诺执行到送达。

SR占据价值不等于最短距离，当前目标选择不搜索完整路线。

## 6．第三层：SR导航与交互

对于相邻目的格 $y$，动作评分为：

$$Q_g^{SR}(x,y)=r_g(x)-c_{nav}+\gamma V_g(y),\qquad c_{nav}=0.1.$$

选择最大Q的邻居，并列均匀抽样。已位于目标格时，Agent返回 `INTERACT`。SR固定、不学习；同图同参数复用矩阵和动作概率。

## 7．累计真实收益学习

每个训练 episode 只记录实际模式的一条 $(C_i,f_i,R_i)$；拟合前令 $\phi_i=\phi(f_i)$。`agent.update` 在终止时将该经验交给 Meta，不生成其他模式的反事实奖励标签。对每个模式分别累计：

$$
G_C=\sum_{i:C_i=C}\phi_i\phi_i^\top,\qquad
b_C=\sum_{i:C_i=C}\phi_iR_i.
$$

调用 `meta.fit()` 时求解

$$
w_C=(G_C+\lambda I)^{-1}b_C,
\qquad\lambda=0.001.
$$

它与该模式全部累计真实样本上的 ridge 回归相同，包含偏置正则，没有 bootstrap 或逐段 TD。累计统计避免每次拟合重新扫描历史样本。`meta.update` 累计经验，`meta.fit` 才改变权重；当前实验每 100 个实际 trial 拟合一次。

当前 $c=0.16$ 恒定，成本列为偏置列的 0.16 倍，两个系数不能分别识别。保留五维输入，但解释时使用有效截距

$$b_C^{eff}=w_{C,0}+0.16w_{C,c}.$$

因此参数图解释有效截距与原始三个空间项，不声称单独学到了成本敏感性。RBF 的完整预测还包含 27 个基函数贡献；Notebook 额外显示相对 RBF 权重范数和全部权重列，原始三个系数不能解释全部非线性决策。模式之间的相对参数 $w_P-w_F$、$w_B-w_F$ 决定相对预测；某一行权重较大不直接代表使用能力较强。

## 8．固定执行器期望与数据类别

`build_navigation_steps(sr)` 求同一 SR 动作策略下到目标的期望移动步数：

$$h_g(g)=0,\qquad h_g(x)=1+\sum_yP_g(x,y)h_g(y).$$

`build_initial_steps(env, sr, navigation_steps)` 仅递归初态 000 可达的事件边界，严格遵循相同目标选择、Package 承诺和并列均匀概率，返回 Package-all、Batch、Free 的期望总步数。每完成一个事件再加一次交互，输出不含认知或环境成本。

`build_initial_values` 在此基础上计算

$$J_C(x;c)=100-0.1\,\mathbb E[T_C(x)]-cN_C.$$

全状态 `build_normative_values` 返回 $(n,27,3)$ 的剩余执行收益，模式顺序为 Package-all、Batch、Free，进度索引为 $9s_1+3s_2+s_3$；与初态递归计算一致。成功奖金计一次，入口认知费扣一次。

当前基础类别按三模式总期望成本的唯一最小者划分，跨模式并列另存。原 `task.optimal.classify_task` 比较 90 条合法事件顺序的全局最短距离，用作房间结构信息；它不再限制候选生成或新类别。Free 模式可能执行出 Package、Batch 形式的事件顺序，顺序形状与入口模式分开记录。

成本选择前按占位布局固定 80%／10%／10% 边界。成本候选为 0、0.02、0.04、0.08、0.16，只用训练与验证侧的数量、布局覆盖和成本优势选出 0.16，不读取训练成绩或测试侧统计。全部 201,600 个候选重分类后，Package 48,082、Batch 104,782、Free 48,736，本轮无并列。

基础集保留所有唯一占优任务。优势匹配基线的训练与公共评估抽取任务要求

$$1.0\le\Delta(x)=C_{(2)}(x)-C_{(1)}(x)<1.5,$$

其中 $C_{(1)},C_{(2)}$ 为最低和第二低总成本。三类在此区间内进一步采用相同分箱配额抽样，使收益优势的分布接近；共同区间本身不保证均值和中位数完全相同。实际分箱计数与四分位数保存在数据记录及 Notebook 中。

以上是优势匹配基线。完整收益差方案在固定训练布局中，同时考虑 $J_P-J_F$ 与 $J_B-J_F$ 两项收益差的联合结构；抽样规则与实际分布保存在对应数据目录。所有比较共用原固定验证／测试任务。类别和精确期望用于构造及评估，拟合仅使用 Agent 实际所选模式的真实回报。这是明确收益优势任务上的能力实验，结论不直接推广到弱优势任务；新旧任务不同，准确率差异不能全部归因于模型改善。

## 9．训练经历与能力形成过程

三个模型均为 `library="all"`，独立零权重，固定执行器与超参数相同：

| 训练经历 | Free | Package | Batch | 总数 |
|---|---:|---:|---:|---:|
| `free_package` | 1,500 | 1,500 | 0 | 3,000 |
| `free_batch` | 1,500 | 0 | 1,500 | 3,000 |
| `all` | 1,000 | 1,000 | 1,000 | 3,000 |

两个专门组共用相同 Free 任务，All 每类为对应专门组的子集。All 三类等量，Free 暴露比专门组少 500 个，因此三组不是 Free 经验完全相同的控制比较。训练曲线同时记录总 trial、遇到各类任务次数、实际执行各模式次数；遇到 Package 类任务并不等于执行了 Package。

全部 1,680 个占位布局按 seed=0 固定为训练 1,344、验证 168、测试 168。同布局的配对和格子变体不跨侧。公共验证、公共测试分别三类各 100 任务，所有模型共用。三侧分别按共同分箱配额匹配优势分布，不使用学习结果选择分箱或任务。专门组与三类均衡组的嵌套子集也按配额取样。优势匹配基线的实际输入、区间、分箱、冻结成本和指纹保存在 `learning_datasets/summary.json`；选中方案的数据路径以其正式结果 `summary.json` 的 `data_dir` 为准。

受控方案包含：

| 方案 | 训练数据 | 价值函数 | 真实反馈补覆盖 |
|---|---|---|---|
| `baseline` | 优势匹配 | 线性 | 无 |
| `data` | 完整收益差平衡 | 线性 | 无 |
| `coverage` | 优势匹配 | 线性 | 每 3 epoch |
| `value` | 优势匹配 | RBF | 无 |
| `combined` | 完整收益差平衡 | RBF | 每 3 epoch |

验证阶段固定两个种子、每种经历 5 epoch。五方案平均验证收益损失分别为 baseline 0.6644、data 0.8299、coverage 0.5986、value 0.6156、combined 0.7437；依预先规则选中 `coverage`。正式模型因此使用原优势匹配数据、五维线性价值函数与每 3 epoch 真实反馈覆盖；RBF 的 32 维模型仅作为本轮短程验证对照。正式五种子 × 三种经历 × 50 epoch 已全部完成，主模型保持五维线性；225 万次训练、45,000 次最终实际测试和全部 15 个权重重载核对均已完成。

反馈覆盖方案记录每个训练任务实际执行各模式的次数：先优先选择未观察过的模式，使每任务三模式都获得真实执行；此后每 3 epoch 选择该任务观察次数最少的模式，其他局使用 UCB 与 epsilon。强制模式仍调用同一执行器并记录实际收益，没有补入未执行模式的反事实标签。总 trial 数和每次拟合间隔保持一致。

先在固定验证集做短程比较，并按保存的选择规则冻结方案；不读取测试表现选方案。正式协议为 5 个训练种子、每种经历 50 epoch；每轮打乱全部 3,000 个任务，每 100 trial 拟合并保存检查点。共 225 万次实际训练。固定 SR 的唯一动作链可以压缩执行，实际移动步数与逐步执行随机数消耗不变；目标选择、随机分支和交互仍按原 Agent 规则执行。

能力评估关闭探索。对任务 $x$，令并列预测最优集合为

$$B_t(x)=\arg\max_C\hat Q_C(x;t),\qquad
\pi_t(C\mid x)=\frac{\mathbf1[C\in B_t(x)]}{|B_t(x)|}.$$

并列采用与 Meta 相同的 `rtol=0, atol=1e-10`。零权重时三模式概率精确为 1/3。每次参数更新在固定验证集上计算：

$$H_C(t)=\frac1{|T_C|}\sum_{x\in T_C}\pi_t(C\mid x),$$

$$U_C(t)=\frac1{|T\setminus T_C|}\sum_{x\notin T_C}\pi_t(C\mid x),$$

$$\operatorname{Regret}(t)=\frac1{|T|}\sum_{x\in T}
\left[\max_CJ_C(x)-\sum_C\pi_t(C\mid x)J_C(x)\right].$$

$H_C$ 为对应优势任务上的正确使用率，$U_C$ 为其他类别上的误用率。正确率上升应结合误用及 regret 解释，不能把训练探索比例当成能力。精确概率评估不消耗训练 RNG。固定任务上的边际

$$m_P(x;t)=\hat Q_P(x;t)-\max\{\hat Q_B(x;t),\hat Q_F(x;t)\}$$

连接参数变化与选择变化；Batch 同理。固定实例在查看学习结果前选定。

全部训练完成后，统一用保存的检查点计算公共测试曲线，最终模型固定取第 50 epoch。每个测试任务实际执行 10 次，与精确期望核对。另新建 Agent 只加载最终权重、清空训练统计，检查 Q、选择概率及固定种子执行一致，验证能力保存在参数中。它不等于证明继续接受其他训练后不会遗忘。

五个种子的差异表示固定数据集下的训练随机性，不是重新采样数据集的不确定性。不要求每个 epoch 单调进步；若初期快速形成、后期波动或能力未形成，都保留实际结果。

正式共同测试中，五种子均值的“基线 → 真实反馈覆盖方案”为：

| 训练经历 | Package 条件正确率 | Batch 条件正确率 | Free 条件正确率 | 整体收益损失 |
|---|---:|---:|---:|---:|
| Free + Package | 62.0% → 57.0% | 0.0% → 0.0% | 71.8% → 79.0% | 0.8615 → 0.7286 |
| Free + Batch | 0.0% → 0.0% | 49.0% → 61.4% | 88.0% → 82.0% | 0.7297 → 0.7013 |
| 三类各 1/3 | 56.0% → 49.4% | 55.0% → 67.6% | 64.8% → 58.0% | 0.5450 → 0.5511 |

本轮只改变实际反馈覆盖。它降低两个专门经历组的整体收益损失，但均衡组收益略退、Package 判断下降，未实现全面改善；测试结果不用于再选方案。全部模型最终 `unseen_task_modes=0`、`min_task_mode_count=8`、`coverage_trials=54000`，每任务仍执行 50 次、总 trial 为 150,000。充分覆盖真实反馈不保证当前五维线性价值函数在共同任务上形成全部能力。

整体策略曲线始终使用整个固定测试集：$\overline\pi_C(t)=|T|^{-1}\sum_{x\in T}\pi_t(C\mid x)$，其中 $|T|=300$。最终三种经历的 Package／Batch／Free 比例分别为 27.3%／0.0%／72.7%、0.0%／30.1%／69.9%、23.5%／32.2%／44.3%；它们不按真实类别拆分，不要求三种模式各占三分之一，也不替代条件正确率与收益损失。

另保留一项历史描述性检查：读取 `history/margin_ge_0p2` 历史模型与当前模型的最后权重，在归档测试集的同一批 300 个任务上计算条件正确率和 regret，不重训、不补实际执行、不回溯整条曲线。该测试集已用于前版报告，不称为全新未见评估，也不据此调整参数或抽样规则。这项历史比较的训练数据不同，不能单独归因于覆盖规则；上表的本轮基线与覆盖方案则使用相同训练数据，二者是不同的比较。

选中方案的结果保存在 `learning_comparison/selected/seed_<seed>/<经历>/`，包括实际训练日志、每次更新的权重、验证与测试指标、最终执行与重载检查。展示入口为 `notebooks/fit_distribution_agents.ipynb`，图保存在 `figures/learning_progress/`。

## 10．读取当前任务并执行

在项目根目录运行：

```python
import csv
import json
from pathlib import Path

from cognitivemap.agent import HRLAgent, MetaController, SRController
from cognitivemap.task import DeliveryEnv, plot_task

base = Path("data/maps/rooms_center_001")
result = base / "learning_comparison/selected"
model_params = json.loads((result / "summary.json").read_text())
data = Path(model_params["data_dir"])
params = json.loads((data / "summary.json").read_text())
with (data / "test.csv").open(newline="", encoding="utf-8") as file:
    task = next(csv.DictReader(file))

env = DeliveryEnv(data / "grid_layout.json", task, step_cost=params["step_cost"])
agent = HRLAgent(MetaController(selection_policy="argmax", value_model=model_params["value_model"]), SRController(),
                 cognitive_cost=params["cognitive_cost"])
plot_task(env, title=f"task_{task['task_id']}")
obs, _ = env.reset()
agent.reset(env)
while True:
    action = agent.get_action(obs)
    obs, reward, terminated, _, info = env.step(action)
    episode = agent.update(reward, obs, terminated, learn=False)
    if terminated:
        break
```

`reset` 清空当局状态并保留权重与累计训练统计。上例为零权重 Agent；正式训练完成后加载某个种子的最终参数：

```python
import numpy as np

weights = np.load(result / "seed_0/free_package/weights.npy")
meta = MetaController(weights=weights, library="all", selection_policy="argmax",
                      value_model=model_params["value_model"])
agent = HRLAgent(meta, SRController(), cognitive_cost=params["cognitive_cost"])
```

权重在线性模型中为 $3\times5$，RBF 中为 $3\times32$；行顺序为 Package-all、Batch、Free，前五列为偏置、CA、CB、CP、认知单位成本，RBF 其余列按保存的 `value_features` 顺序排列。新建 Meta 的训练计数和回归统计为零，测试使用 `learn=False`。

## 11．历史结果与当前主流程

前版优势 $\Delta\ge0.2$、未匹配分布的数据与五种子模型保存在 `history/margin_ge_0p2/learning_datasets/` 和 `history/margin_ge_0p2/learning_models/`，均相对于 `data/maps/rooms_center_001/`；图保存在项目根目录 `figures/history/margin_ge_0p2/`。`learning_models/` 保留 [1.0, 1.5) 优势匹配线性基线。当前主结果位于 `learning_comparison/selected/`，与基线共同测试的对照由 Notebook 展示；历史集合的描述性对照另行标注。

`distribution_models/` 保存先前固定成本 0.02、各 6,000 任务、单种子、每 epoch 拟合的结果。`cost_search/` 保存旧比例目标的成本扫描；最佳候选 0.16 未达到三组训练／验证最大偏差 5 个百分点的目标。它们不作为当前能力学习实验结果。

历史入口仍可通过 `script/train_distribution_agents.py --legacy` 复现，`--cognitive-cost`、`--eval-path` 仅作用于该入口。当前受控比较入口为 `script/run_learning_comparison.py`，只用验证集选方案，保持三侧布局边界、冻结成本与每 100 trial 更新协议；`train_distribution_agents.py` 保留单方案复现入口。

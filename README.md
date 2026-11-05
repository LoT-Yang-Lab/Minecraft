# 任务结构分类与在线Agent学习

新的 Agent 对照现已支持 **Tabular full、Linear full 和共同 Free-only**：三者共享固定事件控制器和SR，Full用初始三维房间距离学习程序价值，Free-only不学习。实例化、更新公式和逐步运行示例见[三组Agent接口](docs/agent_comparison.md)。现有分析2—4的结果仍保留原设置。

## 当前六个分析

1. [分析1：任务构建与特征分类](notebooks/1_task_classification.ipynb)：构建基础池、高优势池和训练block；展示标签过程，并仅从基础池抽样检查特征的分类效果。
2. [分析2：独立block的策略学习](notebooks/2_agent_sequential_learning.ipynb)：三模式Agent逐trial学习；比较四种训练结构、五种学习率，显示固定验证集上的策略比例、block均值及95%置信区间。
3. [分析3：九维特征与固定RBF](notebooks/3_agent_rbf_learning.ipynb)：沿用分析2的block流程和策略比例主图；补充九维线性对照、命中率与收益损失。
4. [分析4：九维特征与小型神经网络](notebooks/4_agent_neural_learning.ipynb)：沿用分析2的流程，每trial用实际收益直接更新9→4→1网络的全部层，补充线性对照与隐藏层变化。
5. [分析5：八类条件的客观成本优势覆盖率](notebooks/5_task_advantage_coverage.ipynb)：每类均匀有放回抽取3,000个具体格子任务，精确求Package-like／Batch-like／Mixed最小移动成本。主图暂用最低优势2步；1、2、3、5、10步各自单独画一张覆盖率图，不自动选择阈值。
6. [分析6：优势任务构建与三组Agent学习](notebooks/6_agent_learning_comparison.ipynb)：在一个Notebook中完成房间布局划分、每布局1,000次格子采样、布局内高优势筛选和完整学习对照。三类各1,200题；比较四种阶段结构、20次独立重复。展示优势筛选分布、理论结构优势图、独立的SR实际执行步数图、最终行为序列曲线和阶段程序概率热图。新任务在`data/maps/rooms_center_001/top_gap_task_datasets/`，训练结果在`data/agent_learning_comparison/`，图在`figures/agent_learning_comparison/`。

分析5依据[任务设计](docs/task-design.md)，单独使用room距离的近／远条件与实际格子移动成本；不使用分析1—4的奖励、认知成本或SR筛选。数据在`data/maps/rooms_center_001/room_task_advantage/`，图片在`figures/room_task_advantage/`。当前仍采用十房间地图，主阈值为探索性设置。

分析5末节使用固定优势门槛2步，从近近远／远远近／远远远分别筛出Batch-like／Package-like／Mixed有利任务，再随机无放回各取1,200题。三个任务池在`data/maps/rooms_center_001/advantage_task_datasets/`；也可直接运行`python script/build_advantage_datasets.py`构建，暂未划分训练／测试。

分析6独立生成新的高优势任务：沿用上述三个房间条件，在每个具体布局内部按目标结构相对另两种结构的最短移动优势排序，再在布局之间轮询均衡取题。Package、Batch、Mixed分别比较6、36、48条互斥事件序列；Mixed不是可选择全部90条序列的Free程序。占位布局在生成时全局隔离为校准／训练／测试，三个池不依赖分析5的随机任务文件。直接运行`python script/build_top_gap_datasets.py`也可构建；筛选不使用SR执行结果或学习表现。

**三种Meta设定分别为标准线性、固定RBF映射和可学习小网络。** 均只用实际执行模式的奖励逐trial更新。分析1中的逻辑回归、SVM和MLP用于独立的监督特征检查，不属于Agent的Meta模型。

以上三种Meta设定对应旧分析2—4。分析6使用新对照：原始三维房间距离、表格／无偏置线性价值、固定事件softmax、整局实际移动回报`R=-L`，不使用旧认知成本。正式设置及解释边界见[三组Agent说明](docs/agent_comparison.md)。

图片保存在 `figures/`；任务、模型和数值结果保存在 `data/`。

## 分析1：三层数据与特征检查

数据位于 `data/maps/rooms_center_001/task_datasets/`：

| 目录 | 用途 |
|---|---|
| `base/` | 1,680个占位布局×6种配对×200格子变体，通过全局结构稳定和固定SR执行一致检查的基础任务 |
| `high_gain/` | 最佳SR期望收益为正，且相对第二名优势严格大于20%的基础任务 |
| `blocks/` | 20个独立block，每个准备P30、B60、F90；四种结构使用相应前缀，共用固定验证集 |
| `classification/` | 仅从base每类抽取1,600训练、200验证、200测试，不按收益优势筛选 |
| `classification_models/` | 五组特征与三个监督分类模型的结果 |

三类事件顺序的定义：Package为三个完整的匹配Ai→Bi块；Batch为先全部A、再全部B；Free为其余合法顺序。类内顺序可以并列，跨类别并列的任务不进入对应基础类。基础池要求认知单位成本在[0,0.1]内全局类别稳定，并与认知成本0.1下固定SR执行的唯一收益最佳模式及其事件结构一致。

固定收益为 `100 − 0.5×动作数 − 0.1×认知单元数`。高优势条件比较最佳模式与第二名模式的精确SR期望收益。同一占位布局的全部配对和格子变体属于同一划分，避免跨训练和验证泄漏。

当前2,016,000个候选筛选后的数量：

| 类别 | 基础池 | 高优势池 |
|---|---:|---:|
| Package | 129,563 | 2,189 |
| Batch | 437,942 | 56,133 |
| Free | 622,035 | 93,757 |

验证集从高优势池取三类各200题，共600题，与训练占位布局隔离。分类分析单独使用基础池的6,000题，不能将监督分类成绩当作Agent学习成绩。

分析1直接调用任务生成、优势筛选和block构建函数。参数一致时复用已生成结果；`rebuild_base=True`、`refit_classifiers=True`分别显式重建基础池和重拟合分类模型。三维图直接嵌入Notebook，可拖动旋转。

## 分析2：标准线性Meta

每局开始选择一次Package、Batch或Free，执行到任务结束。输入为偏置与三个空间特征，三模式各有四个参数：

\[
Q_C(x)=w_C^\top z(x),\qquad
w_C\leftarrow w_C+\alpha\big(R-w_C^\top z\big)z.
\]

每局只更新实际执行模式的参数，不使用类别标签或未执行模式的收益。中层按模式约束与SR价值选择目标，底层使用SR导航，二者均不学习。

| 设置 | 当前值 |
|---|---|
| 四种训练结构 | 30P→30B；30P→60B；30P→30B→30F；30P→60B→90F |
| 独立重复 | 每种结构20个block，各自重置参数 |
| 输入处理 | 从3,086个去重训练盘面计算固定均值和标准差；偏置保持1 |
| 初始化与探索 | 三模式初始Q=30，ε=0.5；每阶段前6局三模式各执行两次，其后ε-greedy |
| 学习率 | 0.01、0.03、0.05、0.1、0.2分别运行 |

同一block的各结构共用任务前缀与随机流；各学习率共用任务、验证集、标准化和种子。每个学习率共8,400次真实反馈。

每trial更新后在同一600题验证集读取Q，最大值并列均分，关闭学习和探索。每个block及跨block均值的三种策略比例之和都是100%。π是模式使用比例，不是正确率。

曲线显示block均值，阴影和阶段末误差条为逐时刻95% t置信区间：`mean ± t(.975,19) × SD / sqrt(20)`。误差以block为单位；CSV保留原始区间，图中限制到0—100%。Notebook包含基线逐block轨迹、各学习率主图和同结构学习率对照。

```bash
python script/compare_block_learning_rates.py
```

单个学习率也可运行：

```bash
python script/train_block_learning.py --alpha 0.01
python script/plot_block_learning.py
```

Notebook在结果缺失或参数、代码来源变化时训练；`retrain=True`强制重训。所有预设学习率均展示，不按验证表现自动选参。

| 产物 | 位置 |
|---|---|
| 0.01基线 | `task_datasets/block_learning/` |
| 其他学习率 | `task_datasets/block_learning_rates/alpha_*/` |
| 图表 | `figures/block_learning/` |
| 逐trial记录 | 各结果目录的`history.csv`、`samples.csv` |
| 均值与区间 | `summary.csv` |
| 权重、特征与模型 | `weights.npz`、`inputs.npz`、`models.joblib` |

## 分析3：九维线性与固定RBF对照

两模型输入都是九项实际格子关系：匹配AB三项、AA三项、BB三项。九维线性有30个可学习参数；固定RBF保留原输入与偏置，再追加8个高斯激活，共54个参数。每trial仍只根据实际所选模式的收益更新该行，中心和宽度不学习。

8个中心只用去重训练盘面的标准化特征做KMeans确定（n_init=10、seed=0）；宽度为各中心最近邻距离的中位数，当前为2.589。所有block、结构、模式和学习率共用映射。任务、种子、初始化、探索和评估规则与分析2一致；对照只在九维线性与九维固定RBF之间解释，不能把相对三维模型的变化全部归因于RBF。

```bash
python script/train_rbf_blocks.py
```

结果保存到 `task_datasets/rbf_block_learning/`，每模型每学习率共8,400次反馈，总84,000次。图在 `figures/rbf_block_learning/`，Notebook直接展示；配对终点差值及95% t区间在 `paired_final.csv`。主图与分析2相同：五种学习率各一张2×2策略曲线图、四张同结构学习率对照图、四张α=0.01逐block图，以及阶段末比例表。线性对照和固定中心诊断放在补充部分，不按验证表现挑选学习率。

本次α=0.01下，四种结构的九维线性／固定RBF最终最优命中率依次为61.95%／58.65%、63.25%／48.22%、64.13%／57.31%、56.83%／53.81%。当前固定映射未改善混合验证集的最终选择；较大α也没有带来一致优势。追加RBF同时改变了输入范数和跨任务更新耦合，不能单凭这次结果把差异全部归因于表达能力。

## 分析4：小型神经网络逐trial学习

三个模式各有一个独立的9→4 Tanh→1网络，每模式45个参数、共135个参数。输入与分析3相同，是用训练盘面固定标准化的九项实际格子接近度。初始隐藏权重随机、输出权重为0、输出偏置为30，故所有任务的初始三模式Q均为30。

每trial执行所选模式，得到真实整局收益R后，对平方预测误差做一步普通SGD：只更新所选模式的全部网络参数。首次体验某模式时输出权重为0，因此首次隐藏层梯度为0；后续反馈更新隐藏层。没有固定RBF、经验回放、批量拟合、Adam、奖励改写或反事实收益。

```bash
python script/train_neural_blocks.py
```

任务、四种结构、20个独立block、600题固定验证集、五种学习率与探索规则均与分析2一致。分析4的主图、学习率对照、逐block轨迹和阶段表也采用分析2的格式；补充九维线性对照和隐藏层参数相对初始化的变化图。相同学习率不代表不同模型的实际更新幅度相同。

结果在 `task_datasets/neural_block_learning/`，图在 `figures/neural_block_learning/`。全部五种学习率均已执行，共84,000次实际反馈。本次α=0.01下，小网络四种结构的最终命中率分别为57.75%、49.90%、54.48%、50.08%，均低于九维线性对照；本次设定未显示小网络的终点优势。

## 代码与说明

- [MetaController](src/cognitivemap/agent/meta_controller.py)：线性预测、模式选择、在线更新。
- [NeuralMetaController](src/cognitivemap/agent/neural_meta_controller.py)：各模式独立的小网络与逐trial梯度更新。
- [HRLAgent](src/cognitivemap/agent/hrl_agent.py)：组织模式、目标和交互。
- [SRController](src/cognitivemap/agent/sr_controller.py)：固定目标价值与导航动作。
- [执行工具](script/agent_execution.py)：任务读取、SR快速执行和共享特征构造。
- [模型数学说明](docs/current_model.md)与[任务分类说明](docs/room_task_classification.md)。

历史实验不作为当前分析入口；当前非线性Agent入口为分析3和分析4，不提供旧批量训练接口。

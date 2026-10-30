# 任务结构分类与线性Agent学习

## 当前两个分析

1. [分析1：任务构建与特征分类](notebooks/1_task_classification.ipynb)：构建基础池、高优势池和训练block；展示标签过程，并仅从基础池抽样检查特征的分类效果。
2. [分析2：独立block的策略学习](notebooks/2_agent_sequential_learning.ipynb)：三模式Agent逐trial学习；比较四种训练结构、五种学习率，显示固定验证集上的策略比例、block均值及95%置信区间。

**Agent的Meta只保留标准线性价值函数与在线更新。** 不再提供其他价值模型或批量拟合入口。分析1中的逻辑回归、SVM和MLP用于独立的监督特征检查，不属于Agent的Meta模型。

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

## 代码与说明

- [MetaController](src/cognitivemap/agent/meta_controller.py)：线性预测、模式选择、在线更新。
- [HRLAgent](src/cognitivemap/agent/hrl_agent.py)：组织模式、目标和交互。
- [SRController](src/cognitivemap/agent/sr_controller.py)：固定目标价值与导航动作。
- [执行工具](script/agent_execution.py)：任务读取、SR快速执行和共享特征构造。
- [模型数学说明](docs/current_model.md)与[任务分类说明](docs/room_task_classification.md)。

历史实验的已保存数据与图保留，已删除的非线性或批量训练入口不再作为可运行流程提供。

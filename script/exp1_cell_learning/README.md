# 实验一 · 七档步差混合的反转学习

用同一批格子任务回答两个问题。Object 在训练从 Package 有利转为 Batch 有利、或反向切换后，是否会调整程序偏好？给定相同的题目，观察取送行为或收益能否分辨 Basic 和 Object？

## 题库与训练

1. 从[原始入选表](../../data/exp1_cell_task_selection/samples_500/item_cost_0/abs_gap_le_12_selected_5/selected_tasks.csv)取十种配送结构（I–VIII、X、XI），保留绝对步差 1 至 7 的原题。步差为固定 Batch 的实际动作数减去固定 Package 的实际动作数。正值表示 Package 有利，负值表示 Batch 有利。每种结构、每个有符号步差有 5 个格子级 level2 布局，每个布局取已选的那道具体任务。两库各有 350 道题。
2. 每个 trial 在当前阶段的题库中，依次均匀抽一个结构、一档绝对步差、一个布局。每道题被抽中的概率是 1/350。30+30 和 60+60 两种长度均按局有放回抽样。
3. 每种条件做 200 个独立 repeat。相同 repeat 内，三个 Agent 和三种学习率共用题序。两个训练顺序交换整块，块内顺序保持一致。短块使用同一 repeat 对应长块的前 30 题。Q 在 repeat 开始时归零，在两个 block 之间延续。
4. 三个正式 Agent 从[实验一地图](../../data/maps/exp1/grid_layout.json)的 L0 中心格出发，逐步执行、观测环境反馈。Basic 固定，Object 在局末用实际总回报更新选中的程序，Location 在局末用各区域调用得到的回报更新区域 Q。束宽为 1，搜索与导航采用固定并列规则，顶层按软最大概率抽样。动作成本 0.1，负载成本 0，β 为 1，α 分别为 0.1、0.2、0.3。完成一题的收益为六次取送所得的 6 分减去总动作成本。

## 读图

| 结果 | 观察量 |
|---|---|
| [题库静态核验](../../figures/exp1_cell_learning/task_audit.png) | 在全部 700 道题上逐题固定执行。左侧是 Basic 的三类序列，右侧是对应有利程序与 Basic 收益的胜、平、负。 |
| Object 偏好 · [30+30](../../figures/exp1_cell_learning/block_30/program_preferences.png) · [60+60](../../figures/exp1_cell_learning/block_60/program_preferences.png) | 每次训练反馈后，由当前两个 Q 计算程序概率。第 0 局两项均为 50%。阴影为跨 repeat 的逐点 95% t 区间。 |
| 训练行为 · [30+30](../../figures/exp1_cell_learning/block_30/training_behaviors.png) · [60+60](../../figures/exp1_cell_learning/block_60/training_behaviors.png) | 每个 repeat 的当局实际走完一条序列，按六次取送归为 Package、Batch 或 Mixed。每个时间点的分母是 200 个 repeat，阴影为逐点 95% Wilson 区间。 |
| [Basic 与学习中 Object 的同题比较](../../figures/exp1_cell_learning/basic_object_comparison.png) | 每块末 10 局的辨认正确率、目标序列率差和收益差。后两项取 Object 减 Basic。先在各 repeat 内逐题配对，再跨 repeat 计算均值与 95% t 区间。 |

辨认正确率假定题目已知，Basic 和 Object 各有一半概率。固定并列时，Basic 在一道题上只有一种序列类别。若观测类别与该题的 Basic 相同就判为 Basic，其余判为 Object。这个规则对 Basic 全部判对，对 Object 的正确率等于同题两者类别不同的比例。因此两类等权的辨认正确率为 **(1 + 类别不同率) / 2**。这些数值描述当前模拟 Agent 在该题库上的行为。

## 本次结果

**Object 在两个方向都学会了切换偏好。** 12 个条件中，第二块有利程序的平均选择概率从切换点到块末上升 14.6–20.7 个百分点，各自的 95% 配对区间均在零以上。换块后，平均概率首次超过 50% 所需的局数随学习率变化。α=0.1 为 16–17 局，α=0.2 为 7–8 局，α=0.3 为 4–5 局。

| 题库 | Basic 实际为 Mixed，可凭单局类别完全区分两者 | 未训练时辨认正确率（整库等权） | 每块末 10 局辨认正确率 | 每块末 10 局平均收益差（Object − Basic） |
|---|---:|---:|---:|---:|
| Package 有利 | 162/350（46.3%） | 86.6% | 84.3%–86.1% | −0.146 至 −0.102 |
| Batch 有利 | 191/350（54.6%） | 88.6% | 88.4%–90.1% | −0.056 至 −0.029 |

末 10 局的范围给出不同长度、训练顺序和学习率下的最小与最大均值。未训练时，Object 以相等概率选择两种程序。凡是 Basic 走 Mixed 的题，两者必然有不同的类别。对其余题，Object 有一半概率与 Basic 不同。若 Basic 走 Mixed 的题目比例为 $m$，两类等权的初始辨认率为 $0.75+0.25m$。图里用同一批实际抽中的题计算未训练参照。

**Basic 在两种训练阶段末 10 局的平均收益都更高。** 每库的七档步差等权，有利程序与另一 Object 程序的平均收益差恰为 0.4。Object 的两个 Q 在任务间共享。设选择有利程序的概率为 $p$，则整库的期望收益为另一程序的平均收益加 $0.4p$。Package 库的 Basic 平均收益是 1.813，另一程序是 1.471，追平 Basic 需要选对 85.4% 的题。Batch 库相应为 1.717 和 1.437，需要选对 69.8% 的题。作为数值参考，若两个 Q 恰等于题库内各程序的平均收益，β=1 时有利程序的 softmax 概率是 59.9%。

## 复现和数据

在项目根目录运行，`--workers` 控制并行的独立训练次数。

```bash
export PYTHONPATH=src:.
python -m script.exp1_cell_learning.task_bank
python -m script.exp1_cell_learning.train --workers 96
python -m script.exp1_cell_learning.analyze
```

[题库](../../data/exp1_cell_learning/task_bank.csv) 每题一行，保存六个实际格子和三个固定条件的结果。[排程](../../data/exp1_cell_learning/schedules.csv.gz) 保存每个 repeat 的有序题号，与[逐局记录](../../data/exp1_cell_learning/trials.csv.gz)按块长、顺序、repeat、trial 对齐。逐局记录包含六次取送、步数、收益、实际程序和 Q 更新前后数值。[设置](../../data/exp1_cell_learning/settings.json)保存种子、费用和输入文件校验值。

[逐局曲线](../../data/exp1_cell_learning/learning_curves.csv) · [每块起止偏好和同一 repeat 的概率变化](../../data/exp1_cell_learning/switch_summary.csv) · [整块与末 10 局的同题配对汇总](../../data/exp1_cell_learning/paired_agent_summary.csv) · [按配送结构统计的静态区分结果](../../data/exp1_cell_learning/task_audit.csv)

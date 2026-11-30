# 实验一 · 房内随机取送点的任务筛选

每个有编号的房间布局独立抽取一组不同的格子任务，已有每布局 50 题和 500 题两次运行。先按真实格子移动距离筛选，再在同一道题上比较三个执行器的实际收益。零负载与负载成本 0.02 共用一份题单。

## 复现

从项目根目录执行。第二步用 200 个进程按取送事件批量计算，同时写出两种成本的执行表。

```bash
python script/exp1_cell_task_selection/step1_sample_and_screen.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python script/exp1_cell_task_selection/step2_execute_agents.py --workers 200 --engine events
python script/exp1_cell_task_selection/step3_select_and_summarize.py
```

以上命令使用默认的每布局 50 题。复现每布局 500 题时，三个脚本都加上 `--data-dir data/exp1_cell_task_selection/samples_500`，第一步加上 `--samples-per-layout 500 --seed 20261129`，第三步加上 `--report-dir figures/exp1_cell_task_selection/samples_500`。

### 第四步 · 每种配送结构取 10 道 Package 题

在上述 500 题版本运行后执行 `python script/exp1_cell_task_selection/step4_select_package_tasks.py`。[入选题单](../../data/exp1_cell_task_selection/samples_500/item_cost_0/advantage_ge_0p4/package_10_per_structure.csv) 保留原始 level0、实际格子、三个执行序列和收益。

1. 使用零负载的 Package 候选，以实际收益差 $V_P-\max(V_{\rm Basic},V_B)$ 配额。各结构在 0.4、0.5、0.6、0.7 四档分别取 5、2、2、1 题。III 和 X 各只有 10 种达标的房间取送点位布局，X 中有 5 种仅支持 0.4，因此给该档保留 5 个名额。
2. 同一结构内，每种房间取送点位布局（`room_level3`）只取一次。先分配较高优势档，每次用二分匹配检查剩余名额仍能分给不同布局。优先覆盖当前较少出现的配送矩阵，同等时选择与已选任务最近距离最大的一题。距离用起点和六个取送点之间的 21 个格子距离计算，并对三对物品的六种同步换名取最小 RMS。并列使用固定种子 20261129。
3. 2–2–2 选 50 题，3–2–1 选 50 题。IX 在该候选库中无达标题。IV 的 10 题保留 `reserved_for_probe=True`，其余 90 题可用于 Package 训练。题单按选题顺序排列，实验呈现顺序另行安排。

## 任务与编号

保留实验一的地图、起点 L0 中心格及房间约束。每个房间最多一个取送点，区域占用为 2–2–2 或 3–2–1 的任意区域排列。给定一个 level1，三件物品的取件点和投放点各有 9 个格子可选。从这 $9^6$ 个组合中均匀无放回抽样，随机种子为 20261129。

| 编号 | 比较两个任务时保留的信息 |
|---|---|
| level0 | 带编号的六个实际格子，顺序为 A、B、C、a、b、c。编号由 level1 和六个房内格的九进制编码决定。 |
| level1 | 带编号的六个房间，沿用原联合题库的编号。 |
| level2 | 三对（取件格、对应投放格）。先将每一对绑定，再对三对排序。 |
| level3 | 三个取件格的集合和三个投放格的集合。两组分别排序，保留取送角色。 |

level2 和 level3 将规范化的六个格子编号用 90 进制存为整数，各自在同一地图上无碰撞。两者都以实际格子为准。只交换 a、b 两个投放格会改变 level2，保留 level3；同时交换 A/B 和 a/b 则两个编号都保留。实际运行仍按 level0 分别执行，保留 Agent 的并列选择规则。

## 筛选与收益

1. 对 90 条合法的取送顺序分别求格子最短移动步数，从 L0 中心出发，每次跨门为一步，最后一次投放后结束。Package、Batch、Mixed 各有 6、36、48 条顺序。仅保留最短类别唯一且为 Package 或 Batch 的任务，允许同类内多条顺序并列。记录的 `h_package`、`h_batch`、`h_mixed` 不含六次公共取送动作。
2. 对每个保留的 level0，计算 Basic、固定 Package、固定 Batch 在两种成本下的表现。束宽为 1，固定并列顺序，关闭学习。每个条件单独保存取送序列、序列类别、总动作数和未折扣收益。每局收益为 $V=6-0.1N-c\sum_t L_t$，其中 $N$ 为含取送的总动作数，$L_t$ 为第 $t$ 个动作前背包内的物品数，$c$ 为负载成本。
3. 若目标类为 $T$，仅当 Basic 走出 Mixed，且 $V_T-\max(V_{\rm Basic},V_{\text{另一固定策略}})>0$ 时进入候选集。报告中的优势范围是入选任务的该收益差最小值和最大值。统计单位为 level0；level2、level3 的数量在各自范围内单独去重。IV 组的预留探测题保留标记并计入。

### 第二步的两种执行方式

`--engine stepwise` 是默认入口。每一步调用 Agent 选择物理动作、环境执行和 Agent 接收反馈。最初的每布局 50 题结果使用此方式生成。

`--engine events` 适合当前固定策略的批量筛选。先从三个 Agent 的搜索图读取各进度下允许的取送动作和并列顺序，再从正式 SR 导航策略读取每对格子的实际移动步数。每次交互后按新进度选择下一个目标。若到候选目标需移动 $d$ 步、当前携带 $L$ 件，该段成本为 $(d+1)(0.1+cL)$。当前束宽为 1，所有候选共用同一个正乘数，两种负载成本会选出相同的六次事件。每段在交互完成后更新负载，两种收益分别结算。运行清单的 `engine` 字段记录所用方法。

在每布局 50 题的完整理论池上实测，879,926 题、两种成本、200 个进程，第二步逐格执行约 8 分 29 秒，事件方式约 3.8 秒，均含写出执行表。5,279,556 条记录的序列、类别、步数和收益数值逐行一致。整数结算将原 CSV 中的负零统一写成零。用两套执行表分别筛选得到相同的四份候选清单和结构统计。

## 结果

- 每布局 500 题的[分结构统计表](../../figures/exp1_cell_task_selection/samples_500/structure_summary.md)、[含 level0–3 去重数的 CSV](../../data/exp1_cell_task_selection/samples_500/structure_summary.csv) 和[两种成本的候选与执行明细](../../data/exp1_cell_task_selection/samples_500/)。
- 在 500 题版本的第二步执行完毕后，运行 `python script/exp1_cell_task_selection/plot_level2_step_gap_by_structure.py`。使用零负载下的全部执行记录，以固定 Batch 的实际步数减去固定 Package 的实际步数，分成九档。每种格子级 level2 计一次。图中每格显示行内百分比（布局数），分母为本配送结构的布局数。同一布局在已采样的物品编号下落入多个档时，取出现最多的档。并列时取并列档中最小 level0 所在的档。[热图](../../figures/exp1_cell_task_selection/samples_500/item_cost_0/level2_step_gap_by_structure.png) · [逐格布局数和行内百分比](../../data/exp1_cell_task_selection/samples_500/item_cost_0/level2_step_gap_by_structure.csv)
- 加上 `--exact-steps` 可生成逐步明细。每个 level2 沿用九档图中所选档内编号最小的具体任务，按其实际步差计入一列。500 题版本覆盖 −37 至 +21 的全部 59 个整数，各列按上方的区间合计即可还原九档图。图中每格上方是行内百分比，下方括号内是布局数。[59 列热图](../../figures/exp1_cell_task_selection/samples_500/item_cost_0/level2_step_gap_by_structure_exact.png) · [可放大的 PDF](../../figures/exp1_cell_task_selection/samples_500/item_cost_0/level2_step_gap_by_structure_exact.pdf) · [649 格计数](../../data/exp1_cell_task_selection/samples_500/item_cost_0/level2_step_gap_by_structure_exact.csv)
- 加上 `--max-abs-gap 12` 可只看 −12 到 +12 步（含两端与持平）。百分比仍以该结构的全部布局为分母，颜色沿用 59 列图的色阶。[25 列热图](../../figures/exp1_cell_task_selection/samples_500/item_cost_0/level2_step_gap_by_structure_exact_abs_le_12.png) · [可放大的 PDF](../../figures/exp1_cell_task_selection/samples_500/item_cost_0/level2_step_gap_by_structure_exact_abs_le_12.pdf) · [275 格计数](../../data/exp1_cell_task_selection/samples_500/item_cost_0/level2_step_gap_by_structure_exact_abs_le_12.csv)
- **按 25 列热图分格挑题。** 运行 `python script/exp1_cell_task_selection/select_layouts_by_step_gap.py`。在每个「配送结构 × 实际步差」格中，先沿用热图的 level0 代表，再从这些不同的 level2 中最多选 5 个。距离用起点与六个取送点之间的 21 个格子最短路，在三对物品的六种同步换名中取最小均方根差（RMS，单位为步）。
  候选超过 5 个时，从最小 level2 出发取最远者作为首选，此后每次加入到已选题的最小距离最大者，并列取最小 level2。候选不超过 5 个时全选。[具体题单](../../data/exp1_cell_task_selection/samples_500/item_cost_0/abs_gap_le_12_selected_5/selected_tasks.csv) 按格保存代表题号、起点、六个格子和实测步数。`nearest_selected_rms` 是到本格另一道入选题的最近距离，零表示两题格子编号有别、但在 21 维距离特征上同形。[分格统计](../../data/exp1_cell_task_selection/samples_500/item_cost_0/abs_gap_le_12_selected_5/cell_summary.csv) 给出候选数、入选数、最近一对的 RMS 和零距离题对数。
- **查看入选题的实际布局。** 打开[分结构、步差的图集索引](../../figures/exp1_cell_task_selection/samples_500/item_cost_0/abs_gap_le_12_selected_5/index.html)，点入选数即可并排查看本格所有题目。按[实验一图 1](../../docs/note/Task-design-exp1.md)的三角布局展示十个房间，Λ₁ 在上、Λ₂ 在右下、Λ₃ 在左下。每间房保留原题的 3×3 格和上下左右方向，左起第一幅标出房间编号。实心方块为取件，空心圆为投放，A 蓝、B 紫、C 青绿，同字母配对。图中 ID 对应原始 level0。运行 `python script/exp1_cell_task_selection/plot_selected_step_gap_layouts.py` 可从题单重画。
- 零负载的最大实际优势例题：[Package 省 13 步](../../figures/exp1_cell_task_selection/samples_500/item_cost_0/max_advantage_examples/package_13_steps.png)、[Batch 省 19 步](../../figures/exp1_cell_task_selection/samples_500/item_cost_0/max_advantage_examples/batch_19_steps.png)。运行 `python script/exp1_cell_task_selection/plot_max_advantage_examples.py` 可重画。图中同时给出从 L0 出发、枚举 90 条合法取送顺序得到的全局最短路线。

每布局 50 题的结果如下。

- [按区域占用、结构和成本比较候选数及优势范围](../../figures/exp1_cell_task_selection/structure_summary.md)
- [包含 level0–3 去重数的统计 CSV](../../data/exp1_cell_task_selection/structure_summary.csv)
- [采样记录](../../data/exp1_cell_task_selection/sampling_manifest.json)和[共享理论题库](../../data/exp1_cell_task_selection/theoretical_pool.csv)
- [零成本输出](../../data/exp1_cell_task_selection/item_cost_0/)和[成本 0.02 输出](../../data/exp1_cell_task_selection/item_cost_0p02/)，各含执行记录、运行参数、Package 候选及 Batch 候选。

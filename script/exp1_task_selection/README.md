# 实验一任务筛选

从项目根目录依次运行以下五步。任务、执行和候选数据写入 `data/exp1_task_selection/combined/`。最终结果为[结构统计](../../figures/exp1_task_selection/combined/structure_groups.html)和[按实际收益优势分列的两张表](../../figures/exp1_task_selection/combined/candidate_advantage.md)。

```bash
python script/exp1_task_selection/step1_generate_layouts.py
python script/exp1_task_selection/step2_classify_shortest_patterns.py
python script/exp1_task_selection/step3_execute_agents.py
python script/exp1_task_selection/step4_select_object_candidates.py
python script/exp1_task_selection/step5_summarize_candidates.py
```

| 步骤 | 输入与输出 |
|---|---|
| 1. 枚举任务 | 三个取件点和三个投放点位于六个不同房间的中心格，玩家从 L0 中心出发。枚举每区各 2 点，以及各区分别含 3、2、1 点的六种排列。每道题同时记录三级布局编号、区域占用、有向拓扑及所属的 I–XI 组。 |
| 2. 求理论最短 | 对每道题穷举合法取送序列，分别求 Package、Batch、Mixed 的最少房间跳数，记录所有并列最短的类别。 |
| 3. 执行 Agent | 对同一道题运行 Basic、固定 Package 和固定 Batch 各一次，beam width 为 1，保存实际序列、类别、总步数和收益。三次执行通过全局 level1 编号与任务表关联。 |
| 4. 筛选候选 | 目标类别须为理论上唯一最短的类别，Basic 须走出 Mixed，且固定目标策略的收益须严格高于另外两种执行方式。分别输出 Package、Batch 候选 CSV。 |
| 5. 按组统计 | 同一份 HTML 中分别汇总执行筛选后的候选集和理论唯一最短的任务。每种口径上表按具体任务、下表按 level2 去重；Package 和 Batch 各占一行，列出 11 组结构、矩阵 M 及可展开的 κ 明细。 |

**统计口径。** level2 保留三对取送房间，忽略整对重命名。I–V 对应均衡占用的五种结构；VI–XI 各合并一对配送方向相反的拓扑。合并发生在统计层，每道具体任务始终独立计算理论最短和实际执行收益。

与房内随机摆放作对照时，运行 `python script/exp1_cell_task_selection/plot_level2_step_gap_by_structure.py --room-centers`。先保留理论唯一最短类别为 Package 或 Batch 的任务，再按固定 Batch 步数减去固定 Package 步数分九档。每个中心格 level2 有六种整对换名，按出现最多的档计一次。若并列，取并列档中最小 level1 所在的档。[中心格热图](../../figures/exp1_task_selection/combined/level2_step_gap_by_structure.png) · [逐格计数](../../data/exp1_task_selection/combined/level2_step_gap_by_structure.csv)

**优势表。** `advantage` 等于固定目标策略的实际收益减去另外两种执行方式的最高收益。两张表分别汇总 2–2–2 和 3–2–1 候选集，按精确优势值统计具体任务数。

**负载成本对照。** 零成本基线在 `combined/`。每步每件成本 0.02 的对照实验在 `item_cost_0p02/`，理论类别仍按房间跳数判定。复现时，第一步用 `--output` 指定对照目录的 `task_layouts.csv`，第二、三步用 `--input` 读取它，第三步加 `--item-cost 0.02`。第四、五步均用 `--data-dir` 指定该数据目录，第五步用 `--output-dir figures/exp1_task_selection/item_cost_0p02` 单独保存报告。

运行 `python script/exp1_cell_task_selection/plot_level2_step_gap_by_structure.py --room-centers 0.02` 可重画中心格收益差热图。对同一批布局计算固定 Package 减去固定 Batch 的实际收益差，零值单列。正负两侧按绝对差 0.40、0.80、1.30 分切成四档，恰好等于分界值时归入优势较大的一档。每个 level2 的六种换名按上述规则合计一票。[收益差热图](../../figures/exp1_task_selection/item_cost_0p02/level2_reward_gap_by_structure.png) · [逐格计数](../../data/exp1_task_selection/item_cost_0p02/level2_reward_gap_by_structure.csv)

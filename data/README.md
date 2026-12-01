# 数据目录

公共地图和参考任务放在 `environment/`。四个分析模块各用一个与 `script/` 同名的目录。共享环境输入和 λ 发布题库随仓库保存，单题日志、批量认知地图和训练结果由相应脚本在本地生成。

| 目录 | 保存内容 | 对应入口 |
|---|---|---|
| `environment/` | 十房间、90 格的地图，参考任务 `problem.json` 和两份 PDDL 文件。纯环境示例将逐步日志写入 `example/trace.json`。 | [地图](environment/grid_layout.json) · [环境示例脚本](../script/run_task.py) |
| `basic_agent/` | Basic 的单题执行和批量认知地图 | [Basic 脚本说明](../script/basic_agent/README.md) |
| `object_agent/` | Object 的单题执行和批量认知地图。单题结果按 `example/package/`、`example/batch/` 分开保存。 | [Object 脚本说明](../script/object_agent/README.md) |
| `location_agent/` | Location 的单题区域调用记录，以及循环配送任务的批量认知地图 | [Location 脚本说明](../script/location_agent/README.md) |
| `exp1_non_entry_centers/` | 实验一的任务筛选、λ 题库和反转学习结果 | [题库与字段说明](exp1_non_entry_centers/lambda_task_dataset/README.md) |

## 查看或重建 Agent 的结果

- **看一局怎么走**：运行对应模块的 `step1_example.py`。在 `example/` 中，`problem.json` 是初态与目标，`trace.json` 是主运行的逐步记录，`comparison_trials.json` 可对照不同搜索束宽的实际轨迹。轨迹图保存在项目根目录的 `figures/` 下。
- **看理论图与经验图有多接近**：打开对应模块的 `cognitive_map/summary.json`。逐题核对可读 `comparisons.json`，追溯原始执行可读 `trials.jsonl.gz`。从头生成按 **3 生成任务 → 2 枚举理论图 → 4 执行 → 5 重建与比较 → 6 绘图** 的顺序运行。[各阶段输入与输出](../script/README.md#六个步骤)

## 选用 λ 题库或学习结果

实验一在三个区域各放两个取送点，入口房间留空。筛选后，11 个 λ 共用同一批 78 道具体任务。每个 λ 根据 **Batch 最低成本减去 Package 最低成本** 单独分成五档。跨表对照同一道题使用 `delivery_pair_layout_id`。[分档汇总](exp1_non_entry_centers/lambda_task_dataset/band_summary.csv)

| 在 `exp1_non_entry_centers/` 下找 | 用途 |
|---|---|
| `tasks.csv`、`basic_pair_layouts_item_cost_0.csv` | 追溯 720 道原始任务，以及 Basic 在 120 个配对布局上的筛选记录。 |
| `basic_mixed_lambda_bands/` | 本地生成的运行题库。训练脚本从这里读取各 λ 的任务表。[生成脚本](../script/exp1_non_entry_centers/step4_build_lambda_datasets.py) |
| `lambda_task_dataset/` | 可独立使用的发布包，含任务表、字段说明、示例图和逐档布局图。[示例任务表](exp1_non_entry_centers/lambda_task_dataset/lambda_0.0.csv) |
| `object_lambda_learning/` | 反转学习日志与汇总。在 `learning_rates/` 下，`timecourse.csv` 记录 Object 的程序选择及由 Q 算出的概率，`actual_sequence_timecourse.csv` 记录三类 Agent 实际产生的取送序列比例。[训练脚本](../script/exp1_non_entry_centers/step6a_train_object_lambda_learning.py) · [汇总脚本](../script/exp1_non_entry_centers/step8a_analyze_object_learning_timecourse.py) |

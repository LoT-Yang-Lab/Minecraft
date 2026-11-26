# 两种训练顺序与三个学习率的逐局比较

**左列先 Package 再 Batch，右列先 Batch 再 Package。** 从上到下三行分别是 α=0.1、0.2、0.3。左右两边各独立训练 200 次，每次从 Q=0 开始，跨阶段保留 Q。对同一个重复，将原排程的两个完整阶段交换位置，保留各阶段内的题目、格子和出现顺序，并沿用相同的随机种子。

**程序概率图**显示 Object 在本局收益更新 Q 后选 Package 或 Batch 的概率，trial 0 是训练前。**实际行为图**在每个顺序下都分别展示 Basic、Object 和 Location，把每局的六个真实取送事件归为 Package、Batch 或 Mixed。每点是该训练 trial 的 200 次重复汇总；阴影分别是均值的逐点 95% t 区间和行为比例的逐点 Wilson 区间。

## 阶段末程序概率与图件

下表以 Object 为例，每格三个数依次为 α=0.1 / 0.2 / 0.3。比较“Package 段末”时，左列读取第一个阶段末，右列读取第二个阶段末；比较“Batch 段末”时顺序相反。比较同一类任务的结果时请沿同一指标列阅读。

### 每房最多一个端点

| 每段训练局数和抽样 | 训练顺序 | Package 段末选 Package | Batch 段末选 Batch | 两种顺序左右对照 |
|---|---|---:|---:|---|
| 30+30，无放回 | Package → Batch | 67.46% / 69.70% / 68.99% | 49.15% / 55.97% / 57.37% | [程序概率](../../figures/world_executions/per_region_2_max_per_room_1/object_learning/program_preferences.png) · [实际行为](../../figures/world_executions/per_region_2_max_per_room_1/object_learning/training_behaviors.png) |
| 30+30，无放回 | Batch → Package | 59.59% / 63.60% / 64.43% | 57.32% / 58.76% / 59.21% | 同上 |
| 60+60，有放回 | Package → Batch | 70.06% / 67.06% / 65.37% | 56.36% / 57.89% / 58.06% | [程序概率](../../figures/world_executions/per_region_2_max_per_room_1/object_learning_60_with_replacement/program_preferences.png) · [实际行为](../../figures/world_executions/per_region_2_max_per_room_1/object_learning_60_with_replacement/training_behaviors.png) |
| 60+60，有放回 | Batch → Package | 63.45% / 64.60% / 64.75% | 60.95% / 58.85% / 57.94% | 同上 |

### 同房不同格，全量入选题库

| 每段训练局数和抽样 | 训练顺序 | Package 段末选 Package | Batch 段末选 Batch | 两种顺序左右对照 |
|---|---|---:|---:|---|
| 30+30，无放回 | Package → Batch | 64.60% / 65.43% / 63.54% | 49.41% / 56.62% / 57.19% | [程序概率](../../figures/world_executions/per_region_2_max_per_room_2/object_learning/program_preferences.png) · [实际行为](../../figures/world_executions/per_region_2_max_per_room_2/object_learning/training_behaviors.png) |
| 30+30，无放回 | Batch → Package | 55.21% / 60.10% / 60.66% | 59.75% / 60.75% / 59.42% | 同上 |
| 60+60，有放回 | Package → Batch | 64.57% / 61.37% / 61.27% | 56.73% / 57.86% / 57.87% | [程序概率](../../figures/world_executions/per_region_2_max_per_room_2/object_learning_60_with_replacement/program_preferences.png) · [实际行为](../../figures/world_executions/per_region_2_max_per_room_2/object_learning_60_with_replacement/training_behaviors.png) |
| 60+60，有放回 | Batch → Package | 59.78% / 60.83% / 60.76% | 60.31% / 58.41% / 58.21% | 同上 |

### 同房不同格，优势 > 0.4

| 每段训练局数和抽样 | 训练顺序 | Package 段末选 Package | Batch 段末选 Batch | 两种顺序左右对照 |
|---|---|---:|---:|---|
| 30+30，有放回 | Package → Batch | 69.17% / 70.25% / 69.59% | 53.34% / 61.69% / 63.10% | [程序概率](../../figures/world_executions/per_region_2_max_per_room_2/advantage_gt_0p4/object_learning_30_with_replacement/program_preferences.png) · [实际行为](../../figures/world_executions/per_region_2_max_per_room_2/advantage_gt_0p4/object_learning_30_with_replacement/training_behaviors.png) |
| 30+30，有放回 | Batch → Package | 57.28% / 64.54% / 65.71% | 66.53% / 67.61% / 66.23% | 同上 |
| 60+60，有放回 | Package → Batch | 71.53% / 68.37% / 67.44% | 61.82% / 63.71% / 63.60% | [程序概率](../../figures/world_executions/per_region_2_max_per_room_2/advantage_gt_0p4/object_learning_60_with_replacement/program_preferences.png) · [实际行为](../../figures/world_executions/per_region_2_max_per_room_2/advantage_gt_0p4/object_learning_60_with_replacement/training_behaviors.png) |
| 60+60，有放回 | Batch → Package | 64.90% / 66.38% / 66.08% | 67.73% / 65.09% / 64.78% | 同上 |

## 高优势子集的顺序效应

- **30+30 局，α=0.3。** Package 放在第一段与第二段时，段末选 Package 的概率分别为 69.59% 和 65.71%（后段减前段 -3.88 个百分点）。Batch 放在第一段与第二段时，段末选 Batch 的概率分别为 66.23% 和 63.10%（后段减前段 -3.13 个百分点）。
- **60+60 局，α=0.3。** Package 放在第一段与第二段时，段末选 Package 的概率分别为 67.44% 和 66.08%（后段减前段 -1.36 个百分点）。Batch 放在第一段与第二段时，段末选 Batch 的概率分别为 64.78% 和 63.60%（后段减前段 -1.18 个百分点）。

高优势子集中 Package 有 16 种占房布局，Batch 有 5 种，两种训练长度均有放回抽样。表中差异衡量在这一固定题库和训练排程中，先经历另一种程序任务后再进入当前阶段的结果。有关高优势子集反序训练的原始数据，可按每段长度查看。[30+30 排程与逐局记录](../../data/world_executions/per_region_2_max_per_room_2/advantage_gt_0p4/object_learning_30_with_replacement/batch_then_package/) · [60+60 排程与逐局记录](../../data/world_executions/per_region_2_max_per_room_2/advantage_gt_0p4/object_learning_60_with_replacement/batch_then_package/)

## 复现其中一组

下例在已经保存正序 60+60 局基准排程的高优势子集上，重跑正序的 α=0.2、0.3 和反序的三个学习率，再绘制两列对照图。其他设计相应使用原排程、每段长度及其有放回或无放回选项。

```bash
pool=per_region_2_max_per_room_2/advantage_gt_0p4
design=object_learning_60_with_replacement
data_dir=data/world_executions/$pool
run=$data_dir/$design
fig_dir=figures/world_executions/$pool/$design
for rate in 0.2 0.3; do
  python -m script.world_executions.step9_train_object_sequence --data-dir "$data_dir" --per-block 60 --with-replacement --repeats 200 --alpha "$rate" --baseline-schedule "$run/schedule.csv"
done
for rate in 0.1 0.2 0.3; do
  output=$run/batch_then_package
  case "$rate" in
    0.2) output=$output/alpha_0p2 ;;
    0.3) output=$output/alpha_0p3 ;;
  esac
  python -m script.world_executions.step9_train_object_sequence --data-dir "$data_dir" --per-block 60 --with-replacement --repeats 200 --alpha "$rate" --baseline-schedule "$run/schedule.csv" --reverse-blocks --output-dir "$output"
done
python -m script.world_executions.step10_plot_object_learning --data-dir "$run" --figure-dir "$fig_dir"
```

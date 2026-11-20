# 任务分析脚本

本目录保留原分析9、10的实现，与三个Agent的执行及认知地图流程分开。
原Notebook的分析定义、默认参数和数据目录不变，引用路径已更新为`script.task_analysis`。

已有任务池的缓存元数据已同步脚本新路径；迁移前核验了全部输出摘要，并确认生成代码仅修改项目根目录层级。
没有重新采样任务。原脚本路径与摘要保存在任务池`summary.json`的`script_relocation`字段，源码校验仍保留。

| 分析内容 | 脚本 |
|---|---|
| 真实格子任务及优势分布 | `build_fixed_center_tasks.py`、`plot_fixed_center_tasks.py` |
| 21维特征与PCA | `analyze_fixed_center_features.py`、`plot_fixed_center_features.py` |
| 地图特征与MDS | `analyze_fixed_center_mds.py`、`plot_fixed_center_mds.py` |
| 半径分组与代表任务 | `select_fixed_center_radius.py`、`plot_fixed_center_radius.py` |
| 房间拓扑任务优势 | `analyze_room_topology_advantages.py` |

对应Notebook：

- `notebooks/9_fixed_center_task_advantages.ipynb`
- `notebooks/10_room_topology_task_advantages.ipynb`

例如：`python script/task_analysis/analyze_room_topology_advantages.py`。

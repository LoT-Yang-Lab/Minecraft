"""配送主流程的统一导入入口，集中导出环境、规则、地图及三个Agent。

使用时可从 cognitivemap.delivery 直接导入这些名字，而无需依赖内部文件位置。
RoomMap/Domain/Problem描述空间、规则与本局问题；DeliveryEnv执行动作并产生日志；
Agent负责选择操作与物理方向，SRNavigator是它们共用的导航和期望成本计算组件。
"""

# 空间和任务描述不包含行为选择，既能由手写脚本调用，也能交给Agent使用。
from .map import Action, RoomMap
from .task import Domain, Operation, Problem

# StepRecord是一个真实物理步的记录，认知地图分析据此恢复经验转移。
from .environment import DeliveryEnv, StepRecord

# Basic无可学习的程序Q；Object与Location分别学习程序偏好和区域偏好。
from .agent import BasicAgent, ObjectAgent, SRNavigator
from .location_agent import LocationAgent

# 公共名称列表同时说明本模块对外暴露的接口；内部辅助函数留在各实现文件中。
__all__ = [
    "Action",
    "RoomMap",
    "Domain",
    "Operation",
    "Problem",
    "DeliveryEnv",
    "StepRecord",
    "BasicAgent",
    "ObjectAgent",
    "LocationAgent",
    "SRNavigator",
]

(define (domain delivery)
  (:requirements :strips :typing :equality :negative-preconditions :conditional-effects)
  (:types entity place - object actor item destination - entity cell room region - place)
  (:constants agent - actor)
  ; Navigate 只声明起点和终点；区域与负载由 Agent 执行上下文提供。
  ; 真实上下左右及取送动作、逐步奖励和成本由独立环境执行。
  ; 此文件为形式化参考；运行时 Python 使用同名规则模板与绑定动作。
  (:predicates
    (At ?x0 - entity ?x1 - cell)
    (Matched ?x0 - item ?x1 - destination)
    (In ?x0 - place ?x1 - place)
    (Uncollected ?x0 - item)
    (Carrying ?x0 - item)
    (Delivered ?x0 - item)
  )
  (:action Navigate
    :parameters (?z_from - cell ?z_to - cell)
    :precondition (At agent ?z_from)
    :effect (and (At agent ?z_to) (when (not (= ?z_from ?z_to)) (not (At agent ?z_from))))
  )
  (:action Pickup
    :parameters (?i - item ?z - cell)
    :precondition (and (Uncollected ?i) (At agent ?z) (At ?i ?z))
    :effect (and (Carrying ?i) (not (Uncollected ?i)) (not (At ?i ?z)))
  )
  (:action Deliver
    ; 形式化定义显式给出目的地 h；Python 的 Deliver(i,z) 按任务配对补定 h。
    :parameters (?i - item ?h - destination ?z - cell)
    :precondition (and (Carrying ?i) (Matched ?i ?h) (At agent ?z) (At ?h ?z))
    :effect (and (Delivered ?i) (At ?i ?z) (not (Carrying ?i)))
  )
)

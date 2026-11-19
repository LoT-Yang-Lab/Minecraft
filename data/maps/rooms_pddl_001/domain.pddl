(define (domain delivery)
  (:requirements :strips :typing :equality :negative-preconditions :conditional-effects)
  (:types entity place - object actor item destination - entity cell room region - place)
  (:constants agent - actor)
  ; Navigate 只声明起点和终点，执行范围与真实成本由环境执行层管理。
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
  (:action Collect
    :parameters (?i - item ?z - cell)
    :precondition (and (Uncollected ?i) (At agent ?z) (At ?i ?z))
    :effect (and (Carrying ?i) (not (Uncollected ?i)) (not (At ?i ?z)))
  )
  (:action Deliver
    :parameters (?i - item ?h - destination ?z - cell)
    :precondition (and (Carrying ?i) (Matched ?i ?h) (At agent ?z) (At ?h ?z))
    :effect (and (Delivered ?i) (At ?i ?z) (not (Carrying ?i)))
  )
)

"""检查每个步差格内的整对换名、最远点选样和不足五题时的处理。"""

from itertools import permutations

import numpy as np

from script.exp1_cell_task_selection.select_layouts_by_step_gap import select_by_distance


def line_features(points):
    """在一条直线上放置起点、三个取件点和三个投放点，得到 21 个精确距离。"""
    i, j = np.triu_indices(7, k=1)
    return np.abs(points[:, i] - points[:, j])


def test_preserve_pairings_and_ignore_item_names_and_input_order():
    # 六个候选共享点位；只有取送配对不同。如果分别重排取件点和投放点，它们将全部同形。
    points = np.array([(0, 1, 3, 7, *d) for d in permutations((11, 13, 23))])
    ids = np.array([20, 90, 30, 65, 10, 45])
    # 枚举六种整对换名所得的最小平方差之和：10 到 30 为 288，65 到这两题最近为 80。
    # 接下来的候选到已选集合最近均为 40，按 level2 先取 20 再取 45。
    expected = [30, 10, 65, 20, 45]
    selected = select_by_distance(ids, line_features(points))
    np.testing.assert_array_equal(ids[selected], expected)

    # 每个布局各自使用不同的换名顺序，取件和投放同步换名；再打乱候选的输入顺序。
    renamed = np.empty_like(points)
    for row, order in enumerate(permutations(range(1, 4))):
        renamed[row] = points[row, [0, *order, *(i + 3 for i in order)]]
    shuffled = [5, 3, 1, 0, 4, 2]
    selected = select_by_distance(ids[shuffled], line_features(renamed[shuffled]))
    np.testing.assert_array_equal(ids[shuffled][selected], expected)


def test_keep_small_cell_and_fill_distinct_ids_at_zero_distance():
    ids = np.array([19, 3, 11, 91, 7, 201, 5])
    features = line_features(np.tile([0, 1, 3, 7, 11, 13, 23], (len(ids), 1)))
    selected = select_by_distance(ids[:4], features[:4])
    np.testing.assert_array_equal(ids[:4][selected], [3, 11, 19, 91])
    selected = select_by_distance(ids, features)
    np.testing.assert_array_equal(ids[selected], [3, 5, 7, 11, 19])

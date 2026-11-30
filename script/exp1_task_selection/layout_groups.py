"""实验一配送矩阵的两级分类。行是取件区，列是投放区；区域换名同时作用于行和列。"""

from itertools import permutations

# 前五组各有一种有向拓扑，后六组各有正向和反向两种。按分享图 I–XI 的顺序展示。
GROUP_NAMES = {
    "I": "Fully matched", "II": "Reciprocal delivery", "III": "Parallel delivery",
    "IV": "Cyclic delivery", "V": "Acyclic delivery",
    "VI": "两次区内配送与一次跨区配送", "VII": "区内配送与跨区接力",
    "VIII": "区内配送与跨区汇入或发散", "IX": "集中取件或集中投放",
    "X": "平行配送与跨区接力", "XI": "双向配送与一次跨区配送",
}

# 3–2–1 代表矩阵统一按区域容量 3、2、1 排列。转置会反转全部取送方向。
REPRESENTATIVES = {
    "I":   ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "II":  ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
    "III": ((1, 0, 0), (0, 0, 2), (0, 0, 0)),
    "IV":  ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    "V":   ((0, 1, 1), (0, 0, 1), (0, 0, 0)),
    "VI":  ((1, 0, 1), (0, 1, 0), (0, 0, 0)),
    "VII": ((1, 1, 0), (0, 0, 1), (0, 0, 0)),
    "VIII": ((1, 1, 0), (0, 0, 0), (0, 1, 0)),
    "IX":  ((0, 2, 1), (0, 0, 0), (0, 0, 0)),
    "X":   ((0, 0, 1), (2, 0, 0), (0, 0, 0)),
    "XI":  ((0, 1, 1), (1, 0, 0), (0, 0, 0)),
}


def classify_matrices():
    """返回各实际矩阵的（有向拓扑、展示组）标签，保留原 3–2–1 规范矩阵字典序编号。"""
    labels = {}
    unbalanced = {}
    for group, matrix in REPRESENTATIVES.items():
        is_balanced = group in ("I", "II", "III", "IV", "V")
        directions = [matrix] if is_balanced else [matrix, tuple(zip(*matrix))]
        for direction in directions:
            # 同一有向拓扑内，只允许 R1/R2/R3 同时换名。
            variants = {tuple(tuple(direction[i][j] for j in order) for i in order)
                        for order in permutations(range(3))}
            if is_balanced:
                labels.update(dict.fromkeys(variants, (GROUP_NAMES[group], group)))
            else:
                unbalanced[min(variants)] = (group, variants)
    for index, representative in enumerate(sorted(unbalanced), 1):
        group, variants = unbalanced[representative]
        labels.update(dict.fromkeys(variants, (f"S{index:02d}", group)))
    return labels

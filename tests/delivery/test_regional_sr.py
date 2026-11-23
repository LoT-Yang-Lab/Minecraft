"""验证区域参考 SR、实际动作域与接近阶段切换的期望步数。"""

import json
from pathlib import Path

import numpy as np
import pytest

from cognitivemap.delivery.agents import SpatialMDP
from cognitivemap.delivery.agents.base.model import DIRECTIONS
from cognitivemap.delivery.environment import RoomMap


EXAMPLE = Path(__file__).resolve().parents[2] / "data/maps/rooms_pddl_001"
MAP = RoomMap(json.loads((EXAMPLE / "grid_layout.json").read_text()))


@pytest.mark.parametrize("region", ["R1", "R2", "R3"])
def test_regional_reference_policy_and_sr_use_only_region_tiles(region):
    """独立按实际落点筛选区域方向，检查参考转移矩阵和 SR 方程。"""
    navigator = SpatialMDP(MAP, gamma=0.8)
    transition, sr = navigator.reference_matrices(region)
    cells = MAP.region_cells[region]
    indices = {cell: index for index, cell in enumerate(cells)}
    assert transition.shape == sr.shape == (27, 27)
    np.testing.assert_allclose(transition.sum(axis=1), 1, atol=1e-14)
    np.testing.assert_allclose((np.eye(27) - 0.8 * transition) @ sr, np.eye(27), atol=1e-12)
    for position in cells:
        expected = np.zeros(27)
        actions = tuple(action for action in MAP.actions(position) if MAP.move(position, action) in cells)
        for action in actions:
            expected[indices[MAP.move(position, action)]] += 1 / len(actions)
        np.testing.assert_allclose(transition[indices[position]], expected, atol=1e-14)
    assert navigator.reference_matrices(region)[0] is transition
    assert navigator.reference_matrices(region)[1] is sr


@pytest.mark.parametrize("region", ["R1", "R2", "R3"])
def test_actual_navigation_switches_from_global_to_regional_sr(region):
    """在区域外使用全图读出，进入区域后切换矩阵与合法方向。"""
    navigator = SpatialMDP(MAP, gamma=0.9, arrival_reward=2)
    _, sr = navigator.reference_matrices(region)
    cells = MAP.region_cells[region]
    indices = {cell: index for index, cell in enumerate(cells)}
    target = cells[0]
    for position in range(len(MAP.cells)):
        values = navigator.action_values(position, target, 0.2, 0.3, 2, region=region)
        probabilities = navigator.action_probabilities(position, target, region=region)
        if position not in cells:
            np.testing.assert_array_equal(values, navigator.action_values(position, target, 0.2, 0.3, 2))
            np.testing.assert_array_equal(probabilities, navigator.action_probabilities(position, target))
            continue
        actions = tuple(action for action in MAP.actions(position) if MAP.move(position, action) in cells)
        arrivals = []
        for action in actions:
            landing = MAP.move(position, action)
            h = sr[indices[landing], indices[target]] / sr[indices[target], indices[target]]
            arrivals.append(h)
            assert values[DIRECTIONS.index(action)] == pytest.approx(2 * h - 0.8 * (1 - 0.9 * h) / 0.1)
        blocked = [index for index, kind in enumerate(DIRECTIONS) if kind not in actions]
        assert np.isneginf(values[blocked]).all()
        assert not probabilities[blocked].any()
        if position == target:
            assert not probabilities.any()
        else:
            best = np.isclose(arrivals, max(arrivals), rtol=1e-12, atol=0)
            expected = np.zeros(4)
            expected[np.array([DIRECTIONS.index(action) for action in actions])[best]] = 1 / np.count_nonzero(best)
            np.testing.assert_array_equal(probabilities, expected)


@pytest.mark.parametrize("region", ["R1", "R2", "R3"])
def test_expected_steps_solve_the_full_approach_and_entry_switching_policy(region):
    """完整接近及入域策略满足以目标为吸收终点的期望步数方程。"""
    navigator = SpatialMDP(MAP)
    target = MAP.region_cells[region][0]
    steps = navigator.expected_steps(target, region=region)
    assert steps.shape == (90,) and steps[target] == 0
    assert np.isfinite(steps).all() and not steps.flags.writeable
    for position in range(90):
        if position == target:
            continue
        probabilities = navigator.action_probabilities(position, target, region=region)
        expected = sum(
            probabilities[DIRECTIONS.index(action)] * steps[MAP.move(position, action)]
            for action in MAP.actions(position)
        )
        assert steps[position] == pytest.approx(1 + expected, abs=1e-10)
    assert navigator.expected_steps(target, region=region) is steps


def test_regional_cost_prediction_is_not_replaced_by_the_global_only_prediction():
    """保留已有全局与区域导航的数值差异。"""
    navigator = SpatialMDP(MAP)
    assert navigator.expected_steps(42)[69] == pytest.approx(7)
    assert navigator.expected_steps(42, region="R2")[69] == pytest.approx(6)
    assert navigator.expected_steps(47)[68] == pytest.approx(6)
    assert navigator.expected_steps(47, region="R3")[68] == pytest.approx(7)


def test_approach_cost_forecasts_switch_after_entry_instead_of_following_global_shortcut():
    """最小例子验证进入区域后的限制会改变完整导航成本。"""

    class SwitchingMap:
        """从0进入区域后，不能通过区域外的5抄近路。"""

        cells = tuple(range(6))
        region_cells = {"R1": (1, 2, 3, 4)}
        moves = (
            {"RIGHT": 1},
            {"LEFT": 0, "DOWN": 2, "UP": 5},
            {"UP": 1, "RIGHT": 3},
            {"LEFT": 2, "RIGHT": 4},
            {"LEFT": 3, "UP": 5},
            {"LEFT": 1, "RIGHT": 4},
        )

        def actions(self, position):
            """物理地图始终保留所有方向，区域约束由空间模型施加。"""
            return tuple(kind for kind in DIRECTIONS if kind in self.moves[position])

        def move(self, position, action):
            """返回真实落点，不接受或处理区域参数。"""
            return self.moves[position][action]

    navigator = SpatialMDP(SwitchingMap())
    # 接近时的下一步相同，但完整预测必须包含入域后不能离开的三步。
    np.testing.assert_array_equal(
        navigator.action_probabilities(0, 4, region="R1"), navigator.action_probabilities(0, 4)
    )
    assert navigator.expected_steps(4)[0] == pytest.approx(3)
    assert navigator.expected_steps(4, region="R1")[0] == pytest.approx(4)
    assert navigator.action_probabilities(1, 4)[DIRECTIONS.index("UP")] == 1
    assert navigator.action_probabilities(1, 4, region="R1")[DIRECTIONS.index("DOWN")] == 1

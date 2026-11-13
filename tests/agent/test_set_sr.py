import numpy as np

from cognitivemap.agent.sr_controller import SRController


LINE = ((1,), (0, 2), (1, 3), (2,))


def test_reference_walk_and_sr_definition():
    sr = SRController()
    sr.reset(LINE)
    expected = np.array([[0, 1, 0, 0], [.5, 0, .5, 0], [0, .5, 0, .5], [0, 0, 1, 0]])
    np.testing.assert_array_equal(sr.transition_matrix, expected)
    np.testing.assert_allclose(sr.transition_matrix.sum(axis=1), 1)
    np.testing.assert_allclose(
        (np.eye(4) - sr.gamma * sr.transition_matrix) @ sr.sr_matrix, np.eye(4), atol=1e-14,
    )


def test_single_target_matches_normalized_sr_column():
    sr = SRController()
    sr.reset(LINE)
    for goal in range(4):
        values = sr.get_hitting_values([goal])
        np.testing.assert_allclose(values, sr.sr_matrix[:, goal] / sr.sr_matrix[goal, goal])


def test_multi_target_values_satisfy_first_hitting_equations():
    sr = SRController()
    sr.reset(LINE)
    values = sr.get_hitting_values([0, 3])
    np.testing.assert_allclose(values, [1, 9 / 11, 9 / 11, 1])
    np.testing.assert_allclose(values[[0, 3]], 1)
    np.testing.assert_allclose(values[[1, 2]], sr.gamma * (sr.transition_matrix @ values)[[1, 2]])


def test_actions_use_softmax_of_set_scores():
    sr = SRController()
    sr.reset(LINE)
    q = np.array([.9, .9 * 9 / 11])
    expected = np.exp(10 * (q - q.max()))
    expected /= expected.sum()
    np.testing.assert_allclose(sr.get_action_probs(1, [0, 3]), expected)
    np.testing.assert_allclose(expected, [.83703953, .16296047], atol=1e-8)


def test_zero_beta_is_uniform_and_large_beta_is_stable():
    sr = SRController(beta=0)
    sr.reset(LINE)
    np.testing.assert_allclose(sr.get_action_probs(1, [0, 3]), [.5, .5])
    sr.beta = 1e6
    np.testing.assert_array_equal(sr.get_action_probs(1, [0, 3]), [1, 0])


def test_graph_and_current_target_cache():
    sr = SRController()
    sr.reset(LINE)
    matrix = sr.sr_matrix
    values = sr.get_hitting_values([3, 0, 3])
    assert sr.get_hitting_values([0, 3]) is values
    sr.reset(LINE)
    assert sr.sr_matrix is matrix
    assert sr.get_hitting_values([0, 3]) is values
    assert sr.get_hitting_values([3]) is not values
    sr.reset(((1,), (0, 2), (1,)))
    assert sr.sr_matrix.shape == (3, 3)
    assert sr.hitting_key is sr.hitting_values is None
    matrix = sr.sr_matrix
    sr.gamma = .8
    sr.reset(((1,), (0, 2), (1,)))
    assert sr.sr_matrix is not matrix


def test_sampled_action_is_always_a_neighbor():
    sr = SRController(rng=np.random.default_rng(3))
    sr.reset(LINE)
    for room in range(4):
        actions = [sr.get_action({"player_pos": room}, [0, 3]) for _ in range(30)]
        assert set(actions) <= set(LINE[room])

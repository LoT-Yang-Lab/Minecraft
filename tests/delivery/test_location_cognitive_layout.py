"""位置导向参考图左右顺序固定，缺少经验节点不改变三列的共同坐标。"""

from copy import deepcopy
from itertools import product

import matplotlib.pyplot as plt

from script.location_agent import step6_plot as plots


DOCUMENT_LAYERS = (
    ("000",),
    ("001", "010", "100"),
    ("011", "101", "110"),
    ("021", "102", "210"),
    ("112", "121", "211"),
    ("122", "212", "221"),
    ("222",),
)


def test_compressed_layout_matches_document_rows_and_left_to_right_order():
    nodes = [node for layer in DOCUMENT_LAYERS for node in layer]
    positions = plots._positions(reversed(nodes))
    assert len(positions) == 17
    for rank, expected in enumerate(DOCUMENT_LAYERS):
        actual = sorted((node for node, (_, y) in positions.items() if y == rank), key=lambda node: positions[node][0])
        assert tuple(actual) == expected
        assert sum(positions[node][0] for node in expected) == 0


def test_full_layout_uses_same_left_to_right_convention():
    nodes = ["".join(map(str, values)) for values in product(range(3), repeat=3)]
    positions = plots._positions(nodes)
    assert len(positions) == 27
    for rank in range(7):
        layer = [node for node in nodes if sum(map(int, node)) == rank]
        assert sorted(layer, key=lambda node: positions[node][0]) == sorted(layer)


def test_panels_share_full_coordinates_and_preserve_input(monkeypatch):
    nodes = [node for layer in DOCUMENT_LAYERS for node in layer]
    projection = {
        "theoretical_nodes": nodes,
        "theoretical_edges": [{"region": "R1", "source": "000", "target": "100"}],
        "observed_nodes": ["000", "100"],
        "observed_edges": [{"region": "R1", "source": "000", "target": "100", "count": 2, "frequency": 1}],
    }
    displays = {
        "full": deepcopy(projection),
        "compressed": deepcopy(projection),
        "scope": "cyclic_task_family",
        "task_id": None,
        "task_count": 100,
        "trial_count": 1000,
        "repeats_per_task": 10,
    }
    original = deepcopy(displays)
    calls = []

    def capture(ax, panel_nodes, edges, positions, curvature, panel, theory, observed):
        calls.append((panel_nodes, list(edges), positions, panel))

    monkeypatch.setattr(plots, "_draw_graph", capture)
    fig = plots.plot_comparison(displays)
    assert "100 cyclic tasks · 1,000 trials" in [text.get_text() for text in fig.texts]
    assert not any(text.get_text().startswith("Task ") for text in fig.texts)
    plt.close(fig)
    assert displays == original
    expected_positions = plots._positions(nodes)
    for row in range(2):
        panels = calls[row * 3 : row * 3 + 3]
        assert [call[3] for call in panels] == [0, 1, 2]
        assert all(call[2] is panels[0][2] for call in panels)
        assert all(call[2] == expected_positions for call in panels)
        assert panels[0][0] == projection["theoretical_nodes"]
        assert panels[0][1] == projection["theoretical_edges"]
        assert panels[1][0] == projection["observed_nodes"]
        assert panels[1][1] == projection["observed_edges"]

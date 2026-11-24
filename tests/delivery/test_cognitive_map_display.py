"""独立枚举事件顺序，验证文档式显示压缩与真实执行频率。"""

from collections import Counter, defaultdict
from copy import deepcopy
from itertools import permutations
import json

import pytest
from matplotlib.colors import to_rgba

from script.basic_agent import step6_plot as basic_plots
from script.object_agent import step5_reconstruct_map as object_maps
from script.object_agent import step6_plot as object_plots


ITEMS = ("a", "b", "c")
SCHEMAS = ("Package", "Batch")


def event_orders(schema):
    """直接按程序语法枚举，不依赖生产代码的理论图。"""
    for collect in permutations(ITEMS):
        if schema == "Package":
            yield tuple((action_schema, item) for item in collect for action_schema in ("Pickup", "Deliver"))
        else:
            for deliver in permutations(ITEMS):
                yield tuple(("Pickup", item) for item in collect) + tuple(("Deliver", item) for item in deliver)


def raw_edges(events):
    """只模拟原始单次交互投影，压缩后的预期结果在测试中独立指定。"""
    progress = [0, 0, 0]
    for action_schema, item in events:
        source = "".join(map(str, progress))
        progress[ITEMS.index(item)] = 1 if action_schema == "Pickup" else 2
        yield source, "".join(map(str, progress)), "CollectItem" if action_schema == "Pickup" else "DeliverItem", item


def synthetic_summary(observations=None):
    """构造与分析摘要相同的结构，不读取历史任务或分析大文件。"""
    observations = {} if observations is None else observations
    summary = {"by_schema": {}}
    for schema in SCHEMAS:
        theory = {edge for order in event_orders(schema) for edge in raw_edges(order)}
        actual = Counter()
        sequences = []
        for events, count in observations.get(schema, []):
            actual.update({edge: count for edge in raw_edges(events)})
            sequences.append(
                {"sequence": [f"{action_schema}({item})" for action_schema, item in events], "count": count}
            )
        outgoing = Counter()
        for (source, _, _, _), count in actual.items():
            outgoing[source] += count
        summary["by_schema"][schema] = {
            "projection": {
                "theoretical_nodes": sorted({node for edge in theory for node in edge[:2]}),
                "theoretical_edges": [
                    dict(zip(("source", "target", "program", "item"), edge)) for edge in sorted(theory)
                ],
                "observed_nodes": sorted({node for edge in actual for node in edge[:2]}),
                "observed_edges": [
                    {
                        **dict(zip(("source", "target", "program", "item"), edge)),
                        "count": count,
                        "frequency": count / outgoing[edge[0]],
                    }
                    for edge, count in sorted(actual.items())
                ],
            },
            "event_sequences": sequences,
        }
    return summary


def edge_key(edge):
    return edge["source"], edge["target"], edge["schema"]


@pytest.fixture
def complete_summary():
    return synthetic_summary({schema: [(events, 1) for events in event_orders(schema)] for schema in SCHEMAS})


def test_compressed_theory_has_document_nodes_and_twelve_edges_per_schema(complete_summary):
    assert [len(list(event_orders(schema))) for schema in SCHEMAS] == [6, 36]
    display = object_maps.build_display_projection(complete_summary)

    package_nodes = {"000", "200", "020", "002", "220", "202", "022", "222"}
    batch_nodes = {"000", "110", "101", "011", "111", "211", "121", "112", "222"}
    assert display["compressed"] is True
    assert set(display["theoretical_nodes"]) == package_nodes | batch_nodes
    assert len(display["theoretical_nodes"]) == 15
    assert len(display["theoretical_edges"]) == 24
    assert display["by_schema"] == {"Package": {"nodes": 8, "edges": 12}, "Batch": {"nodes": 9, "edges": 12}}
    for schema, nodes in (("Package", package_nodes), ("Batch", batch_nodes)):
        edges = [edge for edge in display["theoretical_edges"] if edge["schema"] == schema]
        assert {node for edge in edges for node in (edge["source"], edge["target"])} == nodes
    original = {
        node for result in complete_summary["by_schema"].values() for node in result["projection"]["theoretical_nodes"]
    }
    assert original - set(display["theoretical_nodes"]) == {node for node in original if node.count("1") == 1}
    assert set(display["observed_nodes"]) == set(display["theoretical_nodes"])
    assert {edge_key(edge) for edge in display["observed_edges"]} == {
        edge_key(edge) for edge in display["theoretical_edges"]
    }


def test_uncompressed_theory_keeps_six_pairs_of_schema_colored_parallel_edges(complete_summary):
    display = object_maps.build_display_projection(complete_summary, compressed=False)
    assert display["compressed"] is False
    assert len(display["theoretical_nodes"]) == 27
    assert len(display["theoretical_edges"]) == 48
    assert display["by_schema"] == {"Package": {"nodes": 20, "edges": 24}, "Batch": {"nodes": 15, "edges": 24}}
    expected = {
        (edge["source"], edge["target"], schema)
        for schema, result in complete_summary["by_schema"].items()
        for edge in result["projection"]["theoretical_edges"]
    }
    assert {edge_key(edge) for edge in display["theoretical_edges"]} == expected
    schemas_by_pair = defaultdict(set)
    for source, target, schema in expected:
        schemas_by_pair[source, target].add(schema)
    assert {pair for pair, schemas in schemas_by_pair.items() if len(schemas) == 2} == {
        ("000", "100"),
        ("000", "010"),
        ("000", "001"),
        ("221", "222"),
        ("212", "222"),
        ("122", "222"),
    }


@pytest.mark.parametrize("compressed", [True, False])
def test_theory_does_not_depend_on_observations_and_empty_sequences_leave_empty_graph(complete_summary, compressed):
    expected = object_maps.build_display_projection(complete_summary, compressed=compressed)
    for result in complete_summary["by_schema"].values():
        # 保留投影中的经验边，确保它们不能替代完整真实事件顺序。
        result["event_sequences"] = []
    empty = object_maps.build_display_projection(complete_summary, compressed=compressed)
    for field in ("theoretical_nodes", "theoretical_edges", "by_schema"):
        assert empty[field] == expected[field]
    assert empty["observed_nodes"] == empty["observed_edges"] == []


def test_empirical_compression_does_not_join_half_edges_without_a_supporting_sequence():
    events = tuple(("Pickup", item) for item in ("c", "b", "a")) + tuple(("Deliver", item) for item in ("a", "b", "c"))
    summary = synthetic_summary({"Batch": [(events, 2)]})
    projection = summary["by_schema"]["Batch"]["projection"]
    projection["observed_nodes"] = ["000", "100", "110"]
    projection["observed_edges"] = [
        {"source": "000", "target": "100", "program": "CollectItem", "item": "a", "count": 13},
        {"source": "100", "target": "110", "program": "CollectItem", "item": "b", "count": 17},
    ]

    display = object_maps.build_display_projection(summary)
    observed = {edge_key(edge): edge["count"] for edge in display["observed_edges"]}
    assert observed == {
        ("000", "011", "Batch"): 2,
        ("011", "111", "Batch"): 2,
        ("111", "211", "Batch"): 2,
        ("211", "222", "Batch"): 2,
    }
    assert "100" not in display["observed_nodes"] and "110" not in display["observed_nodes"]


def test_batch_orders_merge_counts_and_frequencies_use_all_schemas_at_each_source():
    package = list(event_orders("Package"))
    batch_a = tuple(("Pickup", item) for item in ("a", "b", "c")) + tuple(("Deliver", item) for item in ("a", "b", "c"))
    batch_b = tuple(("Pickup", item) for item in ("b", "a", "c")) + tuple(("Deliver", item) for item in ("b", "c", "a"))
    summary = synthetic_summary({"Package": [(package[0], 2), (package[2], 3)], "Batch": [(batch_a, 5), (batch_b, 7)]})
    display = object_maps.build_display_projection(summary)
    observed = {edge_key(edge): edge for edge in display["observed_edges"]}

    # 两条 Batch 顺序分别经过 100 与 010，显示为同一条 000→110。
    assert observed["000", "110", "Batch"]["count"] == 12
    root_expected = {("000", "200", "Package"): 2, ("000", "020", "Package"): 3, ("000", "110", "Batch"): 12}
    assert {key: edge["count"] for key, edge in observed.items() if key[0] == "000"} == root_expected
    for key, count in root_expected.items():
        assert observed[key]["frequency"] == pytest.approx(count / 17)
    assert observed["111", "211", "Batch"]["frequency"] == pytest.approx(5 / 12)
    assert observed["111", "121", "Batch"]["frequency"] == pytest.approx(7 / 12)
    outgoing_frequencies = defaultdict(float)
    for edge in display["observed_edges"]:
        outgoing_frequencies[edge["source"]] += edge["frequency"]
    assert all(frequency == pytest.approx(1) for frequency in outgoing_frequencies.values())


@pytest.mark.parametrize(
    "schema,expected_nodes,expected_edges",
    [
        ("Package", {"000", "200", "220", "222"}, 3),
        ("Batch", {"000", "110", "111", "211", "222"}, 4),
    ],
)
def test_only_observed_schema_contributes_empirical_nodes_and_edges(schema, expected_nodes, expected_edges):
    summary = synthetic_summary({schema: [(next(event_orders(schema)), 4)]})
    display = object_maps.build_display_projection(summary)
    assert set(display["observed_nodes"]) == expected_nodes
    assert len(display["observed_edges"]) == expected_edges
    assert {edge["schema"] for edge in display["observed_edges"]} == {schema}
    assert all(edge["count"] == 4 and edge["frequency"] == 1 for edge in display["observed_edges"])


@pytest.mark.parametrize("compressed", [True, False])
def test_building_display_preserves_the_input_summary(complete_summary, compressed):
    before = deepcopy(complete_summary)
    object_maps.build_display_projection(complete_summary, compressed=compressed)
    assert complete_summary == before


def test_basic_layout_places_progress_upward_from_000_to_222():
    nodes = sorted(
        {
            node
            for schema in SCHEMAS
            for events in event_orders(schema)
            for edge in raw_edges(events)
            for node in edge[:2]
        }
    )
    positions = basic_plots._positions(nodes, [])
    assert positions["000"][1] == min(y for _, y in positions.values())
    assert positions["222"][1] == max(y for _, y in positions.values())
    for schema in SCHEMAS:
        for events in event_orders(schema):
            for source, target, _, _ in raw_edges(events):
                assert positions[source][1] < positions[target][1]
    assert positions["100"][0] < positions["010"][0] < positions["001"][0]


@pytest.fixture
def basic_progress_summary():
    """用一个缺边的微型摘要检查图的含义和独立输入边界。"""
    return {
        "projection": {
            "theoretical_nodes": ["000", "100", "200"],
            "theoretical_edges": [
                {"source": "000", "target": "100", "program": "CollectItem", "item": "a"},
                {"source": "100", "target": "200", "program": "DeliverItem", "item": "a"},
            ],
            "observed_nodes": ["000", "100"],
            "observed_edges": [
                {"source": "000", "target": "100", "program": "CollectItem", "item": "a", "count": 1, "frequency": 1},
            ],
        }
    }


def test_basic_comparison_has_only_three_progress_panels(basic_progress_summary):
    """同一认知图三列比较，观察列不能借理论数据补齐未观察的节点和边。"""
    before = deepcopy(basic_progress_summary)
    figure = basic_plots.plot_comparison(basic_progress_summary)
    try:
        assert len(figure.axes) == 3
        assert [axis.get_title() for axis in figure.axes] == ["Theory", "Observed", "Difference"]
        node_labels = [{text.get_text() for text in axis.texts if text.get_text().isdigit()} for axis in figure.axes]
        assert node_labels == [{"000", "100", "200"}, {"000", "100"}, {"000", "100", "200"}]
        assert [len(axis.patches) for axis in figure.axes] == [2, 1, 2]
        assert [text.get_text() for text in figure.legends[0].get_texts()] == [
            "CollectItem",
            "DeliverItem",
            "Matched",
            "Missing",
            "Extra",
        ]
        assert basic_progress_summary == before
    finally:
        basic_plots.plt.close(figure)


def test_basic_redraw_only_needs_summary_and_preserves_example_figures(tmp_path, basic_progress_summary):
    """只有摘要也能重画；独立单题示例不应被汇总绘图覆盖。"""
    data_dir, figure_dir = tmp_path / "data", tmp_path / "figures"
    data_dir.mkdir()
    figure_dir.mkdir()
    summary_bytes = json.dumps(basic_progress_summary).encode()
    (data_dir / "summary.json").write_bytes(summary_bytes)
    sentinels = {"task_trajectory.png": b"trajectory sentinel", "example_search_graph.png": b"search sentinel"}
    for name, content in sentinels.items():
        (figure_dir / name).write_bytes(content)

    basic_plots.plot_results(data_dir, figure_dir)

    assert (figure_dir / "cognitive_map.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert {path.name for path in figure_dir.iterdir()} == {"cognitive_map.png", *sentinels}
    assert all((figure_dir / name).read_bytes() == content for name, content in sentinels.items())
    assert [path.name for path in data_dir.iterdir()] == ["summary.json"]
    assert (data_dir / "summary.json").read_bytes() == summary_bytes


@pytest.mark.parametrize("schema,row_sizes", [("Package", [(8, 12), (20, 24)]), ("Batch", [(15, 24)])])
def test_separate_object_maps_keep_paired_and_expanded_progress_scales(complete_summary, schema, row_sizes):
    """Package保留整对上行并添加真实单次边下行；Batch仍为原单行三列。"""
    displays = {
        "full": object_maps.build_display_projection(complete_summary, compressed=False),
        "compressed": object_maps.build_display_projection(complete_summary, compressed=True),
    }
    before = deepcopy(displays)
    figure = object_plots.plot_comparison(displays, schema)
    try:
        assert len(figure.axes) == 3 * len(row_sizes)
        assert [axis.get_title() for axis in figure.axes] == ["Theory", "Observed", "Difference"] * len(row_sizes)
        for row, (expected_nodes, expected_edges) in enumerate(row_sizes):
            for axis in figure.axes[3 * row : 3 * row + 3]:
                labels = {text.get_text() for text in axis.texts if text.get_text().isdigit()}
                assert len(labels) == expected_nodes and len(axis.patches) == expected_edges
                if schema == "Package":
                    assert all(progress.count("1") <= row for progress in labels)
                else:
                    assert "111" in labels and "200" not in labels
            assert all(
                patch.get_edgecolor() == to_rgba(object_plots.OBSERVED, alpha=0.9)
                for patch in figure.axes[3 * row + 2].patches
            )
        if schema == "Batch":
            assert [text.get_text() for text in figure.legends[0].get_texts()] == [
                "CollectItem",
                "DeliverItem",
                "Matched",
                "Missing",
                "Extra",
            ]
            # Batch前3层只有取件，后3层只有交付；独立按阶段检查每条边的颜色。
            for panel, edge_field in enumerate(("theoretical_edges", "observed_edges")):
                edges = [edge for edge in displays["full"][edge_field] if edge["schema"] == schema]
                for patch, edge in zip(figure.axes[panel].patches, edges):
                    collecting = sum(map(int, edge["source"])) < 3
                    expected_color = basic_plots.COLLECT if collecting else basic_plots.DELIVER
                    assert patch.get_edgecolor() == to_rgba(expected_color, alpha=0.9)
        else:
            assert len(figure.legends) == 2
            assert [text.get_text() for text in figure.legends[0].get_texts()] == [
                "Package",
                "Matched",
                "Missing",
                "Extra",
            ]
            assert [text.get_text() for text in figure.legends[1].get_texts()] == [
                "CollectItem",
                "DeliverItem",
                "Matched",
                "Missing",
                "Extra",
            ]
            paired = [edge for edge in displays["compressed"]["theoretical_edges"] if edge["schema"] == schema]
            expanded = [edge for edge in displays["full"]["theoretical_edges"] if edge["schema"] == schema]
            expanded_pairs = {(edge["source"], edge["target"]) for edge in expanded}
            # 每个整对0→2，均须对应经单个携带中间态的0→1和1→2两条合法边。
            for edge in paired:
                changed = [index for index, (a, b) in enumerate(zip(edge["source"], edge["target"])) if a != b]
                assert len(changed) == 1
                index = changed[0]
                assert (edge["source"][index], edge["target"][index]) == ("0", "2")
                middle = edge["source"][:index] + "1" + edge["source"][index + 1 :]
                assert (edge["source"], middle) in expanded_pairs and (middle, edge["target"]) in expanded_pairs
            for panel in (0, 1):
                assert all(
                    patch.get_edgecolor() == to_rgba(basic_plots.DELIVER, alpha=0.9)
                    for patch in figure.axes[panel].patches
                )
                edge_field = "theoretical_edges" if panel == 0 else "observed_edges"
                edges = [edge for edge in displays["full"][edge_field] if edge["schema"] == schema]
                for patch, edge in zip(figure.axes[3 + panel].patches, edges):
                    changed = [(a, b) for a, b in zip(edge["source"], edge["target"]) if a != b]
                    assert len(changed) == 1 and changed[0] in (("0", "1"), ("1", "2"))
                    color = basic_plots.COLLECT if changed[0] == ("0", "1") else basic_plots.DELIVER
                    assert patch.get_edgecolor() == to_rgba(color, alpha=0.9)
        assert displays == before
    finally:
        object_plots.plt.close(figure)


@pytest.mark.parametrize("observed_schema", SCHEMAS)
def test_separate_object_observed_panels_do_not_borrow_other_programs_trials(observed_schema):
    """只观察一种程序时，另一程序所有观察面板为空，不借共享节点或另一行补图。"""
    summary = synthetic_summary({observed_schema: [(next(event_orders(observed_schema)), 4)]})
    displays = {
        "full": object_maps.build_display_projection(summary, compressed=False),
        "compressed": object_maps.build_display_projection(summary, compressed=True),
    }
    for schema in SCHEMAS:
        figure = object_plots.plot_comparison(displays, schema)
        try:
            indices = (1, 4) if schema == "Package" else (1,)
            for row, index in enumerate(indices):
                observed = figure.axes[index]
                labels = {text.get_text() for text in observed.texts if text.get_text().isdigit()}
                if schema != observed_schema:
                    assert labels == set() and len(observed.patches) == 0
                elif schema == "Package" and row == 0:
                    assert labels == {"000", "200", "220", "222"}
                    assert len(observed.patches) == 3
                elif schema == "Package":
                    assert labels == {"000", "100", "200", "210", "220", "221", "222"}
                    assert len(observed.patches) == 6
                else:
                    assert labels == {"000", "100", "110", "111", "211", "221", "222"}
                    assert len(observed.patches) == 6
        finally:
            object_plots.plt.close(figure)


@pytest.mark.parametrize("restricted_level,row", [("compressed", 0), ("full", 1)])
def test_package_each_observed_row_only_uses_its_own_saved_projection(restricted_level, row):
    """一行只保存一条边时，不可用另一行完整记录或理论边把观察图补齐。"""
    summary = synthetic_summary({"Package": [(next(event_orders("Package")), 4)]})
    displays = {
        "full": object_maps.build_display_projection(summary, compressed=False),
        "compressed": object_maps.build_display_projection(summary, compressed=True),
    }
    restricted = displays[restricted_level]
    first = next(edge for edge in restricted["observed_edges"] if edge["schema"] == "Package")
    restricted["observed_edges"] = [first]
    restricted["observed_nodes"] = [first["source"], first["target"]]
    before = deepcopy(displays)
    figure = object_plots.plot_comparison(displays, "Package")
    try:
        limited = figure.axes[3 * row + 1]
        labels = {text.get_text() for text in limited.texts if text.get_text().isdigit()}
        assert labels == {first["source"], first["target"]} and len(limited.patches) == 1
        assert len(figure.axes[3 * (1 - row) + 1].patches) == (6 if row == 0 else 3)
        assert displays == before
    finally:
        object_plots.plt.close(figure)


@pytest.mark.parametrize("schema", SCHEMAS)
def test_separate_object_maps_normalize_frequencies_within_each_row_without_mutating_input(monkeypatch, schema):
    """每行各按本程序同源次数归一化，不能把整对行和展开行的频率累加。"""
    package, batch = list(event_orders("Package")), list(event_orders("Batch"))
    summary = synthetic_summary(
        {"Package": [(package[0], 2), (package[2], 3)], "Batch": [(batch[0], 5), (batch[12], 7)]}
    )
    displays = {
        "full": object_maps.build_display_projection(summary, compressed=False),
        "compressed": object_maps.build_display_projection(summary, compressed=True),
    }
    before = deepcopy(displays)
    levels = ("compressed", "full") if schema == "Package" else ("full",)
    observed_rows = []
    draw_graph = object_plots._draw_graph

    def capture(ax, nodes, edges, positions, panel, theory, observed):
        edges = list(edges)
        if panel == 1:
            observed_rows.append(edges)
        draw_graph(ax, nodes, edges, positions, panel, theory, observed)

    monkeypatch.setattr(object_plots, "_draw_graph", capture)
    figure = object_plots.plot_comparison(displays, schema)
    try:
        assert len(observed_rows) == len(levels)
        for level, observed_edges in zip(levels, observed_rows):
            original_edges = [edge for edge in displays[level]["observed_edges"] if edge["schema"] == schema]
            assert sum(edge["frequency"] for edge in original_edges if edge["source"] == "000") < 1
            root_frequencies = {edge["target"]: edge["frequency"] for edge in observed_edges if edge["source"] == "000"}
            if schema == "Package":
                expected_root = {"200": 2 / 5, "020": 3 / 5} if level == "compressed" else {"100": 2 / 5, "010": 3 / 5}
            else:
                expected_root = {"100": 5 / 12, "010": 7 / 12}
            assert root_frequencies == pytest.approx(expected_root)
            outgoing = defaultdict(float)
            for edge in observed_edges:
                outgoing[edge["source"]] += edge["frequency"]
            assert all(total == pytest.approx(1) for total in outgoing.values())
            assert {edge_key(edge): edge["count"] for edge in observed_edges} == {
                edge_key(edge): edge["count"] for edge in original_edges
            }
        assert displays == before
    finally:
        object_plots.plt.close(figure)


def test_object_redraw_only_needs_displays_and_preserves_both_programs_examples(tmp_path, complete_summary):
    """只提供投影即可重画；每个程序已有的搜索图和轨迹文件必须保持原样。"""
    data_dir, figure_dir = tmp_path / "data", tmp_path / "figures"
    data_dir.mkdir()
    displays = {
        "full": object_maps.build_display_projection(complete_summary, compressed=False),
        "compressed": object_maps.build_display_projection(complete_summary, compressed=True),
    }
    display_bytes = json.dumps(displays).encode()
    (data_dir / "display_projections.json").write_bytes(display_bytes)
    sentinels = {}
    for schema in SCHEMAS:
        directory = figure_dir / schema.lower()
        directory.mkdir(parents=True)
        for name in ("task_trajectory.png", "example_search_graph.png"):
            sentinel = f"{schema}:{name}".encode()
            (directory / name).write_bytes(sentinel)
            sentinels[directory / name] = sentinel

    object_plots.plot_results(data_dir, figure_dir)

    assert {path.name for path in figure_dir.iterdir()} == {"package", "batch"}
    for schema in SCHEMAS:
        directory = figure_dir / schema.lower()
        assert {path.name for path in directory.iterdir()} == {
            "cognitive_map.png",
            "task_trajectory.png",
            "example_search_graph.png",
        }
        assert (directory / "cognitive_map.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert all(path.read_bytes() == sentinel for path, sentinel in sentinels.items())
    assert [path.name for path in data_dir.iterdir()] == ["display_projections.json"]
    assert (data_dir / "display_projections.json").read_bytes() == display_bytes

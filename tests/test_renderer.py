"""Tests for renderer.py."""

import pytest


@pytest.mark.parametrize("bands", [2, 3, 4, 5])
def test_cartoon_bands_reach_atom_and_vdw_sphere_materials(bands):
    from itertools import pairwise
    from xml.etree import ElementTree as ET

    import networkx as nx

    from xyzrender import build_config
    from xyzrender.renderer import render_svg

    graph = nx.Graph()
    graph.add_node(0, symbol="C", position=(0.0, 0.0, 0.0))
    cfg = build_config("default", gradient="bands", gradient_bands=bands, fog=False, show_vdw=True)
    cfg.color_overrides = {"C": "#3267ab"}
    gradients = ET.fromstring(render_svg(graph, cfg)).findall(".//{*}radialGradient")
    assert len(gradients) == 2
    for gradient in gradients:
        assert gradient.attrib["r"] == ".5"
        assert gradient.attrib["fx"] == gradient.attrib["fy"] == ".35"
        stops = list(gradient)
        offsets = [
            float(stop.attrib["offset"].rstrip("%")) / (100 if stop.attrib["offset"].endswith("%") else 1)
            for stop in stops
        ]
        assert offsets == sorted(offsets)
        hard_edges = [(left, right) for left, right in pairwise(stops) if left.get("offset") == right.get("offset")]
        assert len(hard_edges) == bands - 1
        assert [float(left.attrib["offset"]) for left, _ in hard_edges] == pytest.approx(
            [step / bands for step in range(1, bands)]
        )
        assert all(left.get("stop-color") != right.get("stop-color") for left, right in hard_edges)


@pytest.mark.parametrize("spans", [(2.581718542424236, 2.521087542424236), (2.521087542424236, 2.581718542424236)])
def test_autofit_reaches_requested_canvas_size(monkeypatch, spans):
    import networkx as nx
    import numpy as np

    from xyzrender.renderer import DrawingScene, fit_scene
    from xyzrender.types import RenderConfig

    monkeypatch.setattr("xyzrender.renderer.scene_bounds", lambda _: (np.zeros(2), np.array(spans)))
    cfg = RenderConfig(canvas_size=800)
    *_, width, height = fit_scene(DrawingScene(nx.Graph(), cfg, None))

    assert max(width, height) == cfg.canvas_size
    assert min(width, height) == 782


def test_render_svg_rejects_conflicting_maps():
    from pathlib import Path

    from xyzrender import load
    from xyzrender.renderer import render_svg
    from xyzrender.types import RenderConfig

    mol = load(Path(__file__).resolve().parent.parent / "examples/structures/ethanol.xyz")
    config = RenderConfig(atom_cmap={0: 0.2}, bond_cmap={(0, 1): 0.5})
    with pytest.raises(ValueError, match="Atom and bond colormaps are mutually exclusive"):
        render_svg(mol.graph, config)


def test_raw_render_owns_cell_vectors_and_pores_while_applying_view():
    import copy

    import networkx as nx
    import numpy as np

    from xyzrender.renderer import render_svg
    from xyzrender.types import CellData, RenderConfig, SceneState, VectorArrow
    from xyzrender.utils import pca_transform

    graph = nx.Graph()
    points = np.array([[10.0, 0.0, 2.0], [11.0, 3.0, 4.0], [12.0, -1.0, 8.0]])
    for node, point in enumerate(points):
        graph.add_node(node, symbol="C", position=tuple(point))
    cell = CellData(lattice=np.diag([6.0, 7.0, 8.0]), cell_origin=np.array([0.1, 0.2, 0.3]))
    arrow = VectorArrow(vector=np.array([1.0, 2.0, 3.0]), origin=np.array([10.0, 0.0, 2.0]))
    pore = (11.0, 1.0, 3.0)
    cfg = RenderConfig(
        auto_orient=True,
        vectors=[arrow],
        pore_spheres=True,
        canvas_size=160,
    )
    state = SceneState(cell_data=cell, pore_centroids=[pore], pore_radii=[0.35])
    before_cfg = copy.deepcopy(cfg)
    before_state = copy.deepcopy(state)
    expected_graph, expected_cfg, expected_state = copy.deepcopy(graph), copy.deepcopy(cfg), copy.deepcopy(state)
    pose = pca_transform(points)
    assert not np.allclose(pose.points(points), points)
    pose.apply(expected_graph, expected_state.cell_data)
    expected_cfg.vectors[0].origin = pose.points(arrow.origin)
    expected_cfg.vectors[0].vector = pose.directions(arrow.vector)
    expected_state.pore_centroids = [tuple(pose.points(np.array(pore)))]
    expected_cfg.auto_orient = False
    actual = render_svg(graph, cfg, state=state, _unique_ids=False)
    assert actual == render_svg(expected_graph, expected_cfg, state=expected_state, _unique_ids=False)
    np.testing.assert_array_equal([graph.nodes[node]["position"] for node in graph], points)
    assert before_state.cell_data is not None
    np.testing.assert_array_equal(cell.lattice, before_state.cell_data.lattice)
    np.testing.assert_array_equal(cell.cell_origin, before_state.cell_data.cell_origin)
    np.testing.assert_array_equal(arrow.origin, before_cfg.vectors[0].origin)
    np.testing.assert_array_equal(arrow.vector, before_cfg.vectors[0].vector)
    assert state.pore_centroids == before_state.pore_centroids
    assert cfg.auto_orient is True


def test_projection_requires_integer_row_ids_independent_of_insertion_order():
    import networkx as nx

    from xyzrender.renderer import render_svg
    from xyzrender.types import RenderConfig

    graph = nx.Graph()
    for node, point in enumerate([(0, 0, 0), (2, 0, 0), (0, 2, 0)]):
        graph.add_node(node, symbol="C", position=point)
    graph.add_edge(0, 1, bond_order=1.0)
    shuffled = nx.Graph()
    shuffled.add_nodes_from((node, graph.nodes[node]) for node in [2, 0, 1])
    shuffled.add_edges_from(graph.edges(data=True))
    cfg = RenderConfig(auto_orient=False, fog=False, gradient=False)
    assert render_svg(shuffled, cfg, _unique_ids=False) == render_svg(graph, cfg, _unique_ids=False)
    assert list(shuffled) == [2, 0, 1]
    for labels in ((10, 30, 50), (0.0, 1.0, 2.0), (False, True, 2), ("a", "b", "c")):
        invalid = nx.relabel_nodes(graph, dict(zip(graph, labels, strict=True)))
        with pytest.raises(ValueError, match="contiguous integer atom IDs"):
            render_svg(invalid, cfg)


@pytest.mark.parametrize(
    ("global_style", "local_style", "edge", "primitive"),
    [
        ({}, {"atom_stroke_width": 100}, {}, "circle"),
        ({}, {"bond_width": 0, "bond_outline_width": 80}, {}, "line"),
        *[
            ({}, {"bond_width": 100, "bond_outline_width": 80}, {"bond_order": order}, "line")
            for order in (1, 1.5, 2, 3)
        ],
        ({}, {}, {"TS": True, "bond_width_override": 100, "bond_outline_width_override": 80}, "line"),
        ({}, {}, {"NCI": True, "bond_width_override": 100, "bond_outline_width_override": 80}, "line"),
        pytest.param(
            {"atom_scale": 0, "atom_stroke_width": 0, "bond_width": 50, "bond_outline_width": 3},
            {},
            None,
            "circle",
            id="fallback-marker",
        ),
    ],
)
def test_fitting_and_paint_use_bound_widths(global_style, local_style, edge, primitive):
    from dataclasses import replace
    from xml.etree import ElementTree as ET

    import networkx as nx

    from xyzrender.renderer import render_svg
    from xyzrender.types import RenderConfig, StyleRegion

    graph = nx.Graph()
    graph.add_node(0, symbol="C", position=(-2.0, 0.0, 0.0))
    graph.add_node(1, symbol="C", position=(2.0, 0.0, 0.0))
    if edge is not None:
        graph.add_edge(0, 1, bond_order=1.0)
        graph[0][1].update(edge)
    config = replace(
        RenderConfig(
            auto_orient=False, gradient=False, fog=False, bond_width=0, bond_orders=True, ts_width=30, nci_width=40
        ),
        **global_style,
    )
    config.style_regions = [StyleRegion([0, 1], replace(config, **local_style))]
    root = ET.fromstring(render_svg(graph, config))
    _, _, width, height = map(float, root.attrib["viewBox"].split())
    elements = root.findall(f"{{*}}{primitive}")
    assert elements
    assert any(float(element.attrib["stroke-width"]) > 0 for element in elements)
    for element in elements:
        half_stroke = float(element.attrib["stroke-width"]) / 2
        if primitive == "circle":
            x, y, radius = (float(element.attrib[key]) for key in ("cx", "cy", "r"))
            left, right, top, bottom = x - radius, x + radius, y - radius, y + radius
        else:
            x1, y1, x2, y2 = (float(element.attrib[key]) for key in ("x1", "y1", "x2", "y2"))
            left, right, top, bottom = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
        assert 0 <= left - half_stroke <= right + half_stroke <= width
        assert 0 <= top - half_stroke <= bottom + half_stroke <= height


@pytest.mark.parametrize(
    ("overrides", "atom_scale"),
    [({"vdw_outline_width": 150}, 0.35), ({"vdw_scale": 0.1}, 3.0), ({"atom_stroke_width": 150}, 0.35)],
)
def test_primary_and_vdw_overlay_footprints_both_fit(overrides, atom_scale):
    from dataclasses import replace
    from xml.etree import ElementTree as ET

    import networkx as nx

    from xyzrender.renderer import render_svg
    from xyzrender.types import RenderConfig, StyleRegion

    graph = nx.Graph()
    graph.add_node(0, symbol="C", position=(0.0, 0.0, 0.0))
    cfg = RenderConfig(auto_orient=False, fog=False, gradient=False, show_vdw=True, **overrides)
    cfg.style_regions = [StyleRegion([0], replace(cfg, atom_scale=atom_scale, atom_stroke_width=0))]
    root = ET.fromstring(render_svg(graph, cfg))
    _, _, width, height = map(float, root.attrib["viewBox"].split())
    circles = root.findall(".//{*}circle")
    assert len(circles) == 2  # Both the primary atom and its overlay are drawn.
    for circle in circles:
        x, y, radius = (float(circle.attrib[key]) for key in ("cx", "cy", "r"))
        extent = radius + float(circle.get("stroke-width", 0)) / 2
        assert 0 <= x - extent <= x + extent <= width
        assert 0 <= y - extent <= y + extent <= height


def test_hidden_bonds_do_not_change_fitting():
    import networkx as nx

    from xyzrender.renderer import render_svg
    from xyzrender.types import RenderConfig

    graph = nx.Graph()
    graph.add_node(0, symbol="C", position=(-2.0, 0.0, 0.0))
    graph.add_node(1, symbol="C", position=(2.0, 0.0, 0.0))
    graph.add_edge(0, 1, bond_order=3.0)
    cfg = RenderConfig(hide_bonds=True, bond_width=100, bond_gap=3, auto_orient=False)
    hidden = render_svg(graph, cfg, _unique_ids=False)
    graph.remove_edge(0, 1)
    assert hidden == render_svg(graph, cfg, _unique_ids=False)


@pytest.mark.parametrize("fog", [False, True])
@pytest.mark.parametrize(
    ("gradient", "local_style"),
    [(True, {"atom_gradient_strength": 0}), (True, {"gradient": "bands"}), ("bands", {"gradient_bands": 2})],
)
def test_atom_materials_share_fill_without_losing_region_depth_or_stroke(fog, gradient, local_style):
    from dataclasses import replace
    from xml.etree import ElementTree as ET

    import networkx as nx

    from xyzrender.renderer import render_svg
    from xyzrender.types import RenderConfig, StyleRegion

    graph = nx.Graph()
    for node, (x, z) in enumerate([(-6.0, 0.0), (-2.0, 0.0), (2.0, 4.0), (6.0, 0.0)]):
        graph.add_node(node, symbol="C", position=(x, 0.0, z))
    graph.nodes[0]["structure_atom_stroke_color"] = "#ff0000"
    graph.nodes[1]["structure_atom_stroke_color"] = "#0000ff"
    cfg = RenderConfig(fog=fog, gradient=gradient, auto_orient=False)
    cfg.style_regions = [
        StyleRegion([1], replace(cfg, atom_scale=0.8)),
        StyleRegion([3], replace(cfg, **local_style)),
    ]
    root = ET.fromstring(render_svg(graph, cfg, _unique_ids=False))
    circles = sorted(root.findall("{*}circle"), key=lambda element: float(element.attrib["cx"]))
    fills = [element.attrib["fill"][5:-1] for element in circles]
    gradients = {element.attrib["id"]: element for element in root.findall(".//{*}radialGradient")}
    assert len(circles) == 4
    assert set(fills) <= gradients.keys()
    assert fills[0] == fills[1]  # Different geometry/region identity shares the same material.
    assert (fills[0] != fills[2]) is fog
    assert fills[3] != fills[0]  # Local strength, mode and count remain independent.
    assert circles[0].attrib["stroke"] != circles[1].attrib["stroke"]
    assert len(gradients) == (3 if fog else 2)


@pytest.mark.parametrize("priority", ["edge", "highlight"])
def test_bond_map_respects_explicit_colors_even_when_rgb_matches_molecule_color(priority):
    from xml.etree import ElementTree as ET

    import networkx as nx

    from xyzrender import render
    from xyzrender.api import Molecule
    from xyzrender.colors import Color, bond_color_from_atom
    from xyzrender.types import RenderConfig

    derived = bond_color_from_atom(Color.from_str("#00ffff"))
    graph = nx.Graph()
    graph.add_node(0, symbol="C", position=(-1.0, 0.0, 0.0))
    graph.add_node(1, symbol="C", position=(1.0, 0.0, 0.0))
    graph.add_edge(0, 1, bond_order=1.0)
    if priority == "edge":
        graph[0][1]["bond_color_override"] = derived
    config = RenderConfig(cmap_range=(0, 1), cmap_palette="viridis", fog=False, gradient=False, auto_orient=False)
    svg = str(
        render(
            Molecule(graph),
            config=config,
            mol_color="#00ffff",
            bond_cmap={(1, 2): 1.0},
            highlight=[("1-2", "#00ffff")] if priority == "highlight" else None,
        )
    )
    lines = [element for element in ET.fromstring(svg).iter() if element.tag.endswith("}line")]
    assert any(element.get("stroke") == derived for element in lines)
    assert all(element.get("stroke") != "#fde725" for element in lines)


def test_svg_text_escapes_xml_characters():
    """Annotation and vector labels with <, >, & produce well-formed XML."""
    import xml.etree.ElementTree as ET

    from xyzrender.renderer import _draw_arrow_svg, _text_svg

    text_el = _text_svg(10.0, 20.0, "d < 2.0 & a > 1", 12.0, "#000000", halo=True)
    root = ET.fromstring(f"<svg>{text_el}</svg>")
    assert [el.text for el in root.findall("text")] == ["d < 2.0 & a > 1", "d < 2.0 & a > 1"]

    import numpy as np

    arrow_lines: list[str] = []
    _draw_arrow_svg(
        arrow_lines,
        np.array([0.0, 0.0, 0.0]),
        np.array([2.0, 0.0, 0.0]),
        "#000000",
        "A & B < 1",
        2.0,
        12.0,
        20.0,
        0.0,
        0.0,
        200.0,
        200.0,
    )
    arrow_root = ET.fromstring("<svg>" + "\n".join(arrow_lines) + "</svg>")
    text_node = arrow_root.find("text")
    assert text_node is not None
    assert text_node.text == "A & B < 1"


def test_banded_polygon_svg_handles_degenerate_zero_area():
    """Collinear zero-area polygons do not emit NaN coordinates."""
    import numpy as np

    from xyzrender.colors import Color
    from xyzrender.renderer import _banded_polygon_svg

    palette = [Color(200, 50, 50), Color(150, 30, 30)]
    for n in (5, 16):
        pts = np.column_stack([np.linspace(0.0, 10.0, n), np.zeros(n)])
        svg = _banded_polygon_svg(pts, 5.0, palette)
        assert "nan" not in svg.lower()
        assert svg.startswith("<g>")


def test_marker_atom_stroke_preserves_bond_outline_under_fog_and_gradient():
    """Isolated zero-radius marker spheres keep bond_outline_color when fog=True and gradient=True."""
    import xml.etree.ElementTree as ET

    import networkx as nx

    from xyzrender.renderer import render_svg
    from xyzrender.types import RenderConfig

    graph = nx.Graph()
    graph.add_node(0, symbol="C", position=(0.0, 0.0, -1.0))
    graph.add_node(1, symbol="C", position=(2.0, 0.0, 1.0))
    cfg = RenderConfig(
        atom_scale=0.0,
        bond_outline_width=2.0,
        bond_outline_color="#0000ff",
        atom_stroke_color="#ff0000",
        fog=True,
        gradient=True,
        auto_orient=False,
    )
    svg = render_svg(graph, cfg)
    strokes = [el.get("stroke") for el in ET.fromstring(svg).iter() if el.tag.endswith("}circle")]
    assert len(strokes) == 2
    assert all(s is not None and s.lower() != "#ff0000" for s in strokes)
    assert any(s == "#0000ff" for s in strokes)


def test_annotations_skip_hidden_atoms():
    """Annotations anchored on hidden hydrogens do not render floating in empty space."""
    import networkx as nx

    from xyzrender.annotations import AtomValueLabel, BondLabel
    from xyzrender.renderer import render_svg
    from xyzrender.types import RenderConfig

    graph = nx.Graph()
    graph.add_node(0, symbol="C", position=(0.0, 0.0, 0.0))
    graph.add_node(1, symbol="H", position=(1.0, 0.0, 0.0))
    graph.add_edge(0, 1, bond_order=1.0)
    cfg = RenderConfig(
        hide_h=True,
        auto_orient=False,
        fog=False,
        gradient=False,
        annotations=[
            AtomValueLabel(index=0, text="VISIBLE_C"),
            AtomValueLabel(index=1, text="HIDDEN_H"),
            BondLabel(i=0, j=1, text="HIDDEN_CH"),
        ],
    )
    svg = render_svg(graph, cfg)
    assert "VISIBLE_C" in svg
    assert "HIDDEN_H" not in svg
    assert "HIDDEN_CH" not in svg

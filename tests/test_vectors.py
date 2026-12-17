"""Tests for vector arrow loading and rendering."""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from xyzrender.annotations import load_vectors
from xyzrender.readers import load_molecule
from xyzrender.renderer import render_svg
from xyzrender.types import RenderConfig, VectorArrow

EXAMPLES = Path(__file__).parent.parent / "examples" / "structures"


def _write_json(data, suffix=".json") -> Path:
    """Write *data* to a temporary JSON file and return its path."""
    f = tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False)
    json.dump(data, f)
    f.flush()
    return Path(f.name)


# ---------------------------------------------------------------------------
# load_vectors — parsing
# ---------------------------------------------------------------------------


def test_load_vectors_com_origin(tmp_path):
    graph, _ = load_molecule(EXAMPLES / "caffeine.xyz")
    jf = _write_json([{"vector": [1.0, 0.0, 0.0]}])
    arrows = load_vectors(jf, graph)
    assert len(arrows) == 1
    va = arrows[0]
    assert np.allclose(va.vector, [1.0, 0.0, 0.0])
    # Origin should equal the centroid of all atom positions
    positions = np.array([graph.nodes[i]["position"] for i in graph.nodes()])
    assert np.allclose(va.origin, positions.mean(axis=0))


def test_load_vectors_atom_origin(tmp_path):
    graph, _ = load_molecule(EXAMPLES / "ethanol.xyz")
    jf = _write_json([{"origin": 1, "vector": [0.0, 1.0, 0.0]}])
    arrows = load_vectors(jf, graph)
    assert len(arrows) == 1
    expected = np.array(graph.nodes[next(iter(graph.nodes()))]["position"])
    assert np.allclose(arrows[0].origin, expected)


def test_load_vectors_explicit_origin(tmp_path):
    graph, _ = load_molecule(EXAMPLES / "ethanol.xyz")
    jf = _write_json([{"origin": [1.5, 2.5, 3.5], "vector": [0.0, 0.0, 1.0]}])
    arrows = load_vectors(jf, graph)
    assert np.allclose(arrows[0].origin, [1.5, 2.5, 3.5])


def test_load_vectors_color_and_label(tmp_path):
    graph, _ = load_molecule(EXAMPLES / "caffeine.xyz")
    jf = _write_json([{"vector": [1.0, 0.0, 0.0], "color": "red", "label": "μ", "scale": 2.5}])
    arrows = load_vectors(jf, graph)
    va = arrows[0]
    assert va.color == "#ff0000"
    assert va.label == "μ"
    assert va.scale == pytest.approx(2.5)


def test_load_vectors_multiple(tmp_path):
    graph, _ = load_molecule(EXAMPLES / "caffeine.xyz")
    jf = _write_json(
        [
            {"vector": [1.0, 0.0, 0.0], "color": "#cc0000"},
            {"origin": 2, "vector": [0.0, 1.0, 0.0]},
            {"origin": [0, 0, 0], "vector": [0.0, 0.0, 1.0], "label": "z"},
        ]
    )
    arrows = load_vectors(jf, graph)
    assert len(arrows) == 3
    assert arrows[0].color == "#cc0000"
    assert arrows[2].label == "z"


# ---------------------------------------------------------------------------
# load_vectors — error handling
# ---------------------------------------------------------------------------


def test_load_vectors_missing_vector_key():
    graph, _ = load_molecule(EXAMPLES / "caffeine.xyz")
    jf = _write_json([{"origin": "com"}])
    with pytest.raises(ValueError, match="missing required key 'vector'"):
        load_vectors(jf, graph)


def test_load_vectors_atom_index_out_of_range():
    graph, _ = load_molecule(EXAMPLES / "ethanol.xyz")
    n = graph.number_of_nodes()
    jf = _write_json([{"origin": n + 100, "vector": [1.0, 0.0, 0.0]}])
    with pytest.raises(ValueError, match="out of range"):
        load_vectors(jf, graph)


def test_load_vectors_bad_color():
    graph, _ = load_molecule(EXAMPLES / "caffeine.xyz")
    jf = _write_json([{"vector": [1.0, 0.0, 0.0], "color": "notacolor"}])
    with pytest.raises(ValueError, match="color"):
        load_vectors(jf, graph)


def test_load_vectors_not_an_array():
    graph, _ = load_molecule(EXAMPLES / "caffeine.xyz")
    # A plain object without a 'vectors' key is not valid
    jf = _write_json({"color": "red"})  # no 'vectors' key → empty list
    arrows = load_vectors(jf, graph)
    assert arrows == []


def test_load_vectors_anchor_per_entry():
    """Per-entry anchor overrides the file-level default."""
    graph, _ = load_molecule(EXAMPLES / "ethanol.xyz")
    # File default is 'tail', but first entry overrides to 'center'
    jf = _write_json(
        {
            "anchor": "tail",
            "vectors": [
                {"origin": "com", "vector": [1.0, 0.0, 0.0], "anchor": "center"},
                {"origin": "com", "vector": [0.0, 1.0, 0.0]},
            ],
        }
    )
    arrows = load_vectors(jf, graph)
    assert arrows[0].anchor == "center"
    assert arrows[1].anchor == "tail"


def test_load_vectors_anchor_invalid():
    graph, _ = load_molecule(EXAMPLES / "ethanol.xyz")
    jf = _write_json({"anchor": "middle", "vectors": [{"origin": "com", "vector": [1.0, 0.0, 0.0]}]})
    with pytest.raises(ValueError, match="anchor"):
        load_vectors(jf, graph)


def test_render_anchor_center_differs_from_tail():
    """With anchor=center the rendered tip is offset relative to anchor=tail."""
    graph, _ = load_molecule(EXAMPLES / "caffeine.xyz")
    positions = np.array([graph.nodes[i]["position"] for i in graph.nodes()])
    centroid = positions.mean(axis=0)
    va_tail = VectorArrow(vector=np.array([2.0, 0.0, 0.0]), origin=centroid.copy(), anchor="tail")
    va_center = VectorArrow(vector=np.array([2.0, 0.0, 0.0]), origin=centroid.copy(), anchor="center")
    svg_tail = render_svg(graph, RenderConfig(vectors=[va_tail]))
    svg_center = render_svg(graph, RenderConfig(vectors=[va_center]))
    # The SVGs should differ because the arrow positions differ
    assert svg_tail != svg_center


# ---------------------------------------------------------------------------
# Rendering — vector arrows appear in SVG
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("origin_z", "shaft_foreground"),
    [(0.0, False), (1e-18, False), (-0.1, False), (0.1, True)],
    ids=["tied", "pose-roundoff", "behind", "in-front"],
)
def test_render_with_vector_arrows(origin_z, shaft_foreground):
    """Depth ties put shafts behind hosts; genuinely front origins stay in front."""
    from xml.etree import ElementTree as ET

    import networkx as nx

    graph = nx.Graph()
    graph.add_node(0, symbol="He", position=(0.0, 0.0, 0.0))
    arrow = VectorArrow(
        vector=np.array([0.3, 0.0, 0.3]), origin=np.array([0.0, 0.0, origin_z]), host_atom=0, color="#cc0000", label="μ"
    )
    for factor, foreground in ((1.0, True), (5.0, False)):
        cfg = RenderConfig(vectors=[arrow], auto_orient=False, gradient=False, fog=False, radius_scale=[("He", factor)])
        svg = render_svg(graph, cfg)
        elements = list(ET.fromstring(svg).iter())
        heads = [
            i
            for i, element in enumerate(elements)
            if element.tag.endswith("polygon") and element.get("fill") == arrow.color
        ]
        hosts = [
            i
            for i, element in enumerate(elements)
            if element.tag.endswith("circle") and element.get("fill") != arrow.color
        ]
        shafts = [
            i
            for i, element in enumerate(elements)
            if element.tag.endswith("line") and element.get("stroke") == arrow.color
        ]
        assert len(shafts) == len(hosts) == 1
        assert (shafts[0] > hosts[0]) is shaft_foreground
        assert len(heads) == 1
        assert svg.count("μ") == 1
        if not shaft_foreground:
            assert (heads[0] > hosts[0]) is foreground


def test_short_foreground_vector_emits_single_dot():
    """Short viewer-facing near-Z vectors emit one dot, not two."""
    import xml.etree.ElementTree as ET

    import networkx as nx

    graph = nx.Graph()
    graph.add_node(0, symbol="He", position=(0.0, 0.0, 0.0))
    arrow = VectorArrow(
        vector=np.array([0.0, 0.0, 1.0]),
        origin=np.array([0.0, 0.0, 0.2]),
        host_atom=0,
        color="#cc0000",
    )
    cfg = RenderConfig(vectors=[arrow], auto_orient=False, gradient=False, fog=False)
    svg = render_svg(graph, cfg)
    dots = [el for el in ET.fromstring(svg).iter() if el.tag.endswith("circle") and el.get("fill") == arrow.color]
    assert len(dots) == 1


def test_render_zero_length_vector_no_crash():
    """A zero-length vector should render without errors (shaft only, no arrowhead)."""
    graph, _ = load_molecule(EXAMPLES / "caffeine.xyz")
    positions = np.array([graph.nodes[i]["position"] for i in graph.nodes()])
    centroid = positions.mean(axis=0)
    va = VectorArrow(vector=np.array([0.0, 0.0, 0.0]), origin=centroid)
    svg = render_svg(graph, RenderConfig(vectors=[va]))
    assert "</svg>" in svg


# ---------------------------------------------------------------------------
# load_vectors — dict input (same as JSON file but in-memory)
# ---------------------------------------------------------------------------


def test_load_vectors_dict_input():
    """Passing a dict is equivalent to the equivalent JSON file."""
    graph, _ = load_molecule(EXAMPLES / "caffeine.xyz")
    data = {"anchor": "center", "vectors": [{"origin": "com", "vector": [1.0, 0.0, 0.0], "label": "μ"}]}
    arrows_dict = load_vectors(data, graph)
    jf = _write_json(data)
    arrows_file = load_vectors(jf, graph)
    assert len(arrows_dict) == 1
    assert arrows_dict[0].anchor == arrows_file[0].anchor
    assert np.allclose(arrows_dict[0].vector, arrows_file[0].vector)
    assert arrows_dict[0].label == arrows_file[0].label


# ---------------------------------------------------------------------------
# API — vector= kwarg
# ---------------------------------------------------------------------------


def test_api_render_vector_input_forms():
    """File, dict and documented inline JSON lists share admission and stay owned."""
    from xyzrender import load, render

    mol = load(EXAMPLES / "ethanol.xyz")
    entries = [{"vector": [1.0, 0.0, 0.0], "color": "#cc0000", "label": "F"}]
    for data in (_write_json(entries), {"vectors": entries}, entries):
        result = str(render(mol, vector=data))
        assert "#cc0000" in result
        assert "F" in result
    assert entries == [{"vector": [1.0, 0.0, 0.0], "color": "#cc0000", "label": "F"}]


# ---------------------------------------------------------------------------
# Short-projection rendering: dot and 'x' symbols
# ---------------------------------------------------------------------------


def _make_near_z_arrow(centroid, color, label, z_sign=1):
    """VectorArrow that is nearly along Z so its 2D projected length is << arr.

    z_sign=+1  → tip closer to viewer (dot rendered)
    z_sign=-1  → tip farther from viewer (x rendered)
    """
    return VectorArrow(
        vector=np.array([0.001, 0.0, z_sign * 2.0]),
        origin=centroid.copy(),
        color=color,
        label=label,
        draw_on_top=True,
    )


def test_arrow_dot_drawn_when_short_facing_viewer():
    """Arrow whose 2D projection is shorter than the arrowhead threshold and whose
    tip is closer to the viewer should render as a filled circle (dot), not a polygon."""
    graph, _ = load_molecule(EXAMPLES / "caffeine.xyz")
    positions = np.array([graph.nodes[i]["position"] for i in graph.nodes()])
    centroid = positions.mean(axis=0)
    va = _make_near_z_arrow(centroid, "#bb2200", "Z", z_sign=1)
    svg = render_svg(graph, RenderConfig(vectors=[va]))
    # The dot is drawn as a <circle> with the arrow colour.
    assert re.search(r'<circle[^>]*fill="#bb2200"', svg), "expected a dot circle for viewer-facing short arrow"
    # A polygon arrowhead must NOT appear (no other element in a plain caffeine render uses polygon).
    assert "<polygon" not in svg, "unexpected arrowhead polygon for too-short arrow"
    # Label is suppressed for dot/x symbols.
    assert "Z" not in svg.split("<text", 1)[-1] if "<text" in svg else True


def test_arrow_x_drawn_when_short_facing_away():
    """Arrow whose 2D projection is shorter than the arrowhead threshold and whose
    tip is farther from the viewer should render as an 'x' (two crossed lines), not a polygon."""
    graph, _ = load_molecule(EXAMPLES / "caffeine.xyz")
    positions = np.array([graph.nodes[i]["position"] for i in graph.nodes()])
    centroid = positions.mean(axis=0)
    va = _make_near_z_arrow(centroid, "#0033cc", "W", z_sign=-1)
    svg = render_svg(graph, RenderConfig(vectors=[va]))
    # The x is drawn as two <line> elements stroked with the arrow colour.
    x_lines = re.findall(r'<line[^>]*stroke="#0033cc"', svg)
    assert len(x_lines) == 2, f"expected 2 lines for the 'x' symbol, got {len(x_lines)}"
    # No polygon arrowhead.
    assert "<polygon" not in svg, "unexpected arrowhead polygon for too-short arrow"
    # Label is suppressed for dot/x symbols.
    assert "W" not in svg.split("<text", 1)[-1] if "<text" in svg else True


# ---------------------------------------------------------------------------
# API render() — vectors appear when combined with crystal axes
# ---------------------------------------------------------------------------


def test_render_vector_hosts_follow_metal_filter_without_moving_origins(tmp_path):
    """Removing a host clears its depth hint, while surviving IDs remap."""
    from xyzrender import load, render, render_gif

    path = tmp_path / "isolated.xyz"
    path.write_text("3\nisolated atoms\nFe 0 0 0\nHe 5 0 0\nHe 9 0 0\n")
    mol = load(path, quick=True)
    data = {"vectors": [{"origin": index, "vector": [0, 1, 0]} for index in (1, 3)]}
    with patch("xyzrender.renderer._paint_svg", return_value="<svg/>") as paint:
        render(mol, vector=data, hide_metals=True, orient=False)
    arrows = paint.call_args.args[0].config.vectors
    assert [arrow.host_atom for arrow in arrows] == [None, 1]
    np.testing.assert_allclose([arrow.origin for arrow in arrows], [[0, 0, 0], [9, 0, 0]])
    np.testing.assert_allclose([arrow.vector for arrow in arrows], [[0, 1, 0], [0, 1, 0]])
    assert mol.graph.number_of_nodes() == 3
    assert [entry["origin"] for entry in data["vectors"]] == [1, 3]

    config = RenderConfig(
        auto_orient=False,
        vectors=[
            VectorArrow(origin=arrow.origin, vector=arrow.vector, host_atom=host)
            for arrow, host in zip(arrows, (99, 1), strict=True)
        ],
    )
    with patch("xyzrender.gif._render_diffuse_gif") as diffuse:
        render_gif(mol, config=config, gif_diffuse=True, output=tmp_path / "unused.gif")
    admitted = diffuse.call_args.args[0].config.vectors
    assert [arrow.host_atom for arrow in admitted] == [None, 1]
    assert [arrow.host_atom for arrow in config.vectors] == [99, 1]
    assert all(actual is not original for actual, original in zip(admitted, config.vectors, strict=True))
    np.testing.assert_array_equal([arrow.origin for arrow in admitted], [arrow.origin for arrow in config.vectors])
    np.testing.assert_array_equal([arrow.vector for arrow in admitted], [arrow.vector for arrow in config.vectors])


def test_render_user_vector_appears_with_crystal_axes():
    """User arrows and cell axes coexist without accumulating in caller config."""
    from xyzrender import load, render
    from xyzrender.colors import resolve_color
    from xyzrender.config import build_config

    mol = load(EXAMPLES / "caffeine_cell.xyz", cell=True)
    user_color = "#cd5c5c"
    source = _write_json([{"origin": "com", "vector": [2.0, 0.0, 0.0], "color": user_color, "label": "dipole"}])
    cfg = build_config("default")
    for _ in range(2):
        svg = str(render(mol, config=cfg, vector=source, axes=True))
        for color in ("firebrick", "forestgreen", "royalblue"):
            assert resolve_color(color) in svg
        assert len(re.findall(rf'<polygon[^>]*fill="{user_color}"', svg)) == 1
        assert "dipole" in svg
    assert cfg.vectors == []


def test_render_vectors_saved_reference_preserves_model_axes_and_owned_config(tmp_path):
    """Named/prebuilt arrows share the next view, without replaying a known camera."""
    from xyzrender import load, render

    mol = load(EXAMPLES / "ethanol.xyz")
    mol._apply_camera(np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
    positions = np.array([data["position"] for _, data in mol.graph.nodes(data=True)])
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    translation = np.array([3.0, -2.0, 1.0])
    reference = tmp_path / "view.xyz"
    reference.write_text(
        f"{len(positions)}\nreference view\n"
        + "".join(
            f"{data['symbol']} {point[0]:.12g} {point[1]:.12g} {point[2]:.12g}\n"
            for (_, data), point in zip(mol.graph.nodes(data=True), positions @ rotation.T + translation, strict=True)
        )
    )
    arrow = VectorArrow(origin=np.array([1.0, 2.0, 3.0]), vector=np.array([0.4, -0.7, 0.2]))
    for named in (True, False):
        cfg = RenderConfig(vectors=[] if named else [arrow])
        with patch("xyzrender.renderer._paint_svg", return_value="<svg/>") as paint:
            for _ in range(2):
                render(mol, config=cfg, vector=[arrow] if named else None, ref=reference, orient=False)
        for call in paint.call_args_list:
            assert len(call.args[0].config.vectors) == 1
            actual = call.args[0].config.vectors[0]
            np.testing.assert_allclose(actual.origin, rotation @ arrow.origin + translation, atol=1e-9)
            np.testing.assert_allclose(actual.vector, rotation @ arrow.vector, atol=1e-9)
        assert len(cfg.vectors) == (0 if named else 1)
    np.testing.assert_array_equal(arrow.origin, [1, 2, 3])
    np.testing.assert_array_equal(arrow.vector, [0.4, -0.7, 0.2])
    np.testing.assert_array_equal([data["position"] for _, data in mol.graph.nodes(data=True)], positions)


def test_named_vectors_reach_trajectory_with_default_color_and_scale(tmp_path):
    from xyzrender import gif, load, render_gif

    path = tmp_path / "water.xyz"
    path.write_text("3\nwater\nO 2 0 0\nH 2.96 0 0\nH 1.76 .93 0\n" * 2)
    mol = load(path, trajectory=True)
    source_atoms = [list(source.data.atoms) for source in mol._trajectory_sources]
    arrow = VectorArrow(
        origin=np.array([7.0, 0.0, 0.5]), vector=np.array([5.0, 2.0, 0.3]), anchor="center", label="force"
    )
    cfg = RenderConfig(vectors=[arrow], vector_scale=0.5)
    collect = gif._collect_jobs
    with (
        patch("xyzrender.gif._collect_jobs", side_effect=lambda _pool, *args: collect(None, *args)),
        patch("xyzrender.gif._paint_svg", return_value="<svg/>") as paint,
        patch("xyzrender.gif.svg_to_png_bytes", return_value=b"png"),
        patch("xyzrender.gif._stitch_gif"),
    ):
        render_gif(
            mol,
            gif_trj=True,
            config=cfg,
            orient=False,
            vector={"vectors": [{"origin": 1, "vector": [0, 2, 0]}]},
            vector_scale=2.0,
            vector_color="steelblue",
            output=tmp_path / "not-rendered.gif",
        )
    assert paint.call_count == 2
    for call in paint.call_args_list:
        actual = call.args[0].config
        assert len(actual.vectors) == 2
        assert actual.vector_scale == 2.0
        assert actual.vectors[1].color == "#4682b4"
        np.testing.assert_allclose(actual.vectors[1].origin, [2, 0, 0])
        np.testing.assert_allclose(actual.vectors[1].vector, [0, 2, 0])
        # The centered arrow's scaled tail/tip are (2,-2) and (12,2).
        extent = np.abs(np.array([[2.0, -2.0], [12.0, 2.0]]) - actual.fixed_center).max()
        assert actual.fixed_span / 2 > extent  # label clearance beyond the tip
    assert len(cfg.vectors) == 1
    assert cfg.vectors[0] is arrow
    assert cfg.vector_scale == 0.5
    np.testing.assert_array_equal(arrow.origin, [7, 0, 0.5])
    np.testing.assert_array_equal(arrow.vector, [5, 2, 0.3])
    assert [list(source.data.atoms) for source in mol._trajectory_sources] == source_atoms


# ---------------------------------------------------------------------------
# hkl_view_pose + apply_view — user vectors co-rotate with crystal
# ---------------------------------------------------------------------------


def _apply_hkl(graph, cell_data, axis_str: str, cfg: RenderConfig) -> None:
    from xyzrender.align import apply_view, hkl_view_pose
    from xyzrender.types import Molecule

    apply_view(Molecule(graph=graph, cell_data=cell_data), cfg, hkl_view_pose(graph, cell_data, axis_str))


def _cubic_graph_and_cell(a: float = 4.0):
    """Return a minimal 2-atom graph and CellData for a simple cubic cell."""
    import networkx as nx

    from xyzrender.types import CellData

    g = nx.Graph()
    g.add_node(0, symbol="C", position=(0.0, 0.0, 0.0))
    g.add_node(1, symbol="C", position=(a, a, a))
    lattice = np.diag([a, a, a]).astype(float)
    return g, CellData(lattice=lattice, cell_origin=np.zeros(3))


def test_orient_hkl_vectors_001_no_rotation():
    """Axis [001] on a cubic cell is already +z — vector direction and origin are unchanged."""
    from xyzrender.types import RenderConfig

    g, cell_data = _cubic_graph_and_cell()
    va = VectorArrow(vector=np.array([1.0, 2.0, 3.0]), origin=np.array([1.0, 1.0, 1.0]))
    cfg = RenderConfig(vectors=[va])

    _apply_hkl(g, cell_data, "001", cfg)

    np.testing.assert_allclose(np.array(cfg.vectors[0].vector), [1.0, 2.0, 3.0], atol=1e-9)
    np.testing.assert_allclose(np.array(cfg.vectors[0].origin), [1.0, 1.0, 1.0], atol=1e-9)


def test_orient_hkl_vectors_100_moves_point_and_direction():
    """[100] rotates the arrow direction and its displacement about the atom center."""
    graph, cell = _cubic_graph_and_cell(a=4.0)
    arrow = VectorArrow(vector=np.array([1.0, 0.0, 0.0]), origin=np.array([6.0, 2.0, 2.0]))
    cfg = RenderConfig(vectors=[arrow])
    _apply_hkl(graph, cell, "100", cfg)
    np.testing.assert_allclose(cfg.vectors[0].vector, [0.0, 0.0, 1.0], atol=1e-9)
    np.testing.assert_allclose(cfg.vectors[0].origin, [2.0, 2.0, 6.0], atol=1e-9)


def test_orient_hkl_vectors_110_direction():
    """Axis [110] on a cubic cell: a vector along the [110] diagonal must point along +z."""
    from xyzrender.types import RenderConfig

    g, cell_data = _cubic_graph_and_cell()
    # The [110] lattice direction is [1, 1, 0] / sqrt(2).
    va = VectorArrow(
        vector=np.array([1.0, 1.0, 0.0]) / np.sqrt(2),
        origin=np.array([2.0, 2.0, 2.0]),  # at centroid → origin is unchanged
    )
    cfg = RenderConfig(vectors=[va])

    _apply_hkl(g, cell_data, "110", cfg)

    np.testing.assert_allclose(np.array(cfg.vectors[0].vector), [0.0, 0.0, 1.0], atol=1e-9)


# ---------------------------------------------------------------------------
# Integration — user vectors via render() with axis= on a real crystal file
# ---------------------------------------------------------------------------


def test_render_crystal_axis_vector_projects_as_dot_when_parallel_to_view():
    """render() with axis='100' on an orthorhombic cell: a user vector aligned
    with the a-axis must project as a dot (<circle>) in the SVG because the
    arrow is now pointing directly along the viewing axis (+z)."""
    from xyzrender.api import Molecule, render
    from xyzrender.types import CellData

    graph, _ = load_molecule(EXAMPLES / "caffeine_cell.xyz")
    cell_data = CellData(
        lattice=np.array(graph.graph["lattice"], dtype=float),
        cell_origin=np.zeros(3),
    )
    mol = Molecule(graph=graph, cell_data=cell_data)

    # Unit vector along the a-axis (first lattice row)
    a_hat = cell_data.lattice[0] / np.linalg.norm(cell_data.lattice[0])
    positions = np.array([graph.nodes[i]["position"] for i in graph.nodes()])
    centroid = positions.mean(axis=0)

    # Distinct color so we can identify this arrow's elements in the SVG.
    user_color = "#7f1234"
    va = VectorArrow(vector=a_hat.copy(), origin=centroid.copy(), color=user_color)

    # View along [100]: the user vector is now parallel to the viewing axis →
    # projected length ≈ 0 → _draw_arrow_svg renders it as a filled circle, not a polygon.
    svg = str(render(mol, vector=[va], axes=False, ghosts=False, axis="100"))

    assert f'fill="{user_color}"' in svg, "user vector must appear in the rotated SVG"
    # In the short-projection code path the arrow renders as a circle, not a polygon arrowhead.
    assert re.search(rf'<circle[^>]*fill="{re.escape(user_color)}"', svg), (
        "user vector aligned with view axis should render as a dot (circle), not a line+polygon"
    )
    assert not re.search(rf'<polygon[^>]*fill="{re.escape(user_color)}"', svg), (
        "user vector aligned with view axis must NOT render as a polygon arrowhead"
    )

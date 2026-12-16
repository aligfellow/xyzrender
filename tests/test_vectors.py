"""Tests for vector arrow loading and rendering."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from tests.conftest import STRUCTURES, apply_hkl, make_graph
from xyzrender import gif, load, render, render_gif
from xyzrender.annotations import load_vectors
from xyzrender.colors import resolve_color
from xyzrender.config import build_config
from xyzrender.renderer import render_svg
from xyzrender.types import CellData, RenderConfig, VectorArrow

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def write_json(tmp_path: Path):
    """Write JSON payloads to unique temporary files cleaned up with *tmp_path*."""
    counter = 0

    def _write(data: Any, suffix: str = ".json") -> Path:
        nonlocal counter
        counter += 1
        path = tmp_path / f"vectors_{counter}{suffix}"
        path.write_text(json.dumps(data))
        return path

    return _write


def _centroid(graph) -> np.ndarray:
    return np.array([graph.nodes[i]["position"] for i in graph.nodes()], dtype=float).mean(axis=0)


# ---------------------------------------------------------------------------
# load_vectors — parsing
# ---------------------------------------------------------------------------


def test_load_vectors_com_origin(caffeine, write_json):
    graph = caffeine.graph
    arrows = load_vectors(write_json([{"vector": [1.0, 0.0, 0.0]}]), graph)
    assert len(arrows) == 1
    assert np.allclose(arrows[0].vector, [1.0, 0.0, 0.0])
    assert np.allclose(arrows[0].origin, _centroid(graph))


def test_load_vectors_atom_origin(ethanol, write_json):
    graph = ethanol.graph
    arrows = load_vectors(write_json([{"origin": 1, "vector": [0.0, 1.0, 0.0]}]), graph)
    assert len(arrows) == 1
    expected = np.array(graph.nodes[next(iter(graph.nodes()))]["position"])
    assert np.allclose(arrows[0].origin, expected)


def test_load_vectors_explicit_origin(ethanol, write_json):
    arrows = load_vectors(write_json([{"origin": [1.5, 2.5, 3.5], "vector": [0.0, 0.0, 1.0]}]), ethanol.graph)
    assert np.allclose(arrows[0].origin, [1.5, 2.5, 3.5])


def test_load_vectors_color_and_label(caffeine, write_json):
    arrows = load_vectors(
        write_json([{"vector": [1.0, 0.0, 0.0], "color": "red", "label": "μ", "scale": 2.5}]), caffeine.graph
    )
    va = arrows[0]
    assert va.color == "#ff0000"
    assert va.label == "μ"
    assert va.scale == pytest.approx(2.5)


def test_load_vectors_multiple(caffeine, write_json):
    jf = write_json(
        [
            {"vector": [1.0, 0.0, 0.0], "color": "#cc0000"},
            {"origin": 2, "vector": [0.0, 1.0, 0.0]},
            {"origin": [0, 0, 0], "vector": [0.0, 0.0, 1.0], "label": "z"},
        ]
    )
    arrows = load_vectors(jf, caffeine.graph)
    assert len(arrows) == 3
    assert arrows[0].color == "#cc0000"
    assert arrows[2].label == "z"


# ---------------------------------------------------------------------------
# load_vectors — error handling & anchor options
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ([{"origin": "com"}], "missing required key 'vector'"),
        ([{"origin": 999, "vector": [1.0, 0.0, 0.0]}], "out of range"),
        ([{"vector": [1.0, 0.0, 0.0], "color": "notacolor"}], "color"),
        ({"anchor": "middle", "vectors": [{"origin": "com", "vector": [1.0, 0.0, 0.0]}]}, "anchor"),
    ],
    ids=["missing-vector", "index-out-of-range", "bad-color", "bad-anchor"],
)
def test_load_vectors_errors(caffeine, write_json, payload, match):
    with pytest.raises(ValueError, match=match):
        load_vectors(write_json(payload), caffeine.graph)


def test_load_vectors_not_an_array(caffeine, write_json):
    # A plain object without a 'vectors' key yields an empty list.
    assert load_vectors(write_json({"color": "red"}), caffeine.graph) == []


def test_load_vectors_anchor_per_entry(ethanol, write_json):
    """Per-entry anchor overrides the file-level default."""
    jf = write_json(
        {
            "anchor": "tail",
            "vectors": [
                {"origin": "com", "vector": [1.0, 0.0, 0.0], "anchor": "center"},
                {"origin": "com", "vector": [0.0, 1.0, 0.0]},
            ],
        }
    )
    arrows = load_vectors(jf, ethanol.graph)
    assert [arrows[0].anchor, arrows[1].anchor] == ["center", "tail"]


def test_render_anchor_center_differs_from_tail(caffeine):
    """With anchor=center the rendered tip is offset relative to anchor=tail."""
    centroid = _centroid(caffeine.graph)
    va_tail = VectorArrow(vector=np.array([2.0, 0.0, 0.0]), origin=centroid.copy(), anchor="tail")
    va_center = VectorArrow(vector=np.array([2.0, 0.0, 0.0]), origin=centroid.copy(), anchor="center")
    svg_tail = render_svg(caffeine.graph, RenderConfig(vectors=[va_tail]))
    svg_center = render_svg(caffeine.graph, RenderConfig(vectors=[va_center]))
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
    graph = make_graph([("He", (0.0, 0.0, 0.0))])
    arrow = VectorArrow(
        vector=np.array([0.3, 0.0, 0.3]), origin=np.array([0.0, 0.0, origin_z]), host_atom=0, color="#cc0000", label="μ"
    )
    for factor, foreground in ((1.0, True), (5.0, False)):
        cfg = RenderConfig(vectors=[arrow], auto_orient=False, gradient=False, fog=False, radius_scale=[("He", factor)])
        svg = render_svg(graph, cfg)
        elements = list(ET.fromstring(svg).iter())
        heads = [i for i, el in enumerate(elements) if el.tag.endswith("polygon") and el.get("fill") == arrow.color]
        hosts = [i for i, el in enumerate(elements) if el.tag.endswith("circle") and el.get("fill") != arrow.color]
        shafts = [i for i, el in enumerate(elements) if el.tag.endswith("line") and el.get("stroke") == arrow.color]
        assert len(shafts) == len(hosts) == 1
        assert (shafts[0] > hosts[0]) is shaft_foreground
        assert len(heads) == 1
        assert svg.count("μ") == 1
        if not shaft_foreground:
            assert (heads[0] > hosts[0]) is foreground


def test_short_foreground_vector_emits_single_dot():
    """Short viewer-facing near-Z vectors emit one dot, not two."""
    graph = make_graph([("He", (0.0, 0.0, 0.0))])
    arrow = VectorArrow(
        vector=np.array([0.0, 0.0, 1.0]), origin=np.array([0.0, 0.0, 0.2]), host_atom=0, color="#cc0000"
    )
    svg = render_svg(graph, RenderConfig(vectors=[arrow], auto_orient=False, gradient=False, fog=False))
    dots = [el for el in ET.fromstring(svg).iter() if el.tag.endswith("circle") and el.get("fill") == arrow.color]
    assert len(dots) == 1


def test_render_zero_length_vector_no_crash(caffeine):
    """A zero-length vector should render without errors (shaft only, no arrowhead)."""
    va = VectorArrow(vector=np.array([0.0, 0.0, 0.0]), origin=_centroid(caffeine.graph))
    svg = render_svg(caffeine.graph, RenderConfig(vectors=[va]))
    assert "</svg>" in svg


# ---------------------------------------------------------------------------
# load_vectors — dict input & API vector= kwarg
# ---------------------------------------------------------------------------


def test_load_vectors_dict_input(caffeine, write_json):
    """Passing a dict is equivalent to the equivalent JSON file."""
    data = {"anchor": "center", "vectors": [{"origin": "com", "vector": [1.0, 0.0, 0.0], "label": "μ"}]}
    arrows_dict = load_vectors(data, caffeine.graph)
    arrows_file = load_vectors(write_json(data), caffeine.graph)
    assert len(arrows_dict) == 1
    assert arrows_dict[0].anchor == arrows_file[0].anchor
    assert np.allclose(arrows_dict[0].vector, arrows_file[0].vector)
    assert arrows_dict[0].label == arrows_file[0].label


def test_api_render_vector_input_forms(ethanol, write_json):
    """File, dict and documented inline JSON lists share admission and stay owned."""
    entries = [{"vector": [1.0, 0.0, 0.0], "color": "#cc0000", "label": "F"}]
    for data in (write_json(entries), {"vectors": entries}, entries):
        result = str(render(ethanol, vector=data))
        assert "#cc0000" in result
        assert "F" in result
    assert entries == [{"vector": [1.0, 0.0, 0.0], "color": "#cc0000", "label": "F"}]


# ---------------------------------------------------------------------------
# Short-projection rendering: dot and 'x' symbols
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("z_sign", "color", "label", "pattern", "expected_count"),
    [
        (1, "#bb2200", "Z", r'<circle[^>]*fill="#bb2200"', 1),
        (-1, "#0033cc", "W", r'<line[^>]*stroke="#0033cc"', 2),
    ],
    ids=["facing-viewer-dot", "facing-away-x"],
)
def test_arrow_short_projection_symbol(caffeine, z_sign, color, label, pattern, expected_count):
    """Near-Z arrows whose 2D projection is below threshold draw a dot (+z) or 'x' (-z), not a polygon."""
    va = VectorArrow(
        vector=np.array([0.001, 0.0, z_sign * 2.0]),
        origin=_centroid(caffeine.graph),
        color=color,
        label=label,
        draw_on_top=True,
    )
    svg = render_svg(caffeine.graph, RenderConfig(vectors=[va]))
    assert len(re.findall(pattern, svg)) == expected_count
    assert "<polygon" not in svg, "unexpected arrowhead polygon for too-short arrow"
    assert label not in svg.split("<text", 1)[-1] if "<text" in svg else True


# ---------------------------------------------------------------------------
# API render() — vectors with filters, crystal axes, saved reference, trajectories
# ---------------------------------------------------------------------------


def test_render_vector_hosts_follow_metal_filter_without_moving_origins(tmp_path):
    """Removing a host clears its depth hint, while surviving IDs remap."""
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


def test_render_user_vector_appears_with_crystal_axes(write_json):
    """User arrows and cell axes coexist without accumulating in caller config."""
    mol = load(STRUCTURES / "caffeine_cell.xyz", cell=True)
    user_color = "#cd5c5c"
    source = write_json([{"origin": "com", "vector": [2.0, 0.0, 0.0], "color": user_color, "label": "dipole"}])
    cfg = build_config("default")
    for _ in range(2):
        svg = str(render(mol, config=cfg, vector=source, axes=True))
        for color in ("firebrick", "forestgreen", "royalblue"):
            assert resolve_color(color) in svg
        assert len(re.findall(rf'<polygon[^>]*fill="{user_color}"', svg)) == 1
        assert "dipole" in svg
    assert cfg.vectors == []


def test_render_vectors_saved_reference_preserves_model_axes_and_owned_config(ethanol, tmp_path):
    """Named/prebuilt arrows share the next view, without replaying a known camera."""
    mol = ethanol.copy()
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


def _cubic_graph_and_cell(a: float = 4.0):
    """Return a minimal 2-atom graph and CellData for a simple cubic cell."""
    g = make_graph([("C", (0.0, 0.0, 0.0)), ("C", (a, a, a))])
    return g, CellData(lattice=np.diag([a, a, a]), cell_origin=np.zeros(3))


@pytest.mark.parametrize(
    ("axis_str", "vec", "origin", "expected_vec", "expected_origin"),
    [
        ("001", [1.0, 2.0, 3.0], [1.0, 1.0, 1.0], [1.0, 2.0, 3.0], [1.0, 1.0, 1.0]),
        ("100", [1.0, 0.0, 0.0], [6.0, 2.0, 2.0], [0.0, 0.0, 1.0], [2.0, 2.0, 6.0]),
        ("110", [1.0 / np.sqrt(2), 1.0 / np.sqrt(2), 0.0], [2.0, 2.0, 2.0], [0.0, 0.0, 1.0], [2.0, 2.0, 2.0]),
    ],
    ids=["001-identity", "100-rotates-origin-and-dir", "110-diagonal-to-z"],
)
def test_orient_hkl_vectors(axis_str, vec, origin, expected_vec, expected_origin):
    """HKL orientation co-rotates vector directions and origins about the atom centroid."""
    g, cell_data = _cubic_graph_and_cell()
    cfg = RenderConfig(vectors=[VectorArrow(vector=np.array(vec), origin=np.array(origin))])
    apply_hkl(g, cell_data, axis_str, cfg)
    np.testing.assert_allclose(cfg.vectors[0].vector, expected_vec, atol=1e-9)
    np.testing.assert_allclose(cfg.vectors[0].origin, expected_origin, atol=1e-9)


# ---------------------------------------------------------------------------
# Integration — user vectors via render() with axis= on a real crystal file
# ---------------------------------------------------------------------------


def test_render_crystal_axis_vector_projects_as_dot_when_parallel_to_view():
    """render() with axis='100' on an orthorhombic cell: a user vector aligned
    with the a-axis must project as a dot (<circle>) in the SVG because the
    arrow is now pointing directly along the viewing axis (+z)."""
    mol = load(STRUCTURES / "caffeine_cell.xyz", cell=True)
    assert mol.cell_data is not None

    # Unit vector along the a-axis (first lattice row)
    a_hat = mol.cell_data.lattice[0] / np.linalg.norm(mol.cell_data.lattice[0])
    user_color = "#7f1234"
    va = VectorArrow(vector=a_hat.copy(), origin=_centroid(mol.graph), color=user_color)

    # View along [100]: the user vector is now parallel to the viewing axis →
    # projected length ≈ 0 → _draw_arrow_svg renders it as a filled circle, not a polygon.
    svg = str(render(mol, vector=[va], axes=False, ghosts=False, axis="100"))

    assert f'fill="{user_color}"' in svg, "user vector must appear in the rotated SVG"
    assert re.search(rf'<circle[^>]*fill="{re.escape(user_color)}"', svg), (
        "user vector aligned with view axis should render as a dot (circle), not a line+polygon"
    )
    assert not re.search(rf'<polygon[^>]*fill="{re.escape(user_color)}"', svg), (
        "user vector aligned with view axis must NOT render as a polygon arrowhead"
    )

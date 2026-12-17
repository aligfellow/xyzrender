"""Tests for convex hull, face detection, and pore detection."""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import replace
from unittest.mock import patch

import networkx as nx
import numpy as np
import pytest
from xyzgraph import DATA

import xyzrender as xr
import xyzrender.pore as pore_mod
from tests.conftest import STRUCTURES, make_graph
from xyzrender import renderer
from xyzrender.colors import Color, get_color
from xyzrender.face import find_2d_faces
from xyzrender.hull import (
    _convex_hull_2d,
    _ring_colors,
    apply_hull_to_config,
    get_ring_facets,
    get_silhouette_polygon,
    hull_facets_svg,
    normalize_hull_subsets,
    pore_size_colors,
    resolve_hull_flag_and_indices,
    resolve_hull_metals,
    ring_fingerprint,
)
from xyzrender.pore import _cycles_to_pore_data, _tile_pbc, find_pores
from xyzrender.renderer import _HULL_EDGE_DARKEN, render_svg
from xyzrender.scene import _apply_hull_pore_workflow, _tile_pore_centroids_radii, _tile_supercell_indices
from xyzrender.types import CellData, Molecule, RenderConfig, SceneState

_TET_POS = ((1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0))


def _tetrahedron(omit_edge: tuple[int, int] | None = None) -> nx.Graph:
    edges = [(i, j) for i in range(4) for j in range(i + 1, 4) if (i, j) != omit_edge]
    return make_graph([("C", p) for p in _TET_POS], edges)


def _two_tetrahedra() -> nx.Graph:
    t2 = tuple((x + 4.0, y + 4.0, z + 4.0) for x, y, z in _TET_POS)
    edges = [(i, j) for off in (0, 4) for i in range(off, off + 4) for j in range(i + 1, off + 4)]
    return make_graph([("C", p) for p in (*_TET_POS, *t2)], edges)


def _c6_chain() -> nx.Graph:
    return make_graph([("C", (float(i), 0.0, 0.0)) for i in range(6)], [(i, i + 1) for i in range(5)])


def _octahedron(dist: float = 2.4) -> nx.Graph:
    ligands = [(-dist, 0, 0), (dist, 0, 0), (0, dist, 0), (0, -dist, 0), (0, 0, dist), (0, 0, -dist)]
    return make_graph([("Co", (0, 0, 0)), *(("Cl", p) for p in ligands)], [(0, i) for i in range(1, 7)])


def _triangle() -> nx.Graph:
    return make_graph([("C", (0, 0, 0)), ("C", (1, 0, 0)), ("C", (0.5, 0.866, 0))], [(0, 1), (1, 2), (0, 2)])


def _load(name: str) -> Molecule:
    path = STRUCTURES / name
    if not path.exists():
        pytest.skip(f"{name} not in examples/structures/")
    return xr.load(str(path))


@pytest.fixture(scope="module")
def buckyball() -> Molecule:
    return _load("buckyball.xyz")


@pytest.fixture(scope="module")
def cocl6() -> Molecule:
    return _load("CoCl6.xyz")


def test_get_silhouette_polygon_basics():
    """Silhouette polygon returns 1 boundary polygon for >=3 points and [] for <3."""
    assert get_silhouette_polygon(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])) == []
    pts = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 1.0], [2.0, 2.0, 2.0], [0.0, 2.0, 3.0], [1.0, 1.0, 9.0]])
    facets = get_silhouette_polygon(pts)
    assert len(facets) == 1
    assert facets[0][0].shape == (4, 3)
    mask = np.array([True, True, True, False, False])
    masked = get_silhouette_polygon(pts, include_mask=mask)
    assert len(masked) == 1
    assert masked[0][0].shape == (3, 3)


def test_hull_facets_svg_produces_polygons():
    """hull_facets_svg returns one polygon per facet with correct attributes."""
    face = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]], dtype=float)
    svg = hull_facets_svg([(face, 0.0)], "#4682b4", 0.2, scale=100.0, cx=0.5, cy=0.5, canvas_w=800, canvas_h=600)
    assert len(svg) == 1
    assert "<polygon" in svg[0]
    assert "fill-opacity" in svg[0]
    assert "#4682b4" in svg[0]
    assert 'stroke="none"' in svg[0]


@pytest.mark.parametrize("indices", [None, [0, 1, 2, 3]], ids=["whole", "single-subset"])
def test_render_svg_with_convex_hull(indices):
    """Rendering with show_convex_hull=True produces SVG containing hull polygons."""
    cfg = RenderConfig(
        show_convex_hull=True,
        hull_atom_indices=indices,
        hull_colors=["steelblue"],
        hull_opacity=0.2,
    )
    svg = render_svg(_tetrahedron(), cfg)
    assert "<polygon" in svg
    assert svg.count("fill-opacity") >= 1


def test_render_svg_with_multiple_subsets():
    """Multiple subsets as list of index lists draw multiple hulls, depth-sorted."""
    cfg = RenderConfig(
        show_convex_hull=True,
        hull_atom_indices=[[0, 1, 2, 3], [4, 5, 6, 7]],
        hull_colors=["#4682b4"],
        hull_opacity=0.3,
    )
    svg = render_svg(_two_tetrahedra(), cfg)
    assert "<polygon" in svg
    # Two subsets -> 2 silhouette polygons
    assert svg.count("<polygon") == 2
    assert svg.count("fill-opacity") == 2


def test_render_svg_with_per_subset_colors():
    """Per-subset hull_colors apply correct hue per hull."""
    cfg = RenderConfig(
        show_convex_hull=True,
        hull_atom_indices=[[0, 1, 2, 3], [4, 5, 6, 7]],
        hull_colors=["red", "blue"],
        hull_opacity=0.3,
    )
    svg = render_svg(_two_tetrahedra(), cfg)
    assert "<polygon" in svg
    assert "fill-opacity" in svg
    assert "0.30" in svg
    # Per-subset colors (resolved to hex): red -> #ff0000, blue -> #0000ff
    assert "#ff0000" in svg
    assert "#0000ff" in svg


def test_render_svg_with_empty_subset_list():
    """Empty list of subsets draws no hull (no crash)."""
    g = make_graph([("C", (float(i), 0.0, 0.0)) for i in range(4)], [(0, 1), (1, 2), (2, 3), (0, 3)])
    cfg = RenderConfig(
        show_convex_hull=True,
        hull_atom_indices=[],
        hull_colors=["steelblue"],
        hull_opacity=0.2,
    )
    assert "<polygon" not in render_svg(g, cfg)


@pytest.mark.parametrize(
    ("omit_edge", "expect_lines"),
    [(None, False), ((0, 1), True)],
    ids=["all-bonded", "non-bond"],
)
def test_render_svg_hull_edges(omit_edge, expect_lines):
    """Non-bond hull edges are drawn as darkened lines; bonded edges are not duplicated."""
    cfg = RenderConfig(
        show_convex_hull=True,
        show_hull_edges=True,
        hull_atom_indices=[0, 1, 2, 3],
        hull_colors=["steelblue"],
        hull_opacity=0.2,
    )
    svg = render_svg(_tetrahedron(omit_edge=omit_edge), cfg)
    edge_hex = Color.from_hex("#4682b4").darken(strength=_HULL_EDGE_DARKEN).hex
    assert edge_hex != "#4682b4"
    hull_edge_lines = re.findall(rf'<line [^>]*stroke="{edge_hex}"', svg)
    assert bool(hull_edge_lines) is expect_lines


def test_normalize_hull_subsets():
    """normalize_hull_subsets converts flat lists and nested lists correctly."""
    assert normalize_hull_subsets([]) == []
    assert normalize_hull_subsets([0, 1, 2]) == [[0, 1, 2]]
    assert normalize_hull_subsets([[0, 1], [2, 3]]) == [[0, 1], [2, 3]]


# ---------------------------------------------------------------------------
# Algorithm-level tests for numpy convex hull internals
# ---------------------------------------------------------------------------


def test_convex_hull_2d_square():
    """4 corners of a square yield 4 boundary vertices."""
    pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    verts = _convex_hull_2d(pts)
    assert len(verts) == 4
    assert set(verts) == {0, 1, 2, 3}


def test_convex_hull_2d_with_interior():
    """Interior point is excluded from the hull."""
    pts = np.array([[0, 0], [2, 0], [2, 2], [0, 2], [1, 1]], dtype=float)
    verts = _convex_hull_2d(pts)
    assert len(verts) == 4
    assert 4 not in verts


# ---------------------------------------------------------------------------
# Pore / face detection tests
# ---------------------------------------------------------------------------


def _hex_lattice_graph(rows: int = 2, cols: int = 3) -> nx.Graph:
    """Build a small planar hexagonal lattice graph (like graphene)."""
    g = nx.Graph()
    node_id = 0
    id_map: dict[tuple[int, int, int], int] = {}
    a = 1.42

    for r in range(rows):
        for c in range(cols):
            for sub in (0, 1):
                x = c * a * 3 + sub * a * 1.5
                y = r * a * np.sqrt(3) + sub * a * np.sqrt(3) / 2
                g.add_node(node_id, symbol="C", position=(x, y, 0.0))
                id_map[(r, c, sub)] = node_id
                node_id += 1

    for r in range(rows):
        for c in range(cols):
            g.add_edge(id_map[(r, c, 0)], id_map[(r, c, 1)])
    for r in range(rows):
        for c in range(cols - 1):
            g.add_edge(id_map[(r, c, 1)], id_map[(r, c + 1, 0)])
    for r in range(rows - 1):
        for c in range(cols):
            g.add_edge(id_map[(r + 1, c, 0)], id_map[(r, c, 1)])

    return g


def test_find_2d_faces_hexagonal():
    """Hexagonal lattice yields hexagonal faces."""
    faces = find_2d_faces(_hex_lattice_graph(rows=2, cols=3), max_size=30)
    assert len(faces) > 0
    assert 6 in {len(f) for f in faces}


def test_find_2d_faces_triangle():
    """Three nodes forming a triangle yield one face of size 3."""
    faces = find_2d_faces(_triangle(), max_size=30, min_size=3)
    assert len(faces) == 1
    assert len(faces[0]) == 3


def test_find_2d_faces_empty_graph():
    """Empty graph returns no faces."""
    assert find_2d_faces(make_graph([("C", (0.0, 0.0, 0.0))])) == []


def test_pore_size_colors():
    """pore_size_colors assigns same color to same-size rings."""
    colors = pore_size_colors([[0, 1, 2], [3, 4, 5], [6, 7, 8, 9]])
    assert len(colors) == 3
    assert colors[0] == colors[1]  # both size-3
    assert colors[0] != colors[2]  # size-3 != size-4


def test_resolve_hull_faces():
    """hull='faces' on a 2D graph returns face indices."""
    show, indices = resolve_hull_flag_and_indices("faces", _triangle())
    assert show is True
    assert isinstance(indices, list)
    assert len(indices) == 1


def test_resolve_hull_pores_no_graph():
    """hull='pores' with no graph returns (None, None)."""
    assert resolve_hull_flag_and_indices("pores", None) == (None, None)


def test_ring_fingerprint_modes():
    """ring_fingerprint returns different signatures for size/type/env modes."""
    g = make_graph(
        [("C" if i < 5 else "N", (0, 0, 0)) for i in range(6)],
        [(i, (i + 1) % 6) for i in range(6)],
    )
    ring = list(range(6))
    fp_size = ring_fingerprint(ring, g, mode="size")
    fp_type = ring_fingerprint(ring, g, mode="type")
    fp_env = ring_fingerprint(ring, g, mode="env", shared_atoms={0, 1})

    assert fp_size == (6, ())
    assert fp_size != fp_type
    assert len(fp_type[1]) == 6  # 6 atom signatures
    assert fp_env != fp_type


def test_ring_colors_size_vs_type():
    """_ring_colors produces fewer distinct colours in size mode."""
    # Two 6-rings: one all-C, one with N — same size but different type.
    g = make_graph(
        [("C" if i < 11 else "N", (0, 0, 0)) for i in range(12)],
        [(i, (i + 1) % 6) for i in range(6)] + [(6 + i, 6 + (i + 1) % 6) for i in range(6)],
    )
    subsets = [list(range(6)), list(range(6, 12))]
    colors_type = _ring_colors(subsets, g, mode="type")
    colors_size = _ring_colors(subsets, g, mode="size")

    assert colors_type[0] != colors_type[1]
    assert colors_size[0] == colors_size[1]


def test_ring_facets_single_polygon():
    """get_ring_facets returns one polygon per ring, not triangle fan."""
    pos = np.array(
        [[0, 0, 0], [1, 0, 0], [1.5, 0.87, 0], [1, 1.73, 0], [0, 1.73, 0], [-0.5, 0.87, 0]],
        dtype=float,
    )
    facets = get_ring_facets(pos, [0, 1, 2, 3, 4, 5])
    assert len(facets) == 1  # single polygon
    assert facets[0][0].shape == (6, 3)  # 6 vertices, not 3 (triangle)


def test_tile_supercell_indices():
    """_tile_supercell_indices replicates subsets correctly."""
    tiled = _tile_supercell_indices([[0, 1], [2, 3]], (2, 1, 1), n_base=10)
    assert tiled == [[0, 1], [2, 3], [10, 11], [12, 13]]


@pytest.mark.parametrize(
    ("centroids", "radii", "supercell", "expected_c", "expected_r"),
    [
        (
            [(1.0, 2.0, 3.0), (2.0, 3.0, 4.0)],
            [1.5, 2.0],
            (2, 2, 1),
            [
                (1.0, 2.0, 3.0),
                (2.0, 3.0, 4.0),
                (1.0, 7.0, 3.0),
                (2.0, 8.0, 4.0),
                (6.0, 2.0, 3.0),
                (7.0, 3.0, 4.0),
                (6.0, 7.0, 3.0),
                (7.0, 8.0, 4.0),
            ],
            [1.5, 2.0] * 4,
        ),
        (
            [(1.0, 2.0, 3.0)],
            None,
            (2, 1, 1),
            [(1.0, 2.0, 3.0), (6.0, 2.0, 3.0)],
            None,
        ),
    ],
    ids=["with-radii", "no-radii"],
)
def test_tile_pore_centroids_radii(centroids, radii, supercell, expected_c, expected_r):
    """_tile_pore_centroids_radii tiles centroids and optional radii across supercell replicas."""
    tiled_c, tiled_r = _tile_pore_centroids_radii(centroids, radii, supercell, np.eye(3) * 5.0)
    assert tiled_c == expected_c
    assert tiled_r == expected_r


def test_hull_list_input_no_crash():
    """hull=[[0,1,2,3,4]] (list input) should not crash with unhashable type."""
    cfg = RenderConfig()
    # This previously crashed with TypeError: unhashable type: 'list'
    apply_hull_to_config(cfg, [[0, 1, 2, 3, 4]], None, None, None, None, _c6_chain())
    assert cfg.show_convex_hull is True
    assert cfg.hull_atom_indices is not None


def test_render_hull_pore_with_pore_color_kwarg_propagates_to_cfg(buckyball):
    """Public-API regression for PR #126: `render(mol, hull='pore', pore_color='X')`
    (no `pore=True`) must reach `cfg.pore_sphere_color` and enable `cfg.pore_spheres`."""
    captured: dict = {}

    def _spy(scene, **_kwargs):
        captured["color"] = scene.config.pore_sphere_color
        captured["opacity"] = scene.config.pore_sphere_opacity
        captured["pore_spheres"] = scene.config.pore_spheres
        captured["pore_node_ids"] = scene.state.pore_node_ids
        return "<svg/>"

    with patch("xyzrender.renderer._paint_svg", side_effect=_spy):
        xr.render(buckyball, hull="pore", pore_color="#ff00ff", pore_opacity=0.42)

    assert captured.get("pore_node_ids"), "hull='pore' didn't populate cfg.pore_node_ids"
    assert captured["pore_spheres"] is True
    assert captured["color"] == "#ff00ff"
    assert captured["opacity"] == pytest.approx(0.42)


def test_apply_hull_pore_workflow_subset_list_not_string_mode():
    """CLI --hull 1-6 passes list[list[int]]; workflow must not treat it like 'faces'."""
    cfg = RenderConfig()
    _apply_hull_pore_workflow(
        cfg,
        _c6_chain(),
        hull=[[0, 1, 2, 3, 4, 5]],
        hull_color=None,
        hull_opacity=None,
        hull_edge=None,
        hull_edge_width_ratio=None,
        hull_color_type="type",
        pore=False,
        pore_color=None,
        pore_opacity=None,
        supercell=(1, 1, 1),
        ring_max_size=100,
        ring_min_size=3,
        face_planarity=0.2,
        cell_data=None,
    )
    assert cfg.show_convex_hull is True


# ---------------------------------------------------------------------------
# Integration tests (real structures)
# ---------------------------------------------------------------------------


def test_buckyball_32_faces(buckyball):
    """C60: exactly 12 pentagons + 20 hexagons."""
    sizes = Counter(len(f) for f in find_2d_faces(buckyball.graph))
    assert sizes[5] == 12
    assert sizes[6] == 20


def test_buckyball_cage_pore(buckyball):
    """C60 small cycles merge into 1 cage pore."""
    pores = find_pores(buckyball.graph)
    assert len(pores) == 1
    assert pores[0][1] > 1.5  # radius
    assert len(pores[0][2]) > 10  # wall vertices


def test_mof5_periodic_pore():
    """MOF-5 with lattice: 1 pore near cell centre."""
    mol = _load("MOF-5.xyz")
    assert mol.cell_data is not None
    lat = np.array(mol.cell_data.lattice)
    pores = find_pores(mol.graph, lattice=lat)
    assert len(pores) == 1
    frac = np.linalg.inv(lat) @ np.array(pores[0][0])
    assert all(0.3 < f < 0.7 for f in frac)


def test_render_faces_svg(buckyball):
    """render(hull='faces') produces 32 hull polygons for C60."""
    svg = str(xr.render(buckyball, hull="faces"))
    assert len(re.findall(r"<polygon[^>]*fill-opacity", svg)) == 32


def test_render_pore_svg(buckyball):
    """render(pore=True) produces 1 pore circle for C60."""
    svg = str(xr.render(buckyball, pore=True))
    assert len(re.findall(r"circle[^>]*pore", svg)) == 1


def test_render_supercell_hull_faces_keeps_per_type_coloring():
    """render(--hull faces --supercell) must keep per-type ring coloring."""
    g = make_graph(
        [("C", (np.cos(i * np.pi / 3), np.sin(i * np.pi / 3), 0.0)) for i in range(6)],
        [(i, (i + 1) % 6) for i in range(6)],
    )
    mol = Molecule(graph=g, cell_data=CellData(lattice=np.eye(3) * 10.0))

    captured: dict = {}

    def _spy(cfg, graph, **kwargs):
        captured["color_graph"] = kwargs.get("color_graph")
        raise SystemExit("captured")  # short-circuit before render_svg

    with patch("xyzrender.scene._apply_hull_pore_workflow", side_effect=_spy), pytest.raises(SystemExit):
        xr.render(mol, hull="faces", supercell=(2, 1, 1), hull_color_type="type")

    assert captured.get("color_graph") is not None


# ---------------------------------------------------------------------------
# Metal coordination polyhedra (hull="metals")
# ---------------------------------------------------------------------------


def test_resolve_hull_metals_octahedron():
    """CoCl6: one shell of the six chlorides around Co."""
    assert "Co" in DATA.metals
    assert resolve_hull_metals(_octahedron(2.4)) == [[1, 2, 3, 4, 5, 6]]


def test_resolve_hull_metals_skips_low_cn_and_excludes_mm():
    """Skip metals with too few ligands and exclude metal neighbours from shells."""
    # Fe (0) with 2 C ligands (1, 2) -> skip; Zn (3) with 4 N ligands (4-7) + Fe-Zn bond
    g = make_graph(
        [
            ("Fe", (0.0, 0.0, 0.0)),
            ("C", (1.8, 0.0, 0.0)),
            ("C", (-1.8, 0.0, 0.0)),
            ("Zn", (5.0, 0.0, 0.0)),
            ("N", (6.5, 0.0, 0.0)),
            ("N", (5.0, 1.5, 0.0)),
            ("N", (5.0, -0.8, 1.3)),
            ("N", (5.0, -0.8, -1.3)),
        ],
        [(0, 1), (0, 2), (0, 3), (3, 4), (3, 5), (3, 6), (3, 7)],
    )
    subsets = resolve_hull_metals(g)
    assert subsets == [[4, 5, 6, 7]]


def test_resolve_hull_metals_no_metals_warns(caplog):
    g = make_graph([("C", (0.0, 0.0, 0.0)), ("C", (1.5, 0.0, 0.0))], [(0, 1)])
    with caplog.at_level(logging.WARNING, logger="xyzrender.hull"):
        assert resolve_hull_metals(g) == []
    assert any("no metal atoms" in r.message for r in caplog.records)


def test_apply_hull_metals_sets_indices_and_cpk_color():
    """hull='metals' enables hull, stores ligand indices, CPK-colours by metal."""
    cfg = RenderConfig()
    apply_hull_to_config(cfg, "metals", None, 0.4, None, None, _octahedron(2.0))
    assert cfg.show_convex_hull is True
    assert cfg.hull_ordered is False
    assert cfg.hull_atom_indices == [[1, 2, 3, 4, 5, 6]]
    assert cfg.hull_opacity == 0.4
    assert cfg.hull_colors == [get_color(DATA.s2n["Co"]).hex]


def test_render_hull_metals_cocl6(cocl6):
    """End-to-end: CoCl6 with hull='metals' draws a filled hull polygon."""
    svg = str(xr.render(cocl6, hull="metals", hull_opacity=0.5, orient=False))
    assert "<polygon" in svg
    assert "fill-opacity" in svg


def test_hide_metals_keeps_metals_hull(cocl6):
    """hide_metals drops metals after hull='metals' detection; polyhedra remain."""
    assert any(d.get("symbol") in DATA.metals for _, d in cocl6.graph.nodes(data=True))

    captured: dict = {}

    def _spy(scene, **_kwargs):
        captured["symbols"] = [data.get("symbol") for _, data in scene.graph.nodes(data=True)]
        captured["hull"] = scene.config.hull_atom_indices
        captured["show"] = scene.config.show_convex_hull
        captured["annotations"] = [(annotation.index, annotation.text) for annotation in scene.config.annotations]
        captured["vector"] = scene.config.vectors[0]
        return "<svg/>"

    with patch("xyzrender.renderer._paint_svg", side_effect=_spy):
        xr.render(
            cocl6,
            hull="metals",
            hide_metals=True,
            labels=[["1", "removed"], ["2", "ligand"]],
            vector=[{"origin": 2, "vector": [0, 0.4, 0]}],
            orient=False,
        )

    assert captured["show"] is True
    assert captured["hull"] == [[0, 1, 2, 3, 4, 5]]
    assert "Co" not in captured["symbols"]
    assert captured["symbols"].count("Cl") == 6
    assert captured["annotations"] == [(0, "ligand")]
    assert captured["vector"].host_atom == 0
    np.testing.assert_array_equal(captured["vector"].origin, [-2.4, 0.0, 0.0])


def test_pore_fractional_coords_non_orthorhombic():
    """_cycles_to_pore_data converts Cartesian ring centroids with cart @ inv(lattice)."""
    # Strongly skewed monoclinic row-vector lattice: cart = frac @ lattice.
    lattice = np.array([[10.0, 0.0, 0.0], [15.0, 5.0, 0.0], [0.0, 0.0, 10.0]])
    # Fractional centroid (0.5, 0.5, 0.5) -> Cartesian (12.5, 2.5, 5.0).
    center = np.array([0.5, 0.5, 0.5]) @ lattice
    pts = [
        center + np.array([2.0, 0.0, 0.0]),
        center + np.array([0.0, 2.0, 0.0]),
        center + np.array([-2.0, 0.0, 0.0]),
        center + np.array([0.0, -2.0, 0.0]),
    ]
    pores = _cycles_to_pore_data(
        cycles={frozenset([0, 1, 2, 3])},
        cpos_fn=lambda i: pts[i],
        tiled_pos=None,
        lattice=lattice,
        min_size=3,
        max_size=10,
        min_radius=0.5,
    )
    assert len(pores) == 1


def test_hull_faces_empty_filter_does_not_fallback_to_defaults(caffeine):
    """Filtering out all faces via ring_min_size must not silently re-detect with defaults."""
    with patch.object(renderer, "_paint_svg", wraps=renderer._paint_svg) as painter:
        xr.render(caffeine, hull="faces", ring_min_size=10, ring_max_size=20, orient=False)
    cfg = painter.call_args.args[0].config
    assert cfg.show_convex_hull is False
    assert cfg.hull_atom_indices == []


def test_pore_periodic_boundary_retains_tiled_images():
    """Periodic pores keep distinct tiled image coordinates instead of collapsing to unit-cell refs."""
    lat = np.eye(3) * 10.0
    # 1-cluster cubic net: 4 distinct periodic images of source node 0
    tiled_pos = [
        np.array([5.0, 5.0, 5.0]),
        np.array([15.0, 5.0, 5.0]),
        np.array([15.0, 15.0, 5.0]),
        np.array([5.0, 15.0, 5.0]),
    ]
    pores = _cycles_to_pore_data(
        cycles={frozenset([0, 1, 2, 3])},
        cpos_fn=lambda _: np.array([5.0, 5.0, 5.0]),
        tiled_pos=tiled_pos,
        lattice=lat,
        min_size=3,
        max_size=10,
        min_radius=1.0,
    )
    assert len(pores) == 1
    np.testing.assert_allclose(pores[0][0], (10.0, 10.0, 5.0), atol=1e-6)
    assert len(pores[0][2]) == 4

    # 4-cluster boundary-crossing pore: true centroid at x=10, not wrapped x=5
    tiled_pos2 = [
        np.array([8.0, 3.0, 5.0]),
        np.array([12.0, 3.0, 5.0]),
        np.array([12.0, 7.0, 5.0]),
        np.array([8.0, 7.0, 5.0]),
    ]
    wrapped_cpos = [
        np.array([8.0, 3.0, 5.0]),
        np.array([2.0, 3.0, 5.0]),
        np.array([2.0, 7.0, 5.0]),
        np.array([8.0, 7.0, 5.0]),
    ]
    pores2 = _cycles_to_pore_data(
        cycles={frozenset([0, 1, 2, 3])},
        cpos_fn=lambda i: wrapped_cpos[i],
        tiled_pos=tiled_pos2,
        lattice=lat,
        min_size=3,
        max_size=10,
        min_radius=1.0,
    )
    assert len(pores2) == 1
    np.testing.assert_allclose(pores2[0][0], (10.0, 5.0, 5.0), atol=1e-6)


def test_find_2d_faces_rotation_invariant_and_prunes_dangling():
    """Planar rings are detected in any 3D plane (XZ/YZ/tilted) without folding in degree-1 leaves."""
    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    ring_xy = np.column_stack([1.4 * np.cos(angles), 1.4 * np.sin(angles), np.zeros(6)])
    # Add an inward-pointing dangling substituent at node 0 -> node 6
    pts_xy = np.vstack([ring_xy, [[0.5, 0.0, 0.0]]])

    rotations = [
        np.eye(3),  # XY
        np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float),  # XZ
        np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float),  # YZ
        np.linalg.qr(np.random.default_rng(7).normal(size=(3, 3)))[0],  # arbitrary tilted plane
    ]
    edges = [(i, (i + 1) % 6, 1.5) for i in range(6)] + [(0, 6, 1.0)]
    for rot in rotations:
        pts = pts_xy @ rot.T
        g = make_graph([("C", pts[i]) for i in range(7)], edges)
        faces = find_2d_faces(g)
        assert len(faces) == 1
        assert set(faces[0]) == {0, 1, 2, 3, 4, 5}


def test_find_2d_faces_preserves_unwrapped_pbc_ghost_geometry():
    """PBC boundary faces evaluate planarity and return unwrapped ghost node IDs."""
    g = nx.Graph()
    # Planar 4-ring crossing x=10 in a 10x10x10 cell, plus an out-of-plane 3D anchor.
    real_pts = {
        0: (9.0, 4.0, 5.0),
        1: (9.0, 6.0, 5.0),
        2: (1.0, 6.0, 5.0),  # wrapped unit-cell copy of ghost 12
        3: (1.0, 4.0, 5.0),  # wrapped unit-cell copy of ghost 13
        4: (5.0, 5.0, 8.0),  # 3D out-of-plane atom
        5: (5.0, 8.0, 8.0),
        6: (8.0, 5.0, 8.0),
    }
    for n, p in real_pts.items():
        g.add_node(n, symbol="C", position=p, image=False)
    g.add_node(12, symbol="C", position=(11.0, 6.0, 5.0), image=True, source=2)
    g.add_node(13, symbol="C", position=(11.0, 4.0, 5.0), image=True, source=3)
    for u, v in [(0, 1), (1, 12), (12, 13), (13, 0), (4, 5), (5, 6), (6, 4)]:
        g.add_edge(u, v, bond_order=1.0)

    faces = find_2d_faces(g, cell_data=CellData(lattice=np.eye(3) * 10.0), face_planarity=0.05)
    face_sets = [set(f) for f in faces]
    assert {0, 1, 12, 13} in face_sets
    assert {0, 1, 2, 3} not in face_sets


def test_render_hull_pores_preserves_unwrapped_periodic_vertices(monkeypatch):
    """hull='pores' keeps unwrapped 3D pore vertices so periodic boundary pores render a hull polygon."""
    g = make_graph([("C", (0.0, 0.0, 0.0)), ("C", (0.0, 5.0, 0.0))], [(0, 1)])
    mol = Molecule(graph=g, cell_data=CellData(lattice=np.eye(3) * 10.0))

    unwrapped_verts = [(0.0, 0.0, 0.0), (0.0, 5.0, 0.0), (10.0, 5.0, 0.0), (10.0, 0.0, 0.0)]
    monkeypatch.setattr(
        pore_mod,
        "find_pores",
        lambda *_args, **_kwargs: [((5.0, 2.5, 0.0), 2.5, unwrapped_verts)],
    )

    svg = str(xr.render(mol, hull="pores", orient=False, ghosts=False))
    # Wrapping back to unit-cell atom IDs would collapse 4 vertices to 2 and lose the polygon.
    assert len(re.findall(r"<polygon[^>]*fill-opacity", svg)) == 1


def test_tile_pbc_canonical_edge_order():
    """_tile_pbc inserts edges in canonical (i < j) order so shortest-path cycles are deterministic."""
    pts = np.array([[1.0, 1.0, 1.0], [5.0, 1.0, 1.0], [1.0, 5.0, 1.0], [5.0, 5.0, 1.0]])
    g = nx.Graph([(0, 1), (1, 3), (3, 2), (2, 0)])

    tg, _ = _tile_pbc(g, lambda n: pts[n], np.eye(3) * 8.0)
    edges = [(min(u, v), max(u, v)) for u, v in tg.edges()]
    assert edges == sorted(edges)
    for node in tg.nodes():
        nbs = list(tg.neighbors(node))
        assert nbs == sorted(nbs)


def test_pore_sphere_respects_surface_style_and_outline(caffeine):
    """Pore spheres respect surface_style (flat/banded/schematic) and optional surface_outline_width."""
    base_cfg = RenderConfig(auto_orient=False, pore_spheres=True)
    pore_state = SceneState(
        pore_node_ids=[[0, 1, 2, 3]],
        pore_centroids=[(0.0, 0.0, 0.0)],
        pore_radii=[1.5],
    )
    svg_flat = render_svg(caffeine.graph, replace(base_cfg, surface_style="flat"), state=pore_state)
    assert "pore_" not in svg_flat

    svg_default = render_svg(caffeine.graph, replace(base_cfg, surface_style="banded"), state=pore_state)
    assert "pore_" in svg_default
    assert "<radialGradient" in svg_default
    assert svg_default.count("<stop offset=") == 3

    svg_band = render_svg(
        caffeine.graph,
        replace(
            base_cfg,
            surface_style="banded",
            surface_bands=5,
            surface_outline_width=2.0,
            surface_outline_color="#334455",
        ),
        state=pore_state,
    )
    assert "pore_" in svg_band
    assert "<radialGradient" in svg_band
    assert svg_band.count("<stop offset=") >= 10
    assert 'stroke="#334455"' in svg_band

    svg_cartoon = render_svg(caffeine.graph, replace(base_cfg, gradient="bands", gradient_bands=4), state=pore_state)
    assert svg_cartoon.count("<stop offset=") >= 8

    for style in ("schematic", "banded"):
        svg_named = render_svg(
            caffeine.graph,
            replace(base_cfg, pore_sphere_color="gold", surface_style=style),
            state=pore_state,
        )
        assert 'pore_ffd700"' in svg_named

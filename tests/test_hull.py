"""Tests for convex hull, face detection, and pore detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from xyzrender.hull import (
    _convex_hull_2d,
    _convex_hull_3d,
    get_convex_hull_facets,
    hull_facets_svg,
    normalize_hull_subsets,
)
from xyzrender.renderer import render_svg
from xyzrender.types import RenderConfig


def test_get_convex_hull_facets_tetrahedron():
    """Four points in a tetrahedron yield 4 triangular facets."""
    # Regular tetrahedron
    t = 1.0
    pos = np.array(
        [
            [t, t, t],
            [t, -t, -t],
            [-t, t, -t],
            [-t, -t, t],
        ],
        dtype=float,
    )
    facets = get_convex_hull_facets(pos)
    assert len(facets) == 4
    for face_vertices_3d, centroid_z in facets:
        assert face_vertices_3d.shape == (3, 3)
        assert isinstance(centroid_z, float)


def test_get_convex_hull_facets_fewer_than_three_points():
    """Fewer than 3 points return empty list; exactly 3 returns one triangle."""
    assert get_convex_hull_facets(np.array([[0, 0, 0], [1, 0, 0]])) == []
    facets = get_convex_hull_facets(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]))
    assert len(facets) == 1
    assert facets[0][0].shape == (3, 3)


def test_get_convex_hull_facets_with_include_mask():
    """include_mask restricts which points are used for the hull."""
    # 5 points: 4 in tetrahedron + 1 inside; mask excludes one so we get 4 points -> tetrahedron
    pos = np.array(
        [
            [1, 1, 1],
            [1, -1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [0, 0, 0],
        ],
        dtype=float,
    )
    # Use only first 4 points
    mask = np.array([True, True, True, True, False])
    facets = get_convex_hull_facets(pos, include_mask=mask)
    assert len(facets) == 4
    # All 5 points -> hull has more simplices (e.g. 4 for this configuration)
    facets_all = get_convex_hull_facets(pos)
    assert len(facets_all) >= 4
    # Mask with only 3 points -> single triangle facet
    mask3 = np.array([True, True, True, False, False])
    facets3 = get_convex_hull_facets(pos, include_mask=mask3)
    assert len(facets3) == 1


def test_hull_facets_svg_produces_polygons():
    """hull_facets_svg returns one polygon per facet with correct attributes."""
    # One triangle
    face = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]], dtype=float)
    facets = [(face, 0.0)]
    svg = hull_facets_svg(facets, "#4682b4", 0.2, scale=100.0, cx=0.5, cy=0.5, canvas_w=800, canvas_h=600)
    assert len(svg) == 1
    assert "<polygon" in svg[0]
    assert "fill-opacity" in svg[0]
    assert "#4682b4" in svg[0]
    assert 'stroke="none"' in svg[0]


def test_render_svg_with_convex_hull():
    """Rendering with show_convex_hull=True produces SVG containing hull polygons."""
    import networkx as nx

    # Minimal graph: 4 atoms in a tetrahedron
    g = nx.Graph()
    pos = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ],
        dtype=float,
    )
    for i in range(4):
        g.add_node(i, symbol="C", position=pos[i].tolist())
    for i in range(4):
        for j in range(i + 1, 4):
            g.add_edge(i, j)

    cfg = RenderConfig(show_convex_hull=True, hull_colors=["steelblue"], hull_opacity=0.2)
    svg = render_svg(g, cfg)
    assert "<polygon" in svg
    assert "fill-opacity" in svg


def test_render_svg_with_single_subset_indices():
    """Single subset as flat list of indices (backward compatible) draws one hull."""
    import networkx as nx

    g = nx.Graph()
    pos = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ],
        dtype=float,
    )
    for i in range(4):
        g.add_node(i, symbol="C", position=pos[i].tolist())
    for i in range(4):
        for j in range(i + 1, 4):
            g.add_edge(i, j)

    cfg = RenderConfig(
        show_convex_hull=True,
        hull_atom_indices=[0, 1, 2, 3],
        hull_colors=["steelblue"],
        hull_opacity=0.2,
    )
    svg = render_svg(g, cfg)
    assert "<polygon" in svg
    assert svg.count("fill-opacity") >= 1  # single silhouette polygon


def test_render_svg_with_multiple_subsets():
    """Multiple subsets as list of index lists draw multiple hulls, depth-sorted."""
    import networkx as nx

    # 8 atoms: two tetrahedra (0,1,2,3) and (4,5,6,7)
    g = nx.Graph()
    t1 = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
    t2 = np.array([[5, 5, 5], [5, 3, 3], [3, 5, 3], [3, 3, 5]], dtype=float)
    pos = np.vstack([t1, t2])
    for i in range(8):
        g.add_node(i, symbol="C", position=pos[i].tolist())
    for i in range(4):
        for j in range(i + 1, 4):
            g.add_edge(i, j)
    for i in range(4, 8):
        for j in range(i + 1, 8):
            g.add_edge(i, j)

    cfg = RenderConfig(
        show_convex_hull=True,
        hull_atom_indices=[[0, 1, 2, 3], [4, 5, 6, 7]],
        hull_colors=["#4682b4"],
        hull_opacity=0.3,
    )
    svg = render_svg(g, cfg)
    assert "<polygon" in svg
    # Two subsets → 2 silhouette polygons
    assert svg.count("<polygon") == 2
    assert svg.count("fill-opacity") == 2


def test_render_svg_with_per_subset_colors():
    """Per-subset hull_colors apply correct hue per hull."""
    import networkx as nx

    g = nx.Graph()
    t1 = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
    t2 = np.array([[5, 5, 5], [5, 3, 3], [3, 5, 3], [3, 3, 5]], dtype=float)
    pos = np.vstack([t1, t2])
    for i in range(8):
        g.add_node(i, symbol="C", position=pos[i].tolist())
    for i in range(4):
        for j in range(i + 1, 4):
            g.add_edge(i, j)
    for i in range(4, 8):
        for j in range(i + 1, 8):
            g.add_edge(i, j)

    cfg = RenderConfig(
        show_convex_hull=True,
        hull_atom_indices=[[0, 1, 2, 3], [4, 5, 6, 7]],
        hull_colors=["red", "blue"],
        hull_opacity=0.3,
    )
    svg = render_svg(g, cfg)
    assert "<polygon" in svg
    assert "fill-opacity" in svg
    # Single opacity applied to all facets
    assert "0.30" in svg
    # Per-subset colors (resolved to hex): red -> #ff0000, blue -> #0000ff
    assert "#ff0000" in svg
    assert "#0000ff" in svg


def test_render_svg_with_empty_subset_list():
    """Empty list of subsets draws no hull (no crash)."""
    import networkx as nx

    g = nx.Graph()
    for i in range(4):
        g.add_node(i, symbol="C", position=[float(i), 0.0, 0.0])
    g.add_edges_from([(0, 1), (1, 2), (2, 3), (0, 3)])

    cfg = RenderConfig(
        show_convex_hull=True,
        hull_atom_indices=[],
        hull_colors=["steelblue"],
        hull_opacity=0.2,
    )
    svg = render_svg(g, cfg)
    assert "<polygon" not in svg


def test_render_svg_hull_edges_not_drawn_when_all_bonds():
    """Tetrahedron with all 6 bonds: no non-bond hull edges, so no hull-edge lines."""
    import networkx as nx

    g = nx.Graph()
    pos = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ],
        dtype=float,
    )
    for i in range(4):
        g.add_node(i, symbol="C", position=pos[i].tolist())
    for i in range(4):
        for j in range(i + 1, 4):
            g.add_edge(i, j)
    cfg = RenderConfig(
        show_convex_hull=True,
        show_hull_edges=True,
        hull_atom_indices=[0, 1, 2, 3],
        hull_colors=["steelblue"],
        hull_opacity=0.2,
    )
    svg = render_svg(g, cfg)
    # All 6 hull edges are bonds → no extra hull-edge <line> elements beyond bonds.
    # Hull edges use a darkened shade of the fill color.
    import re

    from xyzrender.colors import Color
    from xyzrender.renderer import _HULL_EDGE_DARKEN

    edge_hex = Color.from_hex("#4682b4").darken(strength=_HULL_EDGE_DARKEN).hex
    hull_edge_lines = re.findall(rf'<line [^>]*stroke="{edge_hex}"', svg)
    assert len(hull_edge_lines) == 0


def test_render_svg_hull_edges_drawn_for_non_bond():
    """Tetrahedron with one bond missing: one hull edge is drawn as thin line."""
    import networkx as nx

    g = nx.Graph()
    pos = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ],
        dtype=float,
    )
    for i in range(4):
        g.add_node(i, symbol="C", position=pos[i].tolist())
    # Only 5 bonds: omit (0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.add_edge(0, 3)
    g.add_edge(0, 2)
    g.add_edge(1, 3)
    cfg = RenderConfig(
        show_convex_hull=True,
        show_hull_edges=True,
        hull_atom_indices=[0, 1, 2, 3],
        hull_colors=["steelblue"],
        hull_opacity=0.2,
    )
    svg = render_svg(g, cfg)
    # Edge color = darkened fill; at least one non-bond edge drawn
    import re

    from xyzrender.colors import Color
    from xyzrender.renderer import _HULL_EDGE_DARKEN

    edge_hex = Color.from_hex("#4682b4").darken(strength=_HULL_EDGE_DARKEN).hex
    assert edge_hex != "#4682b4"
    hull_edge_lines = re.findall(rf'<line [^>]*stroke="{edge_hex}"', svg)
    assert len(hull_edge_lines) >= 1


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


def test_convex_hull_3d_cube():
    """8 corners of a cube yield 12 triangular facets (6 faces x 2 triangles)."""
    pts = np.array(
        [[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)],
        dtype=float,
    )
    simplices = _convex_hull_3d(pts)
    assert simplices.shape[1] == 3
    assert simplices.shape[0] == 12


def test_convex_hull_3d_coplanar_hexagon():
    """6 coplanar points (benzene-like hexagon) produce facets via fan triangulation."""
    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    pts = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(6)])
    simplices = _convex_hull_3d(pts)
    # Fan triangulation of a hexagon: 4 triangles
    assert simplices.shape[0] == 4
    assert simplices.shape[1] == 3


def test_convex_hull_3d_three_points():
    """3 points yield a single triangular facet."""
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    simplices = _convex_hull_3d(pts)
    assert simplices.shape == (1, 3)


# ---------------------------------------------------------------------------
# Pore / face detection tests
# ---------------------------------------------------------------------------


def _hex_lattice_graph(rows: int = 2, cols: int = 3):
    """Build a small planar hexagonal lattice graph (like graphene)."""
    import networkx as nx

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
    from xyzrender.face import find_2d_faces

    g = _hex_lattice_graph(rows=2, cols=3)
    faces = find_2d_faces(g, max_size=30)
    assert len(faces) > 0
    assert 6 in {len(f) for f in faces}


def test_find_2d_faces_triangle():
    """Three nodes forming a triangle yield one face of size 3."""
    import networkx as nx

    from xyzrender.face import find_2d_faces

    g = nx.Graph()
    g.add_node(0, symbol="C", position=(0.0, 0.0, 0.0))
    g.add_node(1, symbol="C", position=(1.0, 0.0, 0.0))
    g.add_node(2, symbol="C", position=(0.5, 0.866, 0.0))
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(0, 2)

    faces = find_2d_faces(g, max_size=30, min_size=3)
    assert len(faces) == 1
    assert len(faces[0]) == 3


def test_find_2d_faces_empty_graph():
    """Empty graph returns no faces."""
    import networkx as nx

    from xyzrender.face import find_2d_faces

    g = nx.Graph()
    g.add_node(0, symbol="C", position=(0.0, 0.0, 0.0))
    assert find_2d_faces(g) == []


def test_pore_size_colors():
    """pore_size_colors assigns same color to same-size rings."""
    from xyzrender.hull import pore_size_colors

    subsets = [[0, 1, 2], [3, 4, 5], [6, 7, 8, 9]]
    colors = pore_size_colors(subsets)
    assert len(colors) == 3
    assert colors[0] == colors[1]  # both size-3
    assert colors[0] != colors[2]  # size-3 != size-4


def test_resolve_hull_faces():
    """hull='faces' on a 2D graph returns face indices."""
    import networkx as nx

    from xyzrender.hull import resolve_hull_flag_and_indices

    g = nx.Graph()
    g.add_node(0, symbol="C", position=(0.0, 0.0, 0.0))
    g.add_node(1, symbol="C", position=(1.0, 0.0, 0.0))
    g.add_node(2, symbol="C", position=(0.5, 0.866, 0.0))
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(0, 2)

    show, indices = resolve_hull_flag_and_indices("faces", g)
    assert show is True
    assert isinstance(indices, list)
    assert len(indices) == 1


def test_resolve_hull_pores_no_graph():
    """hull='pores' with no graph returns (None, None)."""
    from xyzrender.hull import resolve_hull_flag_and_indices

    show, indices = resolve_hull_flag_and_indices("pores", None)
    assert show is None
    assert indices is None


def test_ring_fingerprint_modes():
    """ring_fingerprint returns different signatures for size/type/env modes."""
    import networkx as nx

    from xyzrender.hull import ring_fingerprint

    g = nx.Graph()
    for i in range(6):
        g.add_node(i, symbol="C" if i < 5 else "N", position=(0, 0, 0))
    for i in range(6):
        g.add_edge(i, (i + 1) % 6)

    ring = list(range(6))
    fp_size = ring_fingerprint(ring, g, mode="size")
    fp_type = ring_fingerprint(ring, g, mode="type")
    fp_env = ring_fingerprint(ring, g, mode="env", shared_atoms={0, 1})

    # size: only size matters
    assert fp_size == (6, ())
    # type: includes atom types
    assert fp_size != fp_type
    assert len(fp_type[1]) == 6  # 6 atom signatures
    # env: shared_atoms flag differs from type
    assert fp_env != fp_type


def test_ring_colors_size_vs_type():
    """_ring_colors produces fewer distinct colours in size mode."""
    import networkx as nx

    from xyzrender.hull import _ring_colors

    g = nx.Graph()
    # Two 6-rings: one all-C, one with N — same size but different type.
    for i in range(12):
        g.add_node(i, symbol="C" if i < 6 else ("C" if i < 11 else "N"), position=(0, 0, 0))
    for i in range(6):
        g.add_edge(i, (i + 1) % 6)
    for i in range(6, 12):
        g.add_edge(i, 6 + (i - 6 + 1) % 6)

    subsets = [list(range(6)), list(range(6, 12))]
    colors_type = _ring_colors(subsets, g, mode="type")
    colors_size = _ring_colors(subsets, g, mode="size")

    # type: different atom compositions → different colours
    assert colors_type[0] != colors_type[1]
    # size: same size → same colour
    assert colors_size[0] == colors_size[1]


def test_silhouette_polygon_single_facet():
    """get_silhouette_polygon returns a single polygon, not triangle fan."""
    from xyzrender.hull import get_silhouette_polygon

    pos = np.array(
        [
            [1, 1, 0],
            [1, -1, 0],
            [-1, -1, 0],
            [-1, 1, 0],
            [0, 0, 1],
        ],
        dtype=float,
    )
    facets = get_silhouette_polygon(pos)
    assert len(facets) == 1  # single polygon, not multiple triangles
    verts, _z = facets[0]
    assert verts.shape[0] >= 4  # convex hull of 5 points projected to xy


def test_ring_facets_single_polygon():
    """get_ring_facets returns one polygon per ring, not triangle fan."""
    from xyzrender.hull import get_ring_facets

    pos = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1.5, 0.87, 0],
            [1, 1.73, 0],
            [0, 1.73, 0],
            [-0.5, 0.87, 0],
        ],
        dtype=float,
    )
    facets = get_ring_facets(pos, [0, 1, 2, 3, 4, 5])
    assert len(facets) == 1  # single polygon
    assert facets[0][0].shape == (6, 3)  # 6 vertices, not 3 (triangle)


def test_tile_supercell_indices():
    """_tile_supercell_indices replicates subsets correctly."""
    from xyzrender.scene import _tile_supercell_indices

    subsets = [[0, 1], [2, 3]]
    tiled = _tile_supercell_indices(subsets, (2, 1, 1), n_base=10)
    # 2x1x1 = 2 replicas x 2 subsets = 4 subsets
    assert len(tiled) == 4
    assert tiled[0] == [0, 1]  # replica (0,0,0)
    assert tiled[1] == [2, 3]
    assert tiled[2] == [10, 11]  # replica (1,0,0), offset = 10
    assert tiled[3] == [12, 13]


def test_tile_pore_centroids_radii():
    """_tile_pore_centroids_radii tiles centroids and radii across supercell replicas."""
    import numpy as np

    from xyzrender.scene import _tile_pore_centroids_radii

    # Lattice vectors (simple cubic)
    lattice = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])

    # Two pores in unit cell
    centroids = [(1.0, 2.0, 3.0), (2.0, 3.0, 4.0)]
    radii = [1.5, 2.0]

    # 2x2x1 supercell
    tiled_c, tiled_r = _tile_pore_centroids_radii(centroids, radii, (2, 2, 1), lattice)

    # Should have 4 replicas x 2 pores = 8 centroids
    assert len(tiled_c) == 8
    assert tiled_r is not None
    assert len(tiled_r) == 8

    # Check first replica (0,0,0) — no shift
    assert tiled_c[0] == centroids[0]
    assert tiled_c[1] == centroids[1]

    # Check second replica (0,1,0) — shifted by lattice[1] = [0,5,0]
    assert tiled_c[2] == (1.0, 7.0, 3.0)  # [1,2,3] + [0,5,0]
    assert tiled_c[3] == (2.0, 8.0, 4.0)  # [2,3,4] + [0,5,0]

    # Check third replica (1,0,0) — shifted by lattice[0] = [5,0,0]
    assert tiled_c[4] == (6.0, 2.0, 3.0)  # [1,2,3] + [5,0,0]
    assert tiled_c[5] == (7.0, 3.0, 4.0)  # [2,3,4] + [5,0,0]

    # Check fourth replica (1,1,0) — shifted by [5,5,0]
    assert tiled_c[6] == (6.0, 7.0, 3.0)  # [1,2,3] + [5,5,0]
    assert tiled_c[7] == (7.0, 8.0, 4.0)  # [2,3,4] + [5,5,0]

    # Radii should be replicated (not shifted)
    assert tiled_r == [1.5, 2.0] * 4


def test_tile_pore_centroids_radii_no_radii():
    """_tile_pore_centroids_radii handles None radii gracefully."""
    import numpy as np

    from xyzrender.scene import _tile_pore_centroids_radii

    lattice = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
    centroids = [(1.0, 2.0, 3.0)]

    # No radii
    tiled_c, tiled_r = _tile_pore_centroids_radii(centroids, None, (2, 1, 1), lattice)

    assert len(tiled_c) == 2
    assert tiled_r is None


def test_hull_list_input_no_crash():
    """hull=[[0,1,2,3,4]] (list input) should not crash with unhashable type."""
    import networkx as nx

    from xyzrender.hull import apply_hull_to_config
    from xyzrender.types import RenderConfig

    g = nx.Graph()
    for i in range(6):
        g.add_node(i, symbol="C", position=(float(i), 0.0, 0.0))
    for i in range(5):
        g.add_edge(i, i + 1)

    cfg = RenderConfig()
    # This previously crashed with TypeError: unhashable type: 'list'
    apply_hull_to_config(cfg, [[0, 1, 2, 3, 4]], None, None, None, None, g)
    assert cfg.show_convex_hull is True
    assert cfg.hull_atom_indices is not None


def test_render_hull_pore_with_pore_color_kwarg_propagates_to_cfg():
    """Public-API regression for PR #126: `render(mol, hull='pore', pore_color='X')`
    (no `pore=True`) must reach `cfg.pore_sphere_color`. Same bug as the helper-direct
    test below, captured at the user-facing layer so the test runs on both `main`
    (passes) and `integration` (fails) without needing a `_apply_hull_pore_workflow`
    import."""
    from unittest.mock import patch

    import xyzrender as xr

    mol = _load("buckyball.xyz")  # known to produce exactly 1 pore (see test_buckyball_cage_pore)

    captured: dict = {}

    def _spy(scene, **_kwargs):
        captured["color"] = scene.config.pore_sphere_color
        captured["opacity"] = scene.config.pore_sphere_opacity
        captured["pore_node_ids"] = scene.config.pore_node_ids
        return "<svg/>"

    with patch("xyzrender.renderer._paint_svg", side_effect=_spy):
        xr.render(mol, hull="pore", pore_color="#ff00ff", pore_opacity=0.42)

    assert captured.get("pore_node_ids"), "hull='pore' didn't populate cfg.pore_node_ids"
    assert captured["color"] == "#ff00ff", (
        "render(hull='pore', pore_color=X) silently dropped the colour — see PR #126 "
        "regression in _apply_hull_pore_workflow (api.py:540)."
    )
    assert captured["opacity"] == pytest.approx(0.42), (
        "render(hull='pore', pore_opacity=Y) silently dropped the opacity — same root cause."
    )


def test_apply_hull_pore_workflow_hull_pore_propagates_pore_color():
    """`render(hull='pore', pore_color=X, pore_opacity=Y)` (no `pore=True`) must reach
    cfg.pore_sphere_color / cfg.pore_sphere_opacity (regression for PR #126).

    `_apply_hull_pore_workflow` computed `has_pores = pore or bool(cfg.pore_node_ids)`
    BEFORE `resolve_hull_pores` mutated `cfg.pore_node_ids`, so the color/opacity
    writes guarded by `if has_pores and …` got skipped for the `hull='pore'`-only path.

    Helper-direct variant — skipped on branches that don't carry the helper
    (e.g. `main` before PR #126). The public-API equivalent above
    (`test_render_hull_pore_with_pore_color_kwarg_propagates_to_cfg`) covers
    the same bug at the user-facing layer and runs on all branches.
    """
    from unittest.mock import patch

    import networkx as nx

    import xyzrender.api as _api_mod

    if not hasattr(_api_mod, "_apply_hull_pore_workflow"):
        pytest.skip("_apply_hull_pore_workflow doesn't exist on this branch (pre-PR #126)")

    _apply_hull_pore_workflow = _api_mod._apply_hull_pore_workflow
    from xyzrender.types import RenderConfig

    g = nx.Graph()
    for i in range(6):
        g.add_node(i, symbol="C", position=(float(i), 0.0, 0.0))
    for i in range(5):
        g.add_edge(i, i + 1)

    cfg = RenderConfig()

    # Stub resolve_hull_pores so we don't need a real porous fixture — what we're
    # testing is that *after* it populates cfg.pore_node_ids, downstream writes
    # (color, opacity) actually fire.
    def _fake_resolve_hull_pores(graph, cfg_in, **_kwargs):
        cfg_in.pore_node_ids = [[0, 1, 2, 3, 4, 5]]
        cfg_in.pore_centroids = [(2.5, 0.0, 0.0)]
        cfg_in.pore_radii = [1.0]
        return [[0, 1, 2, 3, 4, 5]]

    with patch("xyzrender.hull.resolve_hull_pores", side_effect=_fake_resolve_hull_pores):
        _apply_hull_pore_workflow(
            cfg,
            g,
            hull="pore",
            hull_color=None,
            hull_opacity=None,
            hull_edge=None,
            hull_edge_width_ratio=None,
            hull_color_type="type",
            pore=False,
            pore_color="#ff00ff",
            pore_opacity=0.42,
            supercell=(1, 1, 1),
            ring_max_size=100,
            ring_min_size=3,
            face_planarity=0.25,
            cell_data=None,
        )

    assert cfg.pore_sphere_color == "#ff00ff", (
        "hull='pore' + pore_color silently dropped — `has_pores` was evaluated before "
        "resolve_hull_pores mutated cfg.pore_node_ids"
    )
    assert cfg.pore_sphere_opacity == pytest.approx(0.42), (
        "hull='pore' + pore_opacity silently dropped — same root cause as pore_color above"
    )
    # And cfg.pore_spheres should be on so the spheres actually render.
    assert cfg.pore_spheres is True


def test_apply_hull_pore_workflow_subset_list_not_string_mode():
    """CLI --hull 1-6 passes list[list[int]]; workflow must not treat it like 'faces'."""
    import networkx as nx

    from xyzrender.scene import _apply_hull_pore_workflow
    from xyzrender.types import RenderConfig

    g = nx.Graph()
    for i in range(6):
        g.add_node(i, symbol="C", position=(float(i), 0.0, 0.0))
    for i in range(5):
        g.add_edge(i, i + 1)

    cfg = RenderConfig()
    _apply_hull_pore_workflow(
        cfg,
        g,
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

_STRUCTURES = Path(__file__).resolve().parent.parent / "examples" / "structures"


def _load(name: str):
    import xyzrender as xr

    path = _STRUCTURES / name
    if not path.exists():
        pytest.skip(f"{name} not in examples/structures/")
    return xr.load(str(path))


def test_buckyball_32_faces():
    """C60: exactly 12 pentagons + 20 hexagons."""
    from collections import Counter

    from xyzrender.face import find_2d_faces

    faces = find_2d_faces(_load("buckyball.xyz").graph)
    sizes = Counter(len(f) for f in faces)
    assert sizes[5] == 12
    assert sizes[6] == 20


def test_buckyball_cage_pore():
    """C60 small cycles merge into 1 cage pore."""
    from xyzrender.pore import find_pores

    pores = find_pores(_load("buckyball.xyz").graph)
    assert len(pores) == 1
    assert pores[0][1] > 1.5  # radius
    assert len(pores[0][2]) > 10  # wall vertices


def test_mof5_periodic_pore():
    """MOF-5 with lattice: 1 pore near cell centre."""
    from xyzrender.pore import find_pores

    mol = _load("MOF-5.xyz")
    lat = np.array(mol.cell_data.lattice)
    pores = find_pores(mol.graph, lattice=lat)
    assert len(pores) == 1
    frac = np.linalg.inv(lat) @ np.array(pores[0][0])
    assert all(0.3 < f < 0.7 for f in frac)


def test_render_faces_svg():
    """render(hull='faces') produces 32 hull polygons for C60."""
    import re
    import tempfile

    import xyzrender as xr

    with tempfile.NamedTemporaryFile(suffix=".svg") as f:
        xr.render(_load("buckyball.xyz"), hull="faces", output=f.name)
        svg = Path(f.name).read_text()
    assert len(re.findall(r"<polygon[^>]*fill-opacity", svg)) == 32


def test_render_pore_svg():
    """render(pore=True) produces 1 pore circle for C60."""
    import re
    import tempfile

    import xyzrender as xr

    with tempfile.NamedTemporaryFile(suffix=".svg") as f:
        xr.render(_load("buckyball.xyz"), pore=True, output=f.name)
        svg = Path(f.name).read_text()
    assert len(re.findall(r"circle[^>]*pore", svg)) == 1


def test_render_supercell_hull_faces_keeps_per_type_coloring():
    """render(--hull faces --supercell) must keep per-type ring coloring.

    apply_hull_to_config needs the (expanded) graph so _ring_colors → ring_fingerprint
    can distinguish same-size rings of different element compositions. If the
    graph collapses to None (e.g. inside _apply_hull_pore_workflow), the
    fingerprint reduces to (size, ()) and same-size rings of different types
    share a colour. render() must forward an expanded-graph context to the
    workflow so this doesn't happen.
    """
    from unittest.mock import patch

    import networkx as nx

    from xyzrender.api import Molecule, render
    from xyzrender.types import CellData

    g = nx.Graph()
    for i in range(6):
        g.add_node(i, symbol="C", position=(np.cos(i * np.pi / 3), np.sin(i * np.pi / 3), 0.0))
    for i in range(6):
        g.add_edge(i, (i + 1) % 6)

    cell = CellData(lattice=np.eye(3) * 10.0)
    mol = Molecule(graph=g, cell_data=cell)

    captured: dict = {}

    def _spy(cfg, graph, **kwargs):
        captured["color_graph"] = kwargs.get("color_graph")
        raise SystemExit("captured")  # short-circuit before render_svg

    with patch("xyzrender.scene._apply_hull_pore_workflow", side_effect=_spy):
        try:
            render(mol, hull="faces", supercell=(2, 1, 1), hull_color_type="type")
        except SystemExit:
            pass

    assert captured.get("color_graph") is not None, (
        "render() did not forward color_graph to _apply_hull_pore_workflow — "
        "per-type/per-env hull coloring collapses to size-only "
        "(see ring_fingerprint at hull.py:447)"
    )


# ---------------------------------------------------------------------------
# Metal coordination polyhedra (hull="metals")
# ---------------------------------------------------------------------------


def test_resolve_hull_metals_octahedron():
    """CoCl6: one shell of the six chlorides around Co."""
    import networkx as nx
    from xyzgraph import DATA

    from xyzrender.hull import resolve_hull_metals

    g = nx.Graph()
    g.add_node(0, symbol="Co", position=(0.0, 0.0, 0.0))
    coords = [
        (-2.4, 0.0, 0.0),
        (2.4, 0.0, 0.0),
        (0.0, 2.4, 0.0),
        (0.0, -2.4, 0.0),
        (0.0, 0.0, 2.4),
        (0.0, 0.0, -2.4),
    ]
    for i, pos in enumerate(coords, start=1):
        g.add_node(i, symbol="Cl", position=pos)
        g.add_edge(0, i)

    assert "Co" in DATA.metals
    subsets = resolve_hull_metals(g)
    assert subsets == [[1, 2, 3, 4, 5, 6]]


def test_resolve_hull_metals_skips_low_cn_and_excludes_mm():
    """Skip metals with too few ligands and exclude metal neighbours from shells."""
    import networkx as nx

    from xyzrender.hull import resolve_hull_metals

    g = nx.Graph()
    # Fe with only two ligands → skip
    g.add_node(0, symbol="Fe", position=(0.0, 0.0, 0.0))
    g.add_node(1, symbol="C", position=(1.8, 0.0, 0.0))
    g.add_node(2, symbol="C", position=(-1.8, 0.0, 0.0))
    g.add_edge(0, 1)
    g.add_edge(0, 2)
    # Zn tetrahedron, plus an Fe neighbour that must not enter the shell
    g.add_node(3, symbol="Zn", position=(5.0, 0.0, 0.0))
    for i, pos in enumerate(
        [(6.5, 0.0, 0.0), (5.0, 1.5, 0.0), (5.0, -0.8, 1.3), (5.0, -0.8, -1.3)],
        start=4,
    ):
        g.add_node(i, symbol="N", position=pos)
        g.add_edge(3, i)
    g.add_edge(0, 3)  # Fe-Zn

    subsets = resolve_hull_metals(g)
    assert len(subsets) == 1
    assert subsets[0] == [4, 5, 6, 7]
    assert 0 not in subsets[0]


def test_resolve_hull_metals_no_metals_warns(caplog):
    import logging

    import networkx as nx

    from xyzrender.hull import resolve_hull_metals

    g = nx.Graph()
    g.add_node(0, symbol="C", position=(0.0, 0.0, 0.0))
    g.add_node(1, symbol="C", position=(1.5, 0.0, 0.0))
    g.add_edge(0, 1)

    with caplog.at_level(logging.WARNING, logger="xyzrender.hull"):
        assert resolve_hull_metals(g) == []
    assert any("no metal atoms" in r.message for r in caplog.records)


def test_apply_hull_metals_sets_indices_and_cpk_color():
    """hull='metals' enables hull, stores ligand indices, CPK-colours by metal."""
    import networkx as nx
    from xyzgraph import DATA

    from xyzrender.colors import get_color
    from xyzrender.hull import apply_hull_to_config
    from xyzrender.types import RenderConfig

    g = nx.Graph()
    g.add_node(0, symbol="Co", position=(0.0, 0.0, 0.0))
    for i, pos in enumerate(
        [(-2.0, 0, 0), (2.0, 0, 0), (0, 2.0, 0), (0, -2.0, 0), (0, 0, 2.0), (0, 0, -2.0)],
        start=1,
    ):
        g.add_node(i, symbol="Cl", position=pos)
        g.add_edge(0, i)

    cfg = RenderConfig()
    apply_hull_to_config(cfg, "metals", None, 0.4, None, None, g)
    assert cfg.show_convex_hull is True
    assert cfg.hull_ordered is False
    assert cfg.hull_atom_indices == [[1, 2, 3, 4, 5, 6]]
    assert cfg.hull_opacity == 0.4
    assert cfg.hull_colors == [get_color(DATA.s2n["Co"]).hex]


def test_render_hull_metals_cocl6():
    """End-to-end: CoCl6 with hull='metals' draws a filled hull polygon."""
    import xyzrender as xr

    mol = _load("CoCl6.xyz")
    svg = str(xr.render(mol, hull="metals", hull_opacity=0.5, orient=False))
    assert "<polygon" in svg
    assert "fill-opacity" in svg


def test_hide_metals_keeps_metals_hull():
    """hide_metals drops metals after hull='metals' detection; polyhedra remain."""
    from unittest.mock import patch

    from xyzgraph import DATA

    import xyzrender as xr

    mol = _load("CoCl6.xyz")
    assert any(d.get("symbol") in DATA.metals for _, d in mol.graph.nodes(data=True))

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
            mol,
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
    from xyzrender.pore import _cycles_to_pore_data

    # Strongly skewed monoclinic row-vector lattice: cart = frac @ lattice.
    lattice = np.array([[10.0, 0.0, 0.0], [15.0, 5.0, 0.0], [0.0, 0.0, 10.0]])
    # Fractional centroid (0.5, 0.5, 0.5) -> Cartesian (12.5, 2.5, 5.0).
    # Buggy `inv(lattice) @ cart` yields frac[0] = 1.25 (> 1.1) and drops the ring;
    # correct `cart @ inv(lattice)` yields (0.5, 0.5, 0.5) and keeps it.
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


def test_hull_faces_empty_filter_does_not_fallback_to_defaults():
    """Filtering out all faces via ring_min_size must not silently re-detect with defaults."""
    from unittest.mock import patch

    from xyzrender import load, render, renderer

    mol = load(Path(__file__).parent.parent / "examples" / "structures" / "caffeine.xyz")
    with patch.object(renderer, "_paint_svg", wraps=renderer._paint_svg) as painter:
        render(mol, hull="faces", ring_min_size=10, ring_max_size=20, orient=False)
    cfg = painter.call_args.args[0].config
    assert cfg.show_convex_hull is False
    assert cfg.hull_atom_indices == []


def test_convex_hull_3d_coplanar_rotated_cube_invariants():
    """Rotated cube with coplanar edge/face midpoints keeps exact area=24 and volume=8."""
    # 8 corners + 12 edge midpoints + 6 face centers of [-1, 1]^3
    pts = []
    for x in (-1.0, 0.0, 1.0):
        for y in (-1.0, 0.0, 1.0):
            for z in (-1.0, 0.0, 1.0):
                if (x, y, z) != (0.0, 0.0, 0.0):
                    pts.append([x, y, z])
    cube_pts = np.array(pts, dtype=float)

    rng = np.random.default_rng(42)
    for _ in range(100):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        rot_pts = cube_pts @ q.T
        faces = _convex_hull_3d(rot_pts)
        v0 = rot_pts[faces[:, 0]]
        v1 = rot_pts[faces[:, 1]]
        v2 = rot_pts[faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        area = 0.5 * float(np.linalg.norm(cross, axis=1).sum())
        vol = float(np.einsum("ij,ij->i", v0, cross).sum()) / 6.0
        assert abs(area - 24.0) < 1e-6
        assert abs(vol - 8.0) < 1e-6


def test_pore_periodic_boundary_retains_tiled_images():
    """Periodic pores keep distinct tiled image coordinates instead of collapsing to unit-cell refs."""
    from xyzrender.pore import _cycles_to_pore_data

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
    import networkx as nx

    from xyzrender.face import find_2d_faces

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
    for rot in rotations:
        g = nx.Graph()
        pts = pts_xy @ rot.T
        for i in range(7):
            g.add_node(i, symbol="C", position=tuple(pts[i]))
        for i in range(6):
            g.add_edge(i, (i + 1) % 6, bond_order=1.5)
        g.add_edge(0, 6, bond_order=1.0)  # inward dangling substituent
        faces = find_2d_faces(g)
        assert len(faces) == 1
        assert set(faces[0]) == {0, 1, 2, 3, 4, 5}


def test_find_2d_faces_preserves_unwrapped_pbc_ghost_geometry():
    """PBC boundary faces evaluate planarity and return unwrapped ghost node IDs."""
    import networkx as nx

    from xyzrender.face import find_2d_faces
    from xyzrender.types import CellData

    g = nx.Graph()
    # Planar hexagon crossing x=10 in a 10x10x10 cell, plus an out-of-plane 3D anchor
    # so the structure is genuinely 3D.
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
    # Unwrapped periodic images across x=10 of nodes 2 and 3
    g.add_node(12, symbol="C", position=(11.0, 6.0, 5.0), image=True, source=2)
    g.add_node(13, symbol="C", position=(11.0, 4.0, 5.0), image=True, source=3)
    # Planar 4-ring across boundary: 0 - 1 - 12 - 13 - 0
    for u, v in [(0, 1), (1, 12), (12, 13), (13, 0), (4, 5), (5, 6), (6, 4)]:
        g.add_edge(u, v, bond_order=1.0)

    cell = CellData(lattice=np.eye(3) * 10.0)
    faces = find_2d_faces(g, cell_data=cell, face_planarity=0.05)
    face_sets = [set(f) for f in faces]
    # Unwrapped ghost IDs {0, 1, 12, 13} are preserved (not remapped to {0, 1, 2, 3})
    assert {0, 1, 12, 13} in face_sets
    assert {0, 1, 2, 3} not in face_sets


def test_render_hull_pores_preserves_unwrapped_periodic_vertices(monkeypatch):
    """hull='pores' keeps unwrapped 3D pore vertices so periodic boundary pores render a hull polygon."""
    import re

    import networkx as nx

    import xyzrender as xr
    import xyzrender.pore as pore_mod
    from xyzrender.types import CellData

    # Unit cell with only 2 atoms: a boundary-crossing pore has 4 unwrapped vertices
    # (two unit-cell atoms + their periodic images at x+10).
    g = nx.Graph()
    g.add_node(0, symbol="C", position=(0.0, 0.0, 0.0))
    g.add_node(1, symbol="C", position=(0.0, 5.0, 0.0))
    g.add_edge(0, 1, bond_order=1.0)
    cell = CellData(lattice=np.eye(3) * 10.0)
    mol = xr.Molecule(graph=g, cell_data=cell)

    unwrapped_verts = [
        (0.0, 0.0, 0.0),
        (0.0, 5.0, 0.0),
        (10.0, 5.0, 0.0),
        (10.0, 0.0, 0.0),
    ]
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
    import networkx as nx

    from xyzrender.pore import _tile_pbc

    g = nx.Graph()
    pts = np.array([[1.0, 1.0, 1.0], [5.0, 1.0, 1.0], [1.0, 5.0, 1.0], [5.0, 5.0, 1.0]])
    for i in range(4):
        g.add_node(i)
    for u, v in [(0, 1), (1, 3), (3, 2), (2, 0)]:
        g.add_edge(u, v)

    tg, _ = _tile_pbc(g, lambda n: pts[n], np.eye(3) * 8.0)
    edges = [(min(u, v), max(u, v)) for u, v in tg.edges()]
    assert edges == sorted(edges)
    for node in tg.nodes():
        nbs = list(tg.neighbors(node))
        assert nbs == sorted(nbs)

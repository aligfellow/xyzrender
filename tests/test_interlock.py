"""Tests for VDW interlocking-spheres silhouette."""

from __future__ import annotations

import numpy as np
import pytest

from xyzrender.api import load, render
from xyzrender.config import build_render_config
from xyzrender.interlock import _intersection_circles, compute_interlock_polygons


def _fill_boundary(element):
    """Sample the polygon or closed quadratic contour written by the painter."""
    if "points" in element.attrib:
        return np.array([tuple(map(float, item.split(","))) for item in element.attrib["points"].split()])
    import re

    coordinates = np.array([float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", element.attrib["d"])]).reshape(
        -1, 2
    )
    start, control = coordinates[:2]
    samples = []
    t = np.linspace(0, 1, 16)[:, None]
    for end in coordinates[2:]:
        samples.extend((1 - t) ** 2 * start + 2 * t * (1 - t) * control + t**2 * end)
        start, control = end, 2 * end - control
    return np.array(samples)


def test_intersection_circles_on_both_spheres():
    """Sampled points sit exactly on both spheres — the no-gap precondition."""
    c_a = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    c_b = np.array([[1.4, 0.0, 0.0], [0.0, 1.4, 0.0]])
    r_a = np.array([1.0, 1.0])
    r_b = np.array([1.0, 1.0])
    pts = _intersection_circles(c_a, r_a, c_b, r_b, n_arc=24)
    assert pts.shape == (2, 24, 3)
    for p in range(2):
        assert np.allclose(np.linalg.norm(pts[p] - c_a[p], axis=1), r_a[p], atol=1e-9)
        assert np.allclose(np.linalg.norm(pts[p] - c_b[p], axis=1), r_b[p], atol=1e-9)


def test_interlock_no_overlap_returns_all_none():
    """Disjoint atoms fall through to the plain-circle path."""
    centers = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
    radii = np.array([1.0, 1.0, 1.0])
    polys = compute_interlock_polygons(centers, radii)
    assert all(p is None for p in polys)


def test_interlock_polygons_share_intersection_vertices():
    """Adjacent polygons share vertices on the cut — no white gap."""
    centers = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
    radii = np.array([1.0, 1.0])
    polys = compute_interlock_polygons(centers, radii)
    assert polys[0] is not None
    assert polys[1] is not None
    set_a = {tuple(np.round(v, 6)) for v in polys[0]}
    set_b = {tuple(np.round(v, 6)) for v in polys[1]}
    # At least the two endpoints of the visible cut should coincide.
    assert len(set_a & set_b) >= 2


def test_interlock_skip_when_clip_tiny():
    """Sub-threshold overlap stays a circle — keeps file size sane on bubble-like presets."""
    # Centres 1.999 apart, radii 1.0: the visible cut covers ~1° of each
    # perimeter, well below the 3% default threshold.
    centers = np.array([[0.0, 0.0, 0.0], [1.999, 0.0, 0.0]])
    radii = np.array([1.0, 1.0])
    polys = compute_interlock_polygons(centers, radii, min_clip_fraction=0.03)
    assert all(p is None for p in polys)


def test_render_vdw_preset_emits_polygons():
    """Space-filling polygons request their own fills without unused circle materials."""
    from xml.etree import ElementTree as ET

    root = ET.fromstring(str(render(load("examples/structures/benzene.xyz"), config="vdw")))
    assert len(root.findall("{*}polygon")) >= 6
    fills = {element.attrib["fill"][5:-1] for element in root.iter() if element.get("fill", "").startswith("url(#")}
    gradients = {element.attrib["id"] for element in root.findall(".//{*}radialGradient")}
    assert fills == gradients


@pytest.mark.parametrize("overlay", [False, True])
def test_cartoon_interlock_bands_share_one_material_group(overlay):
    """Primary and overlay bands follow the silhouette without repeating alpha/stroke."""
    from xml.etree import ElementTree as ET

    from xyzrender import build_config

    cfg = build_config("default" if overlay else "vdw", gradient="bands", gradient_bands=3, fog=False)
    if overlay:
        cfg.show_vdw = True
        cfg.vdw_indices = None
        cfg.vdw_opacity = 0.5
        cfg.vdw_outline_width = 1.0
    else:
        cfg.atom_opacity = {0: 0.5}
        cfg.atom_stroke_width = 1.0
    root = ET.fromstring(str(render(load("examples/structures/benzene.xyz"), config=cfg)))
    groups = root.findall(".//{*}g[{*}polygon][{*}path]")
    assert groups
    for group in groups:
        assert [element.tag.rsplit("}", 1)[-1] for element in group] == ["polygon", "path", "path", "polygon"]
        polygons, outline = list(group)[:3], group[-1]
        assert all("opacity" not in polygon.attrib for polygon in polygons)
        assert all("stroke" not in polygon.attrib for polygon in polygons)
        assert outline.get("fill") == "none"
        assert outline.get("points") == polygons[0].get("points")
        assert float(outline.attrib["stroke-width"]) > 0
    assert any(float(group.get("opacity", "1")) == 0.5 for group in root.findall(".//{*}g"))


def test_cartoon_thin_convex_bands_remain_nested():
    """A radius-based highlight offset must not escape a heavily clipped fragment."""
    from xml.etree import ElementTree as ET

    from xyzrender.colors import Color
    from xyzrender.renderer import _banded_polygon_svg

    points = np.array([[0.0, 0.0], [500.0, 10.0], [500.0, 11.0], [0.0, 1.0]])
    # A real near-contained sphere produces a thin cap with more than 12 points.
    cap = compute_interlock_polygons(np.array([[0.0, 0.0, 0.0], [1.05, 0.0, 0.0]]), np.array([1.5, 0.5]))[1]
    assert cap is not None
    assert len(cap) > 12
    cap = cap * 500
    palette = [Color(240 - 20 * index, 240 - 20 * index, 240 - 20 * index) for index in range(5)]
    for outer in (points, points[::-1], cap, cap[::-1]):
        group = ET.fromstring(_banded_polygon_svg(outer, 500.0, palette))
        assert len(group) == 5
        assert all(band.attrib["d"].count("T") < 12 for band in list(group)[1:])
        if len(outer) > 12:
            shifted = ET.fromstring(_banded_polygon_svg(np.roll(outer, 7, axis=0), 500.0, palette))
            assert [band.attrib["d"] for band in list(shifted)[1:]] == [band.attrib["d"] for band in list(group)[1:]]
        previous = outer
        for polygon in list(group)[1:]:
            inner = _fill_boundary(polygon)
            edges = np.roll(previous, -1, axis=0) - previous
            to_inner = inner[:, None, :] - previous[None, :, :]
            crosses = edges[None, :, 0] * to_inner[:, :, 1] - edges[None, :, 1] * to_inner[:, :, 0]
            # SVG rounding is subpixel; accept either winding with that tolerance.
            assert np.all(crosses >= -1.0) or np.all(crosses <= 1.0)
            previous = inner


@pytest.mark.parametrize(("xs", "polygon_count"), [((-5, 0, 5), 0), ((-1, 0, 6), 2), ((-1, 0, 1), 3)])
def test_render_overlay_with_interlock_emits_polygons(xs, polygon_count):
    """Mapped VdW colours survive both shape paths without unused definitions."""
    from xml.etree import ElementTree as ET

    import networkx as nx

    from xyzrender.types import Molecule

    graph = nx.Graph()
    for node, x in enumerate(xs):
        graph.add_node(node, symbol="C", position=(x, 0.0, 0.0))
    cfg = build_render_config(
        {"show_vdw": True, "vdw_opacity": 1.0, "vdw_interlocking": True, "fog": False, "gradient": False}, {}
    )
    root = ET.fromstring(str(render(Molecule(graph), config=cfg, cmap={1: 0, 2: 0.5, 3: 1}, orient=False)))
    overlay = root.find("{*}g[@opacity='1.0']")
    assert overlay is not None
    shapes = [element for element in overlay if element.tag.rsplit("}", 1)[-1] in {"circle", "polygon"}]
    assert len(shapes) == 3
    assert sum(element.tag.endswith("}polygon") for element in shapes) == polygon_count
    fills = [element.attrib["fill"][5:-1] for element in shapes]
    gradients = {element.attrib["id"]: element for element in root.findall(".//{*}radialGradient")}
    assert set(fills) == gradients.keys()
    primary_colours = {element.attrib["fill"] for element in root.findall("{*}circle")}
    assert len(primary_colours) == 3
    assert {gradients[gid][0].attrib["stop-color"] for gid in fills} == primary_colours


def test_render_default_emits_no_polygons():
    """Default preset stays circles-only — catches accidental always-on interlocking."""
    svg = str(render(load("examples/structures/benzene.xyz")))
    assert "<polygon" not in svg


def test_interlock_coincident_z_aligned_spheres_no_nan():
    """Near-coincident z-aligned spheres never leak NaN coordinates into polygons."""
    from xyzrender.interlock import compute_interlock_polygons

    centers = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1e-10],
            [1.0, 0.0, 0.0],
        ]
    )
    radii = np.array([1.0, 1.0, 1.0])
    polys = compute_interlock_polygons(centers, radii)
    for poly in polys:
        if poly is not None:
            assert np.all(np.isfinite(poly))


def test_tube_hidden_hydrogens_keeps_heavy_atom_marker():
    """Heavy atoms whose only solid bonds go to hidden H atoms still draw a marker circle in tube preset."""
    from xml.etree import ElementTree as ET

    import networkx as nx

    from xyzrender.types import Molecule

    g = nx.Graph()
    g.add_node(0, symbol="C", atomic_number=6, position=(0.0, 0.0, 0.0))
    for i, pos in enumerate(((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)), start=1):
        p = np.array(pos, dtype=float)
        p = p / np.linalg.norm(p) * 1.09
        g.add_node(i, symbol="H", atomic_number=1, position=tuple(p))
        g.add_edge(0, i, bond_order=1.0)
    root = ET.fromstring(str(render(Molecule(graph=g), config="tube", orient=False)))
    radii = [float(el.attrib["r"]) for el in root.findall(".//{*}circle")]
    assert any(r > 0.0 for r in radii)

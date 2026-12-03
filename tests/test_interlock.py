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
    """Space-filling benzene → all six carbons render as polygons."""
    svg = str(render(load("examples/structures/benzene.xyz"), config="vdw"))
    assert svg.count("<polygon") >= 6


@pytest.mark.parametrize("overlay", [False, True])
def test_cartoon_interlock_bands_share_one_material_group(overlay):
    """Primary and overlay bands follow the silhouette without repeating alpha/stroke."""
    from xml.etree import ElementTree as ET

    from xyzrender import build_config

    cfg = build_config("default" if overlay else "vdw", gradient="bands", gradient_bands=3, fog=False)
    if overlay:
        cfg.vdw_indices = []
        cfg.vdw_opacity = 0.5
        cfg.vdw_outline_width = 1.0
    else:
        cfg.atom_opacity = {0: 0.5}
        cfg.atom_stroke_width = 1.0
    root = ET.fromstring(str(render(load("examples/structures/benzene.xyz"), config=cfg)))
    groups = [
        group
        for group in root.findall(".//{*}g")
        if len(group) == 4
        and group[0].tag.endswith("}polygon")
        and all(el.tag.endswith("}path") for el in list(group)[1:3])
        and group[-1].tag.endswith("}polygon")
    ]
    assert groups
    for group in groups:
        polygons, outline = list(group)[:3], group[-1]
        assert all("opacity" not in polygon.attrib for polygon in polygons)
        assert all("stroke" not in polygon.attrib for polygon in polygons)
        assert outline.get("fill") == "none"
        assert outline.get("points") == polygons[0].get("points")
        assert float(outline.attrib["stroke-width"]) > 0
        areas = []
        for polygon in polygons:
            points = _fill_boundary(polygon)
            following = np.roll(points, -1, axis=0)
            areas.append(abs(np.sum(points[:, 0] * following[:, 1] - points[:, 1] * following[:, 0])))
        assert areas[0] > areas[1] > areas[2]
        assert areas[2] / areas[1] == pytest.approx(1 / 4, abs=1e-4)
    if overlay:
        assert any(group.get("opacity") == "0.5" for group in root.findall(".//{*}g"))
    else:
        assert any(group.get("opacity") == "0.50" for group in groups)


def test_cartoon_thin_convex_bands_remain_nested():
    """A radius-based highlight offset must not escape a heavily clipped fragment."""
    from xml.etree import ElementTree as ET

    from xyzrender.colors import Color
    from xyzrender.renderer import _cartoon_polygon_svg

    points = np.array([[0.0, 0.0], [500.0, 10.0], [500.0, 11.0], [0.0, 1.0]])
    # A real near-contained sphere produces a thin cap with more than 12 points.
    cap = compute_interlock_polygons(np.array([[0.0, 0.0, 0.0], [1.05, 0.0, 0.0]]), np.array([1.5, 0.5]))[1]
    assert cap is not None
    assert len(cap) > 12
    cap = cap * 500
    palette = [Color(240 - 20 * index, 240 - 20 * index, 240 - 20 * index) for index in range(5)]
    for outer in (points, points[::-1], cap, cap[::-1]):
        group = ET.fromstring(_cartoon_polygon_svg(outer, 500.0, palette))
        assert len(group) == 5
        assert all(band.attrib["d"].count("T") < 12 for band in list(group)[1:])
        if len(outer) > 12:
            shifted = ET.fromstring(_cartoon_polygon_svg(np.roll(outer, 7, axis=0), 500.0, palette))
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


def test_render_overlay_with_interlock_emits_polygons():
    """Smooth interlock gradients remain anchored to each original sphere."""
    from xml.etree import ElementTree as ET

    cfg = build_render_config({"vdw_indices": [], "vdw_opacity": 1.0, "vdw_interlocking": True}, {})
    svg = str(render(load("examples/structures/benzene.xyz"), config=cfg))
    assert "<polygon" in svg
    root = ET.fromstring(svg)
    centers = [(float(circle.attrib["cx"]), float(circle.attrib["cy"])) for circle in root.findall(".//{*}circle")]
    gradients = [
        gradient
        for gradient in root.findall(".//{*}radialGradient")
        if gradient.get("gradientUnits") == "userSpaceOnUse"
    ]
    assert gradients
    for gradient in gradients:
        cx, cy, radius, fx, fy = (float(gradient.attrib[key]) for key in ("cx", "cy", "r", "fx", "fy"))
        assert (cx - fx) / radius == pytest.approx(0.34 / 1.32, abs=0.02)
        assert (cy - fy) / radius == pytest.approx(0.34 / 1.32, abs=0.02)
        assert any(abs(cx - x) <= 0.51 and abs(cy - y) <= 0.51 for x, y in centers)


def test_render_default_emits_no_polygons():
    """Default preset stays circles-only — catches accidental always-on interlocking."""
    svg = str(render(load("examples/structures/benzene.xyz")))
    assert "<polygon" not in svg

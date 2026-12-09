"""Tests for style regions, element-coloured bonds, and cylinder shading."""

from __future__ import annotations

import copy
import json
import re
import tempfile
from pathlib import Path

import pytest

from xyzrender import load, render
from xyzrender.colors import Color, get_color, resolve_color
from xyzrender.selectors import original_index_map
from xyzrender.types import OverlayConfig, RenderConfig, StyleRegion
from xyzrender.utils import parse_atom_indices

STRUCTURES = Path(__file__).parent.parent / "examples" / "structures"


# ---------------------------------------------------------------------------
# parse_atom_indices
# ---------------------------------------------------------------------------


class TestParseAtomIndices:
    def test_simple_range(self):
        assert parse_atom_indices("1-5") == [0, 1, 2, 3, 4]

    def test_mixed(self):
        assert parse_atom_indices("1-3,7,10-12") == [0, 1, 2, 6, 9, 10, 11]

    def test_list_1indexed(self):
        assert parse_atom_indices([1, 2, 3]) == [0, 1, 2]


# ---------------------------------------------------------------------------
# Tube preset
# ---------------------------------------------------------------------------


class TestTubePreset:
    def test_tube_no_visible_atom_circles(self, caffeine):
        """Tube preset should produce no visible atom circles (r=0.0)."""
        svg = str(render(caffeine, config="tube", orient=False))
        radii = re.findall(r'<circle[^>]*r="([^"]+)"', svg)
        for r in radii:
            assert float(r) == pytest.approx(0.0, abs=0.1)

    def test_mtube_has_flat_bonds_and_outline(self, caffeine):
        """mtube should disable gradient shading and emit edge stroke shadow."""
        svg = str(render(caffeine, config="mtube", orient=False))
        assert 'stroke="#000000"' in svg


# ---------------------------------------------------------------------------
# Element-coloured bonds
# ---------------------------------------------------------------------------


class TestElementColouredBonds:
    def test_heteroatom_bond_shows_both_colours(self, ethanol):
        """C-O bond should show the oxygen CPK colour in the SVG."""
        svg = str(render(ethanol, config="tube", bond_gradient=False, fog=False, orient=False, hy=True))
        o_color = get_color(8, None).hex  # atomic number 8 = O
        assert o_color in svg

    def test_nci_bonds_uniform_when_nci_element_off(self):
        """With nci_element=False (default) NCI (dotted) bonds use uniform colour
        even when bond_color_by_element is on. The split-half element path is
        opt-in via nci_element=True (pre-enabled in pmol/btube/tube/mtube/wire)."""
        mol = load(STRUCTURES / "Hbond.xyz", nci_detect=True)
        svg = str(render(mol, bond_color_by_element=True, fog=False, gradient=False, orient=False))
        dotted = [line for line in svg.split("\n") if "stroke-dasharray" in line]
        assert len(dotted) > 0
        for line in dotted:
            assert "url(#" not in line

    def test_nci_bond_color_override(self):
        """nci_color should control dotted NCI bond color."""
        import networkx as nx

        from xyzrender.renderer import render_svg

        g = nx.Graph()
        # Use centroid dummy nodes ("*") so this test is independent of
        # element-radius tables from optional xyzgraph versions.
        g.add_node(0, symbol="*", position=[0.0, 0.0, 0.0])
        g.add_node(1, symbol="*", position=[1.2, 0.0, 0.0])
        g.add_edge(0, 1, bond_order=1.0, NCI=True)

        cfg = RenderConfig(
            fog=False,
            gradient=False,
            auto_orient=False,
            nci_color="#ff00ff",
        )
        svg = render_svg(g, cfg, _unique_ids=False)
        dotted = [line for line in svg.split("\n") if "stroke-dasharray" in line and "<line" in line]
        assert len(dotted) > 0
        assert any("#ff00ff" in line for line in dotted)


# ---------------------------------------------------------------------------
# TS / NCI dash + width tuning
# ---------------------------------------------------------------------------


class TestDashAndWidthTuning:
    def test_coerce_dash_accepts_string_and_tuple(self):
        from xyzrender.config import _coerce_dash

        assert _coerce_dash(None) is None
        assert _coerce_dash("0.8,2.2") == (0.8, 2.2)
        assert _coerce_dash((0.8, 2.2)) == (0.8, 2.2)
        assert _coerce_dash([0.8, 2.2]) == (0.8, 2.2)
        with pytest.raises(ValueError, match="dash spec"):
            _coerce_dash("oops")
        with pytest.raises(ValueError, match="dash spec"):
            _coerce_dash("1.0")

    def test_build_config_coerces_dash_strings(self):
        from xyzrender import build_config

        cfg = build_config("default", ts_dash="0.8,2.2", nci_dash="0.1,3.0")
        assert cfg.ts_dash == (0.8, 2.2)
        assert cfg.nci_dash == (0.1, 3.0)

    def test_ts_dash_and_width_propagate_to_svg(self):
        """Custom ts_dash and ts_width should produce a TS line whose dash and
        width match the configured multipliers against the same bond_width
        reference."""
        import re

        mol = load(STRUCTURES / "sn2.out", ts_detect=True)
        dash_mults = (2.0, 1.5)
        width_mult = 0.5
        svg = str(
            render(
                mol,
                config="pmol",
                ts_dash=f"{dash_mults[0]},{dash_mults[1]}",
                ts_width=width_mult,
                orient=False,
                fog=False,
            )
        )
        dashed = [line for line in svg.split("\n") if "stroke-dasharray" in line and "<line" in line]
        assert dashed, "no TS dashed lines in SVG"

        def _grab(pattern: str, s: str) -> str:
            m = re.search(pattern, s)
            assert m is not None, f"no match for {pattern!r}"
            return m.group(1)

        # Dash ratio is independent of width / outline padding — robust check.
        line = dashed[0]
        dd, gg = (float(x) for x in _grab(r'stroke-dasharray="([0-9.,]+)"', line).split(","))
        assert dd / gg == pytest.approx(dash_mults[0] / dash_mults[1], rel=0.01)

        # Inner (fill) stroke width should equal dash_value * (ts_width / ts_dash[0]).
        # Pick the smaller of the two stroke widths (fill, not outline).
        widths = sorted(float(_grab(r'stroke-width="([0-9.]+)"', ln)) for ln in dashed[:2])
        fill_w = widths[0]
        bw_from_width = fill_w / width_mult
        bw_from_dash = dd / dash_mults[0]
        assert abs(bw_from_width - bw_from_dash) / bw_from_dash < 0.05


# ---------------------------------------------------------------------------
# Cylinder shading (bond_gradient)
# ---------------------------------------------------------------------------


class TestCylinderShading:
    def test_gradient_uses_three_stops(self):
        """Each region keeps its lo/hi/lo shading regardless of paint order."""
        from dataclasses import replace
        from xml.etree import ElementTree as ET

        import networkx as nx

        from xyzrender.types import Molecule

        cfg = RenderConfig(
            atom_scale=0.3,
            bond_width=14,
            bond_color="#477fb3",
            bond_gradient=True,
            bond_color_by_element=False,
        )
        regions: list[tuple[str | list[int], str | RenderConfig]] = [
            ("1-2", replace(cfg, bond_gradient_strength=0.05)),
            ("3-4", replace(cfg, bond_gradient_strength=0.85)),
        ]
        results = []
        for depths in [(-1.0, 1.0), (1.0, -1.0)]:
            graph = nx.Graph()
            for node, x in enumerate((-3.0, -1.0, 1.0, 3.0)):
                graph.add_node(node, symbol="C", position=(x, 0.0, depths[node // 2]))
            graph.add_edges_from([(0, 1, {"bond_order": 1.0}), (2, 3, {"bond_order": 1.0})])
            svg = ET.fromstring(str(render(Molecule(graph), config=cfg, regions=regions, orient=False)))
            middle = float(svg.attrib["viewBox"].split()[2]) / 2
            gradients = svg.findall(".//{*}linearGradient")
            assert len(gradients) == 2
            by_region = {}
            for gradient in gradients:
                stops = [stop.attrib["stop-color"] for stop in gradient.findall("{*}stop")]
                assert len(stops) == 3
                assert stops[0] == stops[2] != stops[1]
                by_region[float(gradient.attrib["x1"]) < middle] = stops
            assert by_region[True] != by_region[False]
            results.append(by_region)
        assert results[0] == results[1]

    def test_shading_not_applied_to_dashed_bonds(self):
        """TS (dashed) bonds should not get cylinder shading."""
        mol = load(STRUCTURES / "sn2.out", ts_detect=True)
        svg = str(render(mol, bond_gradient=True, fog=False, orient=False, hy=True))
        dashed = [line for line in svg.split("\n") if "stroke-dasharray" in line and "<line" in line]
        for line in dashed:
            assert "url(#" not in line


# ---------------------------------------------------------------------------
# Style regions
# ---------------------------------------------------------------------------


class TestStyleRegions:
    def test_region_atoms_get_different_radius(self, caffeine):
        """Atoms in a tube region should have r~0 while base atoms have r>0."""
        svg = str(
            render(caffeine, config="default", regions=[("1-5", "tube")], fog=False, gradient=False, orient=False)
        )
        radii = [float(m) for m in re.findall(r'<circle[^>]*r="([^"]+)"', svg)]
        has_zero = any(r < 0.1 for r in radii)
        has_nonzero = any(r > 1.0 for r in radii)
        assert has_zero, "Tube region atoms should have near-zero radius"
        assert has_nonzero, "Base atoms should have visible radius"

    def test_region_atoms_get_region_colours(self, ethanol):
        """Atoms in a region with custom color_overrides should use those colours."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"colors": {"O": "#00ff00"}}, f)
            path = f.name
        svg = str(
            render(ethanol, config="default", regions=[("1-9", path)], fog=False, gradient=False, orient=False, hy=True)
        )
        assert "#00ff00" in svg

    def test_bond_orders_per_region(self, caffeine):
        """Region with bond_orders=False should flatten bond orders (fewer lines)."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"bond_orders": False, "bond_color_by_element": False}, f)
            path = f.name
        svg_base = str(render(caffeine, config="default", fog=False, gradient=False, orient=False))
        svg_flat_bo = str(
            render(caffeine, config="default", regions=[("1-24", path)], fog=False, gradient=False, orient=False)
        )
        assert svg_flat_bo.count("<line") < svg_base.count("<line"), "Flattened bond orders should produce fewer lines"

    def test_no_mutation(self, caffeine):
        """Molecule graph must not be mutated by region rendering."""
        pos_before = {n: copy.deepcopy(caffeine.graph.nodes[n]["position"]) for n in caffeine.graph.nodes()}
        nodes_before = set(caffeine.graph.nodes())
        render(caffeine, config="tube", regions=[("1-10", "default")], orient=False)
        assert set(caffeine.graph.nodes()) == nodes_before
        for n in caffeine.graph.nodes():
            assert caffeine.graph.nodes[n]["position"] == pos_before[n]

    def test_overlapping_regions_raises(self, caffeine):
        """Atoms appearing in multiple regions should raise ValueError."""
        with pytest.raises(ValueError, match="appear in multiple style regions"):
            render(caffeine, regions=[("1-5", "flat"), ("3-8", "tube")], orient=False)

    def test_element_selector_in_region(self, ethanol):
        """Element selectors like 'O' should work in render(regions=...)."""
        svg = str(render(ethanol, config="tube", regions=[("O", "default")], fog=False, orient=False, hy=True))
        radii = [float(m) for m in re.findall(r'<circle[^>]*r="([^"]+)"', svg)]
        assert any(r > 1.0 for r in radii), "O atom in default region should have visible radius"

    def test_bond_outline_in_render(self, caffeine):
        """bond_outline_width > 0 should produce outline strokes in the SVG."""
        svg = str(render(caffeine, bond_outline_width=5, fog=False, gradient=False, orient=False))
        assert 'stroke="#000000"' in svg

    def test_outline_drawn_per_bond_segment(self):
        """Outline strokes should follow visible bond segments for multi-bond orders."""
        import networkx as nx

        from xyzrender.renderer import render_svg

        g = nx.Graph()
        g.add_node(0, symbol="*", position=[0.0, 0.0, 0.0])
        g.add_node(1, symbol="*", position=[1.6, 0.0, 0.0])  # double bond
        g.add_node(2, symbol="*", position=[0.0, 1.7, 0.0])  # triple bond
        g.add_node(3, symbol="*", position=[-1.6, 0.2, 0.0])
        g.add_node(4, symbol="*", position=[-0.8, 1.6, 0.0])  # aromatic bond
        g.add_edge(0, 1, bond_order=2.0)
        g.add_edge(0, 2, bond_order=3.0)
        g.add_edge(3, 4, bond_order=1.5)

        cfg = RenderConfig(
            atom_scale=0.0,
            atom_stroke_width=0.0,
            bond_width=18.0,
            bond_outline_color="#000000",
            bond_outline_width=2.0,
            bond_orders=True,
            bond_gradient=False,
            fog=False,
            gradient=False,
            auto_orient=False,
        )
        svg = render_svg(g, cfg, _unique_ids=False)
        solid_outlines = [line for line in svg.split("\n") if "<path" in line and 'stroke="#000000"' in line]
        dashed_outlines = [
            line
            for line in svg.split("\n")
            if "<line" in line and 'stroke="#000000"' in line and "stroke-dasharray" in line
        ]

        # Expected visible segment count: double=2, triple=3, aromatic=1 solid + 1 dashed.
        assert len(solid_outlines) == 6
        assert len(dashed_outlines) == 1
        assert all('stroke-linecap="round"' in line for line in solid_outlines + dashed_outlines)

    def test_aromatic_dashed_element_split_uses_single_dashed_line(self):
        """Element-split aromatic dashed segment should stay one dashed line (no midpoint dash reset)."""
        import networkx as nx

        from xyzrender.renderer import render_svg

        g = nx.Graph()
        g.add_node(0, symbol="N", position=[0.0, 0.0, 0.0])
        g.add_node(1, symbol="C", position=[1.6, 0.0, 0.0])
        g.add_edge(0, 1, bond_order=1.5)

        cfg = RenderConfig(
            atom_scale=0.0,
            atom_stroke_width=0.0,
            bond_width=18.0,
            bond_outline_width=0.0,
            bond_orders=True,
            bond_color_by_element=True,
            bond_gradient=False,
            fog=False,
            gradient=False,
            auto_orient=False,
            color_overrides={"N": "#1111ff", "C": "#dddddd"},
        )
        svg = render_svg(g, cfg, _unique_ids=False)
        dashed = [line for line in svg.split("\n") if "<line" in line and "stroke-dasharray" in line]
        assert len(dashed) == 1
        assert 'stroke="url(#' in dashed[0]
        assert "#1111ff" in svg
        assert "#dddddd" in svg

    def test_bond_outline_fog_blended(self):
        """With fog enabled, bond outline should fog-blend from one endpoint to the other."""
        import networkx as nx

        from xyzrender.renderer import render_svg

        g = nx.Graph()
        g.add_node(0, symbol="*", position=[0.0, 0.0, 1.0])
        g.add_node(1, symbol="*", position=[1.6, 0.0, -3.0])
        g.add_edge(0, 1, bond_order=1.0)

        cfg = RenderConfig(
            atom_scale=0.0,
            atom_stroke_width=0.0,
            bond_width=18.0,
            bond_color="#ff0000",
            bond_outline_color="#000000",
            bond_outline_width=2.0,
            bond_orders=True,
            bond_color_by_element=False,
            bond_gradient=False,
            fog=True,
            fog_strength=1.2,
            gradient=False,
            auto_orient=False,
        )
        svg = render_svg(g, cfg, _unique_ids=False)
        outline_paths = [line for line in svg.split("\n") if "<path" in line and 'stroke="url(#' in line]
        assert len(outline_paths) == 1
        gid = re.search(r'stroke="url\(#([^)]+)\)"', outline_paths[0])
        assert gid is not None
        gmatch = re.search(rf'<linearGradient id="{re.escape(gid.group(1))}"[^>]*>(.*?)</linearGradient>', svg)
        assert gmatch is not None
        stops = re.findall(r'stop-color="([^"]+)"', gmatch.group(1))
        assert len(stops) == 2
        assert stops[0] != stops[1]

    @pytest.mark.parametrize(("x_off", "bw", "sw"), [(0.0, 40.0, 4.0), (0.06, 5.0, 1.0)])
    def test_tube_crossing_clips_back_bond_and_preserves_front_outline(self, x_off, bw, sw):
        """Regression for #153: front tube keeps its crossing outline; back tube outline is clipped
        even for narrow off-center crossings."""
        import networkx as nx

        from xyzrender.renderer import render_svg

        g = nx.Graph()
        # Horizontal background bond at z=-2.0 crossed by vertical foreground bond at z=+2.0
        g.add_node(0, symbol="C", position=[-2.0, 0.0, -2.0])
        g.add_node(1, symbol="C", position=[2.0, 0.0, -2.0])
        g.add_node(2, symbol="C", position=[x_off, -2.0, 2.0])
        g.add_node(3, symbol="C", position=[x_off, 2.0, 2.0])
        g.add_edge(0, 1, bond_order=1.0)
        g.add_edge(2, 3, bond_order=1.0)

        cfg = RenderConfig(
            atom_scale=0.0,
            atom_stroke_width=0.0,
            bond_width=bw,
            bond_outline_color="#000000",
            bond_outline_width=sw,
            bond_gradient=False,
            fog=False,
            gradient=False,
            auto_orient=False,
        )
        svg = render_svg(g, cfg, _unique_ids=False)
        paths = [line for line in svg.split("\n") if "<path" in line and 'stroke="#000000"' in line]
        assert len(paths) == 2

        # Background bond (drawn first) is split into 2 open subpaths ("M ... M ...") by the crossing;
        # foreground bond (drawn second) remains one closed unbroken stadium ("Z").
        m_back = re.search(r'd="([^"]+)"', paths[0])
        m_front = re.search(r'd="([^"]+)"', paths[1])
        assert m_back is not None
        assert m_front is not None
        d_back = m_back.group(1)
        d_front = m_front.group(1)
        assert d_back.count("M ") == 2
        assert "Z" not in d_back
        assert d_front.count("M ") == 1
        assert d_front.endswith("Z")

    def test_tube_bonded_joint_erases_interior_outline_overlap(self):
        """Two covalently bonded tubes share a clean outer elbow without closed interior rings."""
        import networkx as nx

        from xyzrender.renderer import render_svg

        g = nx.Graph()
        g.add_node(0, symbol="C", position=[0.0, 0.0, 0.0])
        g.add_node(1, symbol="C", position=[1.5, 0.0, 0.0])
        g.add_node(2, symbol="C", position=[0.0, 1.5, 0.0])
        g.add_edge(0, 1, bond_order=1.0)
        g.add_edge(0, 2, bond_order=1.0)

        cfg = RenderConfig(
            atom_scale=0.0,
            atom_stroke_width=0.0,
            bond_width=40.0,
            bond_outline_color="#000000",
            bond_outline_width=4.0,
            bond_gradient=False,
            fog=False,
            gradient=False,
            auto_orient=False,
        )
        svg = render_svg(g, cfg, _unique_ids=False)
        paths = [line for line in svg.split("\n") if "<path" in line and 'stroke="#000000"' in line]
        assert len(paths) == 2
        # Neither bonded tube should emit an unclipped closed ("Z") stadium across the shared vertex.
        for path in paths:
            m = re.search(r'd="([^"]+)"', path)
            assert m is not None
            assert "Z" not in m.group(1)

        # Tilted tetrahedral 4-way joint (opposing bonds tilted ±z): shared vertex stays clean (no stab).
        g_tet = nx.Graph()
        g_tet.add_node(0, symbol="P", position=[0.0, 0.0, 0.0])
        g_tet.add_node(1, symbol="C", position=[1.2, -1.0, 2.0])
        g_tet.add_node(2, symbol="C", position=[-1.2, 1.0, -2.0])
        g_tet.add_node(3, symbol="C", position=[-1.0, -1.2, -1.0])
        g_tet.add_node(4, symbol="C", position=[1.0, 1.2, -1.2])
        for nbr in (1, 2, 3, 4):
            g_tet.add_edge(0, nbr, bond_order=1.0)
        svg_tet = render_svg(g_tet, cfg, _unique_ids=False)
        tet_paths = [line for line in svg_tet.split("\n") if "<path" in line and 'stroke="#000000"' in line]
        assert len(tet_paths) == 4
        # Every bond's outline stops outside the shared vertex (center of canvas = 400, 400).
        for path in tet_paths:
            m = re.search(r'd="([^"]+)"', path)
            assert m is not None
            assert "Z" not in m.group(1)
            for x_s, y_s in re.findall(r"([0-9.]+),([0-9.]+)", m.group(1)):
                assert (float(x_s) - 400.0) ** 2 + (float(y_s) - 400.0) ** 2 > 15.0**2

    def test_tube_foreshortened_adjacent_bond_keeps_foreground_outline(self):
        """A deeper receding adjacent bond must not erase a foreground bond's silhouette outline."""
        import networkx as nx

        from xyzrender.renderer import render_svg

        g = nx.Graph()
        # Shared equatorial vertex 0, receding back bond 0-1, foreground bond 0-2 at narrow 2D angle
        g.add_node(0, symbol="C", position=[0.0, 0.0, 0.0])
        g.add_node(1, symbol="C", position=[-0.12, 2.0, -2.0])
        g.add_node(2, symbol="C", position=[0.12, 2.0, 2.0])
        g.add_edge(0, 1, bond_order=1.0)
        g.add_edge(0, 2, bond_order=1.0)

        cfg = RenderConfig(
            atom_scale=0.0,
            atom_stroke_width=0.0,
            bond_width=35.0,
            bond_outline_color="#000000",
            bond_outline_width=3.0,
            bond_gradient=False,
            fog=False,
            gradient=False,
            auto_orient=False,
        )
        svg = render_svg(g, cfg, _unique_ids=False)
        paths = [line for line in svg.split("\n") if "<path" in line and 'stroke="#000000"' in line]
        assert len(paths) == 2
        # Foreground bond (drawn second) keeps both rails and its free endcap (at least 2 L commands + A).
        m_front = re.search(r'd="([^"]+)"', paths[1])
        assert m_front is not None
        d_front = m_front.group(1)
        assert d_front.count("L ") >= 2
        assert "A " in d_front

    def test_tube_outline_clipped_behind_closer_atom_sphere(self):
        """A closer visible sphere (e.g. metal in mtube or ball-and-stick region) clips a background tube."""
        import networkx as nx

        from xyzrender.types import Molecule

        g = nx.Graph()
        # Tube bond at z=-2.0 passing directly behind a Pd sphere at z=+2.0
        g.add_node(0, symbol="C", position=[-2.0, 0.0, -2.0])
        g.add_node(1, symbol="C", position=[2.0, 0.0, -2.0])
        g.add_node(2, symbol="Pd", position=[0.0, 0.0, 2.0])
        g.add_edge(0, 1, bond_order=1.0)

        svg = str(render(Molecule(graph=g), config="mtube", orient=False))
        paths = [line for line in svg.split("\n") if "<path" in line and 'stroke="#000000"' in line]
        assert len(paths) == 1
        m = re.search(r'd="([^"]+)"', paths[0])
        assert m is not None
        d = m.group(1)
        assert d.count("M ") == 2
        assert "Z" not in d

    def test_tube_outlines_preserve_painter_depth_order(self):
        """Rear tube outlines must emit at their bond's painter slot, behind foreground markers,
        dashed bonds, vectors, and depth-interleaved surfaces."""
        import networkx as nx
        import numpy as np

        from xyzrender.types import Molecule, VectorArrow

        # 1. Rear C-C tube at z=-2 behind foreground isolated O marker (z=+2), dashed TS bond (z=+2),
        # and an interleaved vector at z=+1 (anchored below atom 5 at z=+3).
        g = nx.Graph()
        g.add_node(0, symbol="C", position=[-2.0, 0.0, -2.0])
        g.add_node(1, symbol="C", position=[2.0, 0.0, -2.0])
        g.add_edge(0, 1, bond_order=1.0)
        g.add_node(2, symbol="O", position=[0.0, 0.0, 2.0])
        g.add_node(3, symbol="C", position=[0.5, -2.0, 2.0])
        g.add_node(4, symbol="C", position=[0.5, 2.0, 2.0])
        g.add_edge(3, 4, bond_order=1.0, TS=True)
        g.add_node(5, symbol="C", position=[3.0, 3.0, 3.0])
        g.graph["aromatic_rings"] = []

        vec = VectorArrow(origin=np.array([-0.5, -1.0, 1.0]), vector=np.array([0.0, 2.0, 0.0]), color="#ff0000")
        svg = str(render(Molecule(graph=g), config="tube", vector=[vec], orient=False, fog=False))
        path_pos = svg.find("<path ")
        assert path_pos != -1
        # Rear tube outline is also clipped by the foreground unbonded O marker sphere.
        m_d = re.search(r'<path d="([^"]+)"', svg)
        assert m_d is not None
        assert "Z" not in m_d.group(1)
        # Rear tube outline precedes foreground vector, isolated O marker circle, and foreground TS dash fill.
        assert path_pos < svg.find('stroke="#ff0000"')
        assert path_pos < svg.rfind("stroke-dasharray")
        non_zero_circles = [m.start() for m in re.finditer(r'<circle[^>]*r="(?!0\.0")[^"]+"', svg)]
        assert non_zero_circles
        assert path_pos < non_zero_circles[0]

        # 2. Rear tube outlines precede foreground MO surface lobes (depth-interleaved <g opacity=...>).
        mol_mo = load(STRUCTURES / "caffeine_homo.cube")
        svg_mo = str(render(mol_mo, config="tube", mo=True))
        mo_groups = [m.start() for m in re.finditer(r'<g opacity="0\.', svg_mo)]
        tube_paths = [m.start() for m in re.finditer(r'stroke-linecap="round" stroke-linejoin="round"', svg_mo)]
        assert mo_groups
        assert tube_paths
        assert min(tube_paths) < max(mo_groups)

    def test_tube_short_foreshortened_bond_renders_valid_outline(self):
        """A short foreshortened bond (~2 px projected length) emits a valid non-NaN outline."""
        import networkx as nx

        from xyzrender.types import Molecule

        g = nx.Graph()
        g.add_node(0, symbol="C", position=[0.0, 0.0, 0.0])
        g.add_node(1, symbol="C", position=[0.05, 0.0, 1.5])
        g.add_edge(0, 1, bond_order=1.0)

        svg = str(render(Molecule(graph=g), config="mtube", orient=False))
        assert "nan" not in svg.lower()
        assert svg.count("<path ") == 1

    def test_translucent_foreground_bond_does_not_erase_opaque_tube_outline(self):
        """A low-opacity foreground overlay bond crossing in front must not clip an opaque
        background tube's outline, while the same crossing at full opacity does clip it."""
        import networkx as nx

        from xyzrender.config import build_config
        from xyzrender.types import Molecule, OverlayConfig

        def _make_pair():
            g_back = nx.Graph()
            g_back.add_node(0, symbol="C", position=[0.0, -2.0, -2.0])
            g_back.add_node(1, symbol="C", position=[0.0, 2.0, -2.0])
            g_back.add_edge(0, 1, bond_order=1.0)
            g_back.graph["aromatic_rings"] = []

            g_front = nx.Graph()
            g_front.add_node(0, symbol="C", position=[-2.0, 0.0, 2.0])
            g_front.add_node(1, symbol="C", position=[2.0, 0.0, 2.0])
            g_front.add_edge(0, 1, bond_order=1.0)
            g_front.graph["aromatic_rings"] = []
            return Molecule(graph=g_back), Molecule(graph=g_front)

        # Control: opaque foreground crossing (auto_align=False keeps it at z=+2) splits back outline.
        back_ctrl, front_ctrl = _make_pair()
        svg_opaque = str(
            render(
                back_ctrl,
                config="mtube",
                overlay=front_ctrl,
                overlay_config=OverlayConfig(config=build_config("mtube"), opacity=1.0),
                auto_align=False,
                orient=False,
                fog=False,
            )
        )
        ctrl_paths = [line for line in svg_opaque.split("\n") if "<path" in line and 'stroke="#000000"' in line]
        assert len(ctrl_paths) == 2
        m_ctrl = re.search(r'd="([^"]+)"', ctrl_paths[0])
        assert m_ctrl is not None
        assert m_ctrl.group(1).count("M ") == 2
        assert "Z" not in m_ctrl.group(1)

        # Translucent foreground crossing (opacity=0.3): opaque back bond stays unbroken ("Z").
        back_tr, front_tr = _make_pair()
        svg_trans = str(
            render(
                back_tr,
                config="mtube",
                overlay=front_tr,
                overlay_config=OverlayConfig(config=build_config("mtube"), opacity=0.3),
                auto_align=False,
                orient=False,
                fog=False,
            )
        )
        opaque_paths = [
            line
            for line in svg_trans.split("\n")
            if "<path" in line and 'stroke="#000000"' in line and "opacity=" not in line
        ]
        assert len(opaque_paths) == 1
        m_vis = re.search(r'd="([^"]+)"', opaque_paths[0])
        assert m_vis is not None
        assert m_vis.group(1).endswith("Z")

    def test_tube_outline_color_and_width_configurable(self, caffeine):
        """Custom bond_outline_color and bond_outline_width apply to tube visibility paths."""
        svg_thin = str(
            render(
                caffeine,
                config="mtube",
                bond_outline_color="#ff00aa",
                bond_outline_width=2.0,
                orient=False,
            )
        )
        svg_thick = str(
            render(
                caffeine,
                config="mtube",
                bond_outline_color="#ff00aa",
                bond_outline_width=9.0,
                orient=False,
            )
        )
        assert 'stroke="#ff00aa"' in svg_thin
        assert 'stroke="#000000"' not in svg_thin
        w_thin = [float(m) for m in re.findall(r'<path[^>]*stroke="#ff00aa"[^>]*stroke-width="([^"]+)"', svg_thin)]
        w_thick = [float(m) for m in re.findall(r'<path[^>]*stroke="#ff00aa"[^>]*stroke-width="([^"]+)"', svg_thick)]
        assert w_thin
        assert w_thick
        assert max(w_thick) > max(w_thin) * 3.0

    def test_element_split_order_matches_bond_endpoints_when_drawn_reverse(self):
        """Reverse traversal preserves endpoint colors and tied-depth bond order."""
        import networkx as nx

        from xyzrender.renderer import render_svg

        g = nx.Graph()
        # node 0 is front (higher z), node 1 is back (lower z) so render loop draws 1->0
        g.add_node(0, symbol="O", position=[1.0, 0.0, 1.0])
        g.add_node(1, symbol="N", position=[-1.0, 0.0, 0.0])
        g.add_node(2, symbol="C", position=[0.3, 1.3, 1.0])  # tied depth with node 0
        g.add_edge(0, 1, bond_order=1.0)
        g.add_edge(1, 2, bond_order=1.0)

        cfg = RenderConfig(
            atom_scale=0.0,
            atom_stroke_width=0.0,
            bond_width=14.0,
            bond_orders=True,
            bond_color_by_element=True,
            bond_gradient=False,
            fog=False,
            gradient=False,
            auto_orient=False,
            color_overrides={"N": "#1111ff", "O": "#ff1111", "C": "#22dd22"},
        )
        svg = render_svg(g, cfg, _unique_ids=False)
        split_lines = [
            line
            for line in svg.split("\n")
            if "<line" in line
            and any(f'stroke="{color}"' in line for color in ("#1111ff", "#ff1111", "#22dd22"))
            and "dasharray" not in line
        ]
        assert len(split_lines) == 4

        # Determine colour at left-most endpoint by checking which segment touches min-x.
        segs = []
        for ln in split_lines:
            m = re.search(r'x1="([^"]+)" y1="([^"]+)" x2="([^"]+)" y2="([^"]+)" stroke="([^"]+)"', ln)
            assert m is not None
            x1 = float(m.group(1))
            x2 = float(m.group(3))
            col = m.group(5)
            segs.append((x1, x2, col))
        assert [col for _, _, col in segs] == ["#1111ff", "#ff1111", "#1111ff", "#22dd22"]
        min_x = min(min(x1, x2) for x1, x2, _ in segs)
        left_cols = [col for x1, x2, col in segs if abs(x1 - min_x) < 1e-6 or abs(x2 - min_x) < 1e-6]
        assert "#1111ff" in left_cols

    def test_region_configs_load_and_validate(self, ethanol):
        """Presets load region specs; every public style route validates its config."""
        from xyzrender.config import build_config

        cfg = build_config("mtube")
        assert cfg.region_specs is not None
        assert "M" in cfg.region_specs
        for overrides in ({"gradient": "unknown"}, {"gradient": "bands", "gradient_bands": 0}):
            cfg = build_config("default")
            cfg.region_specs = {"all": overrides}
            with pytest.raises(ValueError, match="gradient"):
                render(ethanol, config=cfg)
        bad = RenderConfig(gradient_bands=1)
        with pytest.raises(ValueError, match="gradient_bands"):
            render(ethanol, regions=[("all", bad)])
        cfg = build_config("default")
        cfg.style_regions = [StyleRegion(indices=[0], config=bad)]
        with pytest.raises(ValueError, match="gradient_bands"):
            render(ethanol, config=cfg)
        with pytest.raises(ValueError, match="gradient_bands"):
            render(ethanol, overlay=ethanol, overlay_config=OverlayConfig(config=bad))

    def test_user_region_overrides_preset_region(self):
        """User region wins over preset region for overlapping atoms."""
        import networkx as nx

        from xyzrender.scene import _apply_style_regions

        g = nx.Graph()
        g.add_node(0, symbol="Fe")
        g.add_node(1, symbol="C")

        cfg = RenderConfig(region_specs={"M": {"atom_scale": 5.0}})
        _apply_style_regions(cfg, g, regions=[("Fe", "flat")], mapping=original_index_map(g, real_atoms=True))
        # Fe should get flat (gradient=False), not the preset's atom_scale=5.0
        fe_region = [r for r in cfg.style_regions if 0 in r._index_set]
        assert len(fe_region) == 1
        assert fe_region[0].config.gradient is False  # flat preset
        assert fe_region[0].config.atom_scale != 5.0  # not the preset override

    def test_preset_region_not_resolved_twice(self):
        """Preset regions cleared after resolution — no duplicates on second call."""
        import networkx as nx

        from xyzrender.scene import _apply_style_regions

        g = nx.Graph()
        g.add_node(0, symbol="Fe")
        g.add_node(1, symbol="C")

        cfg = RenderConfig(
            bond_width=12, region_specs={"M": {"atom_scale": 5.0, "bond_width": 0, "colors": {"Fe": "teal"}}}
        )
        _apply_style_regions(cfg, g, mapping=original_index_map(g, real_atoms=True))
        assert len(cfg.style_regions) == 1
        assert cfg.region_specs is None
        assert cfg.style_regions[0].config.bond_width == 0
        assert cfg.style_regions[0].config.color_overrides == {"Fe": "#008080"}
        assert cfg.bond_width == 12

        _apply_style_regions(cfg, g, mapping=original_index_map(g, real_atoms=True))
        assert len(cfg.style_regions) == 1  # not doubled


# ---------------------------------------------------------------------------
# Structural overlay isolation
# ---------------------------------------------------------------------------


class TestOverlayIsolation:
    def test_centroid_nodes_use_base_config(self):
        """NCI centroid (*) nodes should use base config, not region config.

        Synthetic graph: two atoms + one centroid. Real atoms in tube region
        (atom_scale=0), centroid should keep base config's visible radius.
        """
        import networkx as nx

        from xyzrender.renderer import render_svg

        g = nx.Graph()
        g.add_node(0, symbol="C", position=[0.0, 0.0, 0.0])
        g.add_node(1, symbol="N", position=[1.5, 0.0, 0.0])
        g.add_node(2, symbol="*", position=[0.75, 0.8, 0.0])  # NCI centroid
        g.add_edge(0, 1, bond_order=1.0)
        g.add_edge(0, 2, bond_order=1.0, NCI=True)
        g.add_edge(1, 2, bond_order=1.0, NCI=True)

        tube_cfg = RenderConfig(atom_scale=0, atom_stroke_width=0)
        cfg = RenderConfig(
            fog=False,
            gradient=False,
            auto_orient=False,
            style_regions=[StyleRegion(indices=[0, 1], config=tube_cfg)],
        )

        svg = render_svg(g, cfg, _unique_ids=False)
        radii = [float(m) for m in re.findall(r'<circle[^>]*r="([^"]+)"', svg)]
        assert any(r < 0.1 for r in radii), "Tube atoms should have near-zero radius"
        assert any(r > 0.5 for r in radii), "Centroid (*) node should keep base config radius"

    def test_ts_bonds_width_capped(self):
        """TS bonds should have width capped even when base is tube (bond_width=50)."""
        mol = load(STRUCTURES / "sn2.out", ts_detect=True)
        svg = str(render(mol, config="tube", fog=False, orient=False, hy=True))
        dashed = re.findall(
            r'<line[^>]*stroke-dasharray="[^"]*"[^>]*stroke-width="([^"]+)"',
            svg,
        )
        for w in dashed:
            assert float(w) < 30, f"TS bond width {w} should be capped below tube's bond_width"

    def test_highlight_does_not_colour_nci_bonds_default(self):
        """Default config (nci_element=False) keeps NCI dotted bonds flat even
        when endpoint atoms are highlighted."""
        mol = load(STRUCTURES / "Hbond.xyz", nci_detect=True)
        n = mol.graph.number_of_nodes()
        dark = Color.from_str(resolve_color("orchid")).blend(Color(0, 0, 0), 0.3).hex
        svg = str(render(mol, highlight=list(range(1, n + 1)), fog=False, gradient=False, orient=False, hy=True))
        dotted_lines = [line for line in svg.split("\n") if "stroke-dasharray" in line and "<line" in line]
        for line in dotted_lines:
            if 'stroke-dasharray="0.' in line or 'stroke-dasharray="1.' in line:
                assert dark not in line, "NCI dotted bond should not get highlight colour by default"


# ---------------------------------------------------------------------------
# Config edge cases
# ---------------------------------------------------------------------------


class TestConfigEdgeCases:
    def test_style_regions_stripped_from_json(self):
        """style_regions key in JSON should not cause an error."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"gradient": False, "style_regions": [{"bad": "data"}]}, f)
            path = f.name
        from xyzrender.config import build_region_config

        cfg = build_region_config(path)
        assert cfg.style_regions == []

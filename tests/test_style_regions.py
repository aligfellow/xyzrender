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
        outlines = [line for line in svg.split("\n") if "<line" in line and 'stroke="#000000"' in line]

        # Expected visible segment count: double=2, triple=3, aromatic=1 solid + 1 dashed.
        assert len(outlines) == 7
        assert sum("stroke-dasharray" in line for line in outlines) == 1
        assert all('stroke-linecap="round"' in line for line in outlines)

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
        outline_lines = [line for line in svg.split("\n") if "<line" in line and 'stroke="url(#' in line]
        assert len(outline_lines) == 1
        gid = re.search(r'stroke="url\(#([^)]+)\)"', outline_lines[0])
        assert gid is not None
        gmatch = re.search(rf'<linearGradient id="{re.escape(gid.group(1))}"[^>]*>(.*?)</linearGradient>', svg)
        assert gmatch is not None
        stops = re.findall(r'stop-color="([^"]+)"', gmatch.group(1))
        assert len(stops) == 2
        assert stops[0] != stops[1]

    @pytest.mark.parametrize(("x_off", "bw", "sw"), [(0.0, 40.0, 4.0), (0.06, 5.0, 1.0)])
    def test_tube_crossing_preserves_front_outline_over_back_bond(self, x_off, bw, sw):
        """Regression for #153: front tube paints its outline+fill cleanly over a crossing back tube,
        including narrow off-center crossings, with zero black stripes on the foreground centerline."""
        import io

        import networkx as nx
        import numpy as np
        import resvg_py
        from PIL import Image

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
            bond_color="#00ff00",
            bond_outline_color="#000000",
            bond_outline_width=sw,
            bond_gradient=False,
            fog=False,
            gradient=False,
            auto_orient=False,
        )
        svg = render_svg(g, cfg, _unique_ids=False)
        # Non-adjacent crossing needs no joint clipPaths; foreground outline sits after background fill.
        assert "<clipPath" not in svg
        img = np.array(
            Image.open(io.BytesIO(resvg_py.svg_to_bytes(svg_string=svg, width=800, background="white"))).convert("RGB")
        )
        cy = img.shape[0] // 2
        green_cols = np.where((img[cy - 60, :, 1] > 200) & (img[cy - 60, :, 0] < 50))[0]
        assert len(green_cols) > 0
        fg_cx = int(np.median(green_cols))
        # Foreground vertical centerline across the crossing band has 0 black pixels (no back-outline bleed).
        strip = img[cy - 25 : cy + 25, fg_cx]
        black_px = int(np.sum((strip[:, 0] < 40) & (strip[:, 1] < 40) & (strip[:, 2] < 40)))
        assert black_px == 0
        # And the horizontal row at y=cy has black foreground border pixels flanking the green fill.
        row = img[cy, fg_cx - 80 : fg_cx + 80]
        border_px = int(np.sum((row[:, 0] < 40) & (row[:, 1] < 40) & (row[:, 2] < 40)))
        assert border_px >= 2

    @pytest.mark.parametrize("atom_scale", [0.0, 0.001])
    def test_tube_bonded_joint_erases_interior_outline_overlap(self, atom_scale):
        """Covalently bonded tubes (at atom_scale=0 or tiny atom_scale smaller than bond radius)
        clip interior adjacent-outline overlap via <clipPath> so shared vertices have zero black pixels."""
        import io

        import networkx as nx
        import numpy as np
        import resvg_py
        from PIL import Image

        from xyzrender.renderer import render_svg

        cfg = RenderConfig(
            atom_scale=atom_scale,
            atom_stroke_width=0.0,
            bond_width=40.0,
            bond_color="#ff8800",
            bond_outline_color="#000000",
            bond_outline_width=4.0,
            bond_gradient=False,
            fog=False,
            gradient=False,
            auto_orient=False,
        )
        # Tilted tetrahedral 4-way joint (opposing bonds tilted ±z): shared vertex stays pure orange.
        g_tet = nx.Graph()
        g_tet.add_node(0, symbol="P", position=[0.0, 0.0, 0.0])
        g_tet.add_node(1, symbol="C", position=[1.2, -1.0, 2.0])
        g_tet.add_node(2, symbol="C", position=[-1.2, 1.0, -2.0])
        g_tet.add_node(3, symbol="C", position=[-1.0, -1.2, -1.0])
        g_tet.add_node(4, symbol="C", position=[1.0, 1.2, -1.2])
        for nbr in (1, 2, 3, 4):
            g_tet.add_edge(0, nbr, bond_order=1.0)
        svg_tet = render_svg(g_tet, cfg, _unique_ids=False)
        assert "<clipPath" in svg_tet
        img = np.array(
            Image.open(io.BytesIO(resvg_py.svg_to_bytes(svg_string=svg_tet, width=400, background="white"))).convert(
                "RGB"
            )
        )
        cy, cx = img.shape[0] // 2, img.shape[1] // 2
        center_patch = img[cy - 8 : cy + 8, cx - 8 : cx + 8]
        # Zero dark/black pixels inside the shared tetrahedral junction.
        dark_px = int(np.sum((center_patch[:, :, 0] < 80) & (center_patch[:, :, 1] < 80)))
        assert dark_px == 0

    def test_tube_foreshortened_adjacent_bond_continuous_under_rotation(self):
        """Rotating a foreshortened 120° joint by 0.02° across acute 2D angles must vary continuously
        without an abrupt clipping-topology jump."""
        import io

        import networkx as nx
        import numpy as np
        import resvg_py
        from PIL import Image

        def _render_pose(deg_x: float) -> np.ndarray:
            a = np.deg2rad(120.0)
            pts = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5 * np.cos(a), 1.5 * np.sin(a), 0.0]])
            ry, rx = np.deg2rad(70.0), np.deg2rad(deg_x)
            rot_y = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
            rot_x = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
            pts = pts @ (rot_x @ rot_y).T
            g = nx.Graph()
            for idx, pt in enumerate(pts):
                g.add_node(idx, symbol="C", position=tuple(pt))
            g.add_edge(0, 1, bond_order=1.0)
            g.add_edge(0, 2, bond_order=1.0)
            g.graph["aromatic_rings"] = []
            from xyzrender.types import Molecule

            svg = str(render(Molecule(graph=g), config="tube", orient=False, fog=False))
            return np.array(
                Image.open(io.BytesIO(resvg_py.svg_to_bytes(svg_string=svg, width=400, background="white"))).convert(
                    "RGB"
                )
            )

        img_a = _render_pose(6.22)
        img_b = _render_pose(6.24)
        black_a = (img_a[:, :, 0] < 40) & (img_a[:, :, 1] < 40) & (img_a[:, :, 2] < 40)
        black_b = (img_b[:, :, 0] < 40) & (img_b[:, :, 1] < 40) & (img_b[:, :, 2] < 40)
        # Black outline pixel count changes smoothly (previous dot>0.7 jump added >2,000 black pixels).
        assert abs(int(black_b.sum()) - int(black_a.sum())) < 150

    def test_skeletal_overlay_drawn_once_in_mixed_tube_scene(self):
        """A skeletal overlay/region with outline width > 0 on a tube base must still render in one pass."""
        import networkx as nx

        from xyzrender.config import build_config
        from xyzrender.types import Molecule, OverlayConfig

        g_tube = nx.Graph()
        g_tube.add_node(0, symbol="C", position=[-2.0, 0.0, -1.0])
        g_tube.add_node(1, symbol="C", position=[2.0, 0.0, -1.0])
        g_tube.add_edge(0, 1, bond_order=1.0)
        g_tube.graph["aromatic_rings"] = []

        g_skel = nx.Graph()
        g_skel.add_node(0, symbol="N", position=[0.0, -1.5, 1.0])
        g_skel.add_node(1, symbol="O", position=[0.0, 1.5, 1.0])
        g_skel.add_edge(0, 1, bond_order=1.0)
        g_skel.graph["aromatic_rings"] = []

        skel_cfg = build_config("skeletal", bond_outline_width=3.0)
        svg = str(
            render(
                Molecule(graph=g_tube),
                config="tube",
                overlay=Molecule(graph=g_skel),
                overlay_config=OverlayConfig(config=skel_cfg, opacity=0.3),
                auto_align=False,
                orient=False,
                fog=False,
            )
        )
        skel_lines = [line for line in svg.split("\n") if "<line" in line and 'opacity="0.30"' in line]
        assert len(skel_lines) == 1

    def test_tube_outline_covered_by_closer_atom_sphere(self):
        """A closer visible sphere (e.g. metal in mtube or unbonded marker in tube) paints cleanly
        over a deeper tube bond's fill and outline in painter order."""
        import io

        import networkx as nx
        import numpy as np
        import resvg_py
        from PIL import Image

        from xyzrender.types import Molecule

        for elem, preset in (("Pd", "mtube"), ("O", "tube")):
            g = nx.Graph()
            g.add_node(0, symbol="C", position=[-2.0, 0.0, -2.0])
            g.add_node(1, symbol="C", position=[2.0, 0.0, -2.0])
            g.add_node(2, symbol=elem, position=[0.0, 0.0, 2.0])
            g.add_edge(0, 1, bond_order=1.0)
            g.graph["aromatic_rings"] = []

            svg = str(render(Molecule(graph=g), config=preset, orient=False, fog=False, gradient=False))
            img = np.array(
                Image.open(io.BytesIO(resvg_py.svg_to_bytes(svg_string=svg, width=400, background="white"))).convert(
                    "RGB"
                )
            )
            cy, cx = img.shape[0] // 2, img.shape[1] // 2
            patch = img[cy - 10 : cy + 10, cx - 10 : cx + 10]
            black_px = int(np.sum((patch[:, :, 0] < 40) & (patch[:, :, 1] < 40) & (patch[:, :, 2] < 40)))
            assert black_px == 0

    def test_tube_outlines_preserve_painter_depth_order(self):
        """Rear tube outlines emit at their bond's painter slot, behind foreground markers,
        dashed TS bonds, vectors, and depth-interleaved MO surfaces."""
        import networkx as nx
        import numpy as np

        from xyzrender.types import Molecule, VectorArrow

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
        rear_outline = svg.find('stroke="#000000"')
        assert rear_outline != -1
        # Rear tube outline precedes foreground vector, isolated O marker circle, and both TS dash outline & fill.
        assert rear_outline < svg.find('stroke="#ff0000"')
        assert rear_outline < svg.find("stroke-dasharray")
        assert rear_outline < svg.rfind("stroke-dasharray")
        non_zero_circles = [m.start() for m in re.finditer(r'<circle[^>]*r="(?!0\.0")[^"]+"', svg)]
        assert non_zero_circles
        assert rear_outline < non_zero_circles[0]

        # Rear tube outlines precede foreground MO surface lobes (depth-interleaved <g opacity=...>).
        mol_mo = load(STRUCTURES / "caffeine_homo.cube")
        svg_mo = str(render(mol_mo, config="tube", mo=True, fog=False))
        mo_groups = [m.start() for m in re.finditer(r'<g opacity="0\.', svg_mo)]
        outline_lines = [m.start() for m in re.finditer(r'<line[^>]*stroke="#000000"', svg_mo)]
        assert mo_groups
        assert outline_lines
        assert min(outline_lines) < max(mo_groups)

    def test_tube_short_foreshortened_bond_renders_valid_outline(self):
        """A short foreshortened bond (~2 px projected length) emits valid non-NaN outline lines."""
        import networkx as nx

        from xyzrender.types import Molecule

        g = nx.Graph()
        g.add_node(0, symbol="C", position=[0.0, 0.0, 0.0])
        g.add_node(1, symbol="C", position=[0.05, 0.0, 1.5])
        g.add_edge(0, 1, bond_order=1.0)

        svg = str(render(Molecule(graph=g), config="mtube", orient=False))
        assert "nan" not in svg.lower()
        assert 'stroke="#000000"' in svg

    def test_translucent_foreground_bond_composites_cleanly_over_opaque_tube(self):
        """A translucent foreground overlay bond wraps its outline+fill in a single <g opacity=...>
        group and leaves the opaque rear tube outline intact beneath it."""
        import networkx as nx

        from xyzrender.config import build_config
        from xyzrender.types import Molecule, OverlayConfig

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

        svg_trans = str(
            render(
                Molecule(graph=g_back),
                config="mtube",
                overlay=Molecule(graph=g_front),
                overlay_config=OverlayConfig(config=build_config("mtube"), opacity=0.3),
                auto_align=False,
                orient=False,
                fog=False,
            )
        )
        assert '<g opacity="0.30">' in svg_trans
        # Opaque rear outline is painted before the translucent foreground group.
        assert svg_trans.find('stroke="#000000"') < svg_trans.find('<g opacity="0.30">')

    def test_tube_outline_color_and_width_configurable(self, caffeine):
        """Custom bond_outline_color and bond_outline_width apply to tube outline lines."""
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
        w_thin = [float(m) for m in re.findall(r'<line[^>]*stroke="#ff00aa"[^>]*stroke-width="([^"]+)"', svg_thin)]
        w_thick = [float(m) for m in re.findall(r'<line[^>]*stroke="#ff00aa"[^>]*stroke-width="([^"]+)"', svg_thick)]
        assert w_thin
        assert w_thick
        assert max(w_thick) > max(w_thin)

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

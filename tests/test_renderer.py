"""Tests for renderer.py."""

import pytest


@pytest.mark.parametrize("bands", [2, 3, 4, 5])
def test_cartoon_bands_reach_atom_and_vdw_sphere_materials(bands):
    from itertools import pairwise
    from xml.etree import ElementTree as ET

    import networkx as nx

    from xyzrender import build_config
    from xyzrender.colors import Color
    from xyzrender.renderer import render_svg

    graph = nx.Graph()
    graph.add_node(0, symbol="C", position=(0.0, 0.0, 0.0))
    cfg = build_config("default", gradient="bands", gradient_bands=bands, fog=False, vdw_indices=[])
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
        assert "#3267ab" in {stop.attrib["stop-color"] for stop in stops}
        base = Color.from_hex("#3267ab").to_hls()[1]
        assert Color.from_hex(stops[0].attrib["stop-color"]).to_hls()[1] > base
        if bands == 2:
            assert stops[-1].attrib["stop-color"] == "#3267ab"
        else:
            assert base * 0.5 < Color.from_hex(stops[-1].attrib["stop-color"]).to_hls()[1] < base
    cfg.color_overrides = {"C": "#aaaaaa"}
    neutral = ET.fromstring(render_svg(graph, cfg)).findall(".//{*}radialGradient/{*}stop")
    shades = [Color.from_hex(stop.attrib["stop-color"]) for stop in neutral]
    assert all(shade.r == shade.g == shade.b for shade in shades)
    # White has no lighter headroom: its body must be shaded, for any element.
    cfg.color_overrides = {"C": "#ffffff"}
    white = ET.fromstring(render_svg(graph, cfg)).findall(".//{*}radialGradient")
    for gradient in white:
        palette = [Color.from_hex(stop.attrib["stop-color"]) for stop in list(gradient)[::2]]
        assert len(set(palette)) == bands
        assert all(shade.r == shade.g == shade.b for shade in palette)
        assert [shade.r for shade in palette] == sorted((shade.r for shade in palette), reverse=True)
        assert palette[1].r < 255
    cfg.atom_gradient_strength = cfg.vdw_gradient_strength = 0
    cfg.color_overrides = {"C": "#ffff00"}
    unshaded = ET.fromstring(render_svg(graph, cfg)).findall(".//{*}radialGradient/{*}stop")
    assert {stop.attrib["stop-color"] for stop in unshaded} == {"#ffff00"}


def test_render_svg_rejects_conflicting_maps():
    from pathlib import Path

    from xyzrender import load
    from xyzrender.renderer import render_svg
    from xyzrender.types import RenderConfig

    mol = load(Path(__file__).resolve().parent.parent / "examples/structures/ethanol.xyz")
    config = RenderConfig(atom_cmap={0: 0.2}, bond_cmap={(0, 1): 0.5})
    with pytest.raises(ValueError, match="Atom and bond colormaps are mutually exclusive"):
        render_svg(mol.graph, config)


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

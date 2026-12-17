"""Concrete node and edge appearance binding for xyzrender."""

from __future__ import annotations

from collections import Counter

import networkx as nx
from xyzgraph import DATA

from xyzrender.cmap import bond_color_hex, cmap_value_range, scalar_color
from xyzrender.colors import DEFAULT_CMAP_PALETTE, Color, bond_color_from_atom, get_color
from xyzrender.selectors import resolve_atom_indices
from xyzrender.types import (
    ATOM_APPEARANCE,
    BOND_APPEARANCE,
    STYLE_SOURCE,
    AtomAppearance,
    BondAppearance,
    BondStyle,
    ElementStyle,
    RenderConfig,
    ScalarLegend,
)

ATOM_RADIUS_SCALE = 0.075
_CENTROID_VDW = 0.5
_HIDDEN_HYDROGEN = "_xyzrender_hidden_hydrogen"


def _stereocenter_hydrogens(graph: nx.Graph) -> set[int]:
    """Return H atoms bonded to point stereocenters detected by xyzgraph.

    Only covalent atoms and bonds participate, matching xyzgraph's unified
    stereo annotator while avoiding unrelated E/Z, axial, and planar work.
    """
    from xyzgraph.stereo import assign_rs

    has_non_covalent = any(d.get("symbol") == "*" for _, d in graph.nodes(data=True)) or any(
        d.get("NCI") or d.get("TS") for _, _, d in graph.edges(data=True)
    )
    if has_non_covalent:
        # Materialize a plain graph rather than nx.subgraph_view so assign_rs
        # avoids firing Python filter callbacks tens of thousands of times.
        covalent_graph = nx.Graph()
        covalent_graph.graph.update(graph.graph)
        covalent_graph.add_nodes_from((n, d) for n, d in graph.nodes(data=True) if d.get("symbol") != "*")
        covalent_graph.add_edges_from(
            (u, v, d)
            for u, v, d in graph.edges(data=True)
            if u in covalent_graph and v in covalent_graph and not d.get("NCI") and not d.get("TS")
        )
    else:
        covalent_graph = graph
    centers = set(assign_rs(covalent_graph))
    return {
        neighbor
        for center in centers
        for neighbor in covalent_graph.neighbors(center)
        if covalent_graph.nodes[neighbor].get("symbol") == "H"
    }


def capture_hydrogen_visibility(graph: nx.Graph, cfg: RenderConfig) -> None:
    """Retain scientific C-H visibility before display bond edits.

    Every H must carry this fact through graph construction. Non-H companions
    need none. Final NCI/manual-pair protection belongs to :func:`bind_appearance`.
    """
    if not cfg.hide_h:
        return
    ch_candidates: list[int] = []
    for node, data in graph.nodes(data=True):
        if data["symbol"] == "H":
            neighbors = [
                neighbor
                for neighbor, edge in graph[node].items()
                if graph.nodes[neighbor]["symbol"] != "*" and not edge.get("TS") and not edge.get("NCI")
            ]
            if neighbors and all(graph.nodes[neighbor]["symbol"] == "C" for neighbor in neighbors):
                ch_candidates.append(node)
            else:
                data[_HIDDEN_HYDROGEN] = False
    if not ch_candidates:
        return
    protected = _stereocenter_hydrogens(graph)
    for node in ch_candidates:
        graph.nodes[node][_HIDDEN_HYDROGEN] = node not in protected


def _source_style_graph(graph: nx.Graph) -> tuple[nx.Graph, dict[int, int]]:
    """Return a source-keyed graph and primary display node map for style binding."""
    if not any(STYLE_SOURCE in data for _, data in graph.nodes(data=True)):
        return graph, {node: node for node in graph}
    primary: dict[int, int] = {}
    for node, data in graph.nodes(data=True):
        source = data.get(STYLE_SOURCE, node)
        if source not in primary or (graph.nodes[primary[source]].get("image") and not data.get("image")):
            primary[source] = node
    source_graph = nx.Graph()
    source_graph.graph.update(graph.graph)
    for source, node in primary.items():
        source_graph.add_node(source, **graph.nodes[node])
    for u, v in graph.edges():
        src_u = graph.nodes[u].get(STYLE_SOURCE, u)
        src_v = graph.nodes[v].get(STYLE_SOURCE, v)
        if src_u != src_v:
            source_graph.add_edge(src_u, src_v)
    return source_graph, primary


def _display_pairs(
    graph: nx.Graph,
    cfg: RenderConfig,
    primary: dict[int, int],
) -> tuple[dict[frozenset[int], BondStyle], set[frozenset[int]]]:
    """Materialize display-only pairs after scientific analysis and bond rules."""
    manual_styles = {}
    new_pairs: set[frozenset[int]] = set()
    for pairs, manual_style in (
        (cfg.bond_cmap or (), None),
        (cfg.ts_bonds, BondStyle.DASHED),
        (cfg.nci_bonds, BondStyle.DOTTED),
    ):
        for first, second in pairs:
            label = "bond cmap" if manual_style is None else "Display bond"
            if first == second:
                raise ValueError(f"{label}: atom indices must differ (got {first + 1} {second + 1})")
            if first not in primary or second not in primary:
                raise ValueError(f"{label}: atom pair ({first + 1}, {second + 1}) not in molecule")
            u, v = primary[first], primary[second]
            if not graph.has_edge(u, v):
                graph.add_edge(u, v, bond_order=1.0, **({"NCI": True} if manual_style is None else {}))
                new_pairs.add(frozenset((u, v)))
            if manual_style is not None:
                manual_styles[frozenset((first, second))] = manual_style
    return manual_styles, new_pairs


def _bind_aromatic_rings(graph: nx.Graph) -> None:
    """Retain ring metadata, filling uncovered aromatic bonds from raw order."""
    rings = [set(ring) for ring in graph.graph.get("aromatic_rings", ())]
    aromatic_edges = [(u, v) for u, v, edge in graph.edges(data=True) if 1.3 < edge.get("bond_order", 1.0) < 1.7]
    if any(not any(first in ring and second in ring for ring in rings) for first, second in aromatic_edges):
        rings = [set(ring) for ring in nx.minimum_cycle_basis(nx.Graph(aromatic_edges))]
    graph.graph["aromatic_rings"] = rings


def bind_appearance(graph: nx.Graph, cfg: RenderConfig) -> ScalarLegend | None:
    """Resolve owned node/edge presentation once before visibility filtering.

    Scientific hydrogen facts must already have been captured. Global bond
    rules precede manual display pairs and immutable presentation records.
    Shared styles remain read-only; frame motion changes geometry, not style.
    Return the resolved scalar legend, or None when no scalar map is active.
    """
    if cfg.unbond or cfg.bond or cfg.haptic:
        from xyzrender.bond_rules import apply_bond_rules

        apply_bond_rules(graph, cfg)
    source_graph, primary = _source_style_graph(graph)
    manual_styles, new_pairs = _display_pairs(graph, cfg, primary)
    scalar_values = cfg.atom_cmap if cfg.atom_cmap is not None else cfg.bond_cmap
    legend = None
    if scalar_values is not None:
        vmin, vmax = cmap_value_range(scalar_values.values(), cmap_range=cfg.cmap_range, cmap_symm=cfg.cmap_symm)
        legend = ScalarLegend(vmin, vmax, cfg.cmap_palette or DEFAULT_CMAP_PALETTE)

    region_styles = {node: region.config for region in cfg.style_regions for node in region._index_set}
    element_styles = {
        id(cfg): ElementStyle.from_config(cfg),
        **{id(region.config): ElementStyle.from_config(region.config) for region in cfg.style_regions},
    }
    node_style_cfg: dict[int, RenderConfig] = {}
    source_highlights = {node: group for group in cfg.highlight_groups for node in group._index_set}
    highlights = {}
    highlight_colors = {id(group): Color.from_str(group.color) for group in cfg.highlight_groups}
    radius_multipliers = dict.fromkeys(source_graph, 1.0)
    for spec, factor in cfg.radius_scale:
        selector = spec if isinstance(spec, str) else ",".join(str(node) for node in spec)
        for source_node in resolve_atom_indices(selector, source_graph):
            if source_node in radius_multipliers:
                radius_multipliers[source_node] *= factor
    show_h = set(cfg.show_h_indices)
    show_h.update(node for pair in (*cfg.nci_bonds, *cfg.ts_bonds) for node in pair)
    if not cfg.show_vdw:
        vdw: set[int] = set()
    elif cfg.vdw_indices is None:
        vdw = set(source_graph)
    else:
        vdw = set(cfg.vdw_indices)
    vdw_stroke_width = cfg.vdw_outline_width if cfg.vdw_outline_width is not None else cfg.atom_stroke_width
    glow = set(cfg.glow_indices)
    flat = Color.from_str(cfg.mol_color) if cfg.mol_color is not None else None
    centroid_sites = {**graph.graph.get("nci_centroid_sites", {}), **graph.graph.get("haptic_centroid_sites", {})}

    for node, data in graph.nodes(data=True):
        # Crystal generation supplies a direct primary-source style key.
        # Generic node "source" metadata is unrelated and remains untouched.
        source = data.get(STYLE_SOURCE, node)
        symbol = data["symbol"]
        style = cfg if symbol == "*" else region_styles.get(source, cfg)
        node_style_cfg[node] = style
        if cfg.atom_cmap is not None and legend is not None:
            color = (
                scalar_color(cfg.atom_cmap[source], legend.palette, legend.vmin, legend.vmax)
                if source in cfg.atom_cmap
                else Color.from_str(cfg.cmap_unlabeled)
            )
        else:
            color = get_color(DATA.s2n.get(symbol, 0), style.color_overrides)
            if data.get("file_color"):
                color = Color.from_str(data["file_color"])
        structure_color = data.get("structure_color")
        if structure_color:
            color = Color.from_str(structure_color)
        if flat is not None and data.get("molecule_index", 0) == 0:
            color = flat
        group = source_highlights.get(source)
        if group is not None:
            highlights[node] = group
            color = highlight_colors[id(group)]
        endpoint_hex = color.hex
        members = centroid_sites.get(node)
        if members:
            modal = Counter(graph.nodes[member]["symbol"] for member in members).most_common(1)[0][0]
            endpoint_hex = get_color(DATA.s2n.get(modal, 0), cfg.color_overrides).hex
        atom_scale = data.get("structure_atom_scale")
        if atom_scale is None:
            atom_scale = style.atom_scale
        raw_vdw = (
            _CENTROID_VDW if symbol == "*" else DATA.vdw.get(symbol, 1.5) * (cfg.h_scale if symbol == "H" else 1.0)
        )
        sphere_vdw = (
            _CENTROID_VDW if symbol == "*" else DATA.vdw.get(symbol, 1.5) * (cfg.vdw_h_scale if symbol == "H" else 1.0)
        )
        stroke_width = data.get("structure_atom_stroke_width")
        if stroke_width is None:
            stroke_width = style.atom_stroke_width
        stroke_color = data.get("structure_atom_stroke_color") or style.atom_stroke_color
        opacity = cfg.periodic_image_opacity if data.get("image") else data.get("structure_opacity")
        if opacity is None:
            opacity = 1.0
        if source in cfg.atom_opacity:
            opacity = min(opacity, cfg.atom_opacity[source])
        hidden = (
            cfg.hide_h
            and symbol == "H"
            and data[_HIDDEN_HYDROGEN]
            and source not in show_h
            and not any(graph.nodes[neighbor]["symbol"] != "C" for neighbor in graph.neighbors(node))
        )
        data[ATOM_APPEARANCE] = AtomAppearance(
            element_styles[id(style)],
            color,
            endpoint_hex,
            atom_scale,
            raw_vdw,
            raw_vdw * atom_scale * ATOM_RADIUS_SCALE * radius_multipliers[source],
            sphere_vdw * radius_multipliers[source] * cfg.vdw_scale,
            vdw_stroke_width,
            stroke_width,
            color.hex if stroke_color == "atom" else stroke_color,
            opacity,
            hidden,
            source in glow,
            source in vdw,
        )

    scalar_bonds = (
        {
            frozenset(pair): bond_color_hex(value, legend.palette, legend.vmin, legend.vmax)
            for pair, value in cfg.bond_cmap.items()
        }
        if cfg.bond_cmap is not None and legend is not None
        else {}
    )
    for first, second, edge in graph.edges(data=True):
        pair = frozenset((first, second))
        source_pair = frozenset(
            (graph.nodes[first].get(STYLE_SOURCE, first), graph.nodes[second].get(STYLE_SOURCE, second))
        )
        default_style = BondStyle.DASHED if edge.get("TS") else BondStyle.DOTTED if edge.get("NCI") else BondStyle.SOLID
        style = manual_styles.get(source_pair, default_style)
        left_cfg, right_cfg = node_style_cfg[first], node_style_cfg[second]
        config = left_cfg if style == BondStyle.SOLID and left_cfg is right_cfg else cfg
        color = edge.get("bond_color_override")
        explicit_color = color is not None
        if not explicit_color:
            if flat is not None and style == BondStyle.SOLID and edge.get("molecule_index", 0) == 0:
                color = flat.hex if config.atom_scale <= 0 else bond_color_from_atom(flat)
            if source_pair in scalar_bonds:
                color = scalar_bonds[source_pair]
            if style == BondStyle.SOLID and first in highlights and highlights.get(second) is highlights[first]:
                hl_col = highlight_colors[id(highlights[first])]
                color = hl_col.hex if config.atom_scale <= 0 else bond_color_from_atom(hl_col)
        by_element = (
            color is None
            and config.bond_color_by_element
            and (
                style == BondStyle.SOLID
                or (style == BondStyle.DASHED and config.ts_element and config.ts_color is None)
                or (style == BondStyle.DOTTED and config.nci_element and config.nci_color is None)
            )
        )
        if color is None and not by_element:
            color = config.bond_color
            if style == BondStyle.DASHED and config.ts_color is not None:
                color = config.ts_color
            elif style == BondStyle.DOTTED and config.nci_color is not None:
                color = config.nci_color
        width = edge.get("bond_width_override")
        if width is None:
            width = config.bond_width
        if style != BondStyle.SOLID:
            width = min(width, 20.0)
        outline_width = edge.get("bond_outline_width_override")
        if outline_width is None:
            outline_width = config.bond_outline_width
        outline_color = edge.get("bond_outline_color_override")
        if outline_color is None:
            outline_color = config.bond_outline_color
        if graph.nodes[first].get("image") or graph.nodes[second].get("image"):
            opacity = cfg.periodic_image_opacity
        else:
            structure_opacities = [
                graph.nodes[node]["structure_opacity"]
                for node in (first, second)
                if graph.nodes[node].get("structure_opacity") is not None
            ]
            opacity = min(structure_opacities, default=1.0)
        if edge.get("diffuse_opacity") is not None:
            opacity = min(opacity, edge["diffuse_opacity"])
        edge[BOND_APPEARANCE] = BondAppearance(
            edge.get("bond_order", 1.0) if config.bond_orders else 1.0,
            style,
            element_styles[id(config)],
            color,
            width,
            outline_width,
            outline_color,
            opacity,
            display_only=pair in new_pairs,
        )
    _bind_aromatic_rings(graph)
    return legend

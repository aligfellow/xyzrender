"""Post-alignment merge helpers for overlay and ensemble paths.

Shared by :mod:`xyzrender.overlay` (one extra structure) and
:mod:`xyzrender.ensemble` (N extra structures).

Both paths produce one merged graph: reference atoms keep their IDs, extras
are renumbered, and each extra's nodes / edges are stamped with the same
per-structure attribute set the renderer consumes — ``molecule_index``,
``structure_color``, ``structure_opacity``, ``structure_atom_scale``, stroke /
outline overrides, and (per edge) ``bond_color_override`` / width / outline
overrides.  See each helper's docstring for the exact contract.

``merged.graph["aromatic_rings"]`` is the union across every structure, with
IDs translated, so downstream consumers like :mod:`xyzrender.bond_rules` see
all rings (needed for haptic detection on overlays).

Alignment (Kabsch / MCS) stays in the overlay and ensemble modules because
the two paths genuinely differ; this module only handles the post-alignment
merge bookkeeping.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import TYPE_CHECKING

from xyzrender.colors import Color, bond_color_from_atom

if TYPE_CHECKING:
    from collections.abc import Iterable

    import networkx as nx
    import numpy as np


# Per-structure z-offset step (Å).  Applied with a different multiplier by
# overlay (constant) and ensemble (conformer index) but shared as a single
# constant so the two paths agree on the magnitude.
_Z_NUDGE: float = -1e-3


def select_graph(graph: nx.Graph, keep_nodes: Iterable[int]) -> tuple[nx.Graph, dict[int, int]]:
    """Own a selected graph and translate its consumed atom-index metadata.

    Labels belong to this graph, including its local NCI/haptic dummy labels. The
    request is never expanded: derived interactions/centroids are trimmed when
    their complete participants are absent. Other conformers must supply their
    own dummy labels. Remaining nodes retain insertion order, with one map to
    contiguous IDs; original-source index attributes deliberately stay unchanged.
    """
    import networkx as nx

    keep = set(keep_nodes)
    unknown = keep - graph.nodes
    if unknown:
        raise ValueError(f"Graph selection references unknown nodes: {sorted(unknown)}")
    sites = graph.graph.get("nci_centroid_sites", {})
    centroids = set(graph.graph.get("nci_centroid", ())) | sites.keys()
    keep -= centroids - sites.keys()
    for key in ("nci_centroid_sites", "haptic_centroid_sites"):
        keep -= {cid for cid, atoms in graph.graph.get(key, {}).items() if not atoms or not set(atoms) <= keep}
    by_site = {tuple(sorted(atoms)): cid for cid, atoms in sites.items() if cid in keep}

    def endpoint(site: tuple[int, ...]) -> int | None:
        return site[0] if len(site) == 1 else by_site.get(tuple(sorted(site)))

    interactions = []
    active_edges: dict[frozenset[int], list[str]] = {}
    active_centroids = set()
    for interaction in graph.graph.get("ncis", ()):
        participants = (*interaction.site_a, *interaction.site_b, *interaction.aux_atoms)
        if not interaction.site_a or not interaction.site_b or not set(participants) <= keep:
            continue
        first = endpoint(interaction.site_a)
        if interaction.aux_atoms and graph.nodes[interaction.aux_atoms[0]].get("symbol") == "H":
            first = interaction.aux_atoms[0]
        second = endpoint(interaction.site_b)
        if first not in keep or second not in keep:
            continue
        interactions.append(interaction)
        active_edges.setdefault(frozenset((first, second)), []).append(interaction.type)
        active_centroids.update({first, second} & centroids)
    if "ncis" in graph.graph:
        # Explicit dotted bonds without nci_type remain caller-owned.
        keep -= {
            cid
            for cid in (centroids & keep) - active_centroids
            if not any(
                neighbour in keep and not (edge.get("NCI") and "nci_type" in edge)
                for neighbour, edge in graph[cid].items()
            )
        }

    node_map = {old: new for new, old in enumerate(node for node in graph if node in keep)}
    result = nx.Graph()
    result.add_nodes_from((node_map[node], copy.deepcopy(graph.nodes[node])) for node in node_map)
    for first, second, edge in graph.subgraph(node_map).edges(data=True):
        attributes = copy.deepcopy(edge)
        if "ncis" in graph.graph and edge.get("NCI") and "nci_type" in edge:
            types = active_edges.get(frozenset((first, second)))
            if not types:
                continue
            if attributes["nci_type"] not in types:
                attributes["nci_type"] = types[0]
        if "dative_donor" in attributes:
            attributes["dative_donor"] = node_map[attributes["dative_donor"]]
        result.add_edge(node_map[first], node_map[second], **attributes)

    indexed = {"rings", "aromatic_rings", "ncis", "nci_centroid", "nci_centroid_sites", "haptic_centroid_sites"}
    result.graph.update(copy.deepcopy({key: value for key, value in graph.graph.items() if key not in indexed}))
    for key in ("rings", "aromatic_rings"):
        if key in graph.graph:
            result.graph[key] = [
                type(ring)(node_map[atom] for atom in ring) for ring in graph.graph[key] if set(ring) <= node_map.keys()
            ]
    if "ncis" in graph.graph:
        result.graph["ncis"] = [
            replace(
                copy.deepcopy(interaction),
                site_a=tuple(node_map[atom] for atom in interaction.site_a),
                site_b=tuple(node_map[atom] for atom in interaction.site_b),
                aux_atoms=tuple(node_map[atom] for atom in interaction.aux_atoms),
            )
            for interaction in interactions
        ]
    if "nci_centroid" in graph.graph:
        result.graph["nci_centroid"] = [node_map[cid] for cid in graph.graph["nci_centroid"] if cid in node_map]
    for key in ("nci_centroid_sites", "haptic_centroid_sites"):
        if key in graph.graph:
            result.graph[key] = {
                node_map[cid]: tuple(node_map[atom] for atom in atoms)
                for cid, atoms in graph.graph[key].items()
                if cid in node_map
            }
    return result, node_map


def stamp_structure_nodes(
    merged: nx.Graph,
    source: nx.Graph,
    id_map: dict,
    aligned_positions: np.ndarray,
    *,
    molecule_index: int,
    color: str | None = None,
    opacity: float | None = None,
    atom_scale: float | None = None,
    stroke_width: float | None = None,
    stroke_color: str | None = None,
    z_offset: float = 0.0,
    preserve_index: bool = False,
    carbon_only_color: bool = False,
) -> None:
    """Copy *source* nodes into *merged* with per-structure attributes.

    *id_map* maps each source node ID to its renumbered ID in *merged*.
    *aligned_positions* is an ``(n, 3)`` array indexed in ``id_map`` key order.
    The ``z_offset`` is added to each node's z coordinate to avoid z-fighting.
    The stroke and scale values are absolute: when set they replace (not modify)
    the primary ``RenderConfig`` equivalents for this structure's atoms.
    """
    for k, old_id in enumerate(id_map):
        data = dict(source.nodes[old_id])
        if not (preserve_index and "molecule_index" in data):
            data["molecule_index"] = molecule_index
        x, y, z = aligned_positions[k]
        data["position"] = (float(x), float(y), float(z) + z_offset)
        if color is not None and (not carbon_only_color or data.get("symbol") == "C"):
            data["structure_color"] = color
        if opacity is not None:
            data["structure_opacity"] = opacity
        if atom_scale is not None:
            data["structure_atom_scale"] = atom_scale
        if stroke_width is not None:
            data["structure_atom_stroke_width"] = stroke_width
        if stroke_color is not None:
            data["structure_atom_stroke_color"] = stroke_color
        merged.add_node(id_map[old_id], **data)


def stamp_structure_edges(
    merged: nx.Graph,
    source: nx.Graph,
    id_map: dict,
    *,
    molecule_index: int,
    color: str | None = None,
    bond_color: str | None = None,
    bond_width: float | None = None,
    outline_width: float | None = None,
    outline_color: str | None = None,
    preserve_index: bool = False,
) -> None:
    """Copy *source* edges into *merged* (renumbered via *id_map*).

    *bond_color* (when given) is stamped as ``bond_color_override`` verbatim.
    Otherwise, when *color* (the atom colour) is given, each copied edge gets
    ``bond_color_override`` set to a 30 %-darkened hex so bonds render darker
    than atoms of the same hue.  This lets callers decouple atom and bond
    colour on a structure without removing the ergonomic default.

    The width / outline kwargs stamp absolute per-edge overrides
    (``bond_width_override``, ``bond_outline_width_override``,
    ``bond_outline_color_override``) that the renderer applies on top of the
    base / style-region config — an explicit overlay value wins.  Edges whose
    endpoints are not both in *id_map* are skipped (useful for per-frame
    ensemble graphs that contain out-of-range references).
    """
    extras: dict = {} if preserve_index else {"molecule_index": molecule_index}
    if bond_color is not None:
        extras["bond_color_override"] = bond_color
    elif color is not None:
        extras["bond_color_override"] = bond_color_from_atom(Color.from_str(color))
    if bond_width is not None:
        extras["bond_width_override"] = bond_width
    if outline_width is not None:
        extras["bond_outline_width_override"] = outline_width
    if outline_color is not None:
        extras["bond_outline_color_override"] = outline_color

    for i, j, d in source.edges(data=True):
        if i in id_map and j in id_map:
            edge_data = dict(d)
            if preserve_index and "molecule_index" not in edge_data:
                edge_data["molecule_index"] = molecule_index
            donor = edge_data.get("dative_donor")
            if donor in id_map:
                edge_data["dative_donor"] = id_map[donor]
            merged.add_edge(id_map[i], id_map[j], **edge_data, **extras)


def merge_aromatic_rings(merged: nx.Graph, source: nx.Graph, id_map: dict) -> None:
    """Append *source*'s aromatic rings to *merged*, translated through *id_map*.

    Call this once per extra structure (the reference's rings are copied by
    ``merged.graph.update(reference.graph)`` at the top of each merge).  A ring
    is skipped when any of its atoms is absent from *id_map* — this only
    happens for per-frame ensemble graphs whose topology differs.
    """
    rings: list = source.graph.get("aromatic_rings", [])
    if not rings:
        return
    existing = merged.graph.setdefault("aromatic_rings", [])
    for ring in rings:
        translated = {id_map[a] for a in ring if a in id_map}
        if len(translated) == len(ring):
            existing.append(translated)

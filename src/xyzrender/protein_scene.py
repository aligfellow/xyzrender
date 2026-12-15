"""Protein scene orchestration, active-site graph assembly, surface/void & camera helpers.

Bridges pure structure I/O (:mod:`xyzrender.protein_io`) and pure-SVG ribbon
geometry (:mod:`xyzrender.protein`) with ``xyzrender``'s scene, surface,
overlay, alignment, and GIF pipelines so those core modules stay thin and
free of macromolecular domain policy.
"""

from __future__ import annotations

import copy
import logging
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import networkx as nx
import numpy as np
from xyzgraph import DATA

from xyzrender.protein_io import (
    _BB_BONDS,
    AA_SIDECHAIN_BONDS,
    BACKBONE_ATOMS,
    METAL_ELEMENTS,
    ProteinData,
    Residue,
    align_protein_overlay,
    infer_ligand_bonds,
    transform_protein_points,
)
from xyzrender.selectors import matches_ligand_filter
from xyzrender.utils import RigidTransform, axis_angle_matrix, pca_transform

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from xyzrender.types import Molecule, OverlayConfig, RenderConfig

logger = logging.getLogger(__name__)

# Single source of truth for protein focus framing & surface cropping constants
PROTEIN_FOCUS_PAD: float = 4.2
PROTEIN_FOCUS_SURF_MARGIN: float = 1.40
PROTEIN_FOCUS_SURF_PAD: float = 2.5

_DEFAULT_HYDROPHOBICITY_PALETTE: str = "vik"
_HYDROPHOBICITY_RANGE: tuple[float, float] = (-4.5, 4.5)
_BYSTANDER_OPACITY: float = 0.55

_RES_SPEC_RE = re.compile(r"^(?:([A-Za-z0-9]+):)?([A-Za-z]{3})?(-?\d+)([A-Za-z])?(?:-(-?\d+))?$")
_HBOND_ELEMS: frozenset[str] = frozenset({"N", "O"})
_POLAR_ELEMS: frozenset[str] = frozenset({"N", "O", "S"})
_HALOGEN_ELEMS: frozenset[str] = frozenset({"Cl", "Br", "I"})
_IONIC_POS_RES: frozenset[str] = frozenset({"ARG", "LYS", "HIS", "HIP", "HSP"})
_IONIC_NEG_RES: frozenset[str] = frozenset({"ASP", "GLU"})


# ---------------------------------------------------------------------------
# Typed option & result containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProteinOptions:
    """Protein ligand, pocket side-chain, water & NCI options forwarded to scene preparation."""

    pocket: bool | float = False
    sidechains: str | None = None
    ligand_color: str | None = None
    pocket_waters: bool = False
    show_ligands: bool = True
    detect_nci: bool = False
    nci_types: frozenset[str] | None = None
    pocket_labels: bool | None = None


@dataclass(frozen=True)
class ProteinGraph:
    """Compact atomistic active-site graph and node-role index sets."""

    graph: nx.Graph
    pocket_labels: list[tuple[np.ndarray, str]]
    ligand_nodes: tuple[int, ...]
    sidechain_nodes: tuple[int, ...]
    focus_nodes: tuple[int, ...]
    focus_ligand_nodes: tuple[int, ...]
    _pocket_label_keys: tuple[tuple[str, int, str], ...] = ()


# ---------------------------------------------------------------------------
# Residue selector, active-site pocket detection & atomistic graph builder
# ---------------------------------------------------------------------------


def parse_residue_selector(spec: str, protein: ProteinData) -> set[tuple[str, int, str]]:
    """Parse residue selector strings like ``'A:12,A:16-18,ASP128,60'`` into residue keys."""
    selected: set[tuple[str, int, str]] = set()
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        m = _RES_SPEC_RE.match(tok)
        if not m:
            msg = f"Invalid residue selector {tok!r} (expected e.g. 'A:12', 'ASP128', '10-15')"
            raise ValueError(msg)
        ch_req, rname_req, r0_s, icode_req, r1_s = m.groups()
        if icode_req is not None and r1_s is not None:
            msg = f"Invalid residue selector {tok!r} (insertion codes cannot be combined with numeric ranges)"
            raise ValueError(msg)
        r0 = int(r0_s)
        r1 = int(r1_s) if r1_s is not None else r0
        if r1 < r0:
            r0, r1 = r1, r0
        rname_u = rname_req.upper() if rname_req else None
        ic_u = icode_req.upper() if icode_req else None
        for ch, res_list in protein.chains.items():
            if ch_req is not None and ch != ch_req:
                continue
            for r in res_list:
                if (
                    r0 <= r.resseq <= r1
                    and (rname_u is None or r.resname == rname_u)
                    and (ic_u is None or r.icode.upper() == ic_u)
                ):
                    selected.add(r.key)
    return selected


def _residue_bonds(res: Residue, atom_to_node: dict[str, int]) -> list[tuple[int, int, float]]:
    """Return covalent ``(u, v, order)`` bonds for one residue from :data:`AA_SIDECHAIN_BONDS`."""
    bonds: list[tuple[int, int, float]] = []
    template = _BB_BONDS + AA_SIDECHAIN_BONDS.get(res.resname, ())
    seen: set[tuple[int, int]] = set()
    bonded: set[int] = set()
    for a1, a2, order in template:
        if a1 in atom_to_node and a2 in atom_to_node:
            u, v = atom_to_node[a1], atom_to_node[a2]
            pair = (min(u, v), max(u, v))
            if pair not in seen:
                seen.add(pair)
                bonded.add(u)
                bonded.add(v)
                bonds.append((u, v, order))
    # Fallback covalent check for modified residues or extra atoms (e.g. OP1/OP2/OP3) not in template
    has_unbonded = any(nid not in bonded for nid in atom_to_node.values())
    if (res.resname not in AA_SIDECHAIN_BONDS or has_unbonded) and len(atom_to_node) >= 2:
        names = list(atom_to_node)
        coords = np.array([res.atoms[nm] for nm in names], dtype=float)
        elems = [res.elements.get(nm, "C") for nm in names]
        for i, j, order in infer_ligand_bonds(coords, elems):
            u, v = atom_to_node[names[i]], atom_to_node[names[j]]
            pair = (min(u, v), max(u, v))
            if pair not in seen and (res.resname not in AA_SIDECHAIN_BONDS or u not in bonded or v not in bonded):
                seen.add(pair)
                bonds.append((u, v, order))
    return bonds


def _select_pocket_keys(
    protein: ProteinData,
    anchor_coords: np.ndarray,
    cutoff: float,
    explicit_keys: set[tuple[str, int, str]],
) -> set[tuple[str, int, str]]:
    """Return ``(chain, resseq, icode)`` keys for residues within *cutoff* Å of *anchor_coords*."""
    selected = set(explicit_keys)
    if len(anchor_coords) == 0:
        return selected
    a_lo = anchor_coords.min(axis=0) - (cutoff + 11.0)
    a_hi = anchor_coords.max(axis=0) + (cutoff + 11.0)
    for res_list in protein.chains.values():
        for r in res_list:
            ca = r.ca
            if ca is None or np.any(ca < a_lo) or np.any(ca > a_hi):
                continue
            r_pts = np.array([c for nm, c in r.atoms.items() if r.elements.get(nm, "C") != "H"], dtype=float)
            if len(r_pts) == 0:
                continue
            if float(np.linalg.norm(r_pts[:, None, :] - anchor_coords[None, :, :], axis=-1).min()) <= cutoff:
                selected.add(r.key)
    return selected


def _add_pocket_ncis(
    g: nx.Graph,
    anchor_nodes: list[int],
    ligand_nodes: list[int],
    ion_nodes: list[int],
    sidechain_nodes: list[int],
    water_nodes: list[int],
    *,
    detect_ncis: bool,
    nci_cutoff: float,
    nci_types: frozenset[str] | None = None,
) -> tuple[set[tuple[str, int, str]], set[tuple[str, int, str]]]:
    """Add covalent protein-ligand links and non-covalent H-bond / metal / salt / halogen NCI edges.

    Returns ``(covalent_res_keys, nci_res_keys)`` separately so covalent links
    do not collapse pocket labels when ``detect_ncis=False``.
    """
    covalent_res_keys: set[tuple[str, int, str]] = set()
    nci_res_keys: set[tuple[str, int, str]] = set()
    if not anchor_nodes:
        return covalent_res_keys, nci_res_keys

    allow_hb = nci_types is None or bool(nci_types & {"hbond", "hbond_bifurcated", "hb_pi"})
    allow_salt = nci_types is None or bool(nci_types & {"salt_bridge", "ionic"})
    allow_halogen = nci_types is None or bool(nci_types & {"halogen_bond", "halogen_pi"})
    allow_metal = nci_types is None or bool(nci_types & {"cation_lp", "ionic"})

    if sidechain_nodes:
        a_pos = np.array([g.nodes[u]["position"] for u in anchor_nodes], dtype=float)
        s_pos = np.array([g.nodes[v]["position"] for v in sidechain_nodes], dtype=float)
        dmat = np.linalg.norm(a_pos[:, None, :] - s_pos[None, :, :], axis=-1)
        # Real covalent protein-ligand attachments (heavy non-metal <= 2.00 A, e.g. Cys12 SG-C)
        ci_i, cj_i = np.where((dmat > 0.8) & (dmat <= 2.00))
        for li, sj in zip(ci_i.tolist(), cj_i.tolist(), strict=False):
            u, v = anchor_nodes[li], sidechain_nodes[sj]
            if g.nodes[v].get("atom_name") == "_ANCHOR":
                continue
            eu, ev = g.nodes[u]["symbol"], g.nodes[v]["symbol"]
            if eu != "H" and ev != "H" and eu not in METAL_ELEMENTS and not g.has_edge(u, v):
                g.add_edge(u, v, bond_order=1.0)
                rk = g.nodes[v].get("res_key")
                if rk is not None:
                    covalent_res_keys.add(rk)
        if detect_ncis:
            best_per_res: dict[tuple[tuple[str, int, str], int], tuple[float, int, int]] = {}
            ii, jj = np.where((dmat > 1.35) & (dmat <= max(nci_cutoff, 3.6)))
            for li, sj in zip(ii.tolist(), jj.tolist(), strict=False):
                u, v = anchor_nodes[li], sidechain_nodes[sj]
                if g.has_edge(u, v):
                    continue
                d = float(dmat[li, sj])
                eu, ev = g.nodes[u]["symbol"], g.nodes[v]["symbol"]
                rv = g.nodes[v].get("resname", "")
                is_metal = allow_metal and eu in METAL_ELEMENTS and ev in _POLAR_ELEMS and d <= 2.60
                is_hbond = allow_hb and d > 2.00 and eu in _HBOND_ELEMS and ev in _HBOND_ELEMS and d <= nci_cutoff
                is_salt = (
                    allow_salt
                    and d > 2.00
                    and g.nodes[v].get("atom_name") not in BACKBONE_ATOMS
                    and (
                        (eu == "N" and ev == "O" and rv in _IONIC_NEG_RES)
                        or (eu == "O" and ev == "N" and rv in _IONIC_POS_RES)
                    )
                    and d <= 3.6
                )
                is_halogen = allow_halogen and d > 2.00 and eu in _HALOGEN_ELEMS and ev in _HBOND_ELEMS and d <= 3.4
                if not (is_metal or is_hbond or is_salt or is_halogen):
                    continue
                rk = g.nodes[v].get("res_key")
                if rk is None:
                    continue
                key_p = (rk, u)
                prev = best_per_res.get(key_p)
                if prev is None or d < prev[0]:
                    best_per_res[key_p] = (d, u, v)
            for (rk, _u), (_d, u, v) in best_per_res.items():
                g.add_edge(u, v, bond_order=0.0, NCI=True)
                nci_res_keys.add(rk)

    if detect_ncis and water_nodes:
        a_pos = np.array([g.nodes[u]["position"] for u in anchor_nodes], dtype=float)
        w_pos = np.array([g.nodes[v]["position"] for v in water_nodes], dtype=float)
        dmat_w = np.linalg.norm(a_pos[:, None, :] - w_pos[None, :, :], axis=-1)
        for wj, w_nid in enumerate(water_nodes):
            hits: list[tuple[float, int]] = []
            for li, u in enumerate(anchor_nodes):
                d = float(dmat_w[li, wj])
                eu = g.nodes[u]["symbol"]
                if (allow_metal and eu in METAL_ELEMENTS and 1.6 <= d <= 2.60) or (
                    allow_hb and eu in _HBOND_ELEMS and 2.1 <= d <= 3.25
                ):
                    hits.append((d, u))
            hits.sort()
            for _d, u in hits[:2]:
                if not g.has_edge(u, w_nid):
                    g.add_edge(u, w_nid, bond_order=0.0, NCI=True)

    anchor_set = set(anchor_nodes)
    scoped_ligs = [u for u in ligand_nodes if u in anchor_set]
    scoped_ions = [v for v in ion_nodes if v in anchor_set]
    if detect_ncis and allow_metal and scoped_ligs and scoped_ions:
        l_pos = np.array([g.nodes[u]["position"] for u in scoped_ligs], dtype=float)
        i_pos = np.array([g.nodes[v]["position"] for v in scoped_ions], dtype=float)
        dmat_mi = np.linalg.norm(l_pos[:, None, :] - i_pos[None, :, :], axis=-1)
        ii, jj = np.where((dmat_mi > 1.35) & (dmat_mi <= 2.60))
        for li, ij in zip(ii.tolist(), jj.tolist(), strict=False):
            u, v = scoped_ligs[li], scoped_ions[ij]
            if not g.has_edge(u, v) and g.nodes[u]["symbol"] in _POLAR_ELEMS and g.nodes[v]["symbol"] in METAL_ELEMENTS:
                g.add_edge(u, v, bond_order=0.0, NCI=True)

    return covalent_res_keys, nci_res_keys


def build_protein_graph(
    protein: ProteinData,
    *,
    show_ligands: bool = True,
    pocket: bool | float = False,
    sidechains: str | None = None,
    pocket_waters: bool = False,
    detect_ncis: bool = False,
    nci_types: frozenset[str] | None = None,
    focus_ligand: str | None = None,
    ribbon_anchors: dict[tuple[str, int, str], np.ndarray] | None = None,
    pocket_cutoff: float = 4.0,
    nci_cutoff: float = 3.35,
    extra_pocket_coords: np.ndarray | None = None,
) -> ProteinGraph:
    """Build a compact native ``xyzrender`` graph for ligands, metals, waters & pocket side chains.

    Only atoms rendered atomistically enter the graph (typically 30-250 atoms
    instead of 2,000-20,000), keeping painting and GIF frames fast while giving
    ligands and interacting pocket side chains native sphere/tube/outline/NCI
    rendering.
    """
    g = nx.Graph()
    next_id = 0
    ligand_nodes: list[int] = []
    focused_lig_nodes: list[int] = []
    ion_nodes: list[int] = []
    sidechain_nodes: list[int] = []

    def _add_atom(elem: str, pos: np.ndarray, **attrs) -> int:
        nonlocal next_id
        nid = next_id
        next_id += 1
        e = elem.strip().capitalize() or "C"
        g.add_node(
            nid,
            symbol=e,
            atomic_number=DATA.s2n.get(e, 6),
            position=tuple(float(v) for v in pos),
            **attrs,
        )
        return nid

    has_specific_focus = bool(focus_ligand and focus_ligand.strip().lower() != "ligand")

    # 1. Ligands (keep all ligands; non-focused bystanders are demoted softly in workflow)
    lig_coords_list: list[np.ndarray] = []
    base_focus_parts: list[np.ndarray] = []
    if show_ligands:
        for lig in protein.ligands:
            local_ids: list[int] = []
            is_focused = has_specific_focus and matches_ligand_filter(lig.chain, lig.resname, focus_ligand or "")
            for idx_a in range(len(lig.elements)):
                nid = _add_atom(
                    lig.elements[idx_a],
                    lig.coords[idx_a],
                    protein_role="ligand",
                    resname=lig.resname,
                    chain=lig.chain,
                    resseq=lig.resseq,
                    atom_name=lig.atom_names[idx_a],
                )
                local_ids.append(nid)
                ligand_nodes.append(nid)
                if is_focused:
                    focused_lig_nodes.append(nid)
            for i, j, order in lig.bonds:
                if 0 <= i < len(local_ids) and 0 <= j < len(local_ids):
                    g.add_edge(local_ids[i], local_ids[j], bond_order=float(order))
            if len(lig.coords):
                lig_coords_list.append(lig.coords)
                if is_focused:
                    base_focus_parts.append(lig.coords)

    # 2. Metal & counterions (evaluate proximity against immutable base focus targets)
    unfocused_metal_ions: list[tuple[int, np.ndarray]] = []
    for ion in protein.ions:
        nid = _add_atom(
            ion.element,
            ion.position,
            protein_role="ion",
            resname=ion.resname,
            chain=ion.chain,
            resseq=ion.resseq,
        )
        ion_nodes.append(nid)
        if ion.element in METAL_ELEMENTS:
            lig_coords_list.append(ion.position[None, :])
            is_ion_focus = has_specific_focus and matches_ligand_filter(ion.chain, ion.resname, focus_ligand or "")
            if is_ion_focus:
                base_focus_parts.append(ion.position[None, :])
                focused_lig_nodes.append(nid)
            elif has_specific_focus:
                unfocused_metal_ions.append((nid, ion.position))

    focus_coords_list: list[np.ndarray] = list(base_focus_parts)
    if has_specific_focus and base_focus_parts and unfocused_metal_ions:
        base_focus_ref = np.vstack(base_focus_parts)
        for nid, pos in unfocused_metal_ions:
            if float(np.linalg.norm(base_focus_ref - pos, axis=1).min()) <= 4.5:
                focus_coords_list.append(pos[None, :])
                focused_lig_nodes.append(nid)

    use_focus_scope = has_specific_focus and bool(focus_coords_list)
    if has_specific_focus and not use_focus_scope:
        logger.warning(
            "Protein focus target %r did not match any ligand or metal ion; focusing all ligands", focus_ligand
        )
    anchor_coords = (
        np.vstack(focus_coords_list)
        if use_focus_scope
        else (np.vstack(lig_coords_list) if lig_coords_list else np.zeros((0, 3), dtype=float))
    )
    if extra_pocket_coords is not None and len(extra_pocket_coords) > 0:
        if len(anchor_coords) == 0:
            anchor_coords = extra_pocket_coords
        elif not use_focus_scope:
            anchor_coords = np.vstack([anchor_coords, extra_pocket_coords])
        else:
            dists = np.linalg.norm(extra_pocket_coords[:, None, :] - anchor_coords[None, :, :], axis=2).min(axis=1)
            near = extra_pocket_coords[dists <= 10.0]
            if len(near) > 0:
                anchor_coords = np.vstack([anchor_coords, near])
    metal_ion_nodes = [n for n in ion_nodes if g.nodes[n]["symbol"] in METAL_ELEMENTS]
    anchor_nodes = focused_lig_nodes if use_focus_scope else (ligand_nodes + metal_ion_nodes)
    polar_anchor_coords = (
        np.array(
            [
                g.nodes[u]["position"]
                for u in anchor_nodes
                if g.nodes[u]["symbol"] in _HBOND_ELEMS
                or g.nodes[u]["symbol"] in METAL_ELEMENTS
                or g.nodes[u]["symbol"] in _HALOGEN_ELEMS
            ],
            dtype=float,
        )
        if anchor_nodes
        else np.zeros((0, 3), dtype=float)
    )

    # 3. Pocket & explicit sidechains
    explicit_keys = parse_residue_selector(sidechains, protein) if sidechains else set()
    cutoff = float(pocket) if isinstance(pocket, (int, float)) and not isinstance(pocket, bool) else pocket_cutoff
    nci_only_mode = bool(detect_ncis and not pocket and not explicit_keys and len(anchor_coords) > 0)
    selected_keys = (
        _select_pocket_keys(protein, anchor_coords, cutoff, explicit_keys)
        if (pocket or nci_only_mode)
        else set(explicit_keys)
    )

    candidate_labels: list[tuple[tuple[str, int, str], np.ndarray, str]] = []
    if selected_keys:
        for res_list in protein.chains.values():
            for r in res_list:
                if r.key not in selected_keys:
                    continue
                include_bb = r.resname == "GLY"
                if not include_bb and len(polar_anchor_coords) > 0:
                    for b_nm in ("N", "O"):
                        if (
                            b_nm in r.atoms
                            and float(np.linalg.norm(polar_anchor_coords - r.atoms[b_nm], axis=1).min()) <= nci_cutoff
                        ):
                            include_bb = True
                            break
                atom_to_node: dict[str, int] = {}
                tip_pos = r.ca
                max_ca_d = -1.0
                keep_bb_atoms = {"CA", "N"} if r.resname in ("PRO", "HYP") else {"CA"}
                anchor_pt = ribbon_anchors.get(r.key) if ribbon_anchors is not None else None
                replace_ca_with_anchor = anchor_pt is not None and not include_bb and r.resname not in ("PRO", "HYP")
                for aname, coord in r.atoms.items():
                    elem = r.elements.get(aname, "C")
                    if elem == "H" or (not include_bb and aname in BACKBONE_ATOMS and aname not in keep_bb_atoms):
                        continue
                    pos_use = (
                        anchor_pt if (aname == "CA" and replace_ca_with_anchor and anchor_pt is not None) else coord
                    )
                    nid = _add_atom(
                        elem,
                        pos_use,
                        protein_role="sidechain",
                        resname=r.resname,
                        chain=r.chain,
                        resseq=r.resseq,
                        res_key=r.key,
                        atom_name=aname,
                    )
                    atom_to_node[aname] = nid
                    sidechain_nodes.append(nid)
                    if r.ca is not None:
                        d_ca = float(np.linalg.norm(coord - r.ca))
                        if d_ca > max_ca_d:
                            max_ca_d = d_ca
                            tip_pos = coord
                for u, v, order in _residue_bonds(r, atom_to_node):
                    g.add_edge(u, v, bond_order=float(order))
                # Connect backbone-retained / Proline sidechains cleanly to the smoothed ribbon centerline
                if (
                    anchor_pt is not None
                    and not replace_ca_with_anchor
                    and "CA" in atom_to_node
                    and r.ca is not None
                    and float(np.linalg.norm(anchor_pt - r.ca)) > 0.20
                ):
                    stem_id = _add_atom(
                        "C",
                        anchor_pt,
                        protein_role="sidechain",
                        resname=r.resname,
                        chain=r.chain,
                        resseq=r.resseq,
                        res_key=r.key,
                        atom_name="_ANCHOR",
                    )
                    sidechain_nodes.append(stem_id)
                    g.add_edge(stem_id, atom_to_node["CA"], bond_order=1.0)
                if tip_pos is not None:
                    candidate_labels.append((r.key, tip_pos.copy(), r.label))

    # 4. Waters
    water_nodes: list[int] = []
    if pocket_waters and len(polar_anchor_coords) > 0:
        for w in protein.waters:
            if float(np.linalg.norm(polar_anchor_coords - w.position, axis=1).min()) <= min(nci_cutoff, 3.25):
                water_nodes.append(_add_atom("O", w.position, protein_role="water", resname="HOH", chain=w.chain))

    # 5. Covalent links & NCI edges
    covalent_res_keys, nci_res_keys = _add_pocket_ncis(
        g,
        anchor_nodes,
        ligand_nodes,
        ion_nodes,
        sidechain_nodes,
        water_nodes,
        detect_ncis=detect_ncis,
        nci_cutoff=nci_cutoff,
        nci_types=nci_types,
    )
    contact_keys = covalent_res_keys | nci_res_keys

    if nci_only_mode:
        drop_nodes = [n for n in sidechain_nodes if g.nodes[n].get("res_key") not in contact_keys]
        if drop_nodes:
            g.remove_nodes_from(drop_nodes)
            node_map = {old: idx for idx, old in enumerate(sorted(g.nodes()))}
            g = nx.relabel_nodes(g, node_map, copy=True)
            ligand_nodes = [node_map[n] for n in ligand_nodes if n in node_map]
            focused_lig_nodes = [node_map[n] for n in focused_lig_nodes if n in node_map]
            ion_nodes = [node_map[n] for n in ion_nodes if n in node_map]
            sidechain_nodes = [node_map[n] for n in sidechain_nodes if n in node_map]
            candidate_labels = [(rk, pt, lbl) for rk, pt, lbl in candidate_labels if rk in contact_keys]

    # When detect_ncis=True, focus labels on interacting + explicit residues;
    # when detect_ncis=False, covalent bonds alone must not hide other pocket labels.
    label_keys = (contact_keys | explicit_keys) if detect_ncis else explicit_keys
    if label_keys:
        kept_labels = [(rk, pt, lbl) for rk, pt, lbl in candidate_labels if rk in label_keys]
    else:
        kept_labels = candidate_labels
    pocket_labels = [(pt, lbl) for _rk, pt, lbl in kept_labels]
    pocket_label_keys = tuple(rk for rk, _pt, _lbl in kept_labels)

    # Populate aromatic_rings on the covalent graph so dashed 1.5 bonds render inside aromatic rings
    cov_edges = [(u, v) for u, v, d in g.edges(data=True) if not d.get("NCI") and 1.3 < d.get("bond_order", 1.0) < 1.7]
    if cov_edges:
        arom_g = nx.Graph(cov_edges)
        g.graph["aromatic_rings"] = [set(cyc) for cyc in nx.minimum_cycle_basis(arom_g) if len(cyc) in (5, 6)]
    else:
        g.graph["aromatic_rings"] = []

    base_focus = (
        focused_lig_nodes
        if use_focus_scope
        else (ligand_nodes or [n for n in ion_nodes if g.nodes[n]["symbol"] in METAL_ELEMENTS])
    )
    focus_nodes = base_focus + sidechain_nodes
    focus_lig_out = base_focus if focus_ligand else []
    return ProteinGraph(
        graph=g,
        pocket_labels=pocket_labels,
        ligand_nodes=tuple(ligand_nodes),
        sidechain_nodes=tuple(sidechain_nodes),
        focus_nodes=tuple(focus_nodes),
        focus_ligand_nodes=tuple(focus_lig_out),
        _pocket_label_keys=pocket_label_keys,
    )


# ---------------------------------------------------------------------------
# Input preparation & scene workflow policy
# ---------------------------------------------------------------------------


def resolve_protein_nci_opts(
    mol: Molecule,
    detect_nci: bool | str | list[str],
) -> tuple[bool, frozenset[str] | None]:
    """Validate *detect_nci* via ``resolve_nci_types`` and merge with any load-time protein NCI flag."""
    if detect_nci is not False:
        from xyzrender.nci_filter import resolve_nci_types

        return True, resolve_nci_types(detect_nci)
    if mol.protein is not None and mol._nci_detect:
        return True, mol._nci_types
    return False, None


def resolve_protein_pre_config(
    focus: bool | str | None,
    protein_style: str | None,
    config: str | Mapping[str, Any] | RenderConfig,
    *,
    is_protein: bool = True,
) -> tuple[str | None, str]:
    """Resolve protein focus target and ribbon style before graph assembly.

    Avoids redundant config file reads on small-molecule renders or when both
    *focus* and *protein_style* are already explicitly supplied.
    """
    cfg_focus: str | None = None
    cfg_style: str = "cartoon"
    if is_protein and (focus is None or protein_style is None):
        from xyzrender.types import RenderConfig as _RenderConfig

        if isinstance(config, _RenderConfig):
            cfg_focus = config.protein_focus
            cfg_style = config.protein_style
        else:
            from xyzrender.config import load_config

            raw = load_config(config, merge_defaults=False)
            raw_focus = raw.get("protein_focus")
            raw_style = raw.get("protein_style")
            cfg_focus = raw_focus if isinstance(raw_focus, str) else None
            cfg_style = raw_style if isinstance(raw_style, str) else "cartoon"
    if focus is True:
        eff_focus: str | None = "ligand"
    elif focus is False:
        eff_focus = None
    elif isinstance(focus, str):
        eff_focus = focus
    else:
        eff_focus = cfg_focus
    eff_style = protein_style if protein_style is not None else cfg_style
    return eff_focus, eff_style


def overlay_pocket_coords(
    mol: Molecule,
    overlay_mols: list[Molecule] | None,
    *,
    explicit_align: bool,
) -> np.ndarray | None:
    """Collect raw receptor-frame coordinates of docked small-molecule overlays for pocket discovery."""
    if mol.protein is None or not overlay_mols or explicit_align:
        return None
    pts: list[np.ndarray] = []
    for ov in overlay_mols:
        if ov.protein is None and len(ov.graph) > 0:
            ov_pos = np.array([d["position"] for _, d in ov.graph.nodes(data=True)], dtype=float)
            if ov.oriented and mol._protein_pose is not None:
                ov_pos = mol._protein_pose.inverse().points(ov_pos)
            pts.append(ov_pos)
    return np.vstack(pts) if pts else None


def build_protein_molecule(
    mol: Molecule,
    prot: ProteinOptions,
    *,
    focus: str | None = None,
    protein_style: str = "cartoon",
    extra_pocket_coords: np.ndarray | None = None,
) -> Molecule:
    """Populate the native atomistic graph on a copy of a protein :class:`Molecule` before source styling."""
    from xyzrender.colors import resolve_color
    from xyzrender.protein import protein_ribbon_anchors

    assert mol.protein is not None
    anchors = protein_ribbon_anchors(mol.protein, style=protein_style)
    pg = build_protein_graph(
        mol.protein,
        show_ligands=prot.show_ligands,
        pocket=prot.pocket,
        sidechains=prot.sidechains,
        pocket_waters=prot.pocket_waters,
        detect_ncis=prot.detect_nci,
        nci_types=prot.nci_types,
        focus_ligand=focus,
        ribbon_anchors=anchors,
        extra_pocket_coords=extra_pocket_coords,
    )
    if prot.ligand_color is not None and pg.ligand_nodes:
        lig_hex = resolve_color(prot.ligand_color)
        color_targets = (
            pg.focus_ligand_nodes
            if (focus and focus.strip().lower() != "ligand" and pg.focus_ligand_nodes)
            else pg.ligand_nodes
        )
        for nid in color_targets:
            if nid in pg.graph and pg.graph.nodes[nid]["symbol"] == "C":
                pg.graph.nodes[nid]["file_color"] = lig_hex
    if mol._protein_pose is not None and len(pg.graph) > 0:
        mol._protein_pose.apply(pg.graph)
    out = copy.copy(mol)
    out.graph = pg.graph
    out.protein = replace(
        mol.protein,
        pocket_labels=pg.pocket_labels,
        _pocket_label_keys=pg._pocket_label_keys,
        ligand_nodes=pg.ligand_nodes,
        sidechain_nodes=pg.sidechain_nodes,
        focus_nodes=pg.focus_nodes,
        focus_ligand_nodes=pg.focus_ligand_nodes,
    )
    out._source_frame = None
    return out


def prepare_protein_inputs(
    mol: Molecule,
    *,
    config: str | Mapping[str, Any] | RenderConfig,
    focus: bool | str | None,
    protein_style: str | None,
    pocket: bool | float,
    sidechains: str | None,
    ligand_color: str | None,
    pocket_waters: bool,
    show_ligands: bool,
    detect_nci: bool | str | list[str],
    pocket_labels: bool | None,
    overlay_mols: list[Molecule] | None,
    explicit_align: bool,
) -> tuple[Molecule, str | None, ProteinOptions]:
    """Validate pocket cutoff, resolve protein options, and build native protein graph if applicable."""
    if isinstance(pocket, (int, float)) and not isinstance(pocket, bool) and (not np.isfinite(pocket) or pocket <= 0):
        raise ValueError("pocket cutoff must be finite and > 0 Å")
    eff_focus, eff_protein_style = resolve_protein_pre_config(
        focus, protein_style, config, is_protein=mol.protein is not None
    )
    eff_detect_nci, prot_nci_types = resolve_protein_nci_opts(mol, detect_nci)
    prot_opts = ProteinOptions(
        pocket=pocket,
        sidechains=sidechains,
        ligand_color=ligand_color,
        pocket_waters=pocket_waters,
        show_ligands=show_ligands,
        detect_nci=eff_detect_nci,
        nci_types=prot_nci_types,
        pocket_labels=pocket_labels,
    )
    if mol.protein is not None:
        mol = build_protein_molecule(
            mol,
            prot_opts,
            focus=eff_focus,
            protein_style=eff_protein_style,
            extra_pocket_coords=overlay_pocket_coords(mol, overlay_mols, explicit_align=explicit_align),
        )
    return mol, eff_focus, prot_opts


def _protein_tube_region_config(cfg: RenderConfig) -> RenderConfig:
    """Build sleek tube style config for pocket side chains and non-focused bystander ligands."""
    from xyzrender.config import build_config

    if cfg.atom_scale > 0.3:
        from xyzrender.colors import resolve_color

        sc_base = build_config("tube")
        out_w = cfg.bond_outline_width if cfg.bond_outline_width > 0 else sc_base.bond_outline_width * 0.75
        out_col = cfg.bond_outline_color if cfg.bond_outline_width > 0 else resolve_color(cfg.protein_outline_color)
        return replace(
            sc_base,
            bond_width=sc_base.bond_width * 0.72,
            bond_orders=False,
            gradient=cfg.gradient,
            bond_gradient=bool(sc_base.bond_gradient and cfg.gradient),
            bond_outline_width=out_w,
            bond_outline_color=out_col,
            nci_color=cfg.nci_color,
            fog=cfg.fog,
            fog_strength=cfg.fog_strength,
            background=cfg.background,
            style_regions=[],
        )
    return replace(
        cfg,
        atom_scale=cfg.atom_scale * 0.65,
        bond_width=cfg.bond_width * 0.72,
        style_regions=[],
    )


def demote_bystander_nodes(
    graph: nx.Graph,
    cfg: RenderConfig,
    opacity_nodes: Sequence[int],
    tube_nodes: Sequence[int],
) -> None:
    """Soften bystander ligands/ions (0.55 opacity on atoms & bonds) and apply tube style."""
    for nid in opacity_nodes:
        if nid in graph:
            prev = graph.nodes[nid].get("structure_opacity")
            graph.nodes[nid]["structure_opacity"] = (
                min(float(prev), _BYSTANDER_OPACITY) if prev is not None else _BYSTANDER_OPACITY
            )
    if tube_nodes:
        from xyzrender.types import StyleRegion

        cfg.style_regions = [
            StyleRegion(indices=list(tube_nodes), config=_protein_tube_region_config(cfg)),
            *cfg.style_regions,
        ]


def apply_protein_workflow(
    mol: Molecule,
    cfg: RenderConfig,
    prot: ProteinOptions,
    *,
    has_overlay: bool = False,
) -> Molecule:
    """Attach protein metadata, cartoon-matched sidechain coloring, and bystander tube demotion."""
    pdata = mol.protein
    assert pdata is not None
    rmol = mol
    lig_nodes = list(pdata.ligand_nodes)
    sc_nodes = list(pdata.sidechain_nodes)
    ion_nodes = [nid for nid, d in rmol.graph.nodes(data=True) if d.get("protein_role") == "ion"]

    has_specific_focus = bool(cfg.protein_focus and cfg.protein_focus.strip().lower() != "ligand")
    foc_lig_set = set(pdata.focus_ligand_nodes) if (has_specific_focus and pdata.focus_ligand_nodes) else set()
    bystander_lig_nodes = (
        [nid for nid in lig_nodes if nid in rmol.graph and nid not in foc_lig_set] if foc_lig_set else []
    )
    bystander_ion_nodes = [nid for nid in ion_nodes if nid not in foc_lig_set] if foc_lig_set else []
    if sc_nodes:
        from xyzrender.colors import Color, get_color
        from xyzrender.protein import protein_residue_colors

        res_colors = protein_residue_colors(
            pdata,
            cfg.protein_color or "auto",
            cfg.cmap_palette,
            protein_colors=cfg.protein_colors,
        )
        for nid in sc_nodes:
            if nid not in rmol.graph or rmol.graph.nodes[nid].get("file_color"):
                continue
            rk = rmol.graph.nodes[nid].get("res_key")
            rc_hex = res_colors.get(rk)
            if not rc_hex:
                continue
            sym = rmol.graph.nodes[nid].get("symbol", "C")
            if sym == "C":
                rmol.graph.nodes[nid]["file_color"] = rc_hex
            elif cfg.sidechain_blend:
                cpk = get_color(DATA.s2n.get(sym, 0), cfg.color_overrides)
                rmol.graph.nodes[nid]["file_color"] = cpk.blend(Color.from_hex(rc_hex), 0.50).hex

    # Sleek tube style for pocket sidechains & non-focused bystander ligands (including apo + docked overlay / metals)
    has_hero = bool(lig_nodes or ion_nodes or has_overlay)
    tube_nodes = [*sc_nodes, *bystander_lig_nodes] if has_hero else []
    demote_bystander_nodes(rmol.graph, cfg, (*bystander_lig_nodes, *bystander_ion_nodes), tube_nodes)
    cfg.protein_data = pdata
    if rmol._protein_pose is not None and cfg.protein_pose is None:
        cfg.protein_pose = rmol._protein_pose
    if prot.pocket_labels is not None:
        cfg.protein_pocket_labels = prot.pocket_labels
    return rmol


def prune_protein_metadata(
    protein: ProteinData,
    filtered: nx.Graph,
    node_map: Mapping[int, int],
) -> ProteinData:
    """Remap protein node indices and prune pocket labels after atom filtering."""
    surviving_sc_keys = {
        d["res_key"] for _, d in filtered.nodes(data=True) if d.get("protein_role") == "sidechain" and "res_key" in d
    }
    if not surviving_sc_keys:
        pruned_labels: list[tuple[np.ndarray, str]] = []
        pruned_keys: tuple[tuple[str, int, str], ...] = ()
    elif len(protein._pocket_label_keys) == len(protein.pocket_labels):
        kept = [
            (rk, entry)
            for rk, entry in zip(protein._pocket_label_keys, protein.pocket_labels, strict=True)
            if rk in surviving_sc_keys
        ]
        pruned_keys = tuple(rk for rk, _ in kept)
        pruned_labels = [entry for _, entry in kept]
    else:
        surviving_res = [r for ch_res in protein.chains.values() for r in ch_res if r.key in surviving_sc_keys]
        pruned_labels = [
            (pt, lbl)
            for pt, lbl in protein.pocket_labels
            if any(
                r.label == lbl and any(np.allclose(pt, c, atol=1e-4) for c in r.atoms.values()) for r in surviving_res
            )
        ]
        pruned_keys = ()
    return replace(
        protein,
        pocket_labels=pruned_labels,
        _pocket_label_keys=pruned_keys,
        ligand_nodes=tuple(node_map[n] for n in protein.ligand_nodes if n in node_map),
        sidechain_nodes=tuple(node_map[n] for n in protein.sidechain_nodes if n in node_map),
        focus_nodes=tuple(node_map[n] for n in protein.focus_nodes if n in node_map),
        focus_ligand_nodes=tuple(node_map[n] for n in protein.focus_ligand_nodes if n in node_map),
    )


def align_protein_reference(
    rmol: Molecule,
    cfg: RenderConfig,
    ref_path: Path,
    ref_mol: Molecule | None,
) -> bool:
    """Handle ``--ref`` alignment/saving for protein primary models.

    Returns ``True`` when handled completely; ``False`` to fall through to
    ordinary atom-graph reference alignment.
    """
    from xyzrender.align import REFERENCE_VIEW, apply_view, prepare_view

    assert rmol.protein is not None
    if not ref_path.is_file():
        if len(rmol.graph) == 0:
            msg = (
                "--ref cannot save a new reference XYZ for an apo protein without atoms; "
                "pass an existing protein file as --ref or use --overlay"
            )
            raise ValueError(msg)
        prepare_view(rmol, cfg, REFERENCE_VIEW)
        rmol.to_xyz(ref_path, title="xyzrender orientation reference")
        return True
    if ref_mol is None:
        msg = f"Existing reference file {ref_path} must be loaded before _apply_reference()"
        raise ValueError(msg)
    if ref_mol.protein is not None:
        if rmol.oriented:
            logger.warning("ref overrides existing orientation (ref file %s exists)", ref_path)
        target_pose = align_protein_overlay(ref_mol.protein, ref_mol._protein_pose, rmol.protein)
        delta_pose = rmol._protein_pose.inverse().then(target_pose) if rmol._protein_pose is not None else target_pose
        apply_view(rmol, cfg, delta_pose)
        return True
    if len(rmol.graph) == 0:
        msg = (
            f"--ref: cannot align apo protein {rmol.protein.name!r} to non-protein reference {ref_path}; "
            "pass a protein PDB/mmCIF reference"
        )
        raise ValueError(msg)
    return False


def protein_rot_pivot(rmol: Molecule, cfg: RenderConfig) -> np.ndarray | None:
    """Return the camera rotation pivot for a protein scene (active focus or C-alpha centroid)."""
    if cfg.protein_data is None:
        return None
    if cfg.protein_focus:
        f_pts = [rmol.graph.nodes[n]["position"] for n in cfg.protein_data.active_focus_nodes() if n in rmol.graph]
        if f_pts:
            return np.mean(f_pts, axis=0)
    ca = transform_protein_points(cfg.protein_data.all_ca_positions(), cfg.protein_pose)
    return ca.mean(axis=0) if len(ca) > 0 else None


def append_overlay_focus_nodes(
    cfg: RenderConfig,
    merged: nx.Graph,
    mol2_nodes: Sequence[int],
) -> None:
    """Extend protein ``focus_nodes`` with nearby overlay components (ignoring distant cofactors)."""
    if cfg.protein_data is None or not mol2_nodes or not (cfg.protein_focus or cfg.protein_data.focus_nodes):
        return
    existing = [n for n in cfg.protein_data.focus_nodes if n in merged]
    if not existing:
        keep = list(mol2_nodes)
    else:
        ref_ids = [n for n in (cfg.protein_data.focus_ligand_nodes or existing) if n in merged]
        ref_pts = np.array([merged.nodes[n]["position"] for n in ref_ids], dtype=float)
        keep = []
        sub = merged.subgraph(mol2_nodes)
        for comp in nx.connected_components(sub):
            c_pts = np.array([merged.nodes[n]["position"] for n in comp], dtype=float)
            if float(np.linalg.norm(c_pts[:, None, :] - ref_pts[None, :, :], axis=2).min()) <= 10.0:
                keep.extend(sorted(comp))
    if keep:
        cfg.protein_data = replace(cfg.protein_data, focus_nodes=(*cfg.protein_data.focus_nodes, *keep))


def apply_protein_overlay(
    rmol: Molecule,
    cfg: RenderConfig,
    overlay_mol: Molecule,
    ov_slot: OverlayConfig,
    ov_idx: int,
    raw_col: str | None,
    *,
    view_pose: RigidTransform | None,
    merged: nx.Graph,
    show_ligands: bool,
    single_overlay: bool,
) -> nx.Graph:
    """Align and merge a secondary protein onto *rmol*, updating ``cfg.overlay_proteins``."""
    from xyzrender.appearance import capture_hydrogen_visibility
    from xyzrender.config import resolve_protein_color_spec, validate_gradient
    from xyzrender.overlay import merge_graphs
    from xyzrender.protein import VALID_PROTEIN_COLOR_MODES, resolve_protein_palette

    assert rmol.protein is not None
    assert overlay_mol.protein is not None
    ov_prot = overlay_mol.protein
    cand_col = raw_col if raw_col is not None else ov_slot.color
    if cand_col is not None:
        ov_slot.color = resolve_protein_color_spec(cand_col, field_name="overlay_color")

    if cfg.auto_align:
        ov_pose = align_protein_overlay(rmol.protein, cfg.protein_pose, ov_prot)
    elif overlay_mol._protein_pose is not None:
        ov_pose = overlay_mol._protein_pose.then(view_pose) if view_pose is not None else overlay_mol._protein_pose
    elif not overlay_mol.oriented:
        ov_pose = cfg.protein_pose
    else:
        ov_pose = view_pose

    cfg.overlay_proteins.append((ov_prot, ov_pose, ov_slot))

    g2 = copy.deepcopy(overlay_mol.graph)
    g2_is_raw = False
    if len(g2) == 0 and ((show_ligands and ov_prot.ligands) or ov_prot.ions):
        g2 = build_protein_graph(ov_prot, show_ligands=show_ligands, pocket=False, detect_ncis=False).graph
        g2_is_raw = True

    if len(g2) > 0:
        capture_hydrogen_visibility(g2, cfg)
        pos2 = np.array([g2.nodes[n]["position"] for n in g2.nodes()], dtype=float)
        if not g2_is_raw and overlay_mol._protein_pose is not None:
            pos2 = overlay_mol._protein_pose.inverse().points(pos2)
        aligned2 = ov_pose.points(pos2) if ov_pose is not None else pos2
        col_norm = ov_slot.color.strip() if ov_slot.color is not None else None
        is_prot_mode = col_norm is not None and (
            col_norm.lower() in VALID_PROTEIN_COLOR_MODES
            or resolve_protein_palette(col_norm) is not None
            or "," in col_norm
        )
        merge_ov = replace(ov_slot, color=None) if is_prot_mode else ov_slot
        has_c = any(d.get("symbol") == "C" for _, d in g2.nodes(data=True))
        merged = merge_graphs(
            merged,
            g2,
            aligned2,
            replace(cfg, overlay=merge_ov),
            molecule_index=ov_idx,
            carbon_only_color=has_c,
        )
        mol2_nodes = [nid for nid, d in merged.nodes(data=True) if d.get("molecule_index", 0) == ov_idx]
        if ov_slot.config is not None and mol2_nodes:
            from xyzrender.types import StyleRegion

            validate_gradient(ov_slot.config)
            cfg.style_regions = [*cfg.style_regions, StyleRegion(indices=mol2_nodes, config=ov_slot.config)]
        append_overlay_focus_nodes(cfg, merged, mol2_nodes)
        if (
            cfg.protein_focus
            and cfg.protein_focus.strip().lower() != "ligand"
            and cfg.protein_data is not None
            and cfg.protein_data.focus_nodes
        ):
            foc_now = set(cfg.protein_data.focus_nodes)
            ov_bystanders = [nid for nid in mol2_nodes if nid not in foc_now]
            if ov_bystanders:
                ov_byst_ligs = [nid for nid in ov_bystanders if merged.nodes[nid].get("protein_role") != "ion"]
                demote_bystander_nodes(merged, cfg, ov_bystanders, ov_byst_ligs)
    if single_overlay:
        cfg.overlay = ov_slot
    return merged


# ---------------------------------------------------------------------------
# Protein PCA camera, GIF pivot & surface / cavity helpers
# ---------------------------------------------------------------------------


def orient_pocket_toward_camera(pose: RigidTransform, ca_pts: np.ndarray) -> RigidTransform:
    """Ensure a ligand-focused PCA view looks into the open binding pocket (+Z) rather than through the protein back."""
    if len(ca_pts) == 0:
        return pose
    ca_rot = pose.points(ca_pts)
    if float(ca_rot[:, 2].mean()) > 0.0:
        flip_y = axis_angle_matrix(np.array([0.0, 1.0, 0.0]), 180.0)
        return RigidTransform(flip_y @ pose.rotation, pose.source_center, pose.target_center)
    return pose


def protein_pca_pose(
    protein: ProteinData,
    graph: nx.Graph,
    current_pose: RigidTransform | None,
    *,
    use_focus: bool = True,
    tilt_degrees: float | None = None,
) -> RigidTransform | None:
    """Compute a PCA camera pose for a protein (ligand-focused facing +Z when requested, else C-alpha)."""
    ca_pts = transform_protein_points(protein.all_ca_positions(), current_pose)
    fit_pts = np.zeros((0, 3), dtype=float)
    using_focus = False
    focus_ids = protein.focus_ligand_nodes or protein.active_focus_nodes()
    if use_focus and focus_ids:
        lig_pts = np.array(
            [graph.nodes[n]["position"] for n in focus_ids if n in graph],
            dtype=float,
        )
        if len(lig_pts) >= 3:
            fit_pts = lig_pts
            using_focus = True
    if len(fit_pts) < 3:
        fit_pts = ca_pts
    if len(fit_pts) < 3:
        return None
    pose = pca_transform(fit_pts)
    if using_focus:
        pose = orient_pocket_toward_camera(pose, ca_pts)
    if tilt_degrees is not None:
        tilt = axis_angle_matrix(np.array([1.0, 0.0, 0.0]), tilt_degrees)
        pose = RigidTransform(tilt @ pose.rotation, pose.source_center, pose.target_center)
    return pose


def protein_gif_pivot_and_clip(
    graph: nx.Graph,
    cfg: RenderConfig,
) -> tuple[np.ndarray, bool, float | None]:
    """Return ``(pivot, focused_protein, focus_clip_radius)`` for rotating protein GIFs."""
    assert cfg.protein_data is not None
    ca_pts = transform_protein_points(cfg.protein_data.all_ca_positions(), cfg.protein_pose)
    for ov_prot, ov_pose, _ in cfg.overlay_proteins:
        ov_ca = transform_protein_points(ov_prot.all_ca_positions(), ov_pose)
        if len(ov_ca) > 0:
            ca_pts = np.vstack([ca_pts, ov_ca]) if len(ca_pts) > 0 else ov_ca
    f_ids = list(cfg.protein_data.active_focus_nodes()) if cfg.protein_focus else []
    if f_ids:
        f_pts = np.array([graph.nodes[nid]["position"] for nid in f_ids if nid in graph], dtype=float)
        if len(f_pts) > 0:
            pivot = f_pts.mean(axis=0)
            clip_r = (
                float(np.linalg.norm(f_pts - pivot, axis=1).max()) + PROTEIN_FOCUS_PAD
            ) * PROTEIN_FOCUS_SURF_MARGIN + PROTEIN_FOCUS_SURF_PAD
            return pivot, True, clip_r
    if len(ca_pts) > 0:
        return ca_pts.mean(axis=0), False, None
    g_pos = np.array([d["position"] for _, d in graph.nodes(data=True)], dtype=float)
    return (g_pos.mean(axis=0) if len(g_pos) > 0 else np.zeros(3, dtype=float)), False, None


def resolve_protein_surface_target(
    spec: bool | str | list[int] | None,
    graph: nx.Graph,
    *,
    what: str = "surf",
) -> tuple[bool, tuple[int, ...] | None]:
    """Resolve a protein ``surf`` / ``void`` selector into ``(include_polymer, graph_indices)``."""
    from xyzrender.protein import VALID_PROTEIN_SURF_MODES
    from xyzrender.surfaces import resolve_surface_nodes

    if spec is False:
        return False, ()
    if spec is None or spec is True or spec == "":
        return True, None
    if isinstance(spec, str):
        include_polymer = False
        extra_nodes: set[int] = set()
        parts = [p.strip() for p in spec.split(",") if p.strip()]
        if not parts:
            return True, None
        for part in parts:
            low = part.lower()
            if low in VALID_PROTEIN_SURF_MODES:
                if what == "surf":
                    msg = (
                        f"surf: use --surf-color {low} (or surf_color={low!r}) "
                        f"instead of --surf {part}; --surf selects atoms "
                        f"(e.g. 'protein', 'ligand', a ligand resname, 'all', or indices)"
                    )
                else:
                    msg = (
                        f"{what}: {part!r} is a surface coloring mode, not an atom selector; "
                        f"--{what} selects atoms (e.g. 'protein', 'ligand', a ligand resname, 'all', or indices)"
                    )
                raise ValueError(msg)
            if low == "protein":
                include_polymer = True
            elif low in {"all", "*"}:
                include_polymer = True
                extra_nodes.update(
                    nid
                    for nid, d in graph.nodes(data=True)
                    if d.get("symbol") != "*" and not d.get("image") and d.get("protein_role") != "sidechain"
                )
            else:
                matched = resolve_surface_nodes(part, graph, what=what)
                if matched:
                    extra_nodes.update(matched)
        if include_polymer:
            extra_nodes = {nid for nid in extra_nodes if graph.nodes[nid].get("protein_role") != "sidechain"}
            return True, tuple(sorted(extra_nodes)) if extra_nodes else None
        if not extra_nodes:
            msg = f"{what}: selector {spec!r} matched no atoms in the render"
            raise ValueError(msg)
        return False, tuple(sorted(extra_nodes))
    return False, resolve_surface_nodes(spec, graph, what=what)


def _append_extra_surface_atoms(
    pos: np.ndarray,
    rad: np.ndarray,
    scalars: np.ndarray | None,
    graph: nx.Graph,
    indices: tuple[int, ...] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Append selected real graph atoms (e.g. ligands/ions) to posed polymer surface arrays."""
    if not indices:
        return pos, rad, scalars
    from xyzrender.surfaces import _surface_atom_arrays

    _, ex_pos, ex_rad = _surface_atom_arrays(graph, indices)
    if len(ex_pos) == 0:
        return pos, rad, scalars
    pos = np.vstack([pos, ex_pos]) if len(pos) > 0 else ex_pos
    rad = np.concatenate([rad, ex_rad]) if len(rad) > 0 else ex_rad
    if scalars is not None:
        scalars = np.concatenate([scalars, np.zeros(len(ex_pos), dtype=float)])
    return pos, rad, scalars


def protein_surf_arrays(
    cfg: RenderConfig,
    *,
    mode: str | None = None,
    cache: dict | None = None,
    graph: nx.Graph | None = None,
    extra_indices: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, str, tuple[float, float] | None]:
    """Return posed ``(pos, vdw, scalars, palette, scalar_range)`` for a protein surface."""
    from xyzrender.colors import DEFAULT_CMAP_PALETTE

    assert cfg.protein_data is not None
    cache_key = ("protein_surf", mode)
    if cache is not None and cache_key in cache:
        raw_pos, rad, scalars, palette, scalar_range = cache[cache_key]
    else:
        raw_pos, rad, scalars = cfg.protein_data.all_polymer_atoms(prop=mode)
        if mode == "hydrophobicity":
            palette = cfg.cmap_palette or _DEFAULT_HYDROPHOBICITY_PALETTE
            scalar_range = cfg.cmap_range or _HYDROPHOBICITY_RANGE
        else:
            scalars = None
            palette = cfg.cmap_palette or DEFAULT_CMAP_PALETTE
            scalar_range = cfg.cmap_range
        if cache is not None:
            cache[cache_key] = (raw_pos, rad, scalars, palette, scalar_range)
    pos = transform_protein_points(raw_pos, cfg.protein_pose)
    if graph is not None and extra_indices:
        pos, rad, scalars = _append_extra_surface_atoms(pos, rad, scalars, graph, extra_indices)
    return pos, rad, scalars, palette, scalar_range


def protein_focus_surf_bounds(
    graph: nx.Graph,
    cfg: RenderConfig,
) -> tuple[float, float, float, float] | None:
    """Return focused XY ray-cast bounds ``(x_min, x_max, y_min, y_max)`` for a protein pocket SES."""
    if not cfg.protein_focus or cfg.protein_data is None:
        return None
    f_ids = list(cfg.protein_data.active_focus_nodes())
    f_pts = np.array([graph.nodes[nid]["position"] for nid in f_ids if nid in graph], dtype=float)
    if len(f_pts) == 0:
        return None
    lo_xy = f_pts[:, :2].min(axis=0)
    hi_xy = f_pts[:, :2].max(axis=0)
    cx = 0.5 * float(lo_xy[0] + hi_xy[0])
    cy = 0.5 * float(lo_xy[1] + hi_xy[1])
    half_span = 0.5 * float(max(hi_xy[0] - lo_xy[0], hi_xy[1] - lo_xy[1])) + PROTEIN_FOCUS_PAD
    r = half_span * PROTEIN_FOCUS_SURF_MARGIN + PROTEIN_FOCUS_SURF_PAD
    return (cx - r, cx + r, cy - r, cy + r)


def protein_void_arrays(
    mol: Molecule,
    atoms: str | list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(positions, vdw_radii)`` for standalone :func:`xyzrender.compute_void` on protein inputs."""
    from xyzrender.surfaces import _surface_atom_arrays

    assert mol.protein is not None
    graph = mol.graph
    # Populate ligand/ion graph on demand when a non-polymer selector (e.g. "all", "6IC") is passed to raw load()
    needs_graph = atoms is not None and not (isinstance(atoms, str) and atoms.strip().lower() == "protein")
    if needs_graph and len(graph) == 0 and (mol.protein.ligands or mol.protein.ions):
        pg = build_protein_graph(mol.protein, show_ligands=True, pocket=False, detect_ncis=False)
        graph = pg.graph
        if mol._protein_pose is not None and len(graph) > 0:
            mol._protein_pose.apply(graph)
    include_polymer, indices = resolve_protein_surface_target(atoms, graph, what="void")
    if include_polymer:
        raw_pos, rad, _ = mol.protein.all_polymer_atoms(prop=None)
        pos = transform_protein_points(raw_pos, mol._protein_pose)
        pos, rad, _ = _append_extra_surface_atoms(pos, rad, None, graph, indices)
        return pos, rad
    _, pos, rad = _surface_atom_arrays(graph, indices)
    return pos, rad

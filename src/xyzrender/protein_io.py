"""Fast pure-Python/NumPy PDB & mmCIF protein parser, DSSP-lite, AA topology & overlay alignment.

Kept intentionally self-contained with zero rendering dependencies so this module
can be migrated cleanly into ``xyzgraph`` later without changing ``xyzrender``'s
rendering pipeline.

Performance design:
- **Zero ``xyzgraph`` perception on polymer atoms**: covalent bonds & bond orders
  for all 20 standard amino acids come from :data:`AA_SIDECHAIN_BONDS` in O(N_residues) (~1 ms).
- **``xyzgraph.build_graph()`` ONLY on small HETATM ligands** (typically 10-80 atoms,
  <3 ms) so ligands get accurate Kekulé double/aromatic bond orders without ever
  running O(N²) perception on 2,000-20,000 protein atoms.
"""

from __future__ import annotations

import difflib
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import networkx as nx
import numpy as np
from xyzgraph import DATA, build_graph

from xyzrender.parsers import choose_pdb_altloc, pdb_element_from_name

if TYPE_CHECKING:
    import os
    from collections.abc import Iterator

    from xyzrender.utils import RigidTransform

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Amino-acid, ion, water & physicochemical tables
# ---------------------------------------------------------------------------

CANONICAL_AA: frozenset[str] = frozenset(
    {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
    }
)

# Modified / protonation-state polymer residues commonly written as HETATM
MODIFIED_AA: frozenset[str] = frozenset(
    {
        "MSE",
        "SEC",
        "PYL",
        "SEP",
        "TPO",
        "PTR",
        "CSO",
        "MLY",
        "HYP",
        "HID",
        "HIE",
        "HIP",
        "HSD",
        "HSE",
        "HSP",
        "CYX",
        "ASH",
        "GLH",
        "LYN",
    }
)

STANDARD_AA: frozenset[str] = CANONICAL_AA | MODIFIED_AA

WATER_NAMES: frozenset[str] = frozenset({"HOH", "WAT", "DOD", "SOL", "TIP", "TIP3", "SPC"})

METAL_ELEMENTS: frozenset[str] = frozenset(DATA.metals)
_ION_ELEMENTS: frozenset[str] = METAL_ELEMENTS | {"F", "Cl", "Br", "I"}

_AA_PARENT_ALIAS: dict[str, str] = {
    "HID": "HIS",
    "HIE": "HIS",
    "HIP": "HIS",
    "HSD": "HIS",
    "HSE": "HIS",
    "HSP": "HIS",
    "CYX": "CYS",
    "ASH": "ASP",
    "GLH": "GLU",
    "LYN": "LYS",
    "MSE": "MET",
    "CSO": "CYS",
    "SEC": "CYS",
    "PYL": "LYS",
    "MLY": "LYS",
    "SEP": "SER",
    "TPO": "THR",
    "PTR": "TYR",
    "HYP": "PRO",
}

# Kyte-Doolittle hydrophobicity (-4.5 polar to +4.5 hydrophobic)
HYDROPHOBICITY: dict[str, float] = {
    "ILE": 4.5,
    "VAL": 4.2,
    "LEU": 3.8,
    "PHE": 2.8,
    "CYS": 2.5,
    "MET": 1.9,
    "ALA": 1.8,
    "GLY": -0.4,
    "THR": -0.7,
    "SER": -0.8,
    "TRP": -0.9,
    "TYR": -1.3,
    "PRO": -1.6,
    "HIS": -3.2,
    "GLU": -3.5,
    "GLN": -3.5,
    "ASP": -3.5,
    "ASN": -3.5,
    "LYS": -3.9,
    "ARG": -4.5,
}
for _alias, _parent in _AA_PARENT_ALIAS.items():
    HYDROPHOBICITY.setdefault(_alias, HYDROPHOBICITY[_parent])

BACKBONE_ATOMS: frozenset[str] = frozenset({"N", "CA", "C", "O", "OXT"})

# Standard heavy-atom covalent bonds (atom1, atom2, bond_order) per amino acid.
# Backbone N-CA-C=O is shared; per-residue entries list sidechain bonds from CA outward.
BACKBONE_BONDS: tuple[tuple[str, str, float], ...] = (
    ("N", "CA", 1.0),
    ("CA", "C", 1.0),
    ("C", "O", 2.0),
    ("C", "OXT", 1.0),
)

AA_SIDECHAIN_BONDS: dict[str, tuple[tuple[str, str, float], ...]] = {
    "GLY": (),
    "ALA": (("CA", "CB", 1.0),),
    "VAL": (("CA", "CB", 1.0), ("CB", "CG1", 1.0), ("CB", "CG2", 1.0)),
    "LEU": (("CA", "CB", 1.0), ("CB", "CG", 1.0), ("CG", "CD1", 1.0), ("CG", "CD2", 1.0)),
    "ILE": (("CA", "CB", 1.0), ("CB", "CG1", 1.0), ("CB", "CG2", 1.0), ("CG1", "CD1", 1.0)),
    "PRO": (("CA", "CB", 1.0), ("CB", "CG", 1.0), ("CG", "CD", 1.0), ("CD", "N", 1.0)),
    "HYP": (("CA", "CB", 1.0), ("CB", "CG", 1.0), ("CG", "CD", 1.0), ("CD", "N", 1.0), ("CG", "OD1", 1.0)),
    "SER": (("CA", "CB", 1.0), ("CB", "OG", 1.0)),
    "SEP": (
        ("CA", "CB", 1.0),
        ("CB", "OG", 1.0),
        ("OG", "P", 1.0),
        ("P", "O1P", 1.5),
        ("P", "O2P", 1.5),
        ("P", "O3P", 1.5),
        ("P", "OP1", 1.5),
        ("P", "OP2", 1.5),
        ("P", "OP3", 1.5),
    ),
    "THR": (("CA", "CB", 1.0), ("CB", "OG1", 1.0), ("CB", "CG2", 1.0)),
    "TPO": (
        ("CA", "CB", 1.0),
        ("CB", "OG1", 1.0),
        ("CB", "CG2", 1.0),
        ("OG1", "P", 1.0),
        ("P", "O1P", 1.5),
        ("P", "O2P", 1.5),
        ("P", "O3P", 1.5),
        ("P", "OP1", 1.5),
        ("P", "OP2", 1.5),
        ("P", "OP3", 1.5),
    ),
    "CYS": (("CA", "CB", 1.0), ("CB", "SG", 1.0)),
    "CSO": (("CA", "CB", 1.0), ("CB", "SG", 1.0), ("SG", "OD", 1.0)),
    "MET": (("CA", "CB", 1.0), ("CB", "CG", 1.0), ("CG", "SD", 1.0), ("SD", "CE", 1.0)),
    "MSE": (("CA", "CB", 1.0), ("CB", "CG", 1.0), ("CG", "SE", 1.0), ("SE", "CE", 1.0)),
    "ASP": (("CA", "CB", 1.0), ("CB", "CG", 1.0), ("CG", "OD1", 1.5), ("CG", "OD2", 1.5)),
    "ASN": (("CA", "CB", 1.0), ("CB", "CG", 1.0), ("CG", "OD1", 2.0), ("CG", "ND2", 1.0)),
    "GLU": (("CA", "CB", 1.0), ("CB", "CG", 1.0), ("CG", "CD", 1.0), ("CD", "OE1", 1.5), ("CD", "OE2", 1.5)),
    "GLN": (("CA", "CB", 1.0), ("CB", "CG", 1.0), ("CG", "CD", 1.0), ("CD", "OE1", 2.0), ("CD", "NE2", 1.0)),
    "LYS": (("CA", "CB", 1.0), ("CB", "CG", 1.0), ("CG", "CD", 1.0), ("CD", "CE", 1.0), ("CE", "NZ", 1.0)),
    "ARG": (
        ("CA", "CB", 1.0),
        ("CB", "CG", 1.0),
        ("CG", "CD", 1.0),
        ("CD", "NE", 1.0),
        ("NE", "CZ", 1.0),
        ("CZ", "NH1", 1.5),
        ("CZ", "NH2", 1.5),
    ),
    "HIS": (
        ("CA", "CB", 1.0),
        ("CB", "CG", 1.0),
        ("CG", "ND1", 1.5),
        ("CG", "CD2", 1.5),
        ("ND1", "CE1", 1.5),
        ("CD2", "NE2", 1.5),
        ("CE1", "NE2", 1.5),
    ),
    "PHE": (
        ("CA", "CB", 1.0),
        ("CB", "CG", 1.0),
        ("CG", "CD1", 1.5),
        ("CG", "CD2", 1.5),
        ("CD1", "CE1", 1.5),
        ("CD2", "CE2", 1.5),
        ("CE1", "CZ", 1.5),
        ("CE2", "CZ", 1.5),
    ),
    "TYR": (
        ("CA", "CB", 1.0),
        ("CB", "CG", 1.0),
        ("CG", "CD1", 1.5),
        ("CG", "CD2", 1.5),
        ("CD1", "CE1", 1.5),
        ("CD2", "CE2", 1.5),
        ("CE1", "CZ", 1.5),
        ("CE2", "CZ", 1.5),
        ("CZ", "OH", 1.0),
    ),
    "PTR": (
        ("CA", "CB", 1.0),
        ("CB", "CG", 1.0),
        ("CG", "CD1", 1.5),
        ("CG", "CD2", 1.5),
        ("CD1", "CE1", 1.5),
        ("CD2", "CE2", 1.5),
        ("CE1", "CZ", 1.5),
        ("CE2", "CZ", 1.5),
        ("CZ", "OH", 1.0),
        ("OH", "P", 1.0),
        ("P", "O1P", 1.5),
        ("P", "O2P", 1.5),
        ("P", "O3P", 1.5),
        ("P", "OP1", 1.5),
        ("P", "OP2", 1.5),
        ("P", "OP3", 1.5),
    ),
    "TRP": (
        ("CA", "CB", 1.0),
        ("CB", "CG", 1.0),
        ("CG", "CD1", 1.5),
        ("CG", "CD2", 1.5),
        ("CD1", "NE1", 1.5),
        ("NE1", "CE2", 1.5),
        ("CD2", "CE2", 1.5),
        ("CD2", "CE3", 1.5),
        ("CE2", "CZ2", 1.5),
        ("CE3", "CZ3", 1.5),
        ("CZ2", "CH2", 1.5),
        ("CZ3", "CH2", 1.5),
    ),
}
# Map protonation aliases to parent templates
for _alias, _parent in _AA_PARENT_ALIAS.items():
    if _alias not in AA_SIDECHAIN_BONDS and _parent in AA_SIDECHAIN_BONDS:
        AA_SIDECHAIN_BONDS[_alias] = AA_SIDECHAIN_BONDS[_parent]

_AA_3TO1: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}
for _alias, _parent in _AA_PARENT_ALIAS.items():
    _AA_3TO1.setdefault(_alias, _AA_3TO1[_parent])


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class Residue:
    """One polymer residue along a protein chain."""

    chain: str
    resseq: int
    resname: str
    icode: str = ""
    ss: str = "C"  # "H" (alpha/3_10 helix), "E" (beta strand), "C" (coil/loop)
    bfactor: float = 0.0
    atoms: dict[str, np.ndarray] = field(default_factory=dict)
    elements: dict[str, str] = field(default_factory=dict)
    source_indices: dict[str, int] = field(default_factory=dict)

    @property
    def ca(self) -> np.ndarray | None:
        """C-alpha Cartesian coordinates, or ``None`` if absent."""
        return self.atoms.get("CA")

    @property
    def label(self) -> str:
        """Short publication residue label, e.g. ``Asp128`` or ``Asp52A``."""
        return f"{self.resname.capitalize()}{self.resseq}{self.icode}"

    @property
    def key(self) -> tuple[str, int, str]:
        """Unique ``(chain, resseq, icode)`` residue key."""
        return (self.chain, self.resseq, self.icode)


@dataclass
class LigandGroup:
    """One non-water, non-monoatomic-ion HETATM ligand."""

    resname: str
    chain: str
    resseq: int
    coords: np.ndarray  # (N, 3) Å
    elements: list[str]
    atom_names: list[str]
    bonds: list[tuple[int, int, float]] = field(default_factory=list)
    source_indices: tuple[int, ...] = ()


@dataclass
class IonAtom:
    """One monoatomic metal or counterion HETATM."""

    element: str
    resname: str
    chain: str
    resseq: int
    position: np.ndarray  # (3,) Å
    source_idx: int = -1


@dataclass
class WaterAtom:
    """One crystallographic water oxygen."""

    chain: str
    resseq: int
    position: np.ndarray  # (3,) Å
    source_idx: int = -1


class PocketLabel(NamedTuple):
    """3D-anchored residue callout label for a pocket side chain."""

    position: np.ndarray
    text: str
    key: tuple[str, int, str]


class _AtomRecord(NamedTuple):
    """Normalized PDB/mmCIF ATOM or HETATM record prior to macromolecule assembly."""

    rec: str
    aname: str
    resname: str
    chain: str
    resseq: int
    icode: str
    coord: np.ndarray
    elem: str
    bfactor: float
    serial: str


@dataclass
class ProteinData:
    """Parsed protein macromolecule attached to :class:`~xyzrender.types.Molecule`."""

    name: str
    chains: dict[str, list[Residue]] = field(default_factory=dict)
    ligands: list[LigandGroup] = field(default_factory=list)
    ions: list[IonAtom] = field(default_factory=list)
    waters: list[WaterAtom] = field(default_factory=list)
    has_header_ss: bool = False
    # Immutable full-structure source atoms and file CONECT bonds for in-memory export/measurement
    source_symbols: tuple[str, ...] = ()
    source_coords: np.ndarray | None = None
    source_bonds: tuple[tuple[int, int, float], ...] | None = None
    # Lazy immutable full-structure edge cache keyed by (charge, multiplicity, kekule, rebuild, quick)
    _connectivity_cache: dict[tuple[int, int | None, bool, bool, bool], tuple[tuple[int, int, float], ...]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    # Optional annotations populated during protein graph assembly
    pocket_labels: list[PocketLabel] = field(default_factory=list)
    ligand_nodes: tuple[int, ...] = ()
    sidechain_nodes: tuple[int, ...] = ()
    focus_nodes: tuple[int, ...] = ()
    focus_ligand_nodes: tuple[int, ...] = ()

    def __deepcopy__(self, memo: dict) -> ProteinData:
        """Share immutable parsed protein geometry across frame copies."""
        return self

    @property
    def n_residues(self) -> int:
        """Total number of polymer residues across all chains."""
        return sum(len(v) for v in self.chains.values())

    def active_focus_nodes(self) -> tuple[int, ...]:
        """Return active focus atom node IDs (explicit focus, or ligands + sidechains)."""
        return self.focus_nodes or (*self.ligand_nodes, *self.sidechain_nodes)

    def all_ca_positions(self) -> np.ndarray:
        """Return ``(N, 3)`` array of all C-alpha positions across chains."""
        pts = [r.ca for ch in self.chains.values() for r in ch if r.ca is not None]
        return np.array(pts, dtype=float) if pts else np.zeros((0, 3), dtype=float)

    def all_atoms_and_bonds(
        self,
        pose: RigidTransform | None = None,
    ) -> tuple[list[tuple[str, tuple[float, float, float]]], list[tuple[int, int, float]] | None]:
        """Return owned full-structure ``(atoms, bonds)`` in memory (with optional *pose* applied).

        Preserves exact parsed ATOM/HETATM records and PDB CONECT connectivity so
        ``Molecule.to_xyz()`` and ``measure()`` stay independent of the filesystem.
        """
        if self.source_coords is not None and len(self.source_symbols) == len(self.source_coords):
            pts = transform_protein_points(self.source_coords, pose) if len(self.source_coords) else self.source_coords
            atoms = [
                (sym, (float(p[0]), float(p[1]), float(p[2]))) for sym, p in zip(self.source_symbols, pts, strict=True)
            ]
            return atoms, list(self.source_bonds) if self.source_bonds is not None else None

        syms: list[str] = []
        raw_pts: list[np.ndarray] = []
        for res_list in self.chains.values():
            for r in res_list:
                for aname, coord in r.atoms.items():
                    syms.append(r.elements.get(aname, "C"))
                    raw_pts.append(coord)
        for lig in self.ligands:
            for elem, coord in zip(lig.elements, lig.coords, strict=True):
                syms.append(elem)
                raw_pts.append(coord)
        for ion in self.ions:
            syms.append(ion.element)
            raw_pts.append(ion.position)
        for wat in self.waters:
            syms.append("O")
            raw_pts.append(wat.position)
        if not raw_pts:
            return [], None
        pts = transform_protein_points(np.asarray(raw_pts, dtype=float), pose)
        return [(sym, (float(p[0]), float(p[1]), float(p[2]))) for sym, p in zip(syms, pts, strict=True)], None

    def all_polymer_atoms(
        self,
        prop: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Return flat polymer ``(pos, vdw, values)`` arrays for ``--surf``.

        When *prop* is ``None``, no per-atom value array is allocated.
        Supported property modes: ``"hydrophobicity"`` (Kyte-Doolittle 1982)
        and ``"chain"`` (0-based integer chain index).
        """
        pos_l: list[np.ndarray] = []
        rad_l: list[float] = []
        val_l: list[float] | None = [] if prop is not None else None
        for ci, res_list in enumerate(self.chains.values()):
            for r in res_list:
                if prop == "hydrophobicity":
                    s_val = HYDROPHOBICITY.get(r.resname, 0.0)
                elif prop == "chain":
                    s_val = float(ci)
                else:
                    s_val = 0.0
                for aname, coord in r.atoms.items():
                    elem = r.elements.get(aname, "C")
                    pos_l.append(coord)
                    rad_l.append(float(DATA.vdw.get(elem, 1.7)))
                    if val_l is not None:
                        val_l.append(s_val)
        if not pos_l:
            z = np.zeros(0, dtype=float)
            return np.zeros((0, 3), dtype=float), z, (z if prop is not None else None)
        return (
            np.array(pos_l, dtype=float),
            np.array(rad_l, dtype=float),
            np.array(val_l, dtype=float) if val_l is not None else None,
        )

    def pca_pose(
        self,
        graph: nx.Graph,
        current_pose: RigidTransform | None,
        *,
        use_focus: bool = True,
        tilt_degrees: float | None = None,
    ) -> RigidTransform | None:
        """Compute a PCA camera pose (ligand-focused facing +Z when requested, else C-alpha)."""
        from xyzrender.utils import RigidTransform, axis_angle_matrix, pca_transform

        ca_pts = transform_protein_points(self.all_ca_positions(), current_pose)
        fit_pts = np.zeros((0, 3), dtype=float)
        using_focus = False
        focus_ids = self.focus_ligand_nodes or self.active_focus_nodes()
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
        if using_focus and len(ca_pts) > 0:
            if float(pose.points(ca_pts)[:, 2].mean()) > 0.0:
                flip_y = axis_angle_matrix(np.array([0.0, 1.0, 0.0]), 180.0)
                pose = RigidTransform(flip_y @ pose.rotation, pose.source_center, pose.target_center)
        if tilt_degrees is not None:
            tilt = axis_angle_matrix(np.array([1.0, 0.0, 0.0]), tilt_degrees)
            pose = RigidTransform(tilt @ pose.rotation, pose.source_center, pose.target_center)
        return pose


def align_protein_overlay(
    primary: ProteinData,
    primary_pose: RigidTransform | None,
    overlay: ProteinData,
) -> RigidTransform:
    """Compute a rigid transform aligning *overlay* C-alpha atoms onto posed *primary*.

    Matches by ``(chain, resseq, icode)`` when residue keys have high coverage
    and sequence identity (fast path for identical numbering and point mutants);
    otherwise runs 1-letter sequence alignment via :class:`difflib.SequenceMatcher`
    and chooses the correspondence with more chemically identical residue matches
    (correctly handling shifted residue numbering, terminal tags, and chain swaps).
    """
    from xyzrender.utils import RigidTransform

    pri_ca: dict[tuple[str, int, str], tuple[str, np.ndarray]] = {}
    pri_chains: dict[str, list[tuple[str, np.ndarray]]] = {}
    for cid, res_list in primary.chains.items():
        ca_res = [r for r in res_list if r.ca is not None]
        if not ca_res:
            continue
        pts_t = transform_protein_points(np.array([r.ca for r in ca_res], dtype=float), primary_pose)
        ch_pts: list[tuple[str, np.ndarray]] = []
        for r, pt in zip(ca_res, pts_t, strict=True):
            aa = _AA_3TO1.get(r.resname, "X")
            pri_ca[r.key] = (aa, pt)
            ch_pts.append((aa, pt))
        pri_chains[cid] = ch_pts

    ov_ca: dict[tuple[str, int, str], tuple[str, np.ndarray]] = {}
    ov_chains: dict[str, list[tuple[str, np.ndarray]]] = {}
    for cid, res_list in overlay.chains.items():
        ch_pts = []
        for r in res_list:
            if r.ca is not None:
                aa = _AA_3TO1.get(r.resname, "X")
                ov_ca[r.key] = (aa, r.ca)
                ch_pts.append((aa, r.ca))
        if ch_pts:
            ov_chains[cid] = ch_pts

    # Stage 1: residue-key intersection, tracking chemically identical amino-acid matches
    pri_pts: list[np.ndarray] = []
    ov_pts: list[np.ndarray] = []
    key_ident = 0
    for k, (aa_p, pt_p) in pri_ca.items():
        if k in ov_ca:
            aa_o, pt_o = ov_ca[k]
            pri_pts.append(pt_p)
            ov_pts.append(pt_o)
            if aa_p == aa_o and aa_p != "X":
                key_ident += 1

    # Single-chain convenience: allow different chain labels when (resseq, icode) matches
    if len(pri_pts) < 3 and len(pri_chains) == 1 and len(ov_chains) == 1:
        pri_by_num = {(k[1], k[2]): val for k, val in pri_ca.items()}
        ov_by_num = {(k[1], k[2]): val for k, val in ov_ca.items()}
        pri_pts, ov_pts, key_ident = [], [], 0
        for k, (aa_p, pt_p) in pri_by_num.items():
            if k in ov_by_num:
                aa_o, pt_o = ov_by_num[k]
                pri_pts.append(pt_p)
                ov_pts.append(pt_o)
                if aa_p == aa_o and aa_p != "X":
                    key_ident += 1

    # Stage 2: 1-letter sequence alignment whenever key coverage or AA identity is not high
    min_n = min(len(pri_ca), len(ov_ca))
    key_trusted = len(pri_pts) >= max(3, int(0.8 * min_n)) and key_ident >= int(0.85 * len(pri_pts))
    if not key_trusted:
        pri_seqs = {cid: "".join(c for c, _ in lst) for cid, lst in pri_chains.items()}
        ov_seqs = {cid: "".join(c for c, _ in lst) for cid, lst in ov_chains.items()}
        candidates: list[tuple[float, int, str, str, list[difflib.Match]]] = []
        for cid_p, s_p in pri_seqs.items():
            for cid_o, s_o in ov_seqs.items():
                sm = difflib.SequenceMatcher(None, s_p, s_o, autojunk=False)
                blocks = sm.get_matching_blocks()
                cnt = sum(b.size for b in blocks)
                ratio = sm.ratio()
                min_len = min(len(s_p), len(s_o))
                if cnt >= 3 and (ratio >= 0.25 or (cnt >= 8 and min_len > 0 and cnt / min_len >= 0.6)):
                    candidates.append((ratio, cnt, cid_p, cid_o, blocks))
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        pri_seq_pts: list[np.ndarray] = []
        ov_seq_pts: list[np.ndarray] = []
        seq_ident = 0
        used_pri: set[str] = set()
        used_ov: set[str] = set()
        for _ratio, _cnt, cid_p, cid_o, blocks in candidates:
            if cid_p in used_pri or cid_o in used_ov:
                continue
            used_pri.add(cid_p)
            used_ov.add(cid_o)
            p_list = pri_chains[cid_p]
            o_list = ov_chains[cid_o]
            for blk in blocks:
                for off in range(blk.size):
                    aa_p, pt_p = p_list[blk.a + off]
                    aa_o, pt_o = o_list[blk.b + off]
                    pri_seq_pts.append(pt_p)
                    ov_seq_pts.append(pt_o)
                    if aa_p == aa_o and aa_p != "X":
                        seq_ident += 1
        if len(pri_seq_pts) >= 3 and (seq_ident, len(pri_seq_pts)) > (key_ident, len(pri_pts)):
            pri_pts, ov_pts = pri_seq_pts, ov_seq_pts

    if len(pri_pts) < 3:
        msg = (
            f"Protein overlay alignment failed: only {len(pri_pts)} matched C-alpha "
            f"atoms between {primary.name!r} and {overlay.name!r} (need >= 3)"
        )
        raise ValueError(msg)

    p_arr = np.array(pri_pts, dtype=float)
    o_arr = np.array(ov_pts, dtype=float)
    pose = RigidTransform.fit(o_arr, p_arr)
    rmsd = float(np.sqrt(np.mean(np.sum((pose.points(o_arr) - p_arr) ** 2, axis=1))))
    logger.info("Protein overlay aligned on %d C-alpha atoms (RMSD = %.2f A)", len(p_arr), rmsd)
    return pose


def transform_protein_points(pts: np.ndarray, pose: RigidTransform | None) -> np.ndarray:
    """Apply *pose* to ``(N, 3)`` protein coordinates without mutating *pts*."""
    if pose is None or len(pts) == 0:
        return pts
    return pose.points(pts)


# ---------------------------------------------------------------------------
# Fast protein file detection
# ---------------------------------------------------------------------------


def _is_polymer_record(rec: str, resname: str) -> bool:
    """Return True if a PDB/mmCIF record belongs to a polypeptide residue."""
    return (rec == "ATOM" and resname in STANDARD_AA) or (rec == "HETATM" and resname in MODIFIED_AA)


def is_protein_file(path: str | os.PathLike, *, min_residues: int = 12) -> bool:
    """Return True if *path* is a PDB or mmCIF file containing a polypeptide (>= *min_residues* C-alpha)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in (".pdb", ".ent", ".cif", ".mmcif"):
        return False
    if not p.is_file():
        return False
    try:
        with p.open(encoding="utf-8", errors="replace") as fh:
            if ext in (".pdb", ".ent"):
                seen_ca: set[tuple[str, str, str]] = set()
                for ln in fh:
                    if ln.startswith("ENDMDL"):
                        break
                    if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 27:
                        rec_p = ln[:6].strip()
                        rname_p = ln[17:20].strip().upper()
                        if ln[12:16].strip() == "CA" and _is_polymer_record(rec_p, rname_p):
                            seen_ca.add((ln[21:22], ln[22:26], ln[26:27]))
                            if len(seen_ca) >= min_residues:
                                return True
                return False
            # mmCIF: stream _atom_site loop using the shared STAR/mmCIF loop reader
            line_iter = iter(fh)
            pushback: list[str] = []
            seen_cif: set[tuple[str, str, str]] = set()
            while (raw := _next_cif_line(line_iter, pushback)) is not None:
                if raw.startswith(";"):
                    _skip_cif_multiline(line_iter)
                    continue
                if raw.strip().lower() != "loop_":
                    continue
                loop_cols = _read_cif_loop_headers(line_iter, pushback)
                if not loop_cols:
                    continue
                cat = loop_cols[0].split(".", 1)[0]
                if cat != "_atom_site":
                    _skip_cif_loop(line_iter, pushback)
                    continue
                col_idx = {c.split(".", 1)[1]: idx for idx, c in enumerate(loop_cols) if "." in c}
                i_rec = (col_idx.get("group_PDB"),)
                i_aname = (col_idx.get("auth_atom_id"), col_idx.get("label_atom_id"))
                i_rname = (col_idx.get("auth_comp_id"), col_idx.get("label_comp_id"))
                i_ch = (col_idx.get("auth_asym_id"), col_idx.get("label_asym_id"))
                i_seq = (col_idx.get("auth_seq_id"), col_idx.get("label_seq_id"))
                i_ic = (col_idx.get("pdbx_PDB_ins_code"),)
                for row in _iter_cif_loop_rows(line_iter, len(loop_cols), pushback):
                    if _cif_pick(row, i_aname) != "CA":
                        continue
                    rec_c = _cif_pick(row, i_rec, default="ATOM")
                    rname_c = _cif_pick(row, i_rname).upper()
                    if not _is_polymer_record(rec_c, rname_c):
                        continue
                    rseq = _cif_pick(row, i_seq)
                    if rseq:
                        ch = _cif_pick(row, i_ch, default="A") or "A"
                        ic = _cif_pick(row, i_ic)
                        seen_cif.add((ch, rseq, ic))
                        if len(seen_cif) >= min_residues:
                            return True
            return False
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Ligand bond inference (xyzgraph ONLY on small ligands!) & DSSP-lite
# ---------------------------------------------------------------------------


def _vdw_covalent_pairs(
    coords: np.ndarray,
    elements: list[str],
    dist: np.ndarray | None = None,
) -> list[tuple[int, int, float]]:
    """Fallback covalent connectivity using ``xyzgraph``'s exact VdW scaling factors."""
    if dist is None:
        dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    vdw = np.array([float(DATA.vdw.get(e, 1.7)) for e in elements], dtype=float)
    is_h = np.array([e == "H" for e in elements], dtype=bool)
    is_tm = np.array([e in METAL_ELEMENTS and e not in DATA.sblock_metals for e in elements], dtype=bool)
    scale = np.full((len(elements), len(elements)), 0.55, dtype=float)
    h_any = is_h[:, None] | is_h[None, :]
    h_both = is_h[:, None] & is_h[None, :]
    tm_any = is_tm[:, None] | is_tm[None, :]
    scale = np.where(tm_any, 0.65, scale)
    scale = np.where(h_any, 0.42, scale)
    scale = np.where(h_both, 0.38, scale)
    max_d = (vdw[:, None] + vdw[None, :]) * scale
    ii, jj = np.where((dist > 0.4) & (dist <= max_d))
    return [(i, j, float(dist[i, j])) for i, j in zip(ii.tolist(), jj.tolist(), strict=False) if i < j]


def _ligand_connectivity(
    coords: np.ndarray,
    elements: list[str],
    conect: list[tuple[int, int]] | None,
    dist: np.ndarray,
) -> list[tuple[int, int]]:
    """Return unique ``(i, j)`` covalent pairs via CONECT, ``xyzgraph(quick=True)``, or VdW fallback."""
    n = len(coords)
    pairs: set[tuple[int, int]] = set()
    if conect:
        for i, j in conect:
            if 0 <= i < n and 0 <= j < n and i != j:
                pairs.add((min(i, j), max(i, j)))
    # If CONECT records are missing or partial (leaving degree-0 atoms in a multi-atom
    # ligand), fill missing covalent bonds for isolated atoms via xyzgraph / VdW fallback.
    bonded = {idx for pair in pairs for idx in pair}
    unbonded = {idx for idx in range(n) if idx not in bonded} if n > 1 else set()
    if not pairs or unbonded:
        inferred: list[tuple[int, int]] = []
        if n <= 160:
            try:
                atoms_in = [(e, tuple(c.tolist())) for e, c in zip(elements, coords, strict=True)]
                g_conn = build_graph(atoms_in, quick=True)
                inferred = [(min(int(u), int(v)), max(int(u), int(v))) for u, v in g_conn.edges()]
            except Exception:
                logger.debug("xyzgraph quick connectivity fallback on ligand (%d atoms)", n)
        if not inferred:
            inferred = [(i, j) for i, j, _dij in _vdw_covalent_pairs(coords, elements, dist)]
        if not pairs:
            pairs.update(inferred)
        else:
            for i, j in inferred:
                if i in unbonded or j in unbonded:
                    pairs.add((i, j))
    return sorted(pairs)


def _infer_heavy_atom_bonds(
    coords: np.ndarray,
    elements: list[str],
    conect: list[tuple[int, int]] | None = None,
) -> list[tuple[int, int, float]]:
    """Conservative geometric bond-order assignment for H-free crystal ligands.

    Uses ``xyzgraph.build_graph(..., quick=True)`` for covalent connectivity
    (avoiding valence-filling perception on missing-H heavy atoms that would
    invent spurious double/triple bonds on ribose rings and phenyls).
    """
    n = len(coords)
    g = nx.Graph()
    g.add_nodes_from(range(n))
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    for i, j in _ligand_connectivity(coords, elements, conect, dist):
        g.add_edge(i, j, bo=1.0, d=float(dist[i, j]))

    # 1. Planar 5- and 6-membered aromatic rings (C/N/O/S, 1.24-1.48 A, max OOP <= 0.12 A)
    arom_elems = {"C", "N", "O", "S"}
    for cyc in nx.minimum_cycle_basis(g):
        if len(cyc) not in (5, 6) or not all(elements[i] in arom_elems for i in cyc):
            continue
        ring_edges = list(g.subgraph(cyc).edges())
        if len(ring_edges) != len(cyc) or not all(
            1.24 <= g[u][v]["d"] <= (1.78 if "S" in (elements[u], elements[v]) else 1.48) for u, v in ring_edges
        ):
            continue
        pts = coords[cyc]
        pts_c = pts - pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts_c, full_matrices=False)
        if float(np.max(np.abs(pts_c @ vt[-1]))) <= 0.12:
            for u, v in ring_edges:
                g[u][v]["bo"] = 1.5

    # 2. Delocalized carboxylate (-COO-) groups: C bonded to two degree-1 O within 1.32 A
    for c_node in g.nodes():
        if elements[c_node] != "C":
            continue
        term_o = [
            nb
            for nb in g.neighbors(c_node)
            if elements[nb] == "O" and int(g.degree(nb)) == 1 and float(g[c_node][nb]["d"]) <= 1.32
        ]
        if len(term_o) == 2:
            for o_nb in term_o:
                g[c_node][o_nb]["bo"] = 1.5

    # 3. Unambiguous multiple bonds from crystal bond lengths & heavy-atom degree
    for u, v, d in g.edges(data=True):
        if d["bo"] > 1.0:
            continue
        eu, ev = elements[u], elements[v]
        du, dv = int(g.degree(u)), int(g.degree(v))
        bl = float(d["d"])
        pair = {eu, ev}
        if pair == {"C", "O"}:
            if (du if eu == "O" else dv) == 1 and bl <= 1.29:
                d["bo"] = 2.0
        elif pair == {"C", "N"}:
            if (du if eu == "N" else dv) == 1 and bl <= 1.20:
                d["bo"] = 3.0
        elif pair == {"C"}:
            if bl <= 1.23:
                d["bo"] = 3.0
            elif bl <= 1.36:
                d["bo"] = 2.0
        elif pair in ({"P", "O"}, {"S", "O"}):
            if (du if eu == "O" else dv) == 1 and bl <= 1.52:
                d["bo"] = 1.5

    return [(min(int(u), int(v)), max(int(u), int(v)), float(d["bo"])) for u, v, d in sorted(g.edges(data=True))]


def infer_ligand_bonds(
    coords: np.ndarray,
    elements: list[str],
    conect: list[tuple[int, int]] | None = None,
    *,
    kekule: bool = False,
) -> list[tuple[int, int, float]]:
    """Infer ligand bonds: ``xyzgraph`` when explicit H are present, geometric perception when H-free."""
    n = len(coords)
    if n < 2:
        return []
    if "H" not in elements:
        return _infer_heavy_atom_bonds(coords, elements, conect)
    bond_orders: dict[tuple[int, int], float] = {
        (min(i, j), max(i, j)): 1.0 for i, j in (conect or ()) if 0 <= i < n and 0 <= j < n and i != j
    }
    if n <= 160:
        try:
            atoms_in = [(e, tuple(c.tolist())) for e, c in zip(elements, coords, strict=True)]
            g = build_graph(atoms_in, kekule=kekule)
            if g.number_of_edges() > 0:
                for u, v, d in g.edges(data=True):
                    bond_orders[(min(int(u), int(v)), max(int(u), int(v)))] = float(d.get("bond_order", 1.0))
                return [(i, j, o) for (i, j), o in sorted(bond_orders.items())]
        except Exception:
            logger.debug("xyzgraph bond perception fallback to covalent distances on ligand (%d atoms)", n)
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    for i, j in _ligand_connectivity(coords, elements, conect, dist):
        bond_orders.setdefault((i, j), 1.0)
    return [(i, j, o) for (i, j), o in sorted(bond_orders.items())]


def assign_dssp_lite(residues: list[Residue]) -> None:
    """Fast spatial-hashed Kabsch-Sander H-bond DSSP-lite secondary structure assignment."""
    n = len(residues)
    if n < 4:
        return

    has_bb = np.array([all(k in r.atoms for k in ("N", "CA", "C", "O")) for r in residues], dtype=bool)
    if not has_bb.any():
        for r in residues:
            r.ss = "C"
        return

    pos_n = np.zeros((n, 3), dtype=float)
    pos_ca = np.zeros((n, 3), dtype=float)
    pos_c = np.zeros((n, 3), dtype=float)
    pos_o = np.zeros((n, 3), dtype=float)
    for i, r in enumerate(residues):
        if has_bb[i]:
            pos_n[i] = r.atoms["N"]
            pos_ca[i] = r.atoms["CA"]
            pos_c[i] = r.atoms["C"]
            pos_o[i] = r.atoms["O"]

    chain_ok = np.zeros(n, dtype=bool)
    if n > 1:
        ca_step = np.linalg.norm(pos_ca[1:] - pos_ca[:-1], axis=1)
        same_ch = np.array([residues[i].chain == residues[i - 1].chain for i in range(1, n)], dtype=bool)
        chain_ok[1:] = same_ch & has_bb[1:] & has_bb[:-1] & (ca_step <= 4.5)

    pos_h = np.zeros((n, 3), dtype=float)
    has_h = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if not chain_ok[i] or residues[i].resname == "PRO":
            continue
        v = pos_c[i - 1] - pos_o[i - 1]
        vn = float(np.linalg.norm(v))
        if vn > 1e-4:
            pos_h[i] = pos_n[i] + (v / vn) * 1.01
            has_h[i] = True

    if not has_h.any():
        for r in residues:
            r.ss = "C"
        return

    # Spatial cell list with 12.0 A bins guarantees every CA pair < 12.0 A lies in a 3x3x3 cell neighborhood.
    cell_size = 12.0
    bb_idx = np.flatnonzero(has_bb)
    acc_cells: dict[tuple[int, int, int], list[int]] = {}
    bb_bins = np.floor(pos_ca[bb_idx] / cell_size).astype(int)
    for idx_val, cell in zip(bb_idx.tolist(), map(tuple, bb_bins.tolist()), strict=True):
        acc_cells.setdefault(cell, []).append(idx_val)
    acc_arr: dict[tuple[int, int, int], np.ndarray] = {k: np.asarray(v, dtype=np.intp) for k, v in acc_cells.items()}

    h_idx = np.flatnonzero(has_h)
    donor_cells: dict[tuple[int, int, int], list[int]] = {}
    h_bins = np.floor(pos_ca[h_idx] / cell_size).astype(int)
    for idx_val, cell in zip(h_idx.tolist(), map(tuple, h_bins.tolist()), strict=True):
        donor_cells.setdefault(cell, []).append(idx_val)

    hb_set: set[tuple[int, int]] = set()
    offsets = tuple((dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1))
    for (cx, cy, cz), d_list in donor_cells.items():
        nbrs = [acc_arr[key] for dx, dy, dz in offsets if (key := (cx + dx, cy + dy, cz + dz)) in acc_arr]
        if not nbrs:
            continue
        d_arr = np.asarray(d_list, dtype=np.intp)
        a_arr = np.concatenate(nbrs) if len(nbrs) > 1 else nbrs[0]
        ca_d = np.linalg.norm(pos_ca[d_arr, None, :] - pos_ca[None, a_arr, :], axis=-1)
        pair_mask = (ca_d < cell_size) & (np.abs(d_arr[:, None] - a_arr[None, :]) >= 2)
        li, lj = np.where(pair_mask)
        if li.size:
            di = d_arr[li]
            aj = a_arr[lj]
            r_on = np.maximum(np.linalg.norm(pos_o[aj] - pos_n[di], axis=1), 0.1)
            r_ch = np.maximum(np.linalg.norm(pos_c[aj] - pos_h[di], axis=1), 0.1)
            r_oh = np.maximum(np.linalg.norm(pos_o[aj] - pos_h[di], axis=1), 0.1)
            r_cn = np.maximum(np.linalg.norm(pos_c[aj] - pos_n[di], axis=1), 0.1)
            energy = 27.888 * (1.0 / r_on + 1.0 / r_ch - 1.0 / r_oh - 1.0 / r_cn)
            hit = energy < -0.5
            for d_i, a_j in zip(di[hit].tolist(), aj[hit].tolist(), strict=False):
                hb_set.add((d_i, a_j))

    ss = ["C"] * n

    # 1. Alpha-helices (i+4 -> i) and 3_10 helices (i+3 -> i)
    t4 = np.zeros(n, dtype=bool)
    t3 = np.zeros(n, dtype=bool)
    for i in range(n - 4):
        if (i + 4, i) in hb_set and chain_ok[i + 1 : i + 5].all():
            t4[i] = True
    for i in range(n - 3):
        if (i + 3, i) in hb_set and chain_ok[i + 1 : i + 4].all():
            t3[i] = True
    for i in range(1, n - 4):
        if t4[i - 1] and t4[i]:
            for k in range(i, min(n, i + 4)):
                ss[k] = "H"
    for i in range(1, n - 3):
        if t3[i - 1] and t3[i] and all(ss[k] == "C" for k in range(i, min(n, i + 3))):
            for k in range(i, min(n, i + 3)):
                ss[k] = "H"

    # 2. Sparse parallel & antiparallel beta-bridges
    if n >= 6 and hb_set:
        valid = np.zeros(n, dtype=bool)
        valid[1 : n - 1] = chain_ok[1 : n - 1] & chain_ok[2:n]
        bridge_pos: set[int] = set()
        for d, a in hb_set:
            if abs(d - a) >= 3 and valid[d] and valid[a] and (a, d) in hb_set:
                bridge_pos.add(d)
                bridge_pos.add(a)
            i_c, j_c = d - 1, a + 1
            if (
                1 <= i_c < n - 1
                and 1 <= j_c < n - 1
                and abs(i_c - j_c) >= 3
                and valid[i_c]
                and valid[j_c]
                and (j_c + 1, i_c - 1) in hb_set
            ):
                bridge_pos.add(i_c)
                bridge_pos.add(j_c)
            i_p, j_p = d - 1, a
            if (
                1 <= i_p < n - 1
                and 1 <= j_p < n - 1
                and abs(i_p - j_p) >= 3
                and valid[i_p]
                and valid[j_p]
                and (j_p, i_p - 1) in hb_set
            ):
                bridge_pos.add(i_p)
                bridge_pos.add(j_p)
        for k_pos in bridge_pos:
            if ss[k_pos] == "C":
                ss[k_pos] = "E"

    # Fill 1-residue gaps and prune stray <3-residue strands / <4-residue helices
    for i in range(1, n - 1):
        if ss[i] == "C" and ss[i - 1] == ss[i + 1] and ss[i - 1] in ("H", "E") and chain_ok[i] and chain_ok[i + 1]:
            ss[i] = ss[i - 1]
    i = 0
    while i < n:
        j = i + 1
        while j < n and ss[j] == ss[i] and residues[j].chain == residues[i].chain:
            j += 1
        min_len = 4 if ss[i] == "H" else 3
        if ss[i] in ("H", "E") and (j - i) < min_len:
            for k in range(i, j):
                ss[k] = "C"
        i = j

    for r, code in zip(residues, ss, strict=True):
        r.ss = code


# ---------------------------------------------------------------------------
# PDB & mmCIF parsers
# ---------------------------------------------------------------------------


def _tokenize_cif_row(line: str) -> list[str]:
    """Fast STAR/mmCIF row tokenizer supporting quotes with embedded apostrophes and ``#`` comments."""
    out: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        while i < n and line[i] in " \t":
            i += 1
        if i >= n or line[i] == "#":
            break
        q = line[i]
        if q in ("'", '"'):
            j = i + 1
            while True:
                j = line.find(q, j)
                if j == -1:
                    out.append(line[i + 1 :])
                    return out
                if j + 1 == n or line[j + 1] in " \t":
                    out.append(line[i + 1 : j])
                    i = j + 1
                    break
                j += 1
        else:
            j = i
            while j < n and line[j] not in " \t":
                j += 1
            out.append(line[i:j])
            i = j
    return out


def _next_cif_line(line_iter: Iterator[str], pushback: list[str]) -> str | None:
    """Return the next line from *pushback* or *line_iter*, or ``None`` at EOF."""
    return pushback.pop() if pushback else next(line_iter, None)


def _skip_cif_multiline(line_iter: Iterator[str]) -> None:
    """Consume lines until the closing ``;`` of a STAR/mmCIF multiline text field."""
    for sub in line_iter:
        if sub.startswith(";"):
            return


def _is_cif_loop_end(st: str) -> bool:
    """Return True when stripped line *st* begins a new STAR/mmCIF construct."""
    if st.startswith("_"):
        return True
    low = st.lower()
    return low in ("loop_", "stop_", "global_") or low.startswith(("data_", "save_"))


def _read_cif_loop_headers(line_iter: Iterator[str], pushback: list[str]) -> list[str]:
    """Read ``_category.field`` column names following ``loop_``, pushing back the first body line."""
    loop_cols: list[str] = []
    while (nxt := _next_cif_line(line_iter, pushback)) is not None:
        st = nxt.strip()
        if not st or st.startswith("#"):
            continue
        if st.startswith("_"):
            loop_cols.append(st)
        else:
            pushback.append(nxt)
            break
    return loop_cols


def _skip_cif_loop(line_iter: Iterator[str], pushback: list[str]) -> None:
    """Fast-skip a STAR/mmCIF loop body without tokenizing discarded rows."""
    while (raw := _next_cif_line(line_iter, pushback)) is not None:
        if raw.startswith(";"):
            _skip_cif_multiline(line_iter)
            continue
        st = raw.strip()
        if not st or st.startswith("#"):
            continue
        if _is_cif_loop_end(st):
            pushback.append(raw)
            return


def _iter_cif_loop_rows(
    line_iter: Iterator[str],
    n_cols: int,
    pushback: list[str],
) -> Iterator[list[str]]:
    """Stream *n_cols*-wide rows from a STAR/mmCIF loop body (skipping blank and ``#`` comment lines)."""
    buf: list[str] = []
    while (raw := _next_cif_line(line_iter, pushback)) is not None:
        if raw.startswith(";"):
            parts = [raw[1:].rstrip("\r\n")]
            for sub in line_iter:
                if sub.startswith(";"):
                    break
                parts.append(sub.rstrip("\r\n"))
            buf.append("\n".join(parts).strip())
        else:
            st = raw.strip()
            if not st or st.startswith("#"):
                continue
            if _is_cif_loop_end(st):
                pushback.append(raw)
                break
            buf.extend(_tokenize_cif_row(st))
        pos_b = 0
        while len(buf) - pos_b >= n_cols:
            yield buf[pos_b : pos_b + n_cols]
            pos_b += n_cols
        if pos_b:
            buf = buf[pos_b:]


def _cif_pick(row: list[str], indices: tuple[int | None, ...], *, default: str = "") -> str:
    """Return the first present non-null STAR/mmCIF field from precomputed column *indices*."""
    for idx in indices:
        if idx is not None and idx < len(row):
            v = row[idx]
            if v and v not in (".", "?"):
                return v
    return default


def _select_altloc_records(
    candidates: list[tuple[_AtomRecord, str]],
    *,
    modres_keys: set[tuple[str, int, str, str]] | None = None,
) -> list[_AtomRecord]:
    """Select one altLoc per atom site using the exact :func:`parse_pdb` priority rule.

    Uses :func:`choose_pdb_altloc` per ``(residue_key, atom_name)`` site so blank /
    ``'A'`` / ``'1'`` win regardless of file order, ``B``-only sites are preserved
    even beside ``A``/``B`` sites, and duplicate blank-altLoc ligand atom names survive.
    """
    chosen_site: dict[tuple[tuple[str, str, int, str, str], str], str] = {}
    keyed: list[tuple[_AtomRecord, str, tuple[str, str, int, str, str]]] = []
    for r, alt in candidates:
        is_modres = modres_keys is not None and (r.chain, r.resseq, r.icode, r.resname) in modres_keys
        key = (
            ("POLY", r.chain, r.resseq, r.icode, "")
            if (_is_polymer_record(r.rec, r.resname) or is_modres)
            else (r.rec, r.chain, r.resseq, r.icode, r.resname)
        )
        keyed.append((r, alt, key))
        atom_key = (key, r.aname)
        chosen_site[atom_key] = choose_pdb_altloc(chosen_site.get(atom_key), alt)

    return [r for r, alt, key in keyed if alt == chosen_site[(key, r.aname)]]


def _assemble_protein(
    name: str,
    records: list[_AtomRecord],
    ss_ranges: list[tuple[str, int, int, str]],
    conect_map: dict[int, list[int]],
    modres_keys: set[tuple[str, int, str, str]] | None = None,
    *,
    rebuild: bool = False,
    kekule: bool = False,
) -> ProteinData:
    res_map: dict[tuple[str, int, str], Residue] = {}
    chain_order: list[str] = []
    res_order: dict[str, list[tuple[str, int, str]]] = {}
    lig_groups: dict[tuple[str, int, str, str], list[tuple[int, int, str, str, np.ndarray]]] = {}
    ions: list[IonAtom] = []
    waters: list[WaterAtom] = []
    skipped_atom_res: dict[tuple[str, int, str, str], None] = {}

    for src_idx, r in enumerate(records):
        serial = int(r.serial) if r.serial.isdigit() else -1
        if r.resname in WATER_NAMES:
            if r.elem == "O" or r.aname in ("O", "OW", "OH2"):
                waters.append(WaterAtom(chain=r.chain, resseq=r.resseq, position=r.coord, source_idx=src_idx))
            continue
        if _is_polymer_record(r.rec, r.resname) or (
            modres_keys is not None and (r.chain, r.resseq, r.icode, r.resname) in modres_keys
        ):
            key = (r.chain, r.resseq, r.icode)
            if key not in res_map:
                res_map[key] = Residue(
                    chain=r.chain, resseq=r.resseq, resname=r.resname, icode=r.icode, bfactor=r.bfactor
                )
                if r.chain not in res_order:
                    chain_order.append(r.chain)
                    res_order[r.chain] = []
                res_order[r.chain].append(key)
            res = res_map[key]
            if r.aname not in res.atoms:
                res.atoms[r.aname] = r.coord
                res.elements[r.aname] = r.elem
                res.source_indices[r.aname] = src_idx
                if r.aname == "CA":
                    res.bfactor = r.bfactor
            continue
        if r.rec == "HETATM":
            lig_groups.setdefault((r.chain, r.resseq, r.icode, r.resname), []).append(
                (src_idx, serial, r.aname, r.elem, r.coord)
            )
        else:
            skipped_atom_res[(r.chain, r.resseq, r.icode, r.resname)] = None

    if skipped_atom_res:
        skip_chains = sorted({k[0] for k in skipped_atom_res})
        skip_names = sorted({k[3] for k in skipped_atom_res})
        sample_names = ", ".join(skip_names[:6]) + ("..." if len(skip_names) > 6 else "")
        logger.warning(
            "Skipped %d non-protein ATOM residue(s) in chain(s) %s (%s); "
            "protein ribbon mode renders polypeptide chains only (use --no-protein for full atomistic view)",
            len(skipped_atom_res),
            ", ".join(skip_chains),
            sample_names,
        )

    chains: dict[str, list[Residue]] = {}
    for ch in chain_order:
        res_list = [res_map[k] for k in res_order[ch] if res_map[k].ca is not None]
        if res_list:
            chains[ch] = res_list

    has_header_ss = bool(ss_ranges)
    if has_header_ss:
        for ch, r0, r1, code in ss_ranges:
            for r in chains.get(ch, ()):
                if r0 <= r.resseq <= r1:
                    r.ss = code
    else:
        all_res = [r for res_list in chains.values() for r in res_list]
        assign_dssp_lite(all_res)

    ligands: list[LigandGroup] = []
    for (ch, rseq, _icode, rname), items in lig_groups.items():
        if len(items) == 1 and items[0][3] in _ION_ELEMENTS:
            ions.append(
                IonAtom(
                    element=items[0][3],
                    resname=rname,
                    chain=ch,
                    resseq=rseq,
                    position=items[0][4],
                    source_idx=items[0][0],
                )
            )
            continue
        coords = np.array([it[4] for it in items], dtype=float)
        elems = [it[3] for it in items]
        names = [it[2] for it in items]
        src_indices = tuple(it[0] for it in items)
        local_conect: list[tuple[int, int]] | None = None
        if not rebuild:
            serial_to_local = {it[1]: idx for idx, it in enumerate(items) if it[1] >= 0}
            local_conect = []
            for s_a, local_i in serial_to_local.items():
                for s_b in conect_map.get(s_a, ()):
                    if s_b in serial_to_local:
                        local_conect.append((local_i, serial_to_local[s_b]))
        bonds = infer_ligand_bonds(coords, elems, local_conect, kekule=kekule)
        ligands.append(
            LigandGroup(
                resname=rname,
                chain=ch,
                resseq=rseq,
                coords=coords,
                elements=elems,
                atom_names=names,
                bonds=bonds,
                source_indices=src_indices,
            )
        )

    source_symbols = tuple(r.elem for r in records)
    source_coords = np.array([r.coord for r in records], dtype=float) if records else np.zeros((0, 3), dtype=float)
    source_coords.setflags(write=False)
    source_bonds: tuple[tuple[int, int, float], ...] | None = None
    if conect_map:
        serial_to_idx: dict[int, int] = {}
        for idx, r in enumerate(records):
            if r.serial.isdigit():
                serial_to_idx[int(r.serial)] = idx
        seen_pairs: set[tuple[int, int]] = set()
        bonds_list: list[tuple[int, int, float]] = []
        for s_a, targets in conect_map.items():
            i = serial_to_idx.get(s_a)
            if i is None:
                continue
            for s_b in targets:
                j = serial_to_idx.get(s_b)
                if j is not None and i != j:
                    pair = (i, j) if i < j else (j, i)
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        bonds_list.append((pair[0], pair[1], 1.0))
        if bonds_list:
            source_bonds = tuple(sorted(bonds_list))

    return ProteinData(
        name=name,
        chains=chains,
        ligands=ligands,
        ions=ions,
        waters=waters,
        has_header_ss=has_header_ss,
        source_symbols=source_symbols,
        source_coords=source_coords,
        source_bonds=source_bonds,
    )


def _parse_mmcif_records(
    p: Path,
) -> tuple[list[_AtomRecord], list[tuple[str, int, int, str]]]:
    ss_ranges: list[tuple[str, int, int, str]] = []
    single_ss: dict[str, dict[str, str]] = {"_struct_conf": {}, "_struct_sheet_range": {}}
    records: list[_AtomRecord] = []

    def _d_val(d: dict[str, str], *keys: str, default: str = "") -> str:
        for k in keys:
            v = d.get(k, "")
            if v and v not in (".", "?"):
                return v
        return default

    def _consume_ss_dict(d: dict[str, str], code: str) -> None:
        if code == "H" and not _d_val(d, "conf_type_id", default="HELX").startswith("HELX"):
            return
        ch = _d_val(d, "beg_auth_asym_id", "beg_label_asym_id", default="A")
        s0 = _d_val(d, "beg_auth_seq_id", "beg_label_seq_id")
        s1 = _d_val(d, "end_auth_seq_id", "end_label_seq_id")
        if not s0 or not s1:
            return
        try:
            ss_ranges.append((ch, int(s0), int(s1), code))
        except ValueError:
            pass

    with p.open(encoding="utf-8", errors="replace") as fh:
        line_iter = iter(fh)
        pushback: list[str] = []
        while (raw := _next_cif_line(line_iter, pushback)) is not None:
            if raw.startswith(";"):
                _skip_cif_multiline(line_iter)
                continue
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            if s.lower() == "loop_":
                loop_cols = _read_cif_loop_headers(line_iter, pushback)
                if not loop_cols:
                    continue
                cat = loop_cols[0].split(".", 1)[0]
                if cat == "_atom_site":
                    n_cols = len(loop_cols)
                    col_idx = {c.split(".", 1)[1]: idx for idx, c in enumerate(loop_cols) if "." in c}
                    i_model = (col_idx.get("pdbx_PDB_model_num"),)
                    i_rec = (col_idx.get("group_PDB"),)
                    i_aname = (col_idx.get("auth_atom_id"), col_idx.get("label_atom_id"))
                    i_rname = (col_idx.get("auth_comp_id"), col_idx.get("label_comp_id"))
                    i_ch = (col_idx.get("auth_asym_id"), col_idx.get("label_asym_id"))
                    i_ic = (col_idx.get("pdbx_PDB_ins_code"),)
                    i_alt = (col_idx.get("label_alt_id"),)
                    i_seq = (col_idx.get("auth_seq_id"), col_idx.get("label_seq_id"))
                    i_x = (col_idx.get("Cartn_x"),)
                    i_y = (col_idx.get("Cartn_y"),)
                    i_z = (col_idx.get("Cartn_z"),)
                    i_bf = (col_idx.get("B_iso_or_equiv"),)
                    i_sym = (col_idx.get("type_symbol"),)
                    first_model: str | None = None
                    raw_records: list[tuple[_AtomRecord, str]] = []
                    for toks in _iter_cif_loop_rows(line_iter, n_cols, pushback):
                        model_id = _cif_pick(toks, i_model, default="1")
                        if first_model is None:
                            first_model = model_id
                        elif model_id != first_model:
                            continue
                        rec = _cif_pick(toks, i_rec, default="ATOM")
                        aname = _cif_pick(toks, i_aname)
                        resname = _cif_pick(toks, i_rname).upper()
                        chain = _cif_pick(toks, i_ch, default="A") or "A"
                        icode = _cif_pick(toks, i_ic)
                        alt = _cif_pick(toks, i_alt)
                        try:
                            resseq = int(_cif_pick(toks, i_seq, default="0"))
                            coord = np.array(
                                [
                                    float(_cif_pick(toks, i_x)),
                                    float(_cif_pick(toks, i_y)),
                                    float(_cif_pick(toks, i_z)),
                                ],
                                dtype=float,
                            )
                        except ValueError:
                            continue
                        if not np.all(np.isfinite(coord)):
                            continue
                        bf = 0.0
                        bf_raw = _cif_pick(toks, i_bf)
                        if bf_raw:
                            try:
                                bf_val = float(bf_raw)
                                if math.isfinite(bf_val):
                                    bf = bf_val
                            except ValueError:
                                pass
                        raw_sym = _cif_pick(toks, i_sym)
                        clean_sym = re.sub(r"[^A-Za-z]", "", raw_sym) if raw_sym else ""
                        if clean_sym:
                            elem = clean_sym.capitalize()
                        else:
                            is_poly_atom = rec == "ATOM" or resname in STANDARD_AA
                            padded_name = f" {aname}" if (is_poly_atom and aname != "SE") else aname
                            elem = pdb_element_from_name(padded_name, is_hetatm=(rec == "HETATM"))
                        raw_records.append(
                            (_AtomRecord(rec, aname, resname, chain, resseq, icode, coord, elem, bf, ""), alt)
                        )
                    records.extend(_select_altloc_records(raw_records))
                    continue
                if cat in ("_struct_conf", "_struct_sheet_range"):
                    sub_cols = [c.split(".", 1)[1] if "." in c else c for c in loop_cols]
                    code = "H" if cat == "_struct_conf" else "E"
                    for row in _iter_cif_loop_rows(line_iter, len(loop_cols), pushback):
                        _consume_ss_dict(dict(zip(sub_cols, row, strict=False)), code)
                    continue
                _skip_cif_loop(line_iter, pushback)
                continue
            if s.startswith(("_struct_conf.", "_struct_sheet_range.")):
                toks = _tokenize_cif_row(s)
                if len(toks) >= 2 and "." in toks[0]:
                    cat_kv, key_kv = toks[0].split(".", 1)
                    if cat_kv in single_ss:
                        single_ss[cat_kv][key_kv] = toks[1]

    for cat_kv, code in (("_struct_conf", "H"), ("_struct_sheet_range", "E")):
        if single_ss[cat_kv]:
            _consume_ss_dict(single_ss[cat_kv], code)

    return records, ss_ranges


def load_mmcif_atoms(path: str | os.PathLike) -> list[tuple[str, tuple[float, float, float]]]:
    """Parse all Cartesian ``_atom_site`` atoms from an mmCIF file for atomistic rendering."""
    records, _ = _parse_mmcif_records(Path(path))
    return [(r.elem, (float(r.coord[0]), float(r.coord[1]), float(r.coord[2]))) for r in records]


def load_protein(
    path: str | os.PathLike,
    *,
    rebuild: bool = False,
    kekule: bool = False,
) -> ProteinData:
    """Parse a PDB or mmCIF protein structure into :class:`ProteinData`."""
    p = Path(path)
    if p.suffix.lower() in (".cif", ".mmcif"):
        records, ss_ranges = _parse_mmcif_records(p)
        return _assemble_protein(p.stem, records, ss_ranges, conect_map={}, rebuild=rebuild, kekule=kekule)

    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    ss_ranges: list[tuple[str, int, int, str]] = []
    conect_map: dict[int, list[int]] = {}
    modres_keys: set[tuple[str, int, str, str]] = set()
    raw_records: list[tuple[_AtomRecord, str]] = []

    in_model = False
    model_done = False
    seen_coord = False
    for ln in lines:
        rec = ln[:6].strip()
        if rec == "MODEL":
            if in_model or model_done or seen_coord:
                model_done = True
            else:
                in_model = True
            continue
        if rec == "ENDMDL":
            model_done = True
            continue
        if rec == "HELIX" and len(ln) >= 37:
            ch = ln[19:20].strip() or "A"
            try:
                ss_ranges.append((ch, int(ln[21:25]), int(ln[33:37]), "H"))
            except ValueError:
                pass
        elif rec == "SHEET" and len(ln) >= 37:
            ch = ln[21:22].strip() or "A"
            try:
                ss_ranges.append((ch, int(ln[22:26]), int(ln[33:37]), "E"))
            except ValueError:
                pass
        elif rec == "MODRES" and len(ln) >= 27:
            ch = ln[16:17].strip() or "A"
            m_res = ln[12:15].strip().upper()
            std_res = ln[24:27].strip().upper()
            ic = ln[22:23].strip()
            if std_res in STANDARD_AA and m_res:
                try:
                    modres_keys.add((ch, int(ln[18:22]), ic, m_res))
                except ValueError:
                    pass
        elif rec == "CONECT" and len(ln) >= 16:
            try:
                s0 = int(ln[6:11])
                nbs = [int(ln[k : k + 5]) for k in range(11, min(len(ln), 31), 5) if ln[k : k + 5].strip()]
                conect_map.setdefault(s0, []).extend(nbs)
            except ValueError:
                pass
        elif rec in ("ATOM", "HETATM") and not model_done and len(ln) >= 54:
            alt = ln[16:17].strip()
            raw_aname = ln[12:16]
            aname = raw_aname.strip()
            resname = ln[17:20].strip().upper()
            chain = ln[21:22].strip() or "A"
            icode = ln[26:27].strip()
            try:
                resseq = int(ln[22:26])
                coord = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
            except ValueError:
                continue
            if not np.all(np.isfinite(coord)):
                continue
            seen_coord = True
            bf = 0.0
            if len(ln) > 60:
                try:
                    bf_val = float(ln[60:66])
                    if math.isfinite(bf_val):
                        bf = bf_val
                except ValueError:
                    pass
            raw_elem = ln[76:78].strip() if len(ln) > 76 else ""
            elem = raw_elem.capitalize() if raw_elem else pdb_element_from_name(raw_aname, is_hetatm=(rec == "HETATM"))
            raw_records.append(
                (_AtomRecord(rec, aname, resname, chain, resseq, icode, coord, elem, bf, ln[6:11].strip()), alt)
            )

    records = _select_altloc_records(raw_records, modres_keys=modres_keys)
    return _assemble_protein(
        p.stem, records, ss_ranges, conect_map, modres_keys=modres_keys, rebuild=rebuild, kekule=kekule
    )

"""Tests for native protein parsing, active-site graphs, rendering, overlays, surfaces & CLI."""

from __future__ import annotations

import copy
import itertools
import json
import math
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import networkx as nx
import numpy as np
import pytest
from PIL import Image

import xyzrender as xr
import xyzrender.gif as gif_mod
import xyzrender.readers as readers_mod
from tests.conftest import STRUCTURES, make_graph
from xyzrender.align import prepare_view
from xyzrender.cli import main as cli_main
from xyzrender.colors import Color
from xyzrender.config import build_config
from xyzrender.cube import BOHR_TO_ANG
from xyzrender.nci_filter import resolve_nci_types
from xyzrender.parsers import parse_sdf_all
from xyzrender.protein import (
    DEFAULT_SS_COLORS,
    _centripetal_catmull_rom,
    _compute_helix_spline_frames,
    _compute_ribbon_half_vecs,
    _unit,
    build_protein_overlays,
    protein_residue_colors,
    protein_ribbon_anchors,
    resolve_protein_palette,
)
from xyzrender.protein_io import (
    PocketLabel,
    ProteinData,
    Residue,
    _infer_heavy_atom_bonds,
    align_protein_overlay,
    assign_dssp_lite,
    infer_ligand_bonds,
    is_protein_file,
    load_protein,
    transform_protein_points,
)
from xyzrender.protein_scene import (
    _protein_tube_region_config,
    apply_protein_workflow,
    build_protein_graph,
    build_protein_molecule,
    parse_residue_selector,
)
from xyzrender.selectors import resolve_atom_indices
from xyzrender.surfaces import SurfaceAtoms, build_mol_surface_params, protein_surf_arrays
from xyzrender.types import DEFAULT_PROTEIN_OUTLINE_WIDTH, OverlayConfig, RenderConfig, SceneState

if TYPE_CHECKING:
    from collections.abc import Callable

KRAS_PDB = STRUCTURES / "7rpz.pdb"
AF_KRAS_PDB = STRUCTURES / "af_kras.pdb"

# ---------------------------------------------------------------------------
# Shared synthetic builders, helpers & fixtures
# ---------------------------------------------------------------------------


def _pdb_atom(
    serial: int,
    rec: str,
    name: str,
    resname: str,
    chain: str,
    resseq: int,
    xyz: tuple[float, float, float],
    elem: str,
    bf: float = 85.0,
    alt: str = " ",
) -> str:
    x, y, z = xyz
    return (
        f"{rec:<6}{serial:5d} {name:<4}{alt}{resname:>3} {chain}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{bf:6.2f}          {elem:>2}"
    )


def _write_synthetic_protein_pdb(path: Path, *, include_ss_header: bool = True, include_ligand: bool = True) -> Path:
    """Write a 14-residue synthetic PDB (alpha-helix + coil + beta-strand + LIG + COF + MG + HOH)."""
    lines = ["HEADER    SYNTHETIC MINI-PROTEIN"]
    if include_ss_header:
        lines.extend(
            [
                "HELIX    1   1 ALA A    1  ALA A    7  1                                   7",
                "SHEET    1   A 1 VAL A  10  VAL A  14  0                                     ",
            ]
        )
    seq = itertools.count(1)
    lines.append("MODEL        1")
    resnames = ["ALA", "ASP", "LEU", "LYS", "TYR", "GLU", "GLY", "SER", "ALA", "VAL", "ILE", "PHE", "ASN", "VAL"]
    ca_pts: list[tuple[float, float, float]] = []
    for i, rn in enumerate(resnames, start=1):
        if i <= 7:
            ang = math.radians((i - 1) * 100.0)
            cx, cy, cz = 2.3 * math.cos(ang), 2.3 * math.sin(ang), (i - 1) * 1.5
        elif i <= 9:
            cx, cy, cz = 2.3 + (i - 7) * 2.8, 0.5, 9.0 + (i - 7) * 1.2
        else:
            cx, cy, cz = 8.0 + (i - 10) * 3.3, 0.5 * ((-1) ** i), 11.5
        ca_pts.append((cx, cy, cz))
        bf = 95.0 if i <= 7 else (75.0 if i <= 9 else 55.0)
        lines.append(_pdb_atom(next(seq), "ATOM", " N  ", rn, "A", i, (cx - 1.2, cy - 0.3, cz - 0.5), "N", bf))
        lines.append(_pdb_atom(next(seq), "ATOM", " CA ", rn, "A", i, (cx, cy, cz), "C", bf))
        if i == 1:
            lines.append(_pdb_atom(next(seq), "ATOM", " CA ", rn, "A", i, (cx + 5.0, cy, cz), "C", bf, alt="B"))
        lines.append(_pdb_atom(next(seq), "ATOM", " C  ", rn, "A", i, (cx + 1.2, cy + 0.3, cz + 0.5), "C", bf))
        lines.append(_pdb_atom(next(seq), "ATOM", " O  ", rn, "A", i, (cx + 1.2, cy + 1.5, cz + 0.6), "O", bf))
        if rn != "GLY":
            lines.append(_pdb_atom(next(seq), "ATOM", " CB ", rn, "A", i, (cx, cy - 1.5, cz), "C", bf))
        if rn == "ASP":
            for nm, dx, dy, el in ((" CG ", 0.0, -3.0, "C"), (" OD1", 1.1, -3.6, "O"), (" OD2", -1.1, -3.6, "O")):
                lines.append(_pdb_atom(next(seq), "ATOM", nm, rn, "A", i, (cx + dx, cy + dy, cz), el, bf))
        elif rn == "TYR":
            for nm, dx, dy, el in (
                (" CG ", 0.0, -3.0, "C"),
                (" CD1", 1.2, -3.7, "C"),
                (" CE1", 1.2, -5.1, "C"),
                (" CZ ", 0.0, -5.8, "C"),
                (" OH ", 0.0, -7.1, "O"),
                (" CD2", -1.2, -3.7, "C"),
                (" CE2", -1.2, -5.1, "C"),
            ):
                lines.append(_pdb_atom(next(seq), "ATOM", nm, rn, "A", i, (cx + dx, cy + dy, cz), el, bf))

    if include_ligand:
        ax, ay, az = ca_pts[1]
        lx, ly, lz = ax + 2.5, ay - 5.8, az
        for nm, rn, rseq, xyz, el, bf in (
            (" N1 ", "LIG", 201, (lx - 1.0, ly + 0.5, lz), "N", 40.0),
            (" C1 ", "LIG", 201, (lx, ly, lz), "C", 40.0),
            (" C2 ", "LIG", 201, (lx + 1.4, ly, lz), "C", 40.0),
            (" O1 ", "LIG", 201, (lx + 2.1, ly + 1.0, lz), "O", 40.0),
            (" C1 ", "COF", 202, (16.0, 4.0, 12.0), "C", 45.0),
            (" O1 ", "COF", 202, (17.2, 4.0, 12.0), "O", 45.0),
            ("MG  ", "MG", 301, (lx + 2.1, ly + 3.1, lz), "MG", 30.0),
            (" O  ", "HOH", 401, (lx + 4.4, ly + 1.5, lz), "O", 50.0),
            (" O  ", "HOH", 402, (40.0, 40.0, 40.0), "O", 50.0),
        ):
            lines.append(_pdb_atom(next(seq), "HETATM", nm, rn, "A", rseq, xyz, el, bf))

    lines.extend(["ENDMDL", "MODEL        2"])
    lines.append(_pdb_atom(next(seq), "ATOM", " CA ", "ALA", "A", 99, (99.0, 99.0, 99.0), "C", 50.0))
    lines.extend(["ENDMDL", "END"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_synthetic_protein_mmcif(path: Path, *, n_res: int = 12) -> Path:
    """Write a minimal mmCIF protein with *n_res* residues, SS loop, ligand, ion, and water."""
    lines = [
        "data_mini_prot\nloop_\n_struct_conf.conf_type_id\n_struct_conf.beg_auth_asym_id\n"
        "_struct_conf.beg_auth_seq_id\n_struct_conf.end_auth_asym_id\n_struct_conf.end_auth_seq_id\n"
        "HELX_P A 1 A 7\n#\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
        "_atom_site.auth_atom_id\n_atom_site.label_alt_id\n_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n"
        "_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n_atom_site.pdbx_PDB_model_num"
    ]
    seq = itertools.count(1)
    for i in range(1, n_res + 1):
        ang = math.radians((i - 1) * 100.0)
        cx, cy, cz = 2.3 * math.cos(ang), 2.3 * math.sin(ang), (i - 1) * 1.5
        for aname, elem, dx, dy, dz in (
            ("N", "N", -1.2, -0.3, -0.5),
            ("CA", "C", 0.0, 0.0, 0.0),
            ("C", "C", 1.2, 0.3, 0.5),
            ("O", "O", 1.2, 1.5, 0.6),
        ):
            lines.append(
                f"ATOM {next(seq)} {elem} {aname} . ALA A {i} ? {cx + dx:.3f} {cy + dy:.3f} {cz + dz:.3f} 88.0 1"
            )
    for elem, aname, rn, rseq, xyz, bf in (
        ("C", "C1", "LIG", 101, (6.0, 0.0, 3.0), 40.0),
        ("O", "O1", "LIG", 101, (7.25, 0.0, 3.0), 40.0),
        ("ZN", "ZN", "ZN", 201, (9.2, 0.0, 3.0), 30.0),
        ("O", "O", "HOH", 301, (7.25, 2.7, 3.0), 50.0),
    ):
        lines.append(
            f"HETATM {next(seq)} {elem} {aname} . {rn} A {rseq} ? {xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} {bf:.1f} 1"
        )
    lines.append("#")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_synthetic_cubes(tmp_path: Path) -> tuple[Path, Path]:
    """Write a compact aligned (density/sign-rho, gradient) cube pair in the synthetic LIG pocket."""
    n = 10
    step_b = 0.5 / BOHR_TO_ANG
    orig_b = np.array([5.5, -1.0, 0.5]) / BOHR_TO_ANG
    grid_d = np.zeros((n, n, n), dtype=np.float32)
    grid_g = np.full((n, n, n), 10.0, dtype=np.float32)
    grid_d[3:7, 3:7, 3:7] = -0.02
    grid_d[2:5, 2:5, 2:5] = 0.04
    grid_g[3:7, 3:7, 3:7] = 0.15

    def _dump(path: Path, data: np.ndarray) -> Path:
        cx, cy, cz = orig_b + 4 * step_b
        hdr = [
            "test",
            "cube",
            f"    1 {orig_b[0]:12.6f} {orig_b[1]:12.6f} {orig_b[2]:12.6f}",
            f"{n:5d} {step_b:12.6f} 0.0 0.0",
            f"{n:5d} 0.0 {step_b:12.6f} 0.0",
            f"{n:5d} 0.0 0.0 {step_b:12.6f}",
            f"    6 6.0 {cx:12.6f} {cy:12.6f} {cz:12.6f}",
        ]
        vals = data.ravel()
        rows = [" ".join(f"{v:13.5e}" for v in vals[i : i + 6]) for i in range(0, vals.size, 6)]
        path.write_text("\n".join(hdr + rows) + "\n", encoding="utf-8")
        return path

    return _dump(tmp_path / "dens.cube", grid_d), _dump(tmp_path / "grad.cube", grid_g)


def _make_dimer_protein(prot: ProteinData, name: str = "dimer") -> ProteinData:
    return ProteinData(
        name=name, chains={"A": prot.chains["A"], "B": [replace(r, chain="B") for r in prot.chains["A"]]}
    )


def _with_bfactors(prot: ProteinData, fn: Callable[[int, Residue], float]) -> ProteinData:
    return replace(
        prot, chains={ch: [replace(r, bfactor=fn(i, r)) for i, r in enumerate(res)] for ch, res in prot.chains.items()}
    )


def _svg(mol: Any, **kwargs: Any) -> str:
    kwargs.setdefault("canvas_size", 180)
    return str(xr.render(mol, **kwargs))


def _build_overlays(cfg: RenderConfig, state: SceneState) -> list[tuple[float, list[str]]]:
    return build_protein_overlays(
        cfg, state, scale=10.0, cx=0.0, cy=0.0, canvas_w=200, canvas_h=200, fog_col=Color(255, 255, 255), svg_defs=[]
    )


def _run_cli(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.setattr("sys.argv", ["xyzrender", *argv])
    cli_main()


@pytest.fixture(scope="module")
def syn_holo_pdb(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write_synthetic_protein_pdb(tmp_path_factory.mktemp("syn") / "holo.pdb", include_ligand=True)


@pytest.fixture(scope="module")
def syn_apo_pdb(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write_synthetic_protein_pdb(tmp_path_factory.mktemp("syn") / "apo.pdb", include_ligand=False)


@pytest.fixture(scope="module")
def syn_cif(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write_synthetic_protein_mmcif(tmp_path_factory.mktemp("syn") / "mini.cif")


@pytest.fixture(scope="module")
def syn_cubes(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return _write_synthetic_cubes(tmp_path_factory.mktemp("cubes"))


@pytest.fixture(scope="module")
def syn_dimer_pdb(tmp_path_factory: pytest.TempPathFactory, syn_holo_pdb: Path) -> Path:
    raw = syn_holo_pdb.read_text(encoding="utf-8").splitlines()
    lines_a = [ln for ln in raw[: raw.index("ENDMDL")] if ln.startswith(("ATOM", "HETATM"))]
    chain_b = [
        ln[:21] + "B" + ln[22:30] + f"{float(ln[30:38]) + 10.0:8.3f}" + ln[38:]
        for ln in lines_a
        if ln.startswith("ATOM")
    ]
    out = tmp_path_factory.mktemp("syn") / "dimer.pdb"
    out.write_text("\n".join([*lines_a, *chain_b, "END"]) + "\n", encoding="utf-8")
    return out


@pytest.fixture(scope="module")
def syn_poses(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    d = tmp_path_factory.mktemp("poses")
    files = {
        "apo": "4\nd\nC 3.8 1.2 2.0\nC 5.2 1.2 2.0\nO 5.9 2.3 2.0\nN 3.1 2.3 2.0\n",
        "pose2": "4\np2\nC 6.5 2.5 3.0\nC 7.9 2.5 3.0\nO 8.6 3.6 3.0\nN 5.8 3.6 3.0\n",
        "drug_b": ("6\ndb\nC 5.5 1.0 2.5\nC 6.9 1.0 2.5\nC 7.6 2.2 2.5\nC 6.9 3.4 2.5\nO 5.5 3.4 2.5\nN 4.8 2.2 2.5\n"),
        "mini": "2\np\nC 4.5 1.8 1.5\nO 5.9 1.8 1.5\n",
    }
    paths = {k: d / f"{k}.xyz" for k in files}
    for k, p in paths.items():
        p.write_text(files[k], encoding="utf-8")
    return SimpleNamespace(**paths)


@pytest.fixture(scope="module")
def _syn_holo_base(syn_holo_pdb: Path) -> xr.Molecule:
    return xr.load(syn_holo_pdb)


@pytest.fixture(scope="module")
def _syn_apo_base(syn_apo_pdb: Path) -> xr.Molecule:
    return xr.load(syn_apo_pdb)


@pytest.fixture(scope="module")
def _kras_base() -> xr.Molecule:
    return xr.load(KRAS_PDB)


@pytest.fixture(scope="module")
def _af_kras_base() -> xr.Molecule:
    return xr.load(AF_KRAS_PDB)


@pytest.fixture
def syn_holo(_syn_holo_base: xr.Molecule) -> xr.Molecule:
    return _syn_holo_base.copy()


@pytest.fixture
def syn_apo(_syn_apo_base: xr.Molecule) -> xr.Molecule:
    return _syn_apo_base.copy()


@pytest.fixture
def kras_mol(_kras_base: xr.Molecule) -> xr.Molecule:
    return _kras_base.copy()


@pytest.fixture
def af_kras_mol(_af_kras_base: xr.Molecule) -> xr.Molecule:
    return _af_kras_base.copy()


# ---------------------------------------------------------------------------
# 1. Detection, PDB/mmCIF parsing, DSSP-lite & bond perception
# ---------------------------------------------------------------------------


class TestProteinParsingAndBonds:
    """Fast detection, PDB/mmCIF parsing, DSSP-lite, altLoc/NaN/DNA handling & ligand/PTM bonds."""

    def test_detection_and_atomistic_fallback(
        self,
        tmp_path: Path,
        syn_holo_pdb: Path,
        syn_apo_pdb: Path,
        syn_cif: Path,
        syn_poses: SimpleNamespace,
    ) -> None:
        assert is_protein_file(syn_holo_pdb) is True
        assert is_protein_file(syn_cif) is True

        hexapep = _write_synthetic_protein_mmcif(tmp_path / "hexapep.cif", n_res=6)
        assert is_protein_file(hexapep) is False
        assert is_protein_file(hexapep, min_residues=6) is True

        small_pdb = tmp_path / "tri.pdb"
        small_pdb.write_text(
            f"{_pdb_atom(1, 'ATOM', ' CA ', 'ALA', 'A', 1, (0.0, 0.0, 0.0), 'C', 20.0)}\n"
            f"{_pdb_atom(2, 'ATOM', ' CA ', 'PHE', 'A', 2, (3.8, 0.0, 0.0), 'C', 20.0)}\nEND\n",
            encoding="utf-8",
        )
        assert is_protein_file(small_pdb) is False
        assert is_protein_file(tmp_path / "missing.pdb") is False
        assert is_protein_file(syn_poses.mini) is False

        # protein=False parses .mmcif, .cif, and .ent as atomistic Molecules
        mini_cif = tmp_path / "mini.mmcif"
        mini_cif.write_text(
            "data_mini\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
            "_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
            "_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
            "HETATM 1 C C1 LIG A 1 0.0 0.0 0.0\nHETATM 2 O O1 LIG A 1 1.2 0.0 0.0\n",
            encoding="utf-8",
        )
        atomistic = xr.load(mini_cif, protein=False)
        assert atomistic.protein is None
        assert atomistic.graph.number_of_nodes() == 2
        assert len(xr.load(syn_cif, protein=False, quick=True).graph) > 20
        ent = tmp_path / "mini.ent"
        shutil.copy2(syn_apo_pdb, ent)
        assert len(xr.load(ent, protein=False, quick=True).graph) > 20

        # load(..., protein=True) rejects non-PDB/mmCIF files & SMILES instead of blank SVG
        with pytest.raises(ValueError, match="PDB or mmCIF"):
            xr.load(syn_poses.mini, protein=True)
        with pytest.raises(ValueError, match="PDB or mmCIF"):
            xr.load("CCO", smiles=True, protein=True)

    def test_pdb_mmcif_parsing_and_edge_cases(self, tmp_path: Path, syn_holo: xr.Molecule, syn_cif: Path) -> None:
        prot = syn_holo.protein
        assert prot is not None
        assert prot.n_residues == 14  # MODEL 2 ignored
        assert prot.chains["A"][0].ca is not None
        assert np.allclose(prot.chains["A"][0].ca, [2.3, 0.0, 0.0], atol=1e-2)  # altLoc A kept
        assert prot.has_header_ss is True
        assert prot.chains["A"][2].ss == "H"
        assert prot.chains["A"][11].ss == "E"
        assert {lg.resname for lg in prot.ligands} == {"LIG", "COF"}
        assert len(prot.ions) == 1
        assert prot.ions[0].element == "Mg"
        assert len(prot.waters) == 2

        # mmCIF parity & DSSP-lite fallback
        cif_prot = load_protein(syn_cif)
        assert cif_prot.n_residues == 12
        assert cif_prot.chains["A"][2].ss == "H"
        assert cif_prot.ions[0].element == "Zn"
        no_ss = load_protein(_write_synthetic_protein_pdb(tmp_path / "no_ss.pdb", include_ss_header=False))
        assert no_ss.has_header_ss is False
        assign_dssp_lite(no_ss.chains["A"])
        assert all(r.ss in ("H", "E", "C") for r in no_ss.chains["A"])

        # Missing element cols 77-78 must not misclassify CA/SG/NE2 as Ca/Sg/Ne
        no_elem = tmp_path / "no_elem.pdb"
        no_elem.write_text(
            "ATOM      1  N   CYS A   1       0.000   0.000   0.000  1.00 20.00\n"
            "ATOM      2  CA  CYS A   1       1.450   0.000   0.000  1.00 20.00\n"
            "ATOM      3  SG  CYS A   1       3.700  -0.750   1.250  1.00 20.00\n"
            "ATOM      4  CA  HIS A   2       5.000   0.000   0.000  1.00 20.00\n"
            "ATOM      5  NE2 HIS A   2       6.500   0.000   0.000  1.00 20.00\nEND\n",
            encoding="utf-8",
        )
        p_ne = load_protein(no_elem)
        assert p_ne.chains["A"][0].elements["CA"] == "C"
        assert p_ne.chains["A"][0].elements["SG"] == "S"
        assert p_ne.chains["A"][1].elements["NE2"] == "N"

        # Mixed altLoc, NaN coord/bfactor, duplicate blank-altLoc HETATM names, missing MODEL 1, PRO ring N
        edge = tmp_path / "edge.pdb"
        edge.write_text(
            "ATOM      1  N   PRO A   1       0.000   0.000   0.000  1.00 15.00           N\n"
            "ATOM      2  CA  PRO A   1       1.450   0.000   0.000  1.00 15.00           C\n"
            "ATOM      3  CA BPRO A   1       9.999   0.000   0.000  1.00 99.00           C\n"
            "ATOM      4  CB APRO A   1       2.000   1.200   0.500  1.00 15.00           C\n"
            "ATOM      5  CB BPRO A   1       9.000   1.200   0.500  1.00 99.00           C\n"
            "ATOM      6  CG  PRO A   1       1.200   2.200  -0.200  1.00 15.00           C\n"
            "ATOM      7  CD  PRO A   1      -0.100   1.400  -0.300  1.00 15.00           C\n"
            "ATOM      8  CA  ALA A   2       0.000   0.000   3.800  1.00   nan           C\n"
            "ATOM      9  CA  ALA A   3         nan   0.000   7.600  1.00 20.00           C\n"
            "HETATM   10  C   DKD A 201       5.000   0.000   0.000  1.00 10.00           C\n"
            "HETATM   11  C   DKD A 201       6.400   0.000   0.000  1.00 10.00           C\n"
            "HETATM   12  O   DKD A 201       7.100   1.200   0.000  1.00 10.00           O\n"
            "ENDMDL\nMODEL        2\n"
            "ATOM     13  CA  ALA A   4       5.000   0.000   0.000  1.00 20.00           C\nENDMDL\n",
            encoding="utf-8",
        )
        p_e = load_protein(edge)
        assert p_e.n_residues == 2  # NaN res 3 & Model 2 res 4 skipped
        assert p_e.chains["A"][0].bfactor == pytest.approx(15.0)
        assert np.allclose(p_e.chains["A"][0].atoms["CB"], [2.0, 1.2, 0.5])
        assert p_e.chains["A"][1].bfactor == 0.0
        assert len(p_e.ligands[0].elements) == 3  # duplicate "C" names retained
        g_pro, p_pro = build_protein_graph(p_e, sidechains="A:1")
        assert {"CA", "N", "CB", "CG", "CD"} <= {g_pro.nodes[n].get("atom_name") for n in p_pro.sidechain_nodes}

    def test_mmcif_charged_ions_truncated_pdb_and_modres(self, tmp_path: Path) -> None:
        # mmCIF mid-loop comments, blank lines, non-float bfactor, charged type_symbol (O2-, MG2+, PD2+)
        cif_edge = tmp_path / "cif_edge.cif"
        cif_edge.write_text(
            "data_c\nloop_\n_atom_site.group_PDB\n_atom_site.type_symbol\n_atom_site.auth_atom_id\n"
            "_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n"
            "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n"
            "ATOM C CA ALA A 1 0.0 0.0 0.0 20.0\nATOM O2- O ALA A 1 1.2 0.0 0.0 20.0\n\n# comment\n"
            "ATOM C CA ALA A 2 3.8 0.0 0.0 bad_bf\n"
            "HETATM MG2+ MG MG A 101 4.0 0.0 0.0 20.0\nHETATM PD2+ PD PD A 102 8.0 0.0 0.0 20.0\n#\n",
            encoding="utf-8",
        )
        p_c = load_protein(cif_edge)
        assert p_c.n_residues == 2
        assert p_c.chains["A"][0].elements["O"] == "O"
        assert p_c.chains["A"][1].bfactor == 0.0
        assert {ion.element for ion in p_c.ions} == {"Mg", "Pd"}

        # Truncated PDB line (len=64, B-factor in cols 61-64) + SEC/PYL/SEP + partial CONECT
        trunc_pdb = tmp_path / "trunc.pdb"
        trunc_pdb.write_text(
            "ATOM      1  CA  SEC A   1       0.000   0.000   0.000  1.00 87.5\n"
            "ATOM      2  CA  PYL A   2       3.800   0.000   0.000  1.00 75.00           C\n"
            "ATOM      3  CA  SEP A   3       7.600   0.000   0.000  1.00 20.00           C\n"
            "HETATM    4  C1  LIG A 101      20.000   0.000   0.000  1.00 20.00           C\n"
            "HETATM    5  C2  LIG A 101      21.500   0.000   0.000  1.00 20.00           C\n"
            "HETATM    6  C3  LIG A 101      23.000   0.000   0.000  1.00 20.00           C\n"
            "CONECT    4    5\nEND\n",
            encoding="utf-8",
        )
        p_tr = load_protein(trunc_pdb)
        assert [r.resname for r in p_tr.chains["A"]] == ["SEC", "PYL", "SEP"]
        assert p_tr.chains["A"][0].bfactor == pytest.approx(87.5)
        assert len(p_tr.ligands) == 1
        assert len(p_tr.ligands[0].bonds) == 2

        # PDB MODRES keeps arbitrary custom modified amino acid inside polymer chain (not as a ligand)
        mod_pdb = tmp_path / "modres.pdb"
        mod_pdb.write_text(
            "MODRES 1ABC XCS A    2  CYS  CUSTOM MODIFIED CYS\n"
            "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
            "HETATM    2  CA  XCS A   2       3.800   0.000   0.000  1.00 25.00           C\n"
            "HETATM    3  CB  XCS A   2       3.800   1.500   0.000  1.00 25.00           C\n"
            "ATOM      4  CA  GLY A   3       7.600   0.000   0.000  1.00 30.00           C\nEND\n",
            encoding="utf-8",
        )
        p_mod = load_protein(mod_pdb)
        assert [r.resname for r in p_mod.chains["A"]] == ["ALA", "XCS", "GLY"]
        assert p_mod.ligands == []

    def test_ligand_aromatic_and_carboxylate_bond_perception(self, tmp_path: Path) -> None:
        # H-free benzene + carbonyl + hydroxyl + PHE sidechain + CONECT-less 5-ring & carboxylate
        seq = itertools.count(1)
        lines = [
            _pdb_atom(next(seq), "ATOM", nm, "PHE", "A", 1, (x, y, 0.0), el, 20.0)
            for nm, el, x, y in (
                (" N  ", "N", 10.0, 0.0),
                (" CA ", "C", 11.45, 0.0),
                (" CB ", "C", 12.0, 1.4),
                (" CG ", "C", 13.5, 1.4),
                (" CD1", "C", 14.2, 2.6),
                (" CD2", "C", 14.2, 0.2),
                (" CE1", "C", 15.6, 2.6),
                (" CE2", "C", 15.6, 0.2),
                (" CZ ", "C", 16.3, 1.4),
            )
        ]
        for k in range(6):
            ang = math.radians(60 * k)
            xy = (1.39 * math.cos(ang), 1.39 * math.sin(ang), 0.0)
            lines.append(_pdb_atom(next(seq), "HETATM", f" C{k + 1} ", "BEN", "A", 201, xy, "C", 15.0))
        for nm, el, x, y in (
            (" C7 ", "C", 2.89, 0.0),
            (" O1 ", "O", 3.505, 1.065),
            (" C8 ", "C", -2.89, 0.0),
            (" O2 ", "O", -3.6, 1.24),
        ):
            lines.append(_pdb_atom(next(seq), "HETATM", nm, "BEN", "A", 201, (x, y, 0.0), el, 15.0))
        r5 = 1.38 / (2.0 * math.sin(math.pi / 5.0))
        for i in range(5):
            ang = 2 * math.pi * i / 5
            xy5 = (20.0 + r5 * math.cos(ang), r5 * math.sin(ang), 0.0)
            lines.append(_pdb_atom(next(seq), "HETATM", f" C{i + 1} ", "RNG", "A", 202, xy5, "C", 15.0))
        for nm, el, x, y in ((" C1 ", "C", 30.0, 0.0), (" O1 ", "O", 30.63, 1.091), (" O2 ", "O", 30.63, -1.091)):
            lines.append(_pdb_atom(next(seq), "HETATM", nm, "COO", "A", 203, (x, y, 0.0), el, 15.0))
        pdb = tmp_path / "bonds.pdb"
        pdb.write_text("\n".join([*lines, "END"]) + "\n", encoding="utf-8")

        prot = load_protein(pdb)
        by_rn = {lg.resname: lg for lg in prot.ligands}
        assert len(by_rn["RNG"].bonds) == 5
        assert len(by_rn["COO"].bonds) == 2

        g, p_ann = build_protein_graph(prot, sidechains="A:1")
        ben = {g.nodes[n]["atom_name"]: n for n in p_ann.ligand_nodes if g.nodes[n]["resname"] == "BEN"}
        assert g[ben["C1"]][ben["C2"]]["bond_order"] == pytest.approx(1.5)
        assert g[ben["C7"]][ben["O1"]]["bond_order"] == pytest.approx(2.0)
        assert g[ben["C8"]][ben["O2"]]["bond_order"] == pytest.approx(1.0)
        assert not any(d.get("bond_order", 1.0) >= 2.5 for _, _, d in g.edges(data=True))
        assert len(g.graph["aromatic_rings"]) == 3  # BEN + RNG + PHE1

        # Planar thiophene ring (C-S ~1.72 A) & delocalized carboxylate -COO- receive bo=1.5
        thio = np.array(
            [[0.0, 1.19, 0.0], [-1.24, 0.0, 0.0], [-0.71, -1.27, 0.0], [0.71, -1.27, 0.0], [1.24, 0.0, 0.0]]
        )
        thio_bonds = _infer_heavy_atom_bonds(thio, ["S", "C", "C", "C", "C"])
        assert len(thio_bonds) == 5
        assert all(bo == pytest.approx(1.5) for _, _, bo in thio_bonds)

        coo_coords = np.array([[0.0, 0.0, 0.0], [1.50, 0.0, 0.0], [2.15, 1.08, 0.0], [2.15, -1.08, 0.0]])
        coo_bonds = {(min(i, j), max(i, j)): o for i, j, o in infer_ligand_bonds(coo_coords, ["C", "C", "O", "O"])}
        assert coo_bonds[(1, 2)] == pytest.approx(1.5)
        assert coo_bonds[(1, 3)] == pytest.approx(1.5)

    def test_ptm_sidechain_bond_perception(self, tmp_path: Path) -> None:
        # Modified residues (SEP with OP1/OP2/OP3, HYP) have zero unbonded heavy atoms
        ptm_atoms = [
            (" N  ", "SEP", 1, (0.0, 0.0, 0.0), "N"),
            (" CA ", "SEP", 1, (1.45, 0.0, 0.0), "C"),
            (" CB ", "SEP", 1, (2.0, 1.4, 0.0), "C"),
            (" OG ", "SEP", 1, (3.4, 1.4, 0.0), "O"),
            (" P  ", "SEP", 1, (4.2, 2.75, 0.0), "P"),
            (" OP1", "SEP", 1, (5.65, 2.75, 0.0), "O"),
            (" OP2", "SEP", 1, (3.6, 3.95, 0.6), "O"),
            (" OP3", "SEP", 1, (3.6, 2.75, -1.35), "O"),
            (" CA ", "HYP", 2, (5.0, 0.0, 0.0), "C"),
            (" N  ", "HYP", 2, (3.6, 0.0, 0.0), "N"),
            (" CB ", "HYP", 2, (5.6, -1.4, 0.0), "C"),
            (" CG ", "HYP", 2, (4.5, -2.3, 0.0), "C"),
            (" CD ", "HYP", 2, (3.3, -1.4, 0.0), "C"),
            (" OD1", "HYP", 2, (4.5, -3.7, 0.0), "O"),
        ]
        ptm = tmp_path / "ptm.pdb"
        ptm_lines = [
            _pdb_atom(k, "HETATM", nm, rn, "A", rs, xyz, el, 20.0)
            for k, (nm, rn, rs, xyz, el) in enumerate(ptm_atoms, 1)
        ]
        ptm.write_text("\n".join([*ptm_lines, "END"]) + "\n", encoding="utf-8")
        g_ptm, p_ptm = build_protein_graph(load_protein(ptm), sidechains="A:1,A:2")
        assert len(p_ptm.sidechain_nodes) >= 12
        assert all(g_ptm.degree(n) >= 1 for n in p_ptm.sidechain_nodes)

    def test_dssp_lite_ca_only_fast_path_and_spatial_hash_parity(self, kras_mol: xr.Molecule) -> None:
        """assign_dssp_lite exits immediately on Ca-only chains and matches across replicated all-atom copies."""
        ca_only = [
            Residue("A", i + 1, "ALA", atoms={"CA": np.array([i * 3.8, 0.0, 0.0])}, elements={"CA": "C"}, ss="H")
            for i in range(1500)
        ]
        assign_dssp_lite(ca_only)
        assert all(r.ss == "C" for r in ca_only)

        assert kras_mol.protein is not None
        base = [r for ch in kras_mol.protein.chains.values() for r in ch]
        replicated = [
            replace(
                r,
                chain=chr(65 + k),
                atoms={nm: c + np.array([k * 60.0, 0.0, 0.0]) for nm, c in r.atoms.items()},
                ss="C",
            )
            for k in range(6)
            for r in base
        ]
        assign_dssp_lite(replicated)
        n0 = len(base)
        ref_ss = [r.ss for r in replicated[:n0]]
        assert ref_ss.count("H") > 40
        assert ref_ss.count("E") > 20
        for k in range(1, 6):
            assert [r.ss for r in replicated[k * n0 : (k + 1) * n0]] == ref_ss

    def test_mixed_protein_dna_warns_and_atomistic_fallback_keeps_all(
        self, tmp_path: Path, syn_apo_pdb: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Non-protein ATOM chains (e.g. DNA) log an explicit warning in ribbon mode and render under protein=False."""
        raw_lines = syn_apo_pdb.read_text(encoding="utf-8").splitlines()
        base_lines = [ln for ln in raw_lines[: raw_lines.index("ENDMDL")] if ln.startswith(("ATOM", "HETATM"))]
        seq = itertools.count(500)
        for idx, rname in enumerate(["DA", "DC", "DG", "DT", "DA", "DG"], 1):
            x = 20.0 + idx * 3.4
            base_lines.append(_pdb_atom(next(seq), "ATOM", " P  ", rname, "D", idx, (x, 5.0, 0.0), "P", 20.0))
            base_lines.append(_pdb_atom(next(seq), "ATOM", " C1'", rname, "D", idx, (x, 6.5, 0.0), "C", 20.0))
        mixed_pdb = tmp_path / "protein_dna.pdb"
        mixed_pdb.write_text("\n".join([*base_lines, "END"]) + "\n", encoding="utf-8")

        with caplog.at_level("WARNING", logger="xyzrender.protein_io"):
            pdata = load_protein(mixed_pdb)
        assert "A" in pdata.chains
        assert "D" not in pdata.chains
        assert any("Skipped 6 non-protein ATOM residue(s) in chain(s) D" in rec.message for rec in caplog.records)
        assert any("--no-protein" in rec.message for rec in caplog.records)

        mol_atom = xr.load(mixed_pdb, protein=False)
        assert mol_atom.protein is None
        assert "P" in {d["symbol"] for _, d in mol_atom.graph.nodes(data=True)}
        assert "<svg" in _svg(mol_atom)

    def test_altloc_b_before_a_matches_atomistic_parser(self, tmp_path: Path, syn_apo_pdb: Path) -> None:
        """Both PDB parsers prefer blank/'A'/'1' over 'B' regardless of file order and keep B-only atoms."""
        out_lines: list[str] = []
        ca_replaced = False
        for ln in syn_apo_pdb.read_text(encoding="utf-8").splitlines():
            if not ca_replaced and ln.startswith("ATOM") and ln[12:16].strip() == "CA":
                # Put conformer B (+0.15 A in x) BEFORE conformer A AND add a B-only CB in the SAME residue.
                x_a = float(ln[30:38])
                out_lines.extend(
                    [
                        ln[:16] + "B" + ln[17:30] + f"{x_a + 0.15:8.3f}" + ln[38:],
                        ln[:16] + "A" + ln[17:],
                        f"ATOM  9998  CB B{ln[17:26]}    {x_a + 1.52:8.3f}{ln[38:54]}  1.00 20.00           C  ",
                    ]
                )
                ca_replaced = True
                continue
            out_lines.append(ln)
            if ln.startswith("ATOM") and ln[12:16].strip() == "CA" and int(ln[22:26]) == 2:
                x_cb = float(ln[30:38]) + 1.52
                out_lines.append(f"ATOM  9999  CB B{ln[17:26]}    {x_cb:8.3f}{ln[38:54]}  1.00 20.00           C  ")
        assert ca_replaced
        pdb = tmp_path / "alt_b_before_a.pdb"
        pdb.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

        mol = xr.load(pdb)
        assert mol.protein is not None
        assert len(mol.protein.source_symbols) == len(xr.load(pdb, protein=False).graph)
        assert xr.measure(pdb, "d") == xr.measure(mol, "d")
        assert "CB" in mol.protein.chains["A"][0].atoms
        assert "CB" in mol.protein.chains["A"][1].atoms

        # mmCIF also prefers altLoc 'A' even when 'B' appears first.
        cif = tmp_path / "alt_b_before_a.cif"
        cif.write_text(
            "data_alt\nloop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n"
            "_atom_site.label_comp_id\n_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n"
            "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.type_symbol\n"
            "ATOM CA B ALA A 1 9.0 0.0 0.0 C\nATOM CA A ALA A 1 1.0 0.0 0.0 C\n",
            encoding="utf-8",
        )
        pdata_cif = load_protein(cif)
        assert pdata_cif.chains["A"][0].ca is not None
        assert float(pdata_cif.chains["A"][0].ca[0]) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 2. Pocket discovery, NCIs, ions, waters & selectors
# ---------------------------------------------------------------------------


class TestProteinGraphAndPocket:
    """Native atomistic graph assembly, pocket discovery, NCIs, waters & selectors."""

    def test_residue_selectors(self, syn_holo: xr.Molecule) -> None:
        prot = syn_holo.protein
        assert prot is not None
        sel = parse_residue_selector("A:2,A:10-12,TYR5", prot)
        assert {("A", 2, ""), ("A", 5, ""), ("A", 10, ""), ("A", 11, ""), ("A", 12, "")} == sel
        prot_aa = replace(prot, chains={**prot.chains, "AA": [replace(r, chain="AA") for r in prot.chains["A"]]})
        assert ("AA", 2, "") in parse_residue_selector("AA:2", prot_aa)
        with pytest.raises(ValueError, match="Invalid residue selector"):
            parse_residue_selector("NOT_VALID!!!", prot)
        with pytest.raises(ValueError, match="insertion codes"):
            parse_residue_selector("A:52A-55", prot)

        # Selectors: "PI" / "NO" ligand resnames work; "ligand" fails on small molecules
        g_prot = make_graph(
            [
                ("P", (0, 0, 0), {"atomic_number": 15, "protein_role": "ligand", "resname": "PI", "chain": "A"}),
                ("N", (1, 0, 0), {"atomic_number": 7, "protein_role": "ligand", "resname": "NO", "chain": "A"}),
                ("O", (2, 0, 0), {"atomic_number": 8, "protein_role": "ligand", "resname": "NO", "chain": "A"}),
            ]
        )
        assert resolve_atom_indices("PI", g_prot) == {0}
        assert resolve_atom_indices("NO", g_prot) == {1, 2}
        with pytest.raises(ValueError, match="Unknown"):
            resolve_atom_indices("ligand", make_graph([("C", (0, 0, 0), {"atomic_number": 6})]))

    def test_pocket_ncis_waters_and_filters(self, tmp_path: Path, syn_holo_pdb: Path, syn_holo: xr.Molecule) -> None:
        prot = syn_holo.protein
        assert prot is not None

        # Default: ligands + ions, no waters/sidechains
        g0, p0 = build_protein_graph(prot)
        assert len(p0.ligand_nodes) == 6
        assert len(p0.sidechain_nodes) == 0
        assert p0.pocket_labels == []
        assert any(g0.nodes[n].get("protein_role") == "ion" for n in g0.nodes)
        assert not any(g0.nodes[n].get("protein_role") == "water" for n in g0.nodes)

        # Pocket + detect_ncis + pocket_waters + focus="LIG"
        g1, p1 = build_protein_graph(prot, pocket=4.5, pocket_waters=True, detect_ncis=True, focus_ligand="LIG")
        assert len(p1.sidechain_nodes) > 0
        assert len(p1.focus_ligand_nodes) > 0
        assert all(isinstance(lbl, PocketLabel) for lbl in p1.pocket_labels)
        assert any("Asp2" in lbl.text for lbl in p1.pocket_labels)
        assert sum(1 for _, _, d in g1.edges(data=True) if d.get("NCI")) >= 2
        assert sum(1 for _, d in g1.nodes(data=True) if d.get("protein_role") == "water") == 1
        cof_nodes = {n for n, d in g1.nodes(data=True) if d.get("resname") == "COF"}
        assert cof_nodes
        assert not (cof_nodes & set(p1.focus_nodes))

        # detect_ncis alone selects only NCI residues; pocket alone draws sidechains without NCI dashes
        g_nci, p_nci = build_protein_graph(prot, detect_ncis=True, focus_ligand="LIG")
        assert len(p_nci.sidechain_nodes) > 0
        assert any(d.get("NCI") for _, _, d in g_nci.edges(data=True))
        g_pkt, p_pkt = build_protein_graph(prot, pocket=4.5, detect_ncis=False)
        assert len(p_pkt.sidechain_nodes) > 0
        assert not any(d.get("NCI") for _, _, d in g_pkt.edges(data=True))

        # show_ligands=False hides ligands while preserving ions
        g2, _ = build_protein_graph(prot, show_ligands=False)
        assert not any(d.get("protein_role") == "ligand" for _, d in g2.nodes(data=True))
        assert any(d.get("protein_role") == "ion" for _, d in g2.nodes(data=True))

        # load(..., nci_detect=True), invalid detect_nci, exclude="sidechains"/"ligand"
        mol_nci = xr.load(syn_holo_pdb, nci_detect=True)
        assert "stroke-dasharray=" in _svg(mol_nci, focus="LIG")
        with pytest.raises(ValueError, match="Unknown NCI type"):
            xr.render(mol_nci, detect_nci="totally_bogus_nci")
        assert "Asp2" not in _svg(mol_nci, pocket=4.5, pocket_labels=True, exclude="sidechains")
        metalfree = tmp_path / "metalfree.pdb"
        metalfree.write_text(
            "\n".join(ln for ln in syn_holo_pdb.read_text(encoding="utf-8").splitlines() if " MG " not in ln) + "\n",
            encoding="utf-8",
        )
        assert _svg(metalfree, exclude="ligand", protein_style="tube", fog=False).count("<line ") == 0

    def test_pocket_metals_covalent_and_counterion_guards(self, tmp_path: Path, syn_holo_pdb: Path) -> None:
        # Short Zn-His2 coord (1.95 A) produces NCI; ligand H near Cys SG does NOT form fake covalent bond
        zn_pdb = tmp_path / "zn_cys.pdb"
        zn_pdb.write_text(
            "ATOM      1  CA  CYS A   1       1.450   0.000   0.000  1.00 20.00           C\n"
            "ATOM      2  SG  CYS A   1       3.700  -0.750   1.250  1.00 20.00           S\n"
            "ATOM      3  CA  HIS A   2       5.000   0.000   0.000  1.00 20.00           C\n"
            "ATOM      4  NE2 HIS A   2       6.500   0.000   0.000  1.00 20.00           N\n"
            "HETATM    5 ZN    ZN A 201       8.450   0.000   0.000  1.00 20.00          ZN\n"
            "HETATM    6  C1  LIG A 301       3.700  -3.500   1.250  1.00 20.00           C\n"
            "HETATM    7  H1  LIG A 301       3.700  -2.400   1.250  1.00 20.00           H\nEND\n",
            encoding="utf-8",
        )
        g_zn, p_zn = build_protein_graph(load_protein(zn_pdb), pocket=4.5, detect_ncis=True)
        zn_id = next(n for n, d in g_zn.nodes(data=True) if d["symbol"] == "Zn")
        assert any(g_zn.edges[zn_id, v].get("NCI") for v in g_zn.neighbors(zn_id))
        assert any("His2" in lbl.text for lbl in p_zn.pocket_labels)
        h_id = next(n for n, d in g_zn.nodes(data=True) if d["symbol"] == "H")
        assert all(nb not in p_zn.sidechain_nodes for nb in g_zn.neighbors(h_id))

        # Non-metal Cl- counterion must NOT form bogus halogen NCIs or pull orphan waters
        cl_lines = [
            ln for ln in syn_holo_pdb.read_text(encoding="utf-8").splitlines() if not ln.startswith(("HETATM", "END"))
        ]
        cl_lines.extend(
            [
                _pdb_atom(201, "HETATM", "CL  ", "CL", "A", 501, (4.5, 2.0, 0.0), "CL", 20.0),
                _pdb_atom(202, "HETATM", " O  ", "HOH", "A", 601, (6.5, 2.0, 0.0), "O", 20.0),
                "END",
            ]
        )
        cl_pdb = tmp_path / "cl.pdb"
        cl_pdb.write_text("\n".join(cl_lines) + "\n", encoding="utf-8")
        g_cl, _ = build_protein_graph(load_protein(cl_pdb), pocket=4.5, pocket_waters=True, detect_ncis=True)
        assert not any(d.get("NCI") for _, _, d in g_cl.edges(data=True))
        assert not any(d.get("protein_role") == "water" for _, d in g_cl.nodes(data=True))

        # Covalent link with detect_ncis=False preserves all pocket labels (does not collapse to 1 residue)
        cov_pdb = tmp_path / "cov.pdb"
        cov_pdb.write_text(
            "ATOM      1  CA  CYS A   1       0.000   0.000   0.000  1.00 20.00           C\n"
            "ATOM      2  SG  CYS A   1       1.500   0.000   0.000  1.00 20.00           S\n"
            "ATOM      3  CA  ASP A   2       5.000   0.000   0.000  1.00 20.00           C\n"
            "ATOM      4  OD1 ASP A   2       4.500   1.000   0.000  1.00 20.00           O\n"
            "HETATM    5  C1  LIG A 101       3.200   0.000   0.000  1.00 20.00           C\nEND\n",
            encoding="utf-8",
        )
        _, p_cov = build_protein_graph(load_protein(cov_pdb), pocket=4.5, detect_ncis=False)
        assert {"Cys1", "Asp2"} <= {lbl.text for lbl in p_cov.pocket_labels}

        # Multi-metal focus_ligand inclusion is order-independent (no transitive chaining)
        dimetal = tmp_path / "dimetal.pdb"
        dimetal.write_text(
            "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
            "HETATM    2 MG    MG A 101      10.000   0.000   0.000  1.00 20.00          MG\n"
            "HETATM    3 ZN    ZN A 102      13.500   0.000   0.000  1.00 20.00          ZN\n"
            "HETATM    4 FE    FE A 103       6.500   0.000   0.000  1.00 20.00          FE\nEND\n",
            encoding="utf-8",
        )
        g_dm, p_dm = build_protein_graph(load_protein(dimetal), focus_ligand="ZN")
        assert {g_dm.nodes[n]["symbol"] for n in p_dm.focus_ligand_nodes} == {"Zn", "Mg"}

    def test_protein_nci_classification_and_unsupported_type_rejection(
        self, syn_holo_pdb: Path, kras_mol: xr.Molecule
    ) -> None:
        """Protein pocket NCI filtering rejects unsupported types and preserves exact nci_type labels."""
        assert kras_mol.protein is not None
        mol_nci = xr.load(syn_holo_pdb, nci_detect="hb")
        assert mol_nci.protein_nci_types is not None
        assert "hbond" in mol_nci.protein_nci_types

        for bad in ("pi", "hb_pi", "hbond_bifurcated", "hbond,pi"):
            with pytest.raises(ValueError, match="Protein pocket NCI detection does not support"):
                xr.render(kras_mol, focus="6IC", pocket=4.0, detect_nci=bad)
            with pytest.raises(ValueError, match="Protein pocket NCI detection does not support"):
                xr.load(syn_holo_pdb, nci_detect=bad)

        def _nci_types(spec: str | None) -> list[str]:
            assert kras_mol.protein is not None
            nt = resolve_nci_types(spec) if spec is not None else None
            g, _ = build_protein_graph(kras_mol.protein, focus_ligand="6IC", pocket=4.0, detect_ncis=True, nci_types=nt)
            return [d["nci_type"] for _, _, d in g.edges(data=True) if d.get("NCI")]

        hb_types = _nci_types("hbond")
        salt_types = _nci_types("salt_bridge")
        assert hb_types
        assert set(hb_types) == {"hbond"}
        assert salt_types
        assert set(salt_types) == {"salt_bridge"}
        assert len(salt_types) < len(hb_types)
        assert {"hbond", "salt_bridge"} <= set(_nci_types(None))


# ---------------------------------------------------------------------------
# 3. Ribbons, geometry invariants, styling & sidechain muting
# ---------------------------------------------------------------------------


class TestProteinRibbonsAndStyling:
    """Ribbon geometry, shading, palettes, outlines, focus opacity, tubes, highlights & pLDDT."""

    def test_styles_colors_and_palette_resolution(self, syn_holo: xr.Molecule, syn_apo: xr.Molecule) -> None:
        assert syn_apo.protein is not None
        assert syn_apo.graph.number_of_nodes() == 0

        for style in ("cartoon", "cylinders", "tube"):
            assert "<path" in _svg(syn_apo, protein_style=style, canvas_size=160)

        # All 8 color modes verified directly + representative SVG renders across palettes/modes
        p_mono = syn_holo.protein
        assert p_mono is not None
        for cmode in ("ss", "chain", "rainbow", "plddt", "batlow", "RdBu", "steelblue", "teal,goldenrod,silver"):
            cols = protein_residue_colors(p_mono, cmode)
            assert len(cols) == p_mono.n_residues
            assert all(c.startswith("#") and len(c) == 7 for c in cols.values())
        for cmode in ("ss", "batlow", "teal,goldenrod,silver"):
            assert "<path" in _svg(syn_apo, protein_color=cmode, surface_style="flat", fog=False, canvas_size=160)

        # protein_color="auto" (monomer->ss, dimer->chain) & palette resolution/guards
        assert protein_residue_colors(p_mono, "auto")[("A", 3, "")] == DEFAULT_SS_COLORS["H"]
        cols_dim = protein_residue_colors(_make_dimer_protein(p_mono), "auto")
        assert cols_dim[("A", 3, "")] != cols_dim[("B", 3, "")]
        assert (
            protein_residue_colors(p_mono, "ss", protein_colors=["teal", "goldenrod", "silver"])[("A", 3, "")]
            == "#008080"
        )
        assert resolve_protein_palette("rdbu") == "RdBu"
        assert resolve_protein_palette("steelblue") is None
        assert protein_residue_colors(p_mono, "batlow", palette_name="coolwarm") == protein_residue_colors(
            p_mono, "batlow", palette_name=None
        )
        assert protein_residue_colors(p_mono, "ss", palette_name="rdbu")
        assert protein_residue_colors(p_mono, "chain", palette_name="rdbu")
        with pytest.raises(ValueError, match="Unknown continuous palette"):
            protein_residue_colors(p_mono, "rainbow", palette_name="steelblue")

    def test_outlines_shading_collinear_and_validation(
        self, tmp_path: Path, syn_holo: xr.Molecule, syn_apo: xr.Molecule
    ) -> None:
        # Decoupled ribbon vs surface outlines, null protein_outline_color, high grad inner-helix cap
        assert DEFAULT_PROTEIN_OUTLINE_WIDTH == pytest.approx(1.5)
        assert "#2f4f4f" in _svg(syn_holo, config={"surface_outline_width": 0}, fog=False, canvas_size=160)
        assert "#2f4f4f" not in _svg(syn_holo, config={"protein_outline_width": 0}, fog=False, canvas_size=160)
        assert "#000080" in _svg(syn_apo, protein_outline_width=1.5, protein_outline_color="navy", canvas_size=160)
        assert build_config({"protein_outline_color": None}).protein_outline_color == "darkslategray"
        assert 'fill="#000000"' not in _svg(syn_holo, surface_gradient_strength=3.0, fog=False, canvas_size=160)

        # Flat-shaded white cylinders stay achromatic (zero hue shift on endcaps)
        svg_cyl = _svg(
            syn_apo,
            protein_style="cylinders",
            protein_color="whitesmoke",
            surface_style="flat",
            fog=False,
            canvas_size=160,
        )
        for hx in re.findall(r'fill="(#[0-9a-fA-F]{6})"', svg_cyl):
            rgb = (int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16))
            assert max(rgb) - min(rgb) <= 2

        # Collinear Z-aligned protein renders cleanly without NaN
        collin = tmp_path / "collin.pdb"
        collin.write_text(
            "\n".join(_pdb_atom(i, "ATOM", " CA ", "ALA", "A", i, (0.0, 0.0, i * 3.8), "C", 20.0) for i in range(1, 6))
            + "\nEND\n",
            encoding="utf-8",
        )
        svg_col = _svg(
            xr.load(collin, protein=True), orient=False, surf=True, surf_color="hydrophobicity", canvas_size=160
        )
        assert "nan" not in svg_col.lower()

        # Validation errors
        bad_cases: list[tuple[dict[str, Any], str]] = [
            ({"protein_style": "invalid"}, "Invalid protein_style"),
            ({"protein_opacity": 1.5}, "protein_opacity"),
            ({"config": RenderConfig(protein_style="bogus")}, "Invalid protein_style"),
            ({"pocket": float("nan")}, "finite"),
        ]
        for bad_kw, pat in bad_cases:
            with pytest.raises(ValueError, match=pat):
                xr.render(syn_apo, **bad_kw)
        with pytest.raises(ValueError, match="protein_colors"):
            build_config("default", protein_colors=[])
        with pytest.raises(ValueError, match="at least 3 colors"):
            build_config("default", protein_color="ss", protein_colors=["teal", "coral"])

    def test_ribbon_spline_and_anchor_invariants(self, syn_apo: xr.Molecule) -> None:
        prot = syn_apo.protein
        assert prot is not None
        res = prot.chains["A"]
        ca = np.array([r.ca for r in res if r.ca is not None], dtype=float)

        # 1. Continuous helix spline normals point strictly outward with no >90 deg flips
        sub = 8
        sp = _centripetal_catmull_rom(ca, sub=sub)
        m = len(sp)
        s_t = np.zeros((m, 3))
        s_t[0], s_t[-1] = _unit(sp[1] - sp[0]), _unit(sp[-1] - sp[-2])
        dt = sp[2:] - sp[:-2]
        s_t[1:-1] = dt / np.maximum(np.linalg.norm(dt, axis=1, keepdims=True), 1e-12)
        s_ss = np.array([r.ss for r in res])[np.minimum((np.arange(m) / sub + 0.5).astype(np.intp), len(res) - 1)]
        s_b, s_n = np.zeros((m, 3)), np.zeros((m, 3))
        _compute_helix_spline_frames(ca, 0, 7, sp, s_t, s_ss, sub, s_b, s_n)
        ks = np.flatnonzero(s_ss == "H")
        assert float((s_n[ks[:-1]] * s_n[ks[1:]]).sum(axis=1).min()) > 0.85
        assert float((sp[ks, 0] * s_n[ks, 0] + sp[ks, 1] * s_n[ks, 1]).min()) > 0.5

        # 2. 2-residue helix fragment stays finite & unit length; tilted edge-on beta-strand keeps non-zero width
        ca2 = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]])
        sp2 = _centripetal_catmull_rom(ca2, sub=4)
        sb2, sn2 = np.zeros_like(sp2), np.zeros_like(sp2)
        _compute_helix_spline_frames(
            ca2, 0, 2, sp2, np.tile([[1.0, 0.0, 0.0]], (len(sp2), 1)), np.array(["H"] * len(sp2)), 4, sb2, sn2
        )
        assert np.all(np.isfinite(sn2))
        assert np.allclose(np.linalg.norm(sn2, axis=1), 1.0, atol=1e-5)

        sp_2d = np.column_stack([np.linspace(0.0, 80.0, 9), np.linspace(0.0, 80.0, 9)])
        hv = _compute_ribbon_half_vecs(
            sp_2d,
            np.tile([[math.sqrt(0.5), -math.sqrt(0.5), 0.0]], (9, 1)),
            np.full(9, 0.96),
            ["E"] * 9,
            np.ones(9, dtype=bool),
            scale=12.0,
        )
        assert float(np.min(np.abs(hv @ np.array([-math.sqrt(0.5), math.sqrt(0.5)])))) >= 2.2

        # 3. Sidechain anchors connect to ribbon centerline & cylinder anchors stay clamped
        anchors = protein_ribbon_anchors(prot, style="cartoon")
        g_sc, p_sc = build_protein_graph(prot, sidechains="A:11,A:12", ribbon_anchors=anchors)
        sc_pos = [np.array(g_sc.nodes[n]["position"]) for n in p_sc.sidechain_nodes]
        for rseq in (11, 12):
            assert any(np.allclose(p, anchors[("A", rseq, "")]) for p in sc_pos)

        anc_cyl = protein_ribbon_anchors(prot, style="cylinders")
        p0_c, p1_c = ca[:4].mean(axis=0), ca[3:7].mean(axis=0)
        len_c = float(np.linalg.norm(p1_c - p0_c))
        u_c = (p1_c - p0_c) / len_c
        for rseq in range(1, 8):
            assert -1e-6 <= float(np.dot(anc_cyl[("A", rseq, "")] - p0_c, u_c)) <= len_c + 1e-6

    def test_cylinder_ramp_and_apo_focus_orient(self, syn_apo: xr.Molecule, syn_holo: xr.Molecule) -> None:
        # Cylinders/coil ramp_cache has no collision between cap fills & coil highlight strokes
        cyl_elems = _build_overlays(
            build_config("default", protein_style="cylinders", protein_color="#4682b4"),
            SceneState(protein_data=syn_holo.protein),
        )
        cap_fills = {
            m
            for _, ls in cyl_elems
            for ln in ls
            if "<ellipse" in ln
            for m in re.findall(r'fill="(#[0-9a-fA-F]{6})"', ln)
        }
        coil_hi = {
            m
            for _, ls in cyl_elems
            for ln in ls
            if 'class="rh"' in ln
            for m in re.findall(r'stroke="(#[0-9a-fA-F]{6})"', ln)
        }
        assert cap_fills
        assert coil_hi
        assert cap_fills.isdisjoint(coil_hi)

        # Apo focus camera falls back to active_focus_nodes() (sidechains) & Molecule.orient() sets protein_pose
        apo_foc = build_protein_molecule(syn_apo.copy(), sidechains="A:1-3", focus="ligand")
        assert apo_foc.protein is not None
        assert not apo_foc.protein.focus_ligand_nodes
        assert apo_foc.protein.active_focus_nodes()
        pose_apo = apo_foc.protein.pca_pose(apo_foc.graph, None, use_focus=True)
        assert pose_apo is not None
        sc_pts = np.array([apo_foc.graph.nodes[n]["position"] for n in apo_foc.protein.active_focus_nodes()])
        assert np.allclose(pose_apo.source_center, sc_pts.mean(axis=0), atol=1e-6)

        assert syn_apo.orient(return_transform=True) is not None
        assert syn_apo.protein_pose is not None
        assert syn_apo.oriented is True

    def test_focus_opacity_preset_and_mtube_pocket(self, tmp_path: Path, syn_holo: xr.Molecule) -> None:
        # --focus auto-softens ribbon opacity to 0.65 (overridable; focus=False clears config.protein_focus)
        svg_foc = _svg(syn_holo, focus=True, pocket_labels=True)
        assert 'opacity="0.65"' in svg_foc
        assert "Asp2" not in svg_foc
        assert "stroke-dasharray=" not in svg_foc
        assert 'opacity="0.65"' not in _svg(syn_holo, focus=True, protein_opacity=1.0)
        assert 'opacity="0.65"' not in _svg(syn_holo, config=RenderConfig(protein_focus="LIG"), focus=False)
        assert "<svg" in _svg(syn_holo, focus="LIG", rot="y:180")  # rear-facing fog span

        # JSON preset pre-resolves protein_style & protein_focus
        jcfg = tmp_path / "preset.json"
        jcfg.write_text(json.dumps({"protein_style": "cylinders", "protein_focus": "LIG"}), encoding="utf-8")
        svg_json = _svg(syn_holo, config=str(jcfg), pocket=4.5)
        assert 'gradientUnits="userSpaceOnUse"' in svg_json
        assert 'opacity="0.65"' in svg_json

        # mtube + pocket + NCI + labels + translucent stroke="none" + region overrides
        svg_mt = _svg(
            syn_holo,
            config="mtube",
            protein_opacity=0.30,
            pocket=4.5,
            detect_nci=True,
            ligand_color="teal",
            focus="LIG",
            pocket_labels=True,
        )
        for tok in ('opacity="0.30"', 'stroke="none"', "Asp2", "stroke-dasharray=", "<circle"):
            assert tok in svg_mt
        assert "stroke-dasharray=" in _svg(
            syn_holo, focus="LIG", pocket=4.5, detect_nci=True, regions=[("sidechains", "wire"), ("ligand", "mtube")]
        )

    def test_pocket_labels_false_overrides_preset(self, syn_holo: xr.Molecule) -> None:
        """Explicit pocket_labels=False overrides a preset that enables protein_pocket_labels."""
        preset = {"protein_pocket_labels": True}
        assert "<text " in _svg(syn_holo, config=preset, focus="LIG", pocket=4.5)
        assert "<text " not in _svg(syn_holo, config=preset, focus="LIG", pocket=4.5, pocket_labels=False)

    def test_focus_bystander_demotion_tubes_and_sidechain_blend(
        self, syn_holo: xr.Molecule, syn_apo: xr.Molecule, syn_poses: SimpleNamespace
    ) -> None:
        # Focused PCA orients open pocket toward +Z & demotes bystander COF to 0.55 tube (atoms AND bonds)
        foc_mol = build_protein_molecule(syn_holo.copy(), pocket=4.5, ligand_color="teal", focus="LIG")
        foc_cfg = build_config("default", protein_focus="LIG")
        foc_state = SceneState()
        foc_mol = apply_protein_workflow(foc_mol, foc_cfg, foc_state)
        cof_ids = [n for n, d in foc_mol.graph.nodes(data=True) if d.get("resname") == "COF"]
        lig_c_ids = [n for n, d in foc_mol.graph.nodes(data=True) if d.get("resname") == "LIG" and d["symbol"] == "C"]
        assert all(foc_mol.graph.nodes[n].get("file_color") == "#008080" for n in lig_c_ids)
        assert all(foc_mol.graph.nodes[n].get("file_color") is None for n in cof_ids)
        assert all(foc_mol.graph.nodes[n].get("structure_opacity") == pytest.approx(0.55) for n in cof_ids)
        assert any(set(cof_ids) <= set(reg.indices) for reg in foc_cfg.style_regions)
        assert 'opacity="0.55"' in _svg(syn_holo, focus="LIG", pocket=4.5, fog=False)
        prepare_view(foc_mol, foc_cfg, state=foc_state)
        assert foc_state.protein_data is not None
        assert (
            float(
                transform_protein_points(foc_state.protein_data.all_ca_positions(), foc_state.protein_pose)[:, 2].mean()
            )
            <= 1e-6
        )

        # Apo protein + docked ligand overlay applies tube styling to pocket side chains
        ov_pose = xr.load(syn_poses.mini)
        apo_built = build_protein_molecule(
            syn_apo,
            pocket=4.5,
            extra_pocket_coords=np.array([d["position"] for _, d in ov_pose.graph.nodes(data=True)]),
        )
        apo_cfg = build_config("default")
        apply_protein_workflow(apo_built, apo_cfg, SceneState(), has_overlay=True)
        assert apo_built.protein is not None
        assert len(apo_built.protein.sidechain_nodes) > 0
        assert any(set(apo_built.protein.sidechain_nodes) <= set(r.indices) for r in apo_cfg.style_regions)

        # Tube region config preserves sleek outlines & single sticks; --hl keeps exact colour on tubes
        tube_def = _protein_tube_region_config(build_config("default"))
        assert tube_def.bond_orders is False
        assert tube_def.bond_gradient is True
        assert tube_def.bond_outline_width == pytest.approx(2.25)
        assert _protein_tube_region_config(build_config("flat")).bond_gradient is False
        tube_c = _protein_tube_region_config(
            build_config("default", bond_outline_width=4.0, bond_outline_color="#112233")
        )
        assert tube_c.bond_outline_width == pytest.approx(4.0)
        assert tube_c.bond_outline_color == "#112233"
        svg_hl = _svg(
            syn_holo, focus="LIG", pocket=4.5, highlight=[("sidechains", "whitesmoke")], fog=False, gradient=False
        )
        assert 'stroke="#f5f5f5"' in svg_hl
        assert 'stroke="#ababab"' not in svg_hl

        # 50% sidechain heteroatom muting vs sidechain_blend=False (full CPK)
        base_kw = {"focus": "LIG", "pocket": 4.5, "protein_color": "whitesmoke", "fog": False, "gradient": False}
        assert "#fa8181" in _svg(syn_holo, **base_kw)
        svg_cpk = _svg(syn_holo, sidechain_blend=False, **base_kw)
        assert "#ff0d0d" in svg_cpk
        assert "#fa8181" not in svg_cpk

    def test_residue_ribbon_highlight(self, syn_holo: xr.Molecule, syn_apo: xr.Molecule, syn_apo_pdb: Path) -> None:
        """Residue-level --hl highlights ribbon segments, cylinders, and matching sidechains cleanly."""
        flat = {"protein_color": "lightgray", "surface_style": "flat", "fog": False}

        svg_hl = _svg(syn_apo, highlight=[("A:2-4", "crimson"), ("A:10-12", "teal")], **flat)
        assert "#dc143c" in svg_hl
        assert "#008080" in svg_hl

        # Bare numeric range works on apo proteins (len(graph) == 0); cylinders pick majority highlight color
        assert "#dc143c" in _svg(syn_apo, highlight=[("1-4", "crimson")], **flat)
        assert "#dc143c" in _svg(syn_apo, protein_style="cylinders", highlight=[("A:1-7", "crimson")], **flat)

        # Rainbow boundary crispness + sidechain simultaneous highlight (ASP2 sidechain + ribbon)
        assert "#dc143c" in _svg(
            syn_holo,
            pocket=4.5,
            protein_color="rainbow",
            surface_style="flat",
            fog=False,
            highlight=[("ASP2", "crimson")],
        )

        # Primary-only highlight isolation on protein overlay (overlay keeps its own steelblue color)
        svg_ov = _svg(syn_apo, overlay=syn_apo_pdb, overlay_color="steelblue", highlight=[("A:1-7", "crimson")], **flat)
        assert "#dc143c" in svg_ov
        assert "#4682b4" in svg_ov

        with pytest.raises(ValueError, match="multiple highlight groups"):
            xr.render(syn_apo, highlight=[("A:2-5", "crimson"), ("A:4-7", "teal")])
        with pytest.raises(ValueError, match="matched no residues"):
            xr.render(syn_apo, highlight=[("A:999", "crimson")])

    def test_plddt_guards_bfactor_and_svg_style(self, syn_apo: xr.Molecule, caplog: pytest.LogCaptureFixture) -> None:
        """pLDDT scale/missing guards, bfactor ramp, and ribbon <style> compactness."""
        p_base = syn_apo.protein
        assert p_base is not None
        cols_100 = protein_residue_colors(p_base, "plddt")
        assert protein_residue_colors(_with_bfactors(p_base, lambda _i, r: r.bfactor / 100.0), "plddt") == cols_100

        p_zero = _with_bfactors(p_base, lambda _i, _r: 0.0)
        with pytest.raises(ValueError, match="no positive values"):
            protein_residue_colors(p_zero, "plddt")
        with pytest.raises(ValueError, match="positive per-residue B-factor"):
            protein_residue_colors(p_zero, "bfactor")
        with pytest.raises(ValueError, match="bfactor"):
            protein_residue_colors(_with_bfactors(p_base, lambda i, r: 125.0 if i == 0 else r.bfactor), "plddt")

        p_cryst = _with_bfactors(p_base, lambda i, _r: 12.0 + i * 2.0)
        with caplog.at_level("WARNING", logger="xyzrender.protein"):
            protein_residue_colors(p_cryst, "plddt")
        assert any("crystallographic B-factors" in rec.message for rec in caplog.records)

        assert len(set(protein_residue_colors(p_cryst, "bfactor", palette_name="batlow").values())) > 3
        svg_def = _svg(syn_apo, protein_color="bfactor")
        assert "<style>" in svg_def
        assert 'class="rf"' in svg_def
        assert "<svg" in _svg(syn_apo, surface_style="creased", fog=False)


# ---------------------------------------------------------------------------
# 4. Molecular surfaces, voids, cubes, --rot & GIFs
# ---------------------------------------------------------------------------


class TestProteinSurfacesCubesAndGifs:
    """Protein --surf selectors, --surf-color hydrophobicity/chain, voids, cubes, --rot & GIFs."""

    def test_surf_selectors_defaults_layers_and_rot(self, syn_holo: xr.Molecule, syn_apo: xr.Molecule) -> None:
        mol_state = SceneState(protein_data=syn_holo.protein)

        def _params(*, has_cube: bool = False, **cfg_kw: Any) -> Any:
            s, _ = build_mol_surface_params(
                build_config("default", **cfg_kw), syn_holo.graph, state=mol_state, surf=True, has_cube=has_cube
            )
            assert s is not None
            return s

        # Default protein --surf: back layer, lightgray @ 0.35; sole --opacity overrides; cube coexistence keeps 0.35
        s_def = _params()
        assert (s_def.layer, s_def.color, s_def.include_polymer) == ("back", "lightgray", True)
        assert s_def.opacity == pytest.approx(0.35)
        assert _params(surf_color="steelblue").color == "#4682b4"
        assert _params(opacity=0.55).opacity == pytest.approx(0.55)
        assert _params(opacity=1.0, has_cube=True).opacity == pytest.approx(0.35)

        # Selectors: protein, all, protein+ligand, ligand, specific resname LIG, and --surf-color hydrophobicity
        for surf_spec, scol in (
            ("protein", None),
            ("all", None),
            ("protein,ligand", None),
            ("ligand", "teal"),
            ("LIG", "teal"),
            ("protein", "hydrophobicity"),
        ):
            assert "msurf_0" in _svg(syn_holo, surf=surf_spec, surf_color=scol)

        with pytest.raises(ValueError, match="surf-color hydrophobicity"):
            xr.render(syn_holo, surf="hydrophobicity")
        with pytest.raises(ValueError, match="surf-color chain"):
            xr.render(syn_holo, surf="chain")
        with pytest.raises(ValueError, match="protein polymer"):
            xr.render(syn_holo, surf="ligand", surf_color="hydrophobicity")
        for bad in ("charge", "rainbow"):
            with pytest.raises(ValueError, match="Unknown category or element symbol"):
                xr.render(syn_holo, surf=bad)

        # Back vs front SES ordering (also covers surf=True + surf_color="hydrophobicity") + independent palettes
        layer_kw = {
            "protein_color": "batlow",
            "protein_opacity": 0.80,
            "surf": True,
            "surf_color": "hydrophobicity",
            "cmap_palette": "coolwarm",
        }
        svg_back = _svg(syn_holo, surf_layer="back", **layer_kw)
        svg_front = _svg(syn_holo, surf_layer="front", **layer_kw)
        assert svg_back.index("msurf_0") < svg_back.index('opacity="0.80"')
        assert svg_front.index("msurf_0") > svg_front.index('opacity="0.80"')

        # surf=True default opacity + --rot
        svg_0 = _svg(syn_holo, focus="LIG", surf=True)
        assert 'opacity="0.350"' in svg_0
        assert svg_0 != _svg(syn_holo, focus="LIG", surf=True, rot="y:45")
        assert _svg(syn_apo, orient=False) != _svg(syn_apo, orient=False, rot="y:90")

    def test_chain_categorical_surface_and_flat_creases(self, syn_dimer_pdb: Path, syn_poses: SimpleNamespace) -> None:
        """--surf-color chain renders crisp per-chain categorical bands + flat Goodsell depth creases."""
        mol = xr.load(syn_dimer_pdb)
        cfg = build_config("default", protein_color="crimson,teal")
        sa = protein_surf_arrays(cfg, SceneState(protein_data=mol.protein), mode="chain")
        assert isinstance(sa, SurfaceAtoms)
        assert sa.atom_groups is not None
        assert sa.group_colors == ("#dc143c", "#008080")
        assert set(sa.atom_groups.tolist()) == {0, 1}

        chain_kw = {
            "surf": True,
            "surf_color": "chain",
            "protein_color": "crimson,teal",
            "protein_opacity": 0.0,
            "fog": False,
        }
        svg_flat = _svg(mol, surface_style="flat", canvas_size=200, **chain_kw)
        assert "#dc143c" in svg_flat
        assert "#008080" in svg_flat
        assert "<style>" not in svg_flat  # protein_opacity=0 skips ribbon emission completely

        svg_creased = _svg(mol, surface_style="creased", canvas_size=200, **chain_kw)
        assert "#dc143c" in svg_creased
        assert "#008080" in svg_creased
        assert 'stroke="#000000"' in svg_creased  # built-in ink outline & subunit seam

        assert "<svg" in _svg(
            mol, surf="all", surf_color="chain", protein_color="crimson,teal", surface_style="banded", fog=False
        )
        with pytest.raises(ValueError, match="requires a protein"):
            xr.render(syn_poses.mini, surf=True, surf_color="chain")
        with pytest.raises(ValueError, match="protein polymer surfaces"):
            xr.render(mol, surf="ligand", surf_color="chain")

    def test_void_on_proteins(self, tmp_path: Path, syn_holo: xr.Molecule) -> None:
        # compute_void() works natively on auto-detected proteins & supports protein selectors
        n_shell = 36
        golden = math.pi * (3.0 - math.sqrt(5.0))
        shell_lines = []
        for k in range(n_shell):
            y = 1.0 - (2.0 * (k + 0.5)) / n_shell
            r_xy = math.sqrt(max(0.0, 1.0 - y * y))
            th = golden * k
            shell_lines.append(
                _pdb_atom(
                    k + 1,
                    "ATOM",
                    " CA ",
                    "ALA",
                    "A",
                    k + 1,
                    (4.6 * r_xy * math.cos(th), 4.6 * y, 4.6 * r_xy * math.sin(th)),
                    "C",
                    20.0,
                )
            )
        cav_pdb = tmp_path / "cavity_prot.pdb"
        cav_pdb.write_text("\n".join([*shell_lines, "END"]) + "\n", encoding="utf-8")

        cav = xr.compute_void(cav_pdb, grid_n=20)
        assert cav is not None
        assert cav.approx_volume > 0.0
        assert xr.compute_void(xr.load(cav_pdb), atoms="protein", grid_n=16) is not None

        # --void hydrophobicity does not suggest --surf-color
        with pytest.raises(ValueError, match="not an atom selector") as exc_v:
            xr.render(syn_holo, void="hydrophobicity")
        assert "--surf-color" not in str(exc_v.value)

    def test_protein_cubes_and_gifs(
        self,
        tmp_path: Path,
        syn_holo: xr.Molecule,
        syn_apo: xr.Molecule,
        syn_cubes: tuple[Path, Path],
        inline_gif: None,
    ) -> None:
        dc, gc = syn_cubes

        # Static NCI cube pair + surf, cube + cube_map, bipolar cube on empty-graph apo protein & mutual-exclusivity
        assert "<path" in _svg(syn_holo, focus="LIG", pocket=4.5, surf=True, nci=(dc, gc), iso=0.35)
        assert "<path" in _svg(syn_holo, cube=dc, cube_map=gc, iso=0.01)
        assert "<path" in _svg(syn_apo, cube=dc, cube_color=("maroon", "teal"), iso=0.01)
        with pytest.raises(ValueError, match="mutually exclusive"):
            xr.render(syn_holo, cube=dc, nci=(dc, gc))

        # Apo, holo-focus, and protein+NCI rotation GIFs (inline for speed)
        gif_cases: list[tuple[str, xr.Molecule, dict[str, Any]]] = [
            ("apo.gif", syn_apo, {}),
            ("holo.gif", syn_holo, {"pocket": 4.5, "ligand_color": "teal", "focus": "LIG", "pocket_labels": True}),
            ("nci.gif", syn_holo, {"nci": (dc, gc), "iso": 0.35}),
        ]
        for name, target, kw in gif_cases:
            out = tmp_path / name
            xr.render_gif(target, output=out, gif_rot="y", rot_frames=2, gif_fps=10, canvas_size=120, **kw)
            assert out.is_file()
            assert out.stat().st_size > 500

        with pytest.raises(ValueError, match="gif_diffuse"):
            xr.render_gif(syn_holo, gif_diffuse=True, output=tmp_path / "bad.gif")

    def test_protein_gif_spool_strips_immutable_protein_data(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        kras_mol: xr.Molecule,
        af_kras_mol: xr.Molecule,
        inline_gif: None,
    ) -> None:
        """Protein GIF spool pickles omit immutable ProteinData payloads and share them via pool state."""
        spool_sizes: list[int] = []
        orig_prepare = gif_mod._prepare_frame

        def _record_prepare(idx: int, *args: Any, **kwargs: Any) -> Any:
            out = orig_prepare(idx, *args, **kwargs)
            spool_sizes.append((Path(kwargs["spool_dir"]) / f"{idx}.pickle").stat().st_size)
            return out

        monkeypatch.setattr(gif_mod, "_prepare_frame", _record_prepare)
        res = xr.render_gif(
            kras_mol,
            overlay=af_kras_mol,
            gif_rot="y",
            rot_frames=2,
            orient=False,
            canvas_size=120,
            output=tmp_path / "kras_overlay.gif",
        )
        assert res.path.is_file()
        assert res.path.read_bytes()[:6] == b"GIF89a"
        assert len(spool_sizes) == 2
        assert max(spool_sizes) < 60_000
        assert gif_mod._POOL_SHARED_PROTEINS.get() is None

    def test_concurrent_inline_protein_gifs_stay_isolated(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        syn_holo: xr.Molecule,
        syn_apo: xr.Molecule,
        inline_gif: None,
    ) -> None:
        """Concurrent inline protein GIF renders do not corrupt each other via shared worker context."""

        def _render_pair(tag: str, barrier: threading.Barrier | None) -> tuple[bytes, bytes]:
            orig_paint = gif_mod._paint_frame
            if barrier is not None:

                def _synced_paint(idx: int, **kwargs: Any) -> Any:
                    if idx == 0:
                        barrier.wait(timeout=10.0)
                    return orig_paint(idx, **kwargs)

                monkeypatch.setattr(gif_mod, "_paint_frame", _synced_paint)

            def _run(mol: xr.Molecule, color: str, suffix: str) -> bytes:
                out = tmp_path / f"{tag}_{suffix}.gif"
                xr.render_gif(
                    mol, protein_color=color, gif_rot="y", rot_frames=2, orient=False, canvas_size=120, output=out
                )
                return out.read_bytes()

            if barrier is None:
                return _run(syn_holo, "crimson", "a"), _run(syn_apo, "teal", "b")
            with ThreadPoolExecutor(max_workers=2) as ex:
                fa, fb = ex.submit(_run, syn_holo, "crimson", "a"), ex.submit(_run, syn_apo, "teal", "b")
                return fa.result(), fb.result()

        ser_a, ser_b = _render_pair("serial", None)
        conc_a, conc_b = _render_pair("concurrent", threading.Barrier(2))
        assert gif_mod._POOL_SHARED_PROTEINS.get() is None

        def _frames(data: bytes) -> list[np.ndarray]:
            with Image.open(BytesIO(data)) as im:
                return [np.asarray((im.seek(fi), im.convert("RGBA"))[1]) for fi in range(getattr(im, "n_frames", 1))]

        for f_s, f_c in zip(_frames(ser_a), _frames(conc_a), strict=True):
            assert np.array_equal(f_s, f_c)
        for f_s, f_c in zip(_frames(ser_b), _frames(conc_b), strict=True):
            assert np.array_equal(f_s, f_c)


# ---------------------------------------------------------------------------
# 5. Protein & docked-ligand overlays + CLI end-to-end
# ---------------------------------------------------------------------------


class TestProteinOverlaysAndCli:
    """Protein-protein alignment, docked poses, multi-overlays, JSON overlay config & CLI."""

    def test_protein_overlay_alignment_and_gif(
        self, tmp_path: Path, syn_holo_pdb: Path, syn_holo: xr.Molecule, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Renumbered + shifted + mismatched-length overlay aligns cleanly via sequence fallback
        lines2 = []
        for ln in syn_holo_pdb.read_text(encoding="utf-8").splitlines():
            if ln.startswith("ATOM  "):
                rseq = int(ln[22:26]) + 100
                x, y, z = float(ln[30:38]) + 15.0, float(ln[38:46]) - 8.0, float(ln[46:54]) + 4.0
                bf = 95.0 if rseq < 108 else 42.0
                lines2.append(f"{ln[:22]}{rseq:4d}{ln[26:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:60]}{bf:6.2f}{ln[66:]}")
        lines2.extend(
            [
                _pdb_atom(901, "ATOM", " CA ", "ALA", "A", 118, (28.0, 2.0, 9.0), "C", 45.0),
                _pdb_atom(902, "ATOM", " CA ", "ALA", "A", 119, (31.5, 2.5, 9.5), "C", 40.0),
                "END",
            ]
        )
        pdb2 = tmp_path / "af.pdb"
        pdb2.write_text("\n".join(lines2) + "\n", encoding="utf-8")

        caplog.clear()
        with caplog.at_level("INFO", logger="xyzrender.protein_io"):
            svg_ov = _svg(
                syn_holo, overlay=pdb2, protein_color="#cccccc", overlay_color="plddt", surface_style="flat", fog=False
            )
        assert "#0053d6" in svg_ov
        assert "Protein overlay aligned on" in caplog.text

        # Exercises the real ProcessPoolExecutor path for protein overlay GIFs
        gif_ov = tmp_path / "ov.gif"
        xr.render_gif(
            syn_holo, overlay=pdb2, overlay_color="plddt", output=gif_ov, gif_rot="y", rot_frames=2, canvas_size=120
        )
        assert gif_ov.is_file()
        assert gif_ov.stat().st_size > 500

    def test_protein_overlay_best_ratio_chain_pairing(self) -> None:
        # Global best-ratio chain pairing prevents short peptide stealing long receptor
        aas = ["ALA", "LEU", "VAL", "GLY", "SER", "ASP", "GLU", "LYS", "PHE", "TYR"]
        rec_seq = [aas[(i * 7 + i // 3) % len(aas)] for i in range(60)]
        pep_seq = aas[:8]
        rec_pts = np.column_stack(
            [np.arange(60) * 1.5, np.sin(np.arange(60) * 0.4) * 4.0, np.cos(np.arange(60) * 0.4) * 4.0]
        )
        pep_pts = np.column_stack([np.arange(8) * 1.5 + 20.0, np.cos(np.arange(8) * 0.5) * 2.0, np.full(8, 12.0)])
        shift = np.array([15.0, -7.0, 9.0])
        pri = ProteinData(
            "pri",
            {
                "P": [
                    Residue("P", i + 1, rn, atoms={"CA": pep_pts[i]}, elements={"CA": "C"})
                    for i, rn in enumerate(pep_seq)
                ],
                "A": [
                    Residue("A", i + 1, rn, atoms={"CA": rec_pts[i]}, elements={"CA": "C"})
                    for i, rn in enumerate(rec_seq)
                ],
            },
        )
        ov_p = ProteinData(
            "ov",
            {
                "X": [
                    Residue("X", i + 101, rn, atoms={"CA": rec_pts[i] + shift}, elements={"CA": "C"})
                    for i, rn in enumerate(rec_seq)
                ],
                "Y": [
                    Residue("Y", i + 201, rn, atoms={"CA": pep_pts[i] + shift}, elements={"CA": "C"})
                    for i, rn in enumerate(pep_seq)
                ],
            },
        )
        pose_al = align_protein_overlay(pri, None, ov_p)
        assert float(np.max(np.linalg.norm(pose_al.points(rec_pts + shift) - rec_pts, axis=1))) < 1e-4

    def test_overlay_alignment_renumbered_and_swapped_chains(self, kras_mol: xr.Molecule) -> None:
        """align_protein_overlay verifies sequence correspondence so +5/+500 shifts and chain swaps give 0 RMSD."""
        kras = kras_mol.protein
        assert kras is not None
        base_ca = kras.all_ca_positions()

        # 1. Copy KRAS with +0, +5, and +500 residue renumbering + arbitrary rigid motion
        ang = 0.7
        rot = np.array(
            [[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]], dtype=float
        )
        shift_vec = np.array([12.0, -7.5, 4.2], dtype=float)
        for offset in (0, 5, 500):
            shifted = [
                replace(r, resseq=r.resseq + offset, atoms={k: v @ rot.T + shift_vec for k, v in r.atoms.items()})
                for r in kras.chains["A"]
            ]
            ov = ProteinData(name=f"kras_plus_{offset}", chains={"A": shifted})
            pose = align_protein_overlay(kras, None, ov)
            rmsd = float(np.sqrt(np.mean(np.sum((pose.points(ov.all_ca_positions()) - base_ca) ** 2, axis=1))))
            assert rmsd < 1e-6, f"offset +{offset} gave RMSD={rmsd:.4f} A"

        # 2. Heterodimer with swapped chain IDs (A <-> B) and overlapping residue numbers
        seq_a = ["ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU", "MET", "ASN"]
        seq_b = ["PRO", "GLN", "ARG", "SER", "THR", "VAL", "TRP", "TYR", "ASP", "PHE", "HIS", "MET"]
        ch_a = [
            Residue("A", i + 1, rn, "", atoms={"CA": np.array([i * 3.8, 0.0, (i % 3) * 1.4])}, elements={"CA": "C"})
            for i, rn in enumerate(seq_a)
        ]
        ch_b = [
            Residue(
                "B", i + 1, rn, "", atoms={"CA": np.array([i * 3.8, 12.0, ((i + 1) % 3) * 1.6])}, elements={"CA": "C"}
            )
            for i, rn in enumerate(seq_b)
        ]
        pri = ProteinData("hetero_pri", {"A": ch_a, "B": ch_b})
        sw_a = [replace(r, chain="B", atoms={"CA": r.atoms["CA"] @ rot.T + shift_vec}) for r in ch_a]
        sw_b = [replace(r, chain="A", atoms={"CA": r.atoms["CA"] @ rot.T + shift_vec}) for r in ch_b]
        pose_sw = align_protein_overlay(pri, None, ProteinData("hetero_sw", {"A": sw_b, "B": sw_a}))
        ca_pri = np.vstack([np.array([r.ca for r in ch_a]), np.array([r.ca for r in ch_b])])
        ca_ov = np.vstack([np.array([r.ca for r in sw_a]), np.array([r.ca for r in sw_b])])
        assert float(np.sqrt(np.mean(np.sum((pose_sw.points(ca_ov) - ca_pri) ** 2, axis=1)))) < 1e-6

    def test_multi_protein_overlay_focus_viewport(
        self, tmp_path: Path, syn_holo_pdb: Path, syn_apo_pdb: Path, syn_holo: xr.Molecule
    ) -> None:
        # Multi-protein overlay + --surf + --rot; distant COF (30 A away) must not blow out --focus LIG viewport
        dist_lines = [ln for ln in syn_holo_pdb.read_text(encoding="utf-8").splitlines() if not ln.startswith("END")]
        dist_lines.extend(
            [
                _pdb_atom(201, "HETATM", " C1 ", "COF", "A", 901, (35.0, 35.0, 35.0), "C", 20.0),
                _pdb_atom(202, "HETATM", " O1 ", "COF", "A", 901, (36.2, 35.0, 35.0), "O", 20.0),
                "END",
            ]
        )
        pdb_dist = tmp_path / "dist.pdb"
        pdb_dist.write_text("\n".join(dist_lines) + "\n", encoding="utf-8")

        svg_mp = _svg(
            syn_holo,
            overlay=[pdb_dist, syn_apo_pdb],
            protein_color="slategray",
            overlay_color="plddt,coral",
            surface_style="flat",
            surf=True,
            rot="y:25",
            focus="LIG",
            fog=False,
        )
        assert "#0053d6" in svg_mp
        assert "#ff7f50" in svg_mp
        assert 'opacity="0.350"' in svg_mp

        m1 = re.search(r'viewBox="0 0 ([0-9.]+) ([0-9.]+)"', _svg(syn_holo, focus="LIG", orient=False))
        m2 = re.search(
            r'viewBox="0 0 ([0-9.]+) ([0-9.]+)"', _svg(syn_holo, overlay=pdb_dist, focus="LIG", orient=False)
        )
        assert m1 is not None
        assert m2 is not None
        assert abs(float(m1.group(1)) - float(m2.group(1))) < 20.0
        assert abs(float(m1.group(2)) - float(m2.group(2))) < 20.0

    def test_overlay_json_config_dimer_and_ref(
        self,
        tmp_path: Path,
        syn_holo_pdb: Path,
        syn_apo_pdb: Path,
        syn_holo: xr.Molecule,
        syn_apo: xr.Molecule,
    ) -> None:
        # JSON overlay.color (single/comma/nested config), whitespace normalization, opacity inheritance, dimer & --ref
        ov_json = tmp_path / "ov.json"
        ov_json.write_text(
            json.dumps(
                {
                    "protein_color": "slategray",
                    "overlay": {"color": "plddt", "config": {"surface_style": "flat", "protein_opacity": 0.65}},
                }
            ),
            encoding="utf-8",
        )
        svg_oj = _svg(syn_holo, overlay=syn_apo_pdb, config=str(ov_json), fog=False)
        assert "#0053d6" in svg_oj
        assert 'opacity="0.65"' in svg_oj

        svg_mo = _svg(
            syn_holo,
            overlay=[syn_apo_pdb, syn_apo_pdb],
            config=build_config({"overlay": {"color": "plddt"}}),
            surface_style="flat",
            fog=False,
        )
        assert "#0053d6" in svg_mo
        assert "#ba55d3" in svg_mo

        cfg_c = build_config({"overlay": {"color": "plddt,coral"}})
        assert cfg_c.overlay.color == "plddt,#ff7f50"
        svg_co = _svg(syn_holo, overlay=[syn_apo_pdb, syn_apo_pdb], config=cfg_c, surface_style="flat", fog=False)
        assert "#0053d6" in svg_co
        assert "#ff7f50" in svg_co

        # Whitespace OverlayConfig.color & forwarded cmap_palette / surface_bands + inherited protein_opacity
        assert "<svg" in _svg(
            syn_holo,
            overlay=syn_holo_pdb,
            overlay_config=OverlayConfig(
                color=" plddt ", config=build_config("default", cmap_palette="viridis", surface_bands=4)
            ),
            fog=False,
        )
        assert syn_holo.protein is not None
        ov_elems = _build_overlays(
            build_config("default", protein_style="cylinders", protein_color="#4682b4", protein_opacity=0.45),
            SceneState(
                protein_data=syn_holo.protein,
                overlay_proteins=[(syn_holo.protein, None, OverlayConfig(color="#c85a53", opacity=None))],
            ),
        )
        assert 'opacity="0.45"' in "\n".join(line for _, lines in ov_elems for line in lines)

        # show_ligands=False preserves ions; dimer+monomer; --ref on holo & error on apo
        assert "<circle" in _svg(syn_apo, overlay=syn_holo_pdb, show_ligands=False, fog=False)
        assert "<svg" in _svg(
            xr.Molecule(graph=syn_holo.graph.copy(), protein=_make_dimer_protein(syn_holo.protein, "d")),
            overlay=syn_holo_pdb,
            config=build_config("default", protein_colors=["teal", "coral"]),
        )
        assert "<svg" in _svg(syn_holo, ref=syn_holo_pdb)
        with pytest.raises(ValueError, match="apo protein"):
            xr.render(syn_apo_pdb, ref=tmp_path / "new_ref.xyz")

    def test_docked_ligand_overlays_and_scaffold_colors(
        self, syn_apo_pdb: Path, syn_holo: xr.Molecule, syn_poses: SimpleNamespace
    ) -> None:
        # Pre-docked pose on apo protein works without auto_align=False & discovers Asp2 pocket
        svg_apo = _svg(
            syn_apo_pdb,
            overlay=syn_poses.apo,
            overlay_color="coral",
            focus=True,
            pocket=4.5,
            pocket_labels=True,
            fog=False,
        )
        assert "Asp2" in svg_apo
        assert "#ff7f50" in svg_apo
        assert 'opacity="0.65"' in svg_apo

        # Receptor coordinates preserved by default vs explicit auto_align=True
        pose_kw = {"overlay": syn_poses.pose2, "overlay_color": "coral", "focus": "LIG", "orient": False, "fog": False}
        assert _svg(syn_holo, **pose_kw) != _svg(syn_holo, auto_align=True, **pose_kw)

        # Different scaffold colors; mtube & mol_color keep both CPK oxygen (#ff0d0d) and overlay coral (#ff7f50)
        svg_diff = _svg(
            syn_holo, overlay=syn_poses.drug_b, ligand_color="teal", overlay_color="goldenrod", focus="LIG", fog=False
        )
        assert "#daa520" in svg_diff
        assert "#008080" in svg_diff

        for extra_kw in ({"config": "mtube", "mol_color": "gray"}, {"mol_color": "gray"}):
            svg_scaf = _svg(
                syn_holo, overlay=syn_poses.pose2, overlay_color="coral", fog=False, gradient=False, **extra_kw
            )
            assert "#ff0d0d" in svg_scaf
            assert "#ff7f50" in svg_scaf

    def test_multi_pose_sdf_xyz_and_overlay_guards(
        self,
        tmp_path: Path,
        syn_holo_pdb: Path,
        syn_apo_pdb: Path,
        syn_holo: xr.Molecule,
        syn_poses: SimpleNamespace,
    ) -> None:
        # Multi-record SDF (plus public parse_sdf_all) & multi-frame XYZ auto-expand on proteins
        sdf = (
            "pA\n  x\n\n  3  2  0  0  0  0  0  0  0  0999 V2000\n"
            "    5.0000    1.0000    2.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
            "    6.4000    1.0000    2.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
            "    7.1000    2.2000    2.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n"
            "  1  2  1  0\n  2  3  2  0\nM  END\n$$$$\n"
            "pB\n  x\n\n  3  2  0  0  0  0  0  0  0  0999 V2000\n"
            "    5.8000    2.5000    3.2000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
            "    7.2000    2.5000    3.2000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
            "    7.9000    3.7000    3.2000 N   0  0  0  0  0  0  0  0  0  0  0  0\n"
            "  1  2  1  0\n  2  3  1  0\nM  END\n$$$$\n"
        )
        multi_sdf = tmp_path / "poses.sdf"
        multi_sdf.write_text(sdf, encoding="utf-8")
        assert len(parse_sdf_all(multi_sdf)) == 2
        svg_sdf = _svg(syn_holo, overlay=multi_sdf, overlay_color="coral,goldenrod", focus="LIG", fog=False)
        assert "#ff7f50" in svg_sdf
        assert "#daa520" in svg_sdf

        multi_xyz = tmp_path / "poses.xyz"
        multi_xyz.write_text(
            syn_poses.pose2.read_text(encoding="utf-8") + syn_poses.drug_b.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        svg_mxyz = _svg(syn_holo, overlay=multi_xyz, focus="LIG", fog=False)
        assert "#ba55d3" in svg_mxyz
        assert "#ff7f50" in svg_mxyz

        # Guards: protein on small mol, apo auto_align, protein mode on ligand, empty overlay=[], hide_metals
        with pytest.raises(ValueError, match="primary input"):
            xr.render(syn_poses.pose2, overlay=syn_holo_pdb)
        with pytest.raises(ValueError, match="apo protein"):
            xr.render(syn_apo_pdb, overlay=syn_poses.pose2, auto_align=True)
        with pytest.raises(ValueError, match="small-molecule/ligand overlay"):
            xr.render(syn_holo, overlay=syn_poses.pose2, config=build_config({"overlay": {"color": "plddt"}}))
        assert 'opacity="0.450"' in _svg(syn_holo, overlay=[], surf=True, opacity=0.45)
        assert 'opacity="0.65"' in _svg(
            syn_holo, overlay=syn_poses.pose2, auto_align=False, focus=True, hide_metals=True
        )

    def test_cli_pocket_surface_and_sidechain_blend(
        self, tmp_path: Path, syn_holo_pdb: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        out1 = tmp_path / "out1.svg"
        _run_cli(
            monkeypatch,
            "--pocket",
            str(syn_holo_pdb),
            *"--protein-color batlow --protein-opacity 0.55 --protein-outline-width 1.1 --protein-outline-color navy "
            "--surf --surf-color hydrophobicity --surf-opacity 0.25 --sidechains A:5 --ligand-color teal "
            "--focus LIG --nci --pocket-labels --no-fog".split(),
            "-o",
            str(out1),
        )
        t1 = out1.read_text(encoding="utf-8")
        assert t1.startswith("<svg")
        for token in ("Asp2", "Tyr5", "stroke-dasharray=", "#000080", 'opacity="0.55"', 'opacity="0.250"'):
            assert token in t1

        # --no-sidechain-blend restores full CPK oxygen on whitesmoked pocket
        out_sc = tmp_path / "no_blend.svg"
        _run_cli(
            monkeypatch,
            str(syn_holo_pdb),
            *"--focus LIG --pocket 4.5 --protein-color whitesmoke --no-sidechain-blend --no-fog --no-grad".split(),
            "-o",
            str(out_sc),
        )
        assert "#ff0d0d" in out_sc.read_text(encoding="utf-8")

    def test_cli_overlays_nci_cube_and_removed_flags(
        self,
        tmp_path: Path,
        syn_holo_pdb: Path,
        syn_cubes: tuple[Path, Path],
        syn_poses: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        dc, gc = syn_cubes

        # Repeatable --overlay + comma --overlay-color & --protein + --overlay
        out_ov = tmp_path / "multi_ov.svg"
        _run_cli(
            monkeypatch,
            str(syn_holo_pdb),
            *"--protein --focus LIG --ligand-color teal".split(),
            "--overlay",
            str(syn_poses.pose2),
            "--overlay",
            str(syn_poses.drug_b),
            *"--overlay-color coral,goldenrod --no-fog".split(),
            "-o",
            str(out_ov),
        )
        t_ov = out_ov.read_text(encoding="utf-8")
        for hx in ("#008080", "#ff7f50", "#daa520"):
            assert hx in t_ov

        # --cube + --nci-surf on protein AND --nci-surf before positional cube (non-TTY safe)
        out_nci = tmp_path / "prot_nci.svg"
        _run_cli(
            monkeypatch,
            str(syn_holo_pdb),
            "--cube",
            str(dc),
            "--nci-surf",
            str(gc),
            "--iso",
            "0.35",
            "-o",
            str(out_nci),
        )
        assert "<path" in out_nci.read_text(encoding="utf-8")
        out_before = tmp_path / "nci_before.svg"
        _run_cli(monkeypatch, "--nci-surf", str(gc), str(dc), "--iso", "0.35", "-o", str(out_before))
        assert "<path" in out_before.read_text(encoding="utf-8")

        # Removed --no-ligands fails cleanly
        with pytest.raises(SystemExit):
            _run_cli(monkeypatch, str(syn_holo_pdb), "--no-ligands")


# ---------------------------------------------------------------------------
# 6. Measurement, XYZ export, caching, rebuild & canonical atom identity
# ---------------------------------------------------------------------------


class TestProteinMeasureExportAndIdentity:
    """In-memory measure()/to_xyz(), connectivity caching, --rebuild propagation & canonical atom identity."""

    def test_measure_and_to_xyz_protein_owned_in_memory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """measure() and to_xyz() use owned in-memory protein atoms, independent of later source file changes."""
        copy_pdb = tmp_path / "copied_7rpz.pdb"
        shutil.copy2(KRAS_PDB, copy_pdb)

        atomistic = xr.measure(xr.load(copy_pdb, protein=False), modes=["d"])
        from_path = xr.measure(copy_pdb, modes=["d"])
        loaded = xr.load(copy_pdb)
        assert len(atomistic["distances"]) == 87
        assert len(from_path["distances"]) == 87
        assert len(xr.measure(loaded, modes=["d"])["distances"]) == 87

        # Overwrite source file with water, then delete it: owned protein Molecule must remain unaffected.
        copy_pdb.write_text(
            "ATOM      1  O   HOH A   1       0.000   0.000   0.000  1.00  0.00           O\n"
            "ATOM      2  H1  HOH A   1       0.957   0.000   0.000  1.00  0.00           H\n"
            "ATOM      3  H2  HOH A   1      -0.240   0.927   0.000  1.00  0.00           H\nEND\n",
            encoding="utf-8",
        )
        assert len(xr.measure(loaded, modes=["d"])["distances"]) == 87
        copy_pdb.unlink()
        assert len(xr.measure(loaded, modes=["d"])["distances"]) == 87

        # to_xyz() exports all 1,690 atoms matching atomistic loading and preserves orient() pose.
        xyz_prot = tmp_path / "prot.xyz"
        loaded.to_xyz(xyz_prot)
        prot_lines = xyz_prot.read_text(encoding="utf-8").splitlines()
        assert int(prot_lines[0].strip()) == 1690
        assert len(prot_lines) == 1692

        loaded_oriented = loaded.copy()
        loaded_oriented.orient()
        xyz_ori = tmp_path / "prot_ori.xyz"
        loaded_oriented.to_xyz(xyz_ori)
        ori_lines = xyz_ori.read_text(encoding="utf-8").splitlines()
        assert int(ori_lines[0].strip()) == 1690
        assert ori_lines[2] != prot_lines[2]

        _run_cli(monkeypatch, str(KRAS_PDB), "--measure", "d", "-o", str(tmp_path / "measured.svg"))
        captured = capsys.readouterr().out
        assert "Bond lengths" in captured or "Å" in captured

    def test_protein_measure_caches_graph_across_repeated_calls(
        self, syn_apo_pdb: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Protein connectivity cache survives repeated measure(), orient(), and mol.copy()."""
        calls = 0
        orig_build = readers_mod.build_source

        def _counting_build(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            return orig_build(*args, **kwargs)

        monkeypatch.setattr(readers_mod, "build_source", _counting_build)

        # Fresh cold load so ProteinData._connectivity_cache starts empty
        mol = xr.load(syn_apo_pdb)
        assert calls == 0
        m1, m2, m3 = xr.measure(mol, "d"), xr.measure(mol, "d"), xr.measure(mol, "d")
        assert calls == 1
        assert m1 == m2 == m3

        mol.orient()
        m4 = xr.measure(mol, "d")
        assert calls == 1
        assert len(m4["distances"]) == len(m1["distances"])
        for (i1, j1, d1), (i4, j4, d4) in zip(m1["distances"], m4["distances"], strict=True):
            assert (i1, j1) == (i4, j4)
            assert d4 == pytest.approx(d1, abs=1e-6)

        m5 = xr.measure(mol.copy(), "d")
        assert calls == 1
        assert m5 == m4

    def test_rebuild_propagates_to_ligand_rendering_measure_and_cli(
        self,
        tmp_path: Path,
        syn_apo_pdb: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """load(..., rebuild=True) and CLI --measure --rebuild ignore incomplete CONECT across rendering & measure."""
        raw_lines = syn_apo_pdb.read_text(encoding="utf-8").splitlines()
        endmdl_idx = raw_lines.index("ENDMDL")
        # 4-atom linear chain C1-C2-C3-C4 with CONECT only for (1-2) and (3-4), omitting (2-3).
        lig_lines = [
            "HETATM 5001  C1  CH4 A 301      10.000  10.000  10.000  1.00 20.00           C  ",
            "HETATM 5002  C2  CH4 A 301      11.500  10.000  10.000  1.00 20.00           C  ",
            "HETATM 5003  C3  CH4 A 301      13.000  10.000  10.000  1.00 20.00           C  ",
            "HETATM 5004  C4  CH4 A 301      14.500  10.000  10.000  1.00 20.00           C  ",
            "CONECT 5001 5002",
            "CONECT 5003 5004",
        ]
        pdb = tmp_path / "incomplete_conect.pdb"
        pdb.write_text(
            "\n".join([*raw_lines[:endmdl_idx], *lig_lines, *raw_lines[endmdl_idx:]]) + "\n", encoding="utf-8"
        )

        mol_def, mol_reb = xr.load(pdb), xr.load(pdb, rebuild=True)
        assert mol_def.protein is not None
        assert mol_reb.protein is not None
        assert len(mol_def.protein.ligands[0].bonds) == 2
        assert len(mol_reb.protein.ligands[0].bonds) == 3

        assert _svg(mol_def, protein_opacity=0.0, fog=False, orient=False).count("<line ") == 2
        assert _svg(mol_reb, protein_opacity=0.0, fog=False, orient=False).count("<line ") == 3

        d_default = xr.measure(mol_def, "d")["distances"]
        d_rebuilt = xr.measure(mol_reb, "d")["distances"]
        d_atomistic = xr.measure(xr.load(pdb, protein=False, rebuild=True), "d")["distances"]
        assert len(d_default) == 2
        assert len(d_rebuilt) == len(d_atomistic) > 10

        caplog.clear()
        with caplog.at_level("WARNING"):
            _run_cli(
                monkeypatch, str(pdb), *"--measure d --rebuild --no-orient".split(), "-o", str(tmp_path / "out.svg")
            )
        captured = capsys.readouterr().out
        assert "use --rebuild" not in caplog.text
        assert len([ln for ln in captured.splitlines() if "Å" in ln or "A" in ln]) >= len(d_rebuilt)

    def test_protein_source_atom_identity_only_idx_and_cli_measure(
        self,
        tmp_path: Path,
        kras_mol: xr.Molecule,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Protein display nodes keep 1-based source identity across only=, idx=True, and CLI --only --measure."""
        assert kras_mol.protein is not None
        assert kras_mol.protein.source_symbols[0] == "N"
        assert kras_mol.protein.source_symbols[1342] == "P"  # 1-based atom 1343 (GDP phosphorus)

        # only="1343" selects source atom 1343 (P) and labels it P1343, never P1.
        svg_p = _svg(kras_mol, only="1343", idx=True, orient=False)
        assert ">P1343<" in svg_p
        assert ">P1<" not in svg_p

        # only="1" targets polymer atom 1 (N on ribbon), NOT ligand atom 1343 (P) or Mg (1371).
        svg_n = _svg(kras_mol, only="1", idx=True, orient=False)
        assert ">P" not in svg_n
        assert ">Mg" not in svg_n
        assert ">Mg" not in _svg(kras_mol, only="1", show_ligands=False, idx=True, orient=False)

        with pytest.raises(ValueError, match="outside the molecule"):
            xr.render(kras_mol, only="99999", orient=False)

        # CLI --only 1 --measure d filters measurements consistently (0 bonds instead of 87).
        out_svg = tmp_path / "only1.svg"
        _run_cli(monkeypatch, str(KRAS_PDB), *"--only 1 --measure d --no-orient".split(), "-o", str(out_svg))
        assert "Bond Distances:" not in capsys.readouterr().out

        # CLI --only 1343-1370 --measure d measures only the GDP subset with canonical source labels.
        _run_cli(monkeypatch, str(KRAS_PDB), *"--only 1343-1370 --measure d --no-orient".split(), "-o", str(out_svg))
        out_gdp = capsys.readouterr().out
        assert "Bond Distances:" in out_gdp
        assert "P1343" in out_gdp

    def test_ordinary_molecule_only_filter_skips_full_graph_deepcopy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Atomistic render(mol, only=...) selects before copying instead of deepcopying the full graph."""
        g = make_graph(
            [("C", (float(i) * 1.5, 0.0, 0.0)) for i in range(120)],
            [(i - 1, i) for i in range(1, 120)],
        )
        mol = xr.Molecule(graph=g)

        copied_sizes: list[int] = []
        orig_deepcopy = copy.deepcopy

        def _spy_deepcopy(obj: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(obj, nx.Graph):
                copied_sizes.append(obj.number_of_nodes())
            return orig_deepcopy(obj, *args, **kwargs)

        monkeypatch.setattr(copy, "deepcopy", _spy_deepcopy)
        assert "<svg" in _svg(mol, only="1-5", orient=False, canvas_size=160)
        assert max(copied_sizes, default=0) <= 5

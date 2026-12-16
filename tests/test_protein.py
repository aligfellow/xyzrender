"""Tests for native protein parsing, active-site graphs, rendering, overlays, surfaces & CLI."""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import xyzrender as xr
from xyzrender.cli import main as cli_main
from xyzrender.config import build_config
from xyzrender.cube import BOHR_TO_ANG
from xyzrender.protein import (
    DEFAULT_SS_COLORS,
    _centripetal_catmull_rom,
    _compute_helix_spline_frames,
    _compute_ribbon_half_vecs,
    _unit,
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
from xyzrender.surfaces import SurfaceAtoms, protein_surf_arrays
from xyzrender.types import DEFAULT_PROTEIN_OUTLINE_WIDTH, OverlayConfig, RenderConfig

# ---------------------------------------------------------------------------
# Shared synthetic test builders
# ---------------------------------------------------------------------------


def _write_synthetic_protein_pdb(path: Path, *, include_ss_header: bool = True, include_ligand: bool = True) -> Path:
    """Write a 14-residue synthetic PDB (alpha-helix + coil + beta-strand + LIG + COF + MG + HOH)."""
    lines: list[str] = ["HEADER    SYNTHETIC MINI-PROTEIN"]
    if include_ss_header:
        lines.append("HELIX    1   1 ALA A    1  ALA A    7  1                                   7")
        lines.append("SHEET    1   A 1 VAL A  10  VAL A  14  0                                     ")

    serial = 1

    def _atom(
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
        nonlocal serial
        x, y, z = xyz
        s = (
            f"{rec:<6}{serial:5d} {name:<4}{alt}{resname:>3} {chain}{resseq:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{bf:6.2f}          {elem:>2}"
        )
        serial += 1
        return s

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
        lines.append(_atom("ATOM", " N  ", rn, "A", i, (cx - 1.2, cy - 0.3, cz - 0.5), "N", bf))
        lines.append(_atom("ATOM", " CA ", rn, "A", i, (cx, cy, cz), "C", bf))
        if i == 1:
            lines.append(_atom("ATOM", " CA ", rn, "A", i, (cx + 5.0, cy, cz), "C", bf, alt="B"))
        lines.append(_atom("ATOM", " C  ", rn, "A", i, (cx + 1.2, cy + 0.3, cz + 0.5), "C", bf))
        lines.append(_atom("ATOM", " O  ", rn, "A", i, (cx + 1.2, cy + 1.5, cz + 0.6), "O", bf))
        if rn != "GLY":
            lines.append(_atom("ATOM", " CB ", rn, "A", i, (cx, cy - 1.5, cz), "C", bf))
        if rn == "ASP":
            lines.append(_atom("ATOM", " CG ", rn, "A", i, (cx, cy - 3.0, cz), "C", bf))
            lines.append(_atom("ATOM", " OD1", rn, "A", i, (cx + 1.1, cy - 3.6, cz), "O", bf))
            lines.append(_atom("ATOM", " OD2", rn, "A", i, (cx - 1.1, cy - 3.6, cz), "O", bf))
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
                lines.append(_atom("ATOM", nm, rn, "A", i, (cx + dx, cy + dy, cz), el, bf))

    if include_ligand:
        ax, ay, az = ca_pts[1]
        lx, ly, lz = ax + 2.5, ay - 5.8, az
        lines.append(_atom("HETATM", " N1 ", "LIG", "A", 201, (lx - 1.0, ly + 0.5, lz), "N", 40.0))
        lines.append(_atom("HETATM", " C1 ", "LIG", "A", 201, (lx, ly, lz), "C", 40.0))
        lines.append(_atom("HETATM", " C2 ", "LIG", "A", 201, (lx + 1.4, ly, lz), "C", 40.0))
        lines.append(_atom("HETATM", " O1 ", "LIG", "A", 201, (lx + 2.1, ly + 1.0, lz), "O", 40.0))
        lines.append(_atom("HETATM", " C1 ", "COF", "A", 202, (16.0, 4.0, 12.0), "C", 45.0))
        lines.append(_atom("HETATM", " O1 ", "COF", "A", 202, (17.2, 4.0, 12.0), "O", 45.0))
        lines.append(_atom("HETATM", "MG  ", "MG", "A", 301, (lx + 2.1, ly + 3.1, lz), "MG", 30.0))
        lines.append(_atom("HETATM", " O  ", "HOH", "A", 401, (lx + 4.4, ly + 1.5, lz), "O", 50.0))
        lines.append(_atom("HETATM", " O  ", "HOH", "A", 402, (40.0, 40.0, 40.0), "O", 50.0))

    lines.extend(
        [
            "ENDMDL",
            "MODEL        2",
            _atom("ATOM", " CA ", "ALA", "A", 99, (99.0, 99.0, 99.0), "C", 50.0),
            "ENDMDL",
            "END",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_synthetic_protein_mmcif(path: Path, *, n_res: int = 12) -> Path:
    """Write a minimal mmCIF protein with *n_res* residues, SS loop, ligand, ion, and water."""
    lines = [
        "data_mini_prot",
        "loop_",
        "_struct_conf.conf_type_id",
        "_struct_conf.beg_auth_asym_id",
        "_struct_conf.beg_auth_seq_id",
        "_struct_conf.end_auth_asym_id",
        "_struct_conf.end_auth_seq_id",
        "HELX_P A 1 A 7",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.auth_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.pdbx_PDB_model_num",
    ]
    idx = 1
    for i in range(1, n_res + 1):
        ang = math.radians((i - 1) * 100.0)
        cx, cy, cz = 2.3 * math.cos(ang), 2.3 * math.sin(ang), (i - 1) * 1.5
        for aname, elem, dx, dy, dz in (
            ("N", "N", -1.2, -0.3, -0.5),
            ("CA", "C", 0.0, 0.0, 0.0),
            ("C", "C", 1.2, 0.3, 0.5),
            ("O", "O", 1.2, 1.5, 0.6),
        ):
            lines.append(f"ATOM {idx} {elem} {aname} . ALA A {i} ? {cx + dx:.3f} {cy + dy:.3f} {cz + dz:.3f} 88.0 1")
            idx += 1
    for elem, aname, rn, rseq, xyz, bf in (
        ("C", "C1", "LIG", 101, (6.0, 0.0, 3.0), 40.0),
        ("O", "O1", "LIG", 101, (7.25, 0.0, 3.0), 40.0),
        ("ZN", "ZN", "ZN", 201, (9.2, 0.0, 3.0), 30.0),
        ("O", "O", "HOH", 301, (7.25, 2.7, 3.0), 50.0),
    ):
        lines.append(f"HETATM {idx} {elem} {aname} . {rn} A {rseq} ? {xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} {bf:.1f} 1")
        idx += 1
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
        cx, cy, cz = orig_b[0] + 4 * step_b, orig_b[1] + 4 * step_b, orig_b[2] + 4 * step_b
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


def _run_cli(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.setattr("sys.argv", ["xyzrender", *argv])
    cli_main()


# ---------------------------------------------------------------------------
# 1. Detection, PDB/mmCIF parsing & bond perception
# ---------------------------------------------------------------------------


class TestProteinParsingAndBonds:
    """Fast detection, PDB/mmCIF parsing, DSSP-lite, altLoc/NaN handling & ligand/PTM bonds."""

    def test_detection_and_atomistic_fallback(self, tmp_path: Path) -> None:
        pdb = _write_synthetic_protein_pdb(tmp_path / "mini.pdb")
        cif = _write_synthetic_protein_mmcif(tmp_path / "mini.cif")
        assert is_protein_file(pdb) is True
        assert is_protein_file(cif) is True

        hexapep = _write_synthetic_protein_mmcif(tmp_path / "hexapep.cif", n_res=6)
        assert is_protein_file(hexapep) is False
        assert is_protein_file(hexapep, min_residues=6) is True

        small_pdb = tmp_path / "tri.pdb"
        small_pdb.write_text(
            "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
            "ATOM      2  CA  PHE A   2       3.800   0.000   0.000  1.00 20.00           C\nEND\n",
            encoding="utf-8",
        )
        assert is_protein_file(small_pdb) is False
        assert is_protein_file(tmp_path / "missing.pdb") is False

        xyz = tmp_path / "h2.xyz"
        xyz.write_text("2\n\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
        assert is_protein_file(xyz) is False

        # --no-protein / protein=False parses .mmcif as an atomistic Molecule
        mini_cif = tmp_path / "mini.mmcif"
        mini_cif.write_text(
            "data_mini\nloop_\n"
            "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
            "_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
            "_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
            "HETATM 1 C C1 LIG A 1 0.0 0.0 0.0\nHETATM 2 O O1 LIG A 1 1.2 0.0 0.0\n",
            encoding="utf-8",
        )
        atomistic = xr.load(mini_cif, protein=False)
        assert atomistic.protein is None
        assert atomistic.graph.number_of_nodes() == 2

    def test_pdb_mmcif_parsing_and_edge_cases(self, tmp_path: Path) -> None:
        prot = load_protein(_write_synthetic_protein_pdb(tmp_path / "mini.pdb"))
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
        cif_prot = load_protein(_write_synthetic_protein_mmcif(tmp_path / "mini.cif"))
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
            "\n".join(
                [
                    "ATOM      1  N   PRO A   1       0.000   0.000   0.000  1.00 15.00           N",
                    "ATOM      2  CA  PRO A   1       1.450   0.000   0.000  1.00 15.00           C",
                    "ATOM      3  CA BPRO A   1       9.999   0.000   0.000  1.00 99.00           C",
                    "ATOM      4  CB APRO A   1       2.000   1.200   0.500  1.00 15.00           C",
                    "ATOM      5  CB BPRO A   1       9.000   1.200   0.500  1.00 99.00           C",
                    "ATOM      6  CG  PRO A   1       1.200   2.200  -0.200  1.00 15.00           C",
                    "ATOM      7  CD  PRO A   1      -0.100   1.400  -0.300  1.00 15.00           C",
                    "ATOM      8  CA  ALA A   2       0.000   0.000   3.800  1.00   nan           C",
                    "ATOM      9  CA  ALA A   3         nan   0.000   7.600  1.00 20.00           C",
                    "HETATM   10  C   DKD A 201       5.000   0.000   0.000  1.00 10.00           C",
                    "HETATM   11  C   DKD A 201       6.400   0.000   0.000  1.00 10.00           C",
                    "HETATM   12  O   DKD A 201       7.100   1.200   0.000  1.00 10.00           O",
                    "ENDMDL",
                    "MODEL        2",
                    "ATOM     13  CA  ALA A   4       5.000   0.000   0.000  1.00 20.00           C",
                    "ENDMDL",
                ]
            )
            + "\n",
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

        # mmCIF mid-loop comments, blank lines & non-float bfactor
        cif_cmt = tmp_path / "cmt.cif"
        cif_cmt.write_text(
            "data_c\nloop_\n_atom_site.group_PDB\n_atom_site.type_symbol\n_atom_site.auth_atom_id\n"
            "_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n"
            "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n"
            "ATOM C CA ALA A 1 0.0 0.0 0.0 bad_bf\n\n# comment\nATOM C CA ALA A 2 3.8 0.0 0.0 25.0\n#\n",
            encoding="utf-8",
        )
        p_c = load_protein(cif_cmt)
        assert p_c.n_residues == 2
        assert p_c.chains["A"][0].bfactor == 0.0

    def test_ligand_and_ptm_bond_perception(self, tmp_path: Path) -> None:
        # 1. H-free benzene + carbonyl + hydroxyl + PHE sidechain -> aromatic_rings & exact BOs
        r = 1.39
        lines = [
            "ATOM      1  N   PHE A   1      10.000   0.000   0.000  1.00 20.00           N",
            "ATOM      2  CA  PHE A   1      11.450   0.000   0.000  1.00 20.00           C",
            "ATOM      3  CB  PHE A   1      12.000   1.400   0.000  1.00 20.00           C",
            "ATOM      4  CG  PHE A   1      13.500   1.400   0.000  1.00 20.00           C",
            "ATOM      5  CD1 PHE A   1      14.200   2.600   0.000  1.00 20.00           C",
            "ATOM      6  CD2 PHE A   1      14.200   0.200   0.000  1.00 20.00           C",
            "ATOM      7  CE1 PHE A   1      15.600   2.600   0.000  1.00 20.00           C",
            "ATOM      8  CE2 PHE A   1      15.600   0.200   0.000  1.00 20.00           C",
            "ATOM      9  CZ  PHE A   1      16.300   1.400   0.000  1.00 20.00           C",
        ]
        for k in range(6):
            x, y = r * math.cos(math.radians(60 * k)), r * math.sin(math.radians(60 * k))
            lines.append(f"HETATM{10 + k:5d}  C{k + 1}  BEN A 201    {x:8.3f}{y:8.3f}   0.000  1.00 15.00           C")
        lines.extend(
            [
                "HETATM   16  C7  BEN A 201       2.890   0.000   0.000  1.00 15.00           C",
                "HETATM   17  O1  BEN A 201       3.505   1.065   0.000  1.00 15.00           O",
                "HETATM   18  C8  BEN A 201      -2.890   0.000   0.000  1.00 15.00           C",
                "HETATM   19  O2  BEN A 201      -3.600   1.240   0.000  1.00 15.00           O",
            ]
        )
        # 2. CONECT-less 5-ring & carboxylate (no diagonal chords, no O-O bond)
        r5 = 1.38 / (2.0 * math.sin(math.pi / 5.0))
        for i in range(5):
            ang = 2 * math.pi * i / 5
            lines.append(
                f"HETATM{20 + i:5d}  C{i + 1}  RNG A 202    "
                f"{20.0 + r5 * math.cos(ang):8.3f}{r5 * math.sin(ang):8.3f}   0.000  1.00 15.00           C"
            )
        lines.extend(
            [
                "HETATM   25  C1  COO A 203      30.000   0.000   0.000  1.00 15.00           C",
                "HETATM   26  O1  COO A 203      30.630   1.091   0.000  1.00 15.00           O",
                "HETATM   27  O2  COO A 203      30.630  -1.091   0.000  1.00 15.00           O",
                "END",
            ]
        )
        pdb = tmp_path / "bonds.pdb"
        pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
        prot = load_protein(pdb)
        by_rn = {lg.resname: lg for lg in prot.ligands}
        assert len(by_rn["RNG"].bonds) == 5
        assert len(by_rn["COO"].bonds) == 2

        g, p_ann = build_protein_graph(prot, sidechains="A:1")
        lig_nodes = p_ann.ligand_nodes
        ben = {g.nodes[n]["atom_name"]: n for n in lig_nodes if g.nodes[n]["resname"] == "BEN"}
        assert g[ben["C1"]][ben["C2"]]["bond_order"] == pytest.approx(1.5)
        assert g[ben["C7"]][ben["O1"]]["bond_order"] == pytest.approx(2.0)
        assert g[ben["C8"]][ben["O2"]]["bond_order"] == pytest.approx(1.0)
        assert not any(d.get("bond_order", 1.0) >= 2.5 for _, _, d in g.edges(data=True))
        assert len(g.graph["aromatic_rings"]) == 3  # BEN + RNG + PHE1

        # 3. Planar thiophene ring (C-S ~1.72 A) gets bo=1.5 on all 5 edges
        thio = np.array(
            [[0.0, 1.19, 0.0], [-1.24, 0.0, 0.0], [-0.71, -1.27, 0.0], [0.71, -1.27, 0.0], [1.24, 0.0, 0.0]]
        )
        thio_bonds = _infer_heavy_atom_bonds(thio, ["S", "C", "C", "C", "C"])
        assert len(thio_bonds) == 5
        assert all(bo == pytest.approx(1.5) for _, _, bo in thio_bonds)

        # 4. Modified residues (SEP with OP1/OP2/OP3, HYP) have zero unbonded heavy atoms
        ptm = tmp_path / "ptm.pdb"
        ptm.write_text(
            "\n".join(
                [
                    "HETATM    1  N   SEP A   1       0.000   0.000   0.000  1.00 20.00           N",
                    "HETATM    2  CA  SEP A   1       1.450   0.000   0.000  1.00 20.00           C",
                    "HETATM    3  CB  SEP A   1       2.000   1.400   0.000  1.00 20.00           C",
                    "HETATM    4  OG  SEP A   1       3.400   1.400   0.000  1.00 20.00           O",
                    "HETATM    5  P   SEP A   1       4.200   2.750   0.000  1.00 20.00           P",
                    "HETATM    6  OP1 SEP A   1       5.650   2.750   0.000  1.00 20.00           O",
                    "HETATM    7  OP2 SEP A   1       3.600   3.950   0.600  1.00 20.00           O",
                    "HETATM    8  OP3 SEP A   1       3.600   2.750  -1.350  1.00 20.00           O",
                    "HETATM    9  CA  HYP A   2       5.000   0.000   0.000  1.00 20.00           C",
                    "HETATM   10  N   HYP A   2       3.600   0.000   0.000  1.00 20.00           N",
                    "HETATM   11  CB  HYP A   2       5.600  -1.400   0.000  1.00 20.00           C",
                    "HETATM   12  CG  HYP A   2       4.500  -2.300   0.000  1.00 20.00           C",
                    "HETATM   13  CD  HYP A   2       3.300  -1.400   0.000  1.00 20.00           C",
                    "HETATM   14  OD1 HYP A   2       4.500  -3.700   0.000  1.00 20.00           O",
                    "END",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        g_ptm, p_ptm = build_protein_graph(load_protein(ptm), sidechains="A:1,A:2")
        assert len(p_ptm.sidechain_nodes) >= 12
        assert all(g_ptm.degree(n) >= 1 for n in p_ptm.sidechain_nodes)


# ---------------------------------------------------------------------------
# 2. Pocket discovery, NCIs, ions, waters & selectors
# ---------------------------------------------------------------------------


class TestProteinGraphAndPocket:
    """Native atomistic graph assembly, pocket discovery, NCIs, waters & selectors."""

    def test_residue_selectors(self, tmp_path: Path) -> None:
        prot = load_protein(_write_synthetic_protein_pdb(tmp_path / "mini.pdb"))
        sel = parse_residue_selector("A:2,A:10-12,TYR5", prot)
        assert {("A", 2, ""), ("A", 5, ""), ("A", 10, ""), ("A", 11, ""), ("A", 12, "")} == sel
        prot.chains["AA"] = [replace(r, chain="AA") for r in prot.chains["A"]]
        assert ("AA", 2, "") in parse_residue_selector("AA:2", prot)
        with pytest.raises(ValueError, match="Invalid residue selector"):
            parse_residue_selector("NOT_VALID!!!", prot)
        with pytest.raises(ValueError, match="insertion codes"):
            parse_residue_selector("A:52A-55", prot)

    def test_pocket_ncis_waters_ions_and_filters(self, tmp_path: Path) -> None:
        pdb = _write_synthetic_protein_pdb(tmp_path / "mini.pdb")
        prot = load_protein(pdb)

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
        cl_lines = [ln for ln in pdb.read_text(encoding="utf-8").splitlines() if not ln.startswith(("HETATM", "END"))]
        cl_lines.extend(
            [
                "HETATM  201 CL    CL A 501       4.500   2.000   0.000  1.00 20.00          CL",
                "HETATM  202  O   HOH A 601       6.500   2.000   0.000  1.00 20.00           O",
                "END",
            ]
        )
        cl_pdb = tmp_path / "cl.pdb"
        cl_pdb.write_text("\n".join(cl_lines) + "\n", encoding="utf-8")
        g_cl, _ = build_protein_graph(load_protein(cl_pdb), pocket=4.5, pocket_waters=True, detect_ncis=True)
        assert not any(d.get("NCI") for _, _, d in g_cl.edges(data=True))
        assert not any(d.get("protein_role") == "water" for _, d in g_cl.nodes(data=True))

        # load(..., nci_detect=True), invalid detect_nci, only=, exclude="ligand"/"sidechains"
        mol_nci = xr.load(pdb, nci_detect=True)
        assert "stroke-dasharray=" in str(xr.render(mol_nci, focus="LIG"))
        with pytest.raises(ValueError, match="Unknown NCI type"):
            xr.render(mol_nci, detect_nci="totally_bogus_nci")
        assert "<svg" in str(xr.render(mol_nci, only="1-3"))
        assert "Asp2" not in str(xr.render(mol_nci, pocket=4.5, pocket_labels=True, exclude="sidechains"))
        metalfree = tmp_path / "metalfree.pdb"
        metalfree.write_text(
            "\n".join(ln for ln in pdb.read_text(encoding="utf-8").splitlines() if " MG " not in ln) + "\n",
            encoding="utf-8",
        )
        assert str(xr.render(metalfree, exclude="ligand", protein_style="tube", fog=False)).count("<line ") == 0


# ---------------------------------------------------------------------------
# 3. Ribbons, geometry invariants, styling & sidechain muting
# ---------------------------------------------------------------------------


class TestProteinRibbonsAndStyling:
    """Ribbon geometry, shading, palettes, outlines, focus opacity, tubes & sidechain muting."""

    def test_styles_colors_palettes_outlines_and_validation(self, tmp_path: Path) -> None:
        pdb = _write_synthetic_protein_pdb(tmp_path / "holo.pdb", include_ligand=True)
        apo_mol = xr.load(_write_synthetic_protein_pdb(tmp_path / "apo.pdb", include_ligand=False))
        mol = xr.load(pdb)
        assert apo_mol.protein is not None
        assert apo_mol.graph.number_of_nodes() == 0

        for style in ("cartoon", "cylinders", "tube"):
            assert "<path" in str(xr.render(apo_mol, protein_style=style))
        for cmode in ("ss", "chain", "rainbow", "plddt", "batlow", "RdBu", "steelblue", "teal,goldenrod,silver"):
            assert "<path" in str(xr.render(apo_mol, protein_color=cmode, surface_style="flat", fog=False))

        # protein_color="auto" (monomer->ss, dimer->chain) & protein_colors resolution
        p_mono = mol.protein
        assert p_mono is not None
        assert protein_residue_colors(p_mono, "auto")[("A", 3, "")] == DEFAULT_SS_COLORS["H"]
        p_dimer = ProteinData(
            name="dimer",
            chains={
                "A": p_mono.chains["A"],
                "B": [replace(r, chain="B") for r in p_mono.chains["A"]],
            },
        )
        cols_dim = protein_residue_colors(p_dimer, "auto")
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

        # Decoupled ribbon vs surface outlines, null protein_outline_color, high grad inner-helix cap
        assert DEFAULT_PROTEIN_OUTLINE_WIDTH == pytest.approx(1.5)
        assert "#2f4f4f" in str(xr.render(mol, config={"surface_outline_width": 0}, fog=False))
        assert "#2f4f4f" not in str(xr.render(mol, config={"protein_outline_width": 0}, fog=False))
        assert "#000080" in str(xr.render(apo_mol, protein_outline_width=1.5, protein_outline_color="navy"))
        assert build_config({"protein_outline_color": None}).protein_outline_color == "darkslategray"
        assert 'fill="#000000"' not in str(xr.render(mol, surface_gradient_strength=3.0, fog=False, canvas_size=220))

        # Flat-shaded white cylinders stay achromatic (zero hue shift on endcaps)
        svg_cyl = str(
            xr.render(apo_mol, protein_style="cylinders", protein_color="whitesmoke", surface_style="flat", fog=False)
        )
        for hx in re.findall(r'fill="(#[0-9a-fA-F]{6})"', svg_cyl):
            rgb = (int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16))
            assert max(rgb) - min(rgb) <= 2

        # Collinear Z-aligned protein renders cleanly without NaN
        collin = tmp_path / "collin.pdb"
        collin.write_text(
            "\n".join(
                f"ATOM  {i:5d}  CA  ALA A{i:4d}       0.000   0.000{i * 3.8:8.3f}  1.00 20.00           C"
                for i in range(1, 6)
            )
            + "\nEND\n",
            encoding="utf-8",
        )
        svg_col = str(xr.render(xr.load(collin, protein=True), orient=False, surf=True, surf_color="hydrophobicity"))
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
                xr.render(apo_mol, **bad_kw)
        with pytest.raises(ValueError, match="protein_colors"):
            build_config("default", protein_colors=[])
        with pytest.raises(ValueError, match="at least 3 colors"):
            build_config("default", protein_color="ss", protein_colors=["teal", "coral"])

    def test_ribbon_geometry_invariants_and_orient(self, tmp_path: Path) -> None:
        apo_mol = xr.load(_write_synthetic_protein_pdb(tmp_path / "geom.pdb", include_ligand=False))
        prot = apo_mol.protein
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

        # 2. 2-residue helix fragment stays finite & unit length
        ca2 = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]])
        sp2 = _centripetal_catmull_rom(ca2, sub=4)
        sb2, sn2 = np.zeros_like(sp2), np.zeros_like(sp2)
        _compute_helix_spline_frames(
            ca2, 0, 2, sp2, np.tile([[1.0, 0.0, 0.0]], (len(sp2), 1)), np.array(["H"] * len(sp2)), 4, sb2, sn2
        )
        assert np.all(np.isfinite(sn2))
        assert np.allclose(np.linalg.norm(sn2, axis=1), 1.0, atol=1e-5)

        # 3. Tilted edge-on beta-strand keeps strictly non-zero perpendicular half-width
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

        # 4. Sidechain anchors connect to ribbon centerline & cylinder anchors stay clamped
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

        # 5. Molecule.orient() PCA-orients apo proteins via protein_pose
        assert apo_mol.orient(return_transform=True) is not None
        assert apo_mol.protein_pose is not None
        assert apo_mol.oriented is True

    def test_focus_opacity_preset_and_mtube_pocket(self, tmp_path: Path) -> None:
        pdb = _write_synthetic_protein_pdb(tmp_path / "focus.pdb")
        mol = xr.load(pdb)

        # --focus auto-softens ribbon opacity to 0.65 (overridable; focus=False clears config.protein_focus)
        svg_foc = str(xr.render(mol, focus=True, pocket_labels=True))
        assert 'opacity="0.65"' in svg_foc
        assert "Asp2" not in svg_foc
        assert "stroke-dasharray=" not in svg_foc
        assert 'opacity="0.65"' not in str(xr.render(mol, focus=True, protein_opacity=1.0))
        assert 'opacity="0.65"' not in str(xr.render(mol, config=RenderConfig(protein_focus="LIG"), focus=False))
        assert "<svg" in str(xr.render(mol, focus="LIG", rot="y:180", canvas_size=220))  # rear-facing fog span

        # JSON preset pre-resolves protein_style & protein_focus
        jcfg = tmp_path / "preset.json"
        jcfg.write_text(json.dumps({"protein_style": "cylinders", "protein_focus": "LIG"}), encoding="utf-8")
        svg_json = str(xr.render(mol, config=str(jcfg), pocket=4.5))
        assert 'gradientUnits="userSpaceOnUse"' in svg_json
        assert 'opacity="0.65"' in svg_json

        # mtube + pocket + NCI + labels + translucent stroke="none" (respects preset nci_element natively)
        svg_mt = str(
            xr.render(
                mol,
                config="mtube",
                protein_opacity=0.30,
                pocket=4.5,
                detect_nci=True,
                ligand_color="teal",
                focus="LIG",
                pocket_labels=True,
            )
        )
        assert 'opacity="0.30"' in svg_mt
        assert 'stroke="none"' in svg_mt
        assert "Asp2" in svg_mt
        assert "stroke-dasharray=" in svg_mt
        assert "<circle" in svg_mt
        assert "stroke-dasharray=" in str(
            xr.render(
                mol, focus="LIG", pocket=4.5, detect_nci=True, regions=[("sidechains", "wire"), ("ligand", "mtube")]
            )
        )

    def test_focus_bystander_demotion_tubes_and_sidechain_blend(self, tmp_path: Path) -> None:
        from xyzrender.align import prepare_view
        from xyzrender.types import SceneState

        pdb = _write_synthetic_protein_pdb(tmp_path / "focus_demote.pdb")
        mol = xr.load(pdb)

        # Focused PCA orients open pocket toward +Z & demotes bystander COF to 0.55 tube (atoms AND bonds)
        foc_mol = build_protein_molecule(xr.load(pdb), pocket=4.5, ligand_color="teal", focus="LIG")
        foc_cfg = build_config("default", protein_focus="LIG")
        foc_state = SceneState()
        foc_mol = apply_protein_workflow(foc_mol, foc_cfg, foc_state)
        cof_ids = [n for n, d in foc_mol.graph.nodes(data=True) if d.get("resname") == "COF"]
        lig_c_ids = [n for n, d in foc_mol.graph.nodes(data=True) if d.get("resname") == "LIG" and d["symbol"] == "C"]
        assert all(foc_mol.graph.nodes[n].get("file_color") == "#008080" for n in lig_c_ids)
        assert all(foc_mol.graph.nodes[n].get("file_color") is None for n in cof_ids)
        assert all(foc_mol.graph.nodes[n].get("structure_opacity") == pytest.approx(0.55) for n in cof_ids)
        assert any(set(cof_ids) <= set(reg.indices) for reg in foc_cfg.style_regions)
        assert 'opacity="0.55"' in str(xr.render(mol, focus="LIG", pocket=4.5, fog=False))
        prepare_view(foc_mol, foc_cfg, state=foc_state)
        assert foc_state.protein_data is not None
        assert (
            float(
                transform_protein_points(foc_state.protein_data.all_ca_positions(), foc_state.protein_pose)[:, 2].mean()
            )
            <= 1e-6
        )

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
        svg_hl = str(
            xr.render(mol, focus="LIG", pocket=4.5, highlight=[("sidechains", "whitesmoke")], fog=False, gradient=False)
        )
        assert 'stroke="#f5f5f5"' in svg_hl
        assert 'stroke="#ababab"' not in svg_hl

        # 50% sidechain heteroatom muting vs sidechain_blend=False (full CPK)
        svg_muted = str(
            xr.render(
                mol, focus="LIG", pocket=4.5, protein_color="whitesmoke", fog=False, gradient=False, canvas_size=240
            )
        )
        svg_cpk = str(
            xr.render(
                mol,
                focus="LIG",
                pocket=4.5,
                protein_color="whitesmoke",
                sidechain_blend=False,
                fog=False,
                gradient=False,
                canvas_size=240,
            )
        )
        assert "#fa8181" in svg_muted
        assert "#ff0d0d" in svg_cpk
        assert "#fa8181" not in svg_cpk


# ---------------------------------------------------------------------------
# 4. Molecular surfaces, cubes, --rot & GIFs
# ---------------------------------------------------------------------------


class TestProteinSurfacesCubesAndGifs:
    """Protein --surf selectors, --surf-color hydrophobicity, defaults, cubes, --rot & GIFs."""

    def test_surf_selectors_defaults_layers_and_rot(self, tmp_path: Path) -> None:
        from xyzrender.surfaces import build_mol_surface_params
        from xyzrender.types import SceneState

        mol = xr.load(_write_synthetic_protein_pdb(tmp_path / "surf.pdb", include_ligand=True))
        apo = xr.load(_write_synthetic_protein_pdb(tmp_path / "apo_surf.pdb", include_ligand=False))
        mol_state = SceneState(protein_data=mol.protein)

        # Default protein --surf: back layer, lightgray @ 0.35; sole --opacity overrides; cube coexistence keeps 0.35
        cfg_def = build_config("default")
        s_def, _ = build_mol_surface_params(cfg_def, mol.graph, state=mol_state, surf=True, has_cube=False)
        assert s_def is not None
        assert s_def.layer == "back"
        assert s_def.color == "lightgray"
        assert s_def.opacity == pytest.approx(0.35)
        assert s_def.include_polymer is True

        cfg_sb = build_config("default", surf_color="steelblue")
        s_sb, _ = build_mol_surface_params(cfg_sb, mol.graph, state=mol_state, surf=True, has_cube=False)
        assert s_sb is not None
        assert s_sb.color == "#4682b4"

        cfg_sole = build_config("default", opacity=0.55)
        s_sole, _ = build_mol_surface_params(cfg_sole, mol.graph, state=mol_state, surf=True, has_cube=False)
        assert s_sole is not None
        assert s_sole.opacity == pytest.approx(0.55)

        cfg_co = build_config("default", opacity=1.0)
        s_co, _ = build_mol_surface_params(cfg_co, mol.graph, state=mol_state, surf=True, has_cube=True)
        assert s_co is not None
        assert s_co.opacity == pytest.approx(0.35)

        # Selectors: protein, all, protein+ligand, ligand, specific resname LIG, and --surf-color hydrophobicity
        for surf_spec, scol in (
            (True, None),
            ("protein", None),
            ("all", None),
            ("protein,ligand", None),
            ("ligand", "teal"),
            ("LIG", "teal"),
            (True, "hydrophobicity"),
            ("protein", "hydrophobicity"),
        ):
            assert "msurf_0" in str(xr.render(mol, surf=surf_spec, surf_color=scol, canvas_size=240))

        with pytest.raises(ValueError, match="surf-color hydrophobicity"):
            xr.render(mol, surf="hydrophobicity")
        with pytest.raises(ValueError, match="surf-color chain"):
            xr.render(mol, surf="chain")
        with pytest.raises(ValueError, match="protein polymer"):
            xr.render(mol, surf="ligand", surf_color="hydrophobicity")
        for bad in ("charge", "rainbow"):
            with pytest.raises(ValueError, match="Unknown category or element symbol"):
                xr.render(mol, surf=bad)

        # Back vs front SES ordering + independent ribbon/surface palettes & --rot
        svg_back = str(
            xr.render(
                mol,
                protein_color="batlow",
                protein_opacity=0.80,
                surf=True,
                surf_color="hydrophobicity",
                cmap_palette="coolwarm",
                surf_layer="back",
                canvas_size=240,
            )
        )
        svg_front = str(
            xr.render(
                mol,
                protein_color="batlow",
                protein_opacity=0.80,
                surf=True,
                surf_color="hydrophobicity",
                cmap_palette="coolwarm",
                surf_layer="front",
                canvas_size=240,
            )
        )
        assert svg_back.index("msurf_0") < svg_back.index('opacity="0.80"')
        assert svg_front.index("msurf_0") > svg_front.index('opacity="0.80"')

        svg_0 = str(xr.render(mol, focus="LIG", surf=True, canvas_size=240))
        assert 'opacity="0.350"' in svg_0
        assert svg_0 != str(xr.render(mol, focus="LIG", surf=True, rot="y:45", canvas_size=240))
        assert str(xr.render(apo, orient=False, canvas_size=220)) != str(
            xr.render(apo, orient=False, rot="y:90", canvas_size=220)
        )

    def test_protein_cubes_and_gifs(self, tmp_path: Path) -> None:
        mol = xr.load(_write_synthetic_protein_pdb(tmp_path / "holo.pdb", include_ligand=True))
        apo = xr.load(_write_synthetic_protein_pdb(tmp_path / "apo.pdb", include_ligand=False))
        dc, gc = _write_synthetic_cubes(tmp_path)

        # Static NCI cube pair + surf, cube + cube_map, and bipolar cube on empty-graph apo protein
        assert "<path" in str(
            xr.render(mol, focus="LIG", pocket=4.5, surf=True, nci=(dc, gc), iso=0.35, canvas_size=240)
        )
        assert "<path" in str(xr.render(mol, cube=dc, cube_map=gc, iso=0.01, canvas_size=220))
        assert "<path" in str(xr.render(apo, cube=dc, cube_color=("maroon", "teal"), iso=0.01, canvas_size=220))

        # Apo, holo-focus, and protein+NCI rotation GIFs
        gif_cases: list[tuple[str, xr.Molecule, dict[str, Any]]] = [
            ("apo.gif", apo, {}),
            ("holo.gif", mol, {"pocket": 4.5, "ligand_color": "teal", "focus": "LIG", "pocket_labels": True}),
            ("nci.gif", mol, {"nci": (dc, gc), "iso": 0.35}),
        ]
        for name, target, kw in gif_cases:
            out = tmp_path / name
            xr.render_gif(target, output=out, gif_rot="y", rot_frames=4, gif_fps=10, canvas_size=180, **kw)
            assert out.is_file()
            assert out.stat().st_size > 500

        with pytest.raises(ValueError, match="gif_diffuse"):
            xr.render_gif(mol, gif_diffuse=True, output=tmp_path / "bad.gif")


# ---------------------------------------------------------------------------
# 5. Protein & docked-ligand overlays + CLI end-to-end
# ---------------------------------------------------------------------------


class TestProteinOverlaysAndCli:
    """Protein-protein alignment, docked poses, multi-overlays, JSON overlay config & CLI."""

    def test_protein_overlay_alignment_and_gif(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        pdb = _write_synthetic_protein_pdb(tmp_path / "rec.pdb", include_ligand=True)
        mol = xr.load(pdb)

        # Renumbered + shifted + mismatched-length overlay aligns cleanly via sequence fallback
        lines2 = []
        for ln in pdb.read_text(encoding="utf-8").splitlines():
            if ln.startswith("ATOM  "):
                rseq = int(ln[22:26]) + 100
                x, y, z = float(ln[30:38]) + 15.0, float(ln[38:46]) - 8.0, float(ln[46:54]) + 4.0
                bf = 95.0 if rseq < 108 else 42.0
                lines2.append(f"{ln[:22]}{rseq:4d}{ln[26:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:60]}{bf:6.2f}{ln[66:]}")
        lines2.extend(
            [
                "ATOM    901  CA  ALA A 118      28.000   2.000   9.000  1.00 45.00           C",
                "ATOM    902  CA  ALA A 119      31.500   2.500   9.500  1.00 40.00           C",
                "END",
            ]
        )
        pdb2 = tmp_path / "af.pdb"
        pdb2.write_text("\n".join(lines2) + "\n", encoding="utf-8")

        caplog.clear()
        with caplog.at_level("INFO", logger="xyzrender.protein_io"):
            svg_ov = str(
                xr.render(
                    mol, overlay=pdb2, protein_color="#cccccc", overlay_color="plddt", surface_style="flat", fog=False
                )
            )
        assert "#0053d6" in svg_ov
        assert "Protein overlay aligned on" in caplog.text

        gif_ov = tmp_path / "ov.gif"
        xr.render_gif(
            mol, overlay=pdb2, overlay_color="plddt", output=gif_ov, gif_rot="y", rot_frames=4, canvas_size=180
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

    def test_multi_protein_overlay_focus_viewport(self, tmp_path: Path) -> None:
        pdb = _write_synthetic_protein_pdb(tmp_path / "rec.pdb", include_ligand=True)
        apo_pdb = _write_synthetic_protein_pdb(tmp_path / "apo.pdb", include_ligand=False)
        mol = xr.load(pdb)

        # Multi-protein overlay + --surf + --rot; distant COF (30 A away) must not blow out --focus LIG viewport
        dist_lines = [ln for ln in pdb.read_text(encoding="utf-8").splitlines() if not ln.startswith("END")]
        dist_lines.extend(
            [
                "HETATM  201  C1  COF A 901      35.000  35.000  35.000  1.00 20.00           C",
                "HETATM  202  O1  COF A 901      36.200  35.000  35.000  1.00 20.00           O",
                "END",
            ]
        )
        pdb_dist = tmp_path / "dist.pdb"
        pdb_dist.write_text("\n".join(dist_lines) + "\n", encoding="utf-8")
        svg_mp = str(
            xr.render(
                mol,
                overlay=[pdb_dist, apo_pdb],
                protein_color="slategray",
                overlay_color="plddt,coral",
                surface_style="flat",
                surf=True,
                rot="y:25",
                focus="LIG",
                fog=False,
                canvas_size=240,
            )
        )
        assert "#0053d6" in svg_mp
        assert "#ff7f50" in svg_mp
        assert 'opacity="0.350"' in svg_mp
        m1 = re.search(
            r'viewBox="0 0 ([0-9.]+) ([0-9.]+)"', str(xr.render(mol, focus="LIG", orient=False, canvas_size=240))
        )
        m2 = re.search(
            r'viewBox="0 0 ([0-9.]+) ([0-9.]+)"',
            str(xr.render(mol, overlay=pdb_dist, focus="LIG", orient=False, canvas_size=240)),
        )
        assert m1 is not None
        assert m2 is not None
        assert abs(float(m1.group(1)) - float(m2.group(1))) < 20.0
        assert abs(float(m1.group(2)) - float(m2.group(2))) < 20.0

    def test_overlay_json_config_dimer_and_ref(self, tmp_path: Path) -> None:
        pdb = _write_synthetic_protein_pdb(tmp_path / "rec.pdb", include_ligand=True)
        apo_pdb = _write_synthetic_protein_pdb(tmp_path / "apo.pdb", include_ligand=False)
        mol = xr.load(pdb)
        apo_mol = xr.load(apo_pdb)

        # JSON overlay.color (single/comma/nested config), dimer+monomer, show_ligands=False ions & --ref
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
        svg_oj = str(xr.render(mol, overlay=apo_pdb, config=str(ov_json), fog=False, canvas_size=220))
        assert "#0053d6" in svg_oj
        assert 'opacity="0.65"' in svg_oj

        cfg_m = build_config({"overlay": {"color": "plddt"}})
        svg_mo = str(
            xr.render(mol, overlay=[apo_pdb, apo_pdb], config=cfg_m, surface_style="flat", fog=False, canvas_size=220)
        )
        assert "#0053d6" in svg_mo
        assert "#ba55d3" in svg_mo
        cfg_c = build_config({"overlay": {"color": "plddt,coral"}})
        assert cfg_c.overlay.color == "plddt,#ff7f50"
        svg_co = str(
            xr.render(mol, overlay=[apo_pdb, apo_pdb], config=cfg_c, surface_style="flat", fog=False, canvas_size=220)
        )
        assert "#0053d6" in svg_co
        assert "#ff7f50" in svg_co

        assert "<circle" in str(xr.render(apo_mol, overlay=pdb, show_ligands=False, fog=False, canvas_size=220))
        assert mol.protein is not None
        p_dimer = ProteinData(
            "d", {"A": mol.protein.chains["A"], "B": [replace(r, chain="B") for r in mol.protein.chains["A"]]}
        )
        assert "<svg" in str(
            xr.render(
                xr.Molecule(graph=mol.graph.copy(), protein=p_dimer),
                overlay=pdb,
                config=build_config("default", protein_colors=["teal", "coral"]),
            )
        )

        assert "<svg" in str(xr.render(mol, ref=pdb))
        with pytest.raises(ValueError, match="apo protein"):
            xr.render(apo_pdb, ref=tmp_path / "new_ref.xyz")

    def test_docked_ligand_overlays_and_scaffold_colors(self, tmp_path: Path) -> None:
        pdb = _write_synthetic_protein_pdb(tmp_path / "rec.pdb", include_ligand=True)
        apo_pdb = _write_synthetic_protein_pdb(tmp_path / "apo.pdb", include_ligand=False)
        mol = xr.load(pdb)

        pose_apo = tmp_path / "dock_apo.xyz"
        pose_apo.write_text("4\nd\nC 3.8 1.2 2.0\nC 5.2 1.2 2.0\nO 5.9 2.3 2.0\nN 3.1 2.3 2.0\n", encoding="utf-8")
        pose2 = tmp_path / "pose2.xyz"
        pose2.write_text("4\np2\nC 6.5 2.5 3.0\nC 7.9 2.5 3.0\nO 8.6 3.6 3.0\nN 5.8 3.6 3.0\n", encoding="utf-8")
        drug_b = tmp_path / "drug_b.xyz"
        drug_b.write_text(
            "6\ndb\nC 5.5 1.0 2.5\nC 6.9 1.0 2.5\nC 7.6 2.2 2.5\nC 6.9 3.4 2.5\nO 5.5 3.4 2.5\nN 4.8 2.2 2.5\n",
            encoding="utf-8",
        )

        # Pre-docked pose on apo protein works without auto_align=False & discovers Asp2 pocket
        svg_apo = str(
            xr.render(
                apo_pdb,
                overlay=pose_apo,
                overlay_color="coral",
                focus=True,
                pocket=4.5,
                pocket_labels=True,
                fog=False,
                canvas_size=240,
            )
        )
        assert "Asp2" in svg_apo
        assert "#ff7f50" in svg_apo
        assert 'opacity="0.65"' in svg_apo

        # Receptor coordinates preserved by default vs explicit auto_align=True
        assert str(
            xr.render(mol, overlay=pose2, overlay_color="coral", focus="LIG", orient=False, fog=False, canvas_size=220)
        ) != str(
            xr.render(
                mol,
                overlay=pose2,
                auto_align=True,
                overlay_color="coral",
                focus="LIG",
                orient=False,
                fog=False,
                canvas_size=220,
            )
        )

        # Different scaffold keeps CPK het under mtube & mol_color
        svg_diff = str(
            xr.render(
                mol,
                overlay=drug_b,
                ligand_color="teal",
                overlay_color="goldenrod",
                focus="LIG",
                fog=False,
                canvas_size=220,
            )
        )
        assert "#daa520" in svg_diff
        assert "#008080" in svg_diff
        assert "#ff0d0d" in str(
            xr.render(
                mol, overlay=pose2, overlay_color="coral", config="mtube", fog=False, gradient=False, canvas_size=220
            )
        )
        assert "#ff0d0d" in str(
            xr.render(
                mol, overlay=pose2, overlay_color="coral", mol_color="gray", fog=False, gradient=False, canvas_size=220
            )
        )

    def test_multi_pose_sdf_xyz_and_overlay_guards(self, tmp_path: Path) -> None:
        pdb = _write_synthetic_protein_pdb(tmp_path / "rec.pdb", include_ligand=True)
        apo_pdb = _write_synthetic_protein_pdb(tmp_path / "apo.pdb", include_ligand=False)
        mol = xr.load(pdb)
        pose2 = tmp_path / "pose2.xyz"
        pose2.write_text("4\np2\nC 6.5 2.5 3.0\nC 7.9 2.5 3.0\nO 8.6 3.6 3.0\nN 5.8 3.6 3.0\n", encoding="utf-8")
        drug_b = tmp_path / "drug_b.xyz"
        drug_b.write_text(
            "6\ndb\nC 5.5 1.0 2.5\nC 6.9 1.0 2.5\nC 7.6 2.2 2.5\nC 6.9 3.4 2.5\nO 5.5 3.4 2.5\nN 4.8 2.2 2.5\n",
            encoding="utf-8",
        )

        # Multi-record SDF & multi-frame XYZ auto-expand on proteins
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
        svg_sdf = str(
            xr.render(mol, overlay=multi_sdf, overlay_color="coral,goldenrod", focus="LIG", fog=False, canvas_size=220)
        )
        assert "#ff7f50" in svg_sdf
        assert "#daa520" in svg_sdf

        multi_xyz = tmp_path / "poses.xyz"
        multi_xyz.write_text(pose2.read_text(encoding="utf-8") + drug_b.read_text(encoding="utf-8"), encoding="utf-8")
        svg_mxyz = str(xr.render(mol, overlay=multi_xyz, focus="LIG", fog=False, canvas_size=220))
        assert "#ba55d3" in svg_mxyz
        assert "#ff7f50" in svg_mxyz

        # Guards: protein on small mol, apo auto_align, protein mode on ligand, empty overlay=[], hide_metals
        with pytest.raises(ValueError, match="primary input"):
            xr.render(pose2, overlay=pdb)
        with pytest.raises(ValueError, match="apo protein"):
            xr.render(apo_pdb, overlay=pose2, auto_align=True)
        with pytest.raises(ValueError, match="small-molecule/ligand overlay"):
            xr.render(mol, overlay=pose2, config=build_config({"overlay": {"color": "plddt"}}), canvas_size=200)
        assert 'opacity="0.450"' in str(xr.render(mol, overlay=[], surf=True, opacity=0.45, canvas_size=220))
        assert 'opacity="0.65"' in str(xr.render(mol, overlay=pose2, auto_align=False, focus=True, hide_metals=True))

    def test_cli_pocket_surface_and_sidechain_blend(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        pdb = _write_synthetic_protein_pdb(tmp_path / "cli.pdb")

        # Main protein CLI (pocket + sidechains + ligand-color + focus + NCI + labels + hydro SES + outline)
        out1 = tmp_path / "out1.svg"
        _run_cli(
            monkeypatch,
            "--pocket",
            str(pdb),
            "--protein-color",
            "batlow",
            "--protein-opacity",
            "0.55",
            "--protein-outline-width",
            "1.1",
            "--protein-outline-color",
            "navy",
            "--surf",
            "--surf-color",
            "hydrophobicity",
            "--surf-opacity",
            "0.25",
            "--sidechains",
            "A:5",
            "--ligand-color",
            "teal",
            "--focus",
            "LIG",
            "--nci",
            "--pocket-labels",
            "--no-fog",
            "-o",
            str(out1),
        )
        t1 = out1.read_text(encoding="utf-8")
        assert t1.startswith("<svg")
        assert "Asp2" in t1
        assert "Tyr5" in t1
        assert "stroke-dasharray=" in t1
        assert "#000080" in t1
        assert 'opacity="0.55"' in t1
        assert 'opacity="0.250"' in t1

        # --no-sidechain-blend restores full CPK oxygen on whitesmoked pocket
        out_sc = tmp_path / "no_blend.svg"
        _run_cli(
            monkeypatch,
            str(pdb),
            "--focus",
            "LIG",
            "--pocket",
            "4.5",
            "--protein-color",
            "whitesmoke",
            "--no-sidechain-blend",
            "--no-fog",
            "--no-grad",
            "-o",
            str(out_sc),
        )
        assert "#ff0d0d" in out_sc.read_text(encoding="utf-8")

    def test_cli_overlays_nci_cube_and_removed_flags(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        pdb = _write_synthetic_protein_pdb(tmp_path / "cli2.pdb")
        dc, gc = _write_synthetic_cubes(tmp_path)
        pose2 = tmp_path / "p2.xyz"
        pose2.write_text("3\np2\nC 6.5 2.5 3.0\nC 7.9 2.5 3.0\nO 8.6 3.6 3.0\n", encoding="utf-8")
        drug_b = tmp_path / "db.xyz"
        drug_b.write_text("3\ndb\nC 5.5 1.0 2.5\nC 6.9 1.0 2.5\nN 7.6 2.2 2.5\n", encoding="utf-8")

        # Repeatable --overlay + comma --overlay-color & --protein + --overlay
        out_ov = tmp_path / "multi_ov.svg"
        _run_cli(
            monkeypatch,
            str(pdb),
            "--protein",
            "--focus",
            "LIG",
            "--ligand-color",
            "teal",
            "--overlay",
            str(pose2),
            "--overlay",
            str(drug_b),
            "--overlay-color",
            "coral,goldenrod",
            "--no-fog",
            "-o",
            str(out_ov),
        )
        t_ov = out_ov.read_text(encoding="utf-8")
        assert "#008080" in t_ov
        assert "#ff7f50" in t_ov
        assert "#daa520" in t_ov

        # --cube + --nci-surf on protein AND --nci-surf before positional cube (non-TTY safe)
        out_nci = tmp_path / "prot_nci.svg"
        _run_cli(monkeypatch, str(pdb), "--cube", str(dc), "--nci-surf", str(gc), "--iso", "0.35", "-o", str(out_nci))
        assert "<path" in out_nci.read_text(encoding="utf-8")
        out_before = tmp_path / "nci_before.svg"
        _run_cli(monkeypatch, "--nci-surf", str(gc), str(dc), "--iso", "0.35", "-o", str(out_before))
        assert "<path" in out_before.read_text(encoding="utf-8")

        # Removed --no-ligands fails cleanly
        with pytest.raises(SystemExit):
            _run_cli(monkeypatch, str(pdb), "--no-ligands")

    def test_atomistic_mmcif_ent_and_void_on_proteins(self, tmp_path: Path) -> None:
        pdb = _write_synthetic_protein_pdb(tmp_path / "mini.pdb")
        mol = xr.load(pdb)

        # Atomistic loading of .cif mmCIF (protein=False) and .ent works cleanly
        cif = _write_synthetic_protein_mmcif(tmp_path / "mini.cif")
        assert len(xr.load(cif, protein=False).graph) > 20
        ent = tmp_path / "mini.ent"
        ent.write_text(pdb.read_text(encoding="utf-8"), encoding="utf-8")
        assert len(xr.load(ent, protein=False).graph) > 20

        # mol_color does not overwrite overlay solid bonds under mtube (bond_color_by_element=True)
        pose = tmp_path / "pose.xyz"
        pose.write_text("2\np\nC 4.5 1.8 1.5\nO 5.9 1.8 1.5\n", encoding="utf-8")
        svg_ov = str(
            xr.render(
                mol,
                config="mtube",
                mol_color="gray",
                overlay=pose,
                overlay_color="coral",
                fog=False,
            )
        )
        assert "#ff7f50" in svg_ov

        # compute_void() works natively on auto-detected proteins & supports protein selectors
        shell_lines: list[str] = []
        n_shell = 36
        golden = math.pi * (3.0 - math.sqrt(5.0))
        for k in range(n_shell):
            y = 1.0 - (2.0 * (k + 0.5)) / n_shell
            r_xy = math.sqrt(max(0.0, 1.0 - y * y))
            th = golden * k
            x, z = 4.6 * r_xy * math.cos(th), 4.6 * r_xy * math.sin(th)
            shell_lines.append(
                f"ATOM  {k + 1:5d}  CA  ALA A{k + 1:4d}    {x:8.3f}{4.6 * y:8.3f}{z:8.3f}  1.00 20.00           C"
            )
        shell_lines.append("END")
        cav_pdb = tmp_path / "cavity_prot.pdb"
        cav_pdb.write_text("\n".join(shell_lines) + "\n", encoding="utf-8")
        cav = xr.compute_void(cav_pdb, grid_n=28)
        assert cav is not None
        assert cav.approx_volume > 0.0
        cav_mol = xr.compute_void(xr.load(cav_pdb), atoms="protein", grid_n=28)
        assert cav_mol is not None

    def test_selectors_covalent_pocket_labels_and_palette_guards(self, tmp_path: Path) -> None:
        import networkx as nx

        from xyzrender.selectors import resolve_atom_indices

        pdb = _write_synthetic_protein_pdb(tmp_path / "sel_pal.pdb")
        mol = xr.load(pdb)

        # Selectors: "PI" / "NO" / "CO" ligand resnames work; "ligand" fails on small molecules
        g_prot = nx.Graph()
        g_prot.add_node(0, symbol="P", atomic_number=15, protein_role="ligand", resname="PI", chain="A")
        g_prot.add_node(1, symbol="N", atomic_number=7, protein_role="ligand", resname="NO", chain="A")
        g_prot.add_node(2, symbol="O", atomic_number=8, protein_role="ligand", resname="NO", chain="A")
        assert resolve_atom_indices("PI", g_prot) == {0}
        assert resolve_atom_indices("NO", g_prot) == {1, 2}
        g_small = nx.Graph()
        g_small.add_node(0, symbol="C", atomic_number=6)
        with pytest.raises(ValueError, match="Unknown"):
            resolve_atom_indices("ligand", g_small)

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
        lbls_cov = {lbl.text for lbl in p_cov.pocket_labels}
        assert {"Cys1", "Asp2"} <= lbls_cov

        # Mixed-case cmap_palette="rdbu" works across modes; CSS color as rainbow palette raises ValueError
        prot = load_protein(pdb)
        assert protein_residue_colors(prot, "ss", palette_name="rdbu")
        assert protein_residue_colors(prot, "chain", palette_name="rdbu")
        with pytest.raises(ValueError, match="Unknown continuous palette"):
            protein_residue_colors(prot, "rainbow", palette_name="steelblue")

        # Overlay protein normalizes whitespace OverlayConfig.color & forwards cmap_palette / surface_bands
        svg_ov_p = str(
            xr.render(
                mol,
                overlay=pdb,
                overlay_config=OverlayConfig(
                    color=" plddt ", config=build_config("default", cmap_palette="viridis", surface_bands=4)
                ),
                fog=False,
                canvas_size=220,
            )
        )
        assert "<svg" in svg_ov_p

    def test_apo_overlay_tube_and_loader_input_guards(self, tmp_path: Path) -> None:
        pdb = _write_synthetic_protein_pdb(tmp_path / "guards.pdb")
        mol = xr.load(pdb)
        pose = tmp_path / "pose.xyz"
        pose.write_text("2\np\nC 4.5 1.8 1.5\nO 5.9 1.8 1.5\n", encoding="utf-8")

        # Apo protein + docked ligand overlay applies tube styling to pocket side chains
        apo_pdb = _write_synthetic_protein_pdb(tmp_path / "apo.pdb", include_ligand=False)
        apo_mol = xr.load(apo_pdb)
        ov_pose_mol = xr.load(pose)
        apo_built = build_protein_molecule(
            apo_mol,
            pocket=4.5,
            extra_pocket_coords=np.array([d["position"] for _, d in ov_pose_mol.graph.nodes(data=True)]),
        )
        from xyzrender.types import SceneState

        apo_cfg = build_config("default")
        apply_protein_workflow(apo_built, apo_cfg, SceneState(), has_overlay=True)
        assert apo_built.protein is not None
        assert len(apo_built.protein.sidechain_nodes) > 0
        assert any(set(apo_built.protein.sidechain_nodes) <= set(r.indices) for r in apo_cfg.style_regions)

        # cube= + 2-tuple nci= raises mutual-exclusivity ValueError
        dc, gc = _write_synthetic_cubes(tmp_path)
        with pytest.raises(ValueError, match="mutually exclusive"):
            xr.render(mol, cube=dc, nci=(dc, gc))

        # load(..., protein=True) rejects non-PDB/mmCIF files & SMILES instead of blank SVG
        with pytest.raises(ValueError, match="PDB or mmCIF"):
            xr.load(pose, protein=True)
        with pytest.raises(ValueError, match="PDB or mmCIF"):
            xr.load("CCO", smiles=True, protein=True)

        # --void hydrophobicity does not suggest --surf-color
        with pytest.raises(ValueError, match="not an atom selector") as exc_v:
            xr.render(mol, void="hydrophobicity")
        assert "--surf-color" not in str(exc_v.value)

        # Multi-metal focus_ligand inclusion is order-independent (no transitive chaining)
        dimetal_a = tmp_path / "dimetal_a.pdb"
        dimetal_a.write_text(
            "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
            "HETATM    2 MG    MG A 101      10.000   0.000   0.000  1.00 20.00          MG\n"
            "HETATM    3 ZN    ZN A 102      13.500   0.000   0.000  1.00 20.00          ZN\n"
            "HETATM    4 FE    FE A 103       6.500   0.000   0.000  1.00 20.00          FE\nEND\n",
            encoding="utf-8",
        )
        g_dm, p_dm = build_protein_graph(load_protein(dimetal_a), focus_ligand="ZN")
        foc_syms = {g_dm.nodes[n]["symbol"] for n in p_dm.focus_ligand_nodes}
        assert foc_syms == {"Zn", "Mg"}

    def test_mmcif_charged_ions_truncated_pdb_and_carboxylate_bonds(self, tmp_path: Path) -> None:
        from xyzrender.protein_io import infer_ligand_bonds

        # mmCIF charged type_symbol (MG2+, FE3+, O2-) & 1-atom non-standard metal (PD) -> IonAtom
        cif = tmp_path / "charged.cif"
        cif.write_text(
            "data_test\n"
            "loop_\n"
            "_atom_site.group_PDB\n"
            "_atom_site.id\n"
            "_atom_site.type_symbol\n"
            "_atom_site.label_atom_id\n"
            "_atom_site.label_comp_id\n"
            "_atom_site.auth_asym_id\n"
            "_atom_site.auth_seq_id\n"
            "_atom_site.Cartn_x\n"
            "_atom_site.Cartn_y\n"
            "_atom_site.Cartn_z\n"
            "_atom_site.B_iso_or_equiv\n"
            "ATOM 1 C CA ALA A 1 0.0 0.0 0.0 20.0\n"
            "ATOM 2 O2- O ALA A 1 1.2 0.0 0.0 20.0\n"
            "HETATM 3 MG2+ MG MG A 101 4.0 0.0 0.0 20.0\n"
            "HETATM 4 PD2+ PD PD A 102 8.0 0.0 0.0 20.0\n",
            encoding="utf-8",
        )
        p_cif = load_protein(cif)
        assert p_cif.chains["A"][0].elements["O"] == "O"
        assert {ion.element for ion in p_cif.ions} == {"Mg", "Pd"}

        # Truncated PDB line (len=64, B-factor in cols 61-64) + SEC/PYL/SEP + partial CONECT + OP1
        edge_pdb = tmp_path / "edge.pdb"
        edge_pdb.write_text(
            "ATOM      1  CA  SEC A   1       0.000   0.000   0.000  1.00 87.5\n"
            "ATOM      2  CA  PYL A   2       3.800   0.000   0.000  1.00 75.00           C\n"
            "ATOM      3  CA  SEP A   3       7.600   0.000   0.000  1.00 20.00           C\n"
            "ATOM      4  CB  SEP A   3       7.600   1.520   0.000  1.00 20.00           C\n"
            "ATOM      5  OG  SEP A   3       7.600   2.950   0.000  1.00 20.00           O\n"
            "ATOM      6  P   SEP A   3       7.600   4.550   0.000  1.00 20.00           P\n"
            "ATOM      7  OP1 SEP A   3       9.050   4.550   0.000  1.00 20.00           O\n"
            "HETATM    8  C1  LIG A 101      20.000   0.000   0.000  1.00 20.00           C\n"
            "HETATM    9  C2  LIG A 101      21.500   0.000   0.000  1.00 20.00           C\n"
            "HETATM   10  C3  LIG A 101      23.000   0.000   0.000  1.00 20.00           C\n"
            "CONECT    8    9\n"
            "END\n",
            encoding="utf-8",
        )
        p_edge = load_protein(edge_pdb)
        assert [r.resname for r in p_edge.chains["A"]] == ["SEC", "PYL", "SEP"]
        assert p_edge.chains["A"][0].bfactor == pytest.approx(87.5)
        assert len(p_edge.ligands) == 1
        assert len(p_edge.ligands[0].bonds) == 2
        g_sep, _ = build_protein_graph(p_edge, sidechains="A:3")
        op1_nid = next(n for n, d in g_sep.nodes(data=True) if d.get("atom_name") == "OP1")
        assert g_sep.degree(op1_nid) >= 1

        # Delocalized carboxylate -COO- receives 1.5 bond order on both C-O bonds
        coo_coords = np.array([[0.0, 0.0, 0.0], [1.50, 0.0, 0.0], [2.15, 1.08, 0.0], [2.15, -1.08, 0.0]])
        coo_bonds = {(min(i, j), max(i, j)): o for i, j, o in infer_ligand_bonds(coo_coords, ["C", "C", "O", "O"])}
        assert coo_bonds[(1, 2)] == pytest.approx(1.5)
        assert coo_bonds[(1, 3)] == pytest.approx(1.5)

    def test_overlay_opacity_cylinder_ramp_and_apo_focus_camera(self, tmp_path: Path) -> None:
        from xyzrender.colors import Color
        from xyzrender.protein import build_protein_overlays
        from xyzrender.types import SceneState

        # build_protein_overlays inherits cfg.protein_opacity + cylinders/coil ramp_cache has no collision
        pdb = _write_synthetic_protein_pdb(tmp_path / "ov_op.pdb")
        p_syn = load_protein(pdb)
        cfg_op = build_config("default", protein_style="cylinders", protein_color="#4682b4", protein_opacity=0.45)
        state_op = SceneState(
            protein_data=p_syn,
            overlay_proteins=[(p_syn, None, OverlayConfig(color="#c85a53", opacity=None))],
        )
        ov_elems = build_protein_overlays(
            cfg_op,
            state_op,
            scale=10.0,
            cx=0.0,
            cy=0.0,
            canvas_w=200,
            canvas_h=200,
            fog_col=Color(255, 255, 255),
            svg_defs=[],
        )
        ov_svg = "\n".join(line for _, lines in ov_elems for line in lines)
        assert 'opacity="0.45"' in ov_svg

        cfg_cyl = build_config("default", protein_style="cylinders", protein_color="#4682b4")
        cyl_elems = build_protein_overlays(
            cfg_cyl,
            SceneState(protein_data=p_syn),
            scale=10.0,
            cx=0.0,
            cy=0.0,
            canvas_w=200,
            canvas_h=200,
            fog_col=Color(255, 255, 255),
            svg_defs=[],
        )
        cap_fills = {
            m
            for _, lines in cyl_elems
            for ln in lines
            if "<ellipse" in ln
            for m in re.findall(r'fill="(#[0-9a-fA-F]{6})"', ln)
        }
        coil_hi_strokes = {
            m
            for _, lines in cyl_elems
            for ln in lines
            if 'class="rh"' in ln
            for m in re.findall(r'stroke="(#[0-9a-fA-F]{6})"', ln)
        }
        assert cap_fills
        assert coil_hi_strokes
        assert cap_fills.isdisjoint(coil_hi_strokes)

        # Apo focus camera falls back to active_focus_nodes() (sidechains) when no ligand is present
        apo_pdb = _write_synthetic_protein_pdb(tmp_path / "apo_foc.pdb", include_ligand=False)
        apo_mol = build_protein_molecule(xr.load(apo_pdb), sidechains="A:1-3", focus="ligand")
        assert apo_mol.protein is not None
        assert not apo_mol.protein.focus_ligand_nodes
        assert apo_mol.protein.active_focus_nodes()
        pose_apo = apo_mol.protein.pca_pose(apo_mol.graph, None, use_focus=True)
        assert pose_apo is not None
        sc_pts = np.array([apo_mol.graph.nodes[n]["position"] for n in apo_mol.protein.active_focus_nodes()])
        assert np.allclose(pose_apo.source_center, sc_pts.mean(axis=0), atol=1e-6)

    def test_residue_ribbon_highlight(self, tmp_path: Path) -> None:
        """Residue-level --hl highlights ribbon segments, cylinders, and matching sidechains cleanly."""
        pdb = _write_synthetic_protein_pdb(tmp_path / "hl_prot.pdb")
        apo_pdb = _write_synthetic_protein_pdb(tmp_path / "hl_apo.pdb", include_ligand=False)
        mol = xr.load(pdb)
        apo_mol = xr.load(apo_pdb)

        # 1. Monomer flat ribbon: crimson (#dc143c) highlight on A:2-4 + teal (#008080) on A:10-12
        svg_hl = str(
            xr.render(
                apo_mol,
                protein_color="lightgray",
                surface_style="flat",
                fog=False,
                highlight=[("A:2-4", "crimson"), ("A:10-12", "teal")],
                canvas_size=240,
            )
        )
        assert "#dc143c" in svg_hl
        assert "#008080" in svg_hl

        # 2. Bare numeric range works on apo proteins (len(graph) == 0)
        svg_bare = str(
            xr.render(
                apo_mol,
                protein_color="lightgray",
                surface_style="flat",
                fog=False,
                highlight=[("1-4", "crimson")],
                canvas_size=240,
            )
        )
        assert "#dc143c" in svg_bare

        # 3. Cylinders style picks majority highlight color on highlighted helix
        svg_cyl = str(
            xr.render(
                apo_mol,
                protein_style="cylinders",
                protein_color="lightgray",
                surface_style="flat",
                fog=False,
                highlight=[("A:1-7", "crimson")],
                canvas_size=240,
            )
        )
        assert "#dc143c" in svg_cyl

        # 4. Rainbow boundary crispness + sidechain simultaneous highlight (ASP2 sidechain + ribbon)
        svg_sc = str(
            xr.render(
                mol,
                pocket=4.5,
                protein_color="rainbow",
                surface_style="flat",
                fog=False,
                highlight=[("ASP2", "crimson")],
                canvas_size=240,
            )
        )
        assert "#dc143c" in svg_sc

        # 5. Primary-only highlight isolation on protein overlay (overlay keeps its own slate color)
        svg_ov = str(
            xr.render(
                apo_mol,
                protein_color="lightgray",
                surface_style="flat",
                fog=False,
                overlay=apo_pdb,
                overlay_color="steelblue",
                highlight=[("A:1-7", "crimson")],
                canvas_size=240,
            )
        )
        assert "#dc143c" in svg_ov
        assert "#4682b4" in svg_ov

        # 6. Overlap and unmatched residue selectors raise clear ValueErrors
        with pytest.raises(ValueError, match="multiple highlight groups"):
            xr.render(apo_mol, highlight=[("A:2-5", "crimson"), ("A:4-7", "teal")])
        with pytest.raises(ValueError, match="matched no residues"):
            xr.render(apo_mol, highlight=[("A:999", "crimson")])

    def test_chain_categorical_surface_and_flat_creases(self, tmp_path: Path) -> None:
        """--surf-color chain renders crisp per-chain categorical bands + flat Goodsell depth creases."""
        from xyzrender.parsers import parse_sdf_all

        # Build a clean 2-chain dimer PDB (chains A and B separated by 10 A)
        lines_a = [
            ln
            for ln in _write_synthetic_protein_pdb(tmp_path / "mono_a.pdb", include_ligand=True)
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.startswith(("ATOM", "HETATM"))
        ]
        dimer_lines = list(lines_a)
        for ln in lines_a:
            if ln.startswith("ATOM"):
                x = float(ln[30:38]) + 10.0
                dimer_lines.append(ln[:21] + "B" + ln[22:30] + f"{x:8.3f}" + ln[38:])
        dimer_lines.append("END")
        dimer_pdb = tmp_path / "dimer.pdb"
        dimer_pdb.write_text("\n".join(dimer_lines) + "\n", encoding="utf-8")

        from xyzrender.types import SceneState

        mol = xr.load(dimer_pdb)
        cfg = build_config("default", protein_color="crimson,teal")
        sa = protein_surf_arrays(cfg, SceneState(protein_data=mol.protein), mode="chain")
        assert isinstance(sa, SurfaceAtoms)
        assert sa.atom_groups is not None
        assert sa.group_colors == ("#dc143c", "#008080")
        assert set(sa.atom_groups.tolist()) == {0, 1}

        # Pure flat keeps categorical chain fills without depth creases; creased adds built-in ink outline + seams
        svg_chain_flat = str(
            xr.render(
                mol,
                surf=True,
                surf_color="chain",
                protein_color="crimson,teal",
                surface_style="flat",
                protein_opacity=0.0,
                fog=False,
                canvas_size=260,
            )
        )
        assert "#dc143c" in svg_chain_flat
        assert "#008080" in svg_chain_flat
        assert "<style>" not in svg_chain_flat  # protein_opacity=0 skips ribbon emission completely

        svg_chain_creased = str(
            xr.render(
                mol,
                surf=True,
                surf_color="chain",
                protein_color="crimson,teal",
                surface_style="creased",
                protein_opacity=0.0,
                fog=False,
                canvas_size=260,
            )
        )
        assert "#dc143c" in svg_chain_creased
        assert "#008080" in svg_chain_creased
        assert 'stroke="#000000"' in svg_chain_creased  # built-in ink outline & subunit seam

        # Banded style + --surf all (includes ligands in fallback base color without error)
        svg_chain_all = str(
            xr.render(
                mol,
                surf="all",
                surf_color="chain",
                protein_color="crimson,teal",
                surface_style="banded",
                fog=False,
                canvas_size=240,
            )
        )
        assert "<svg" in svg_chain_all

        # Validation: non-protein or ligand-only --surf rejects surf_color="chain"
        small_xyz = tmp_path / "h2o.xyz"
        small_xyz.write_text("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n", encoding="utf-8")
        with pytest.raises(ValueError, match="requires a protein"):
            xr.render(small_xyz, surf=True, surf_color="chain")
        with pytest.raises(ValueError, match="protein polymer surfaces"):
            xr.render(mol, surf="ligand", surf_color="chain")

        # Public parse_sdf_all & promoted Molecule.protein_nci_types contract
        sdf = tmp_path / "two.sdf"
        rec = "\n\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0\nM  END\n$$$$\n"
        sdf.write_text(rec * 2, encoding="utf-8")
        assert len(parse_sdf_all(sdf)) == 2
        mol_nci = xr.load(dimer_pdb, nci_detect="hb")
        assert mol_nci.protein_nci_types is not None
        assert "hbond" in mol_nci.protein_nci_types

    def test_modres_plddt_guards_bfactor_and_svg_style(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        """MODRES polymer parsing, pLDDT scale/missing guards, bfactor ramp, and ribbon <style> compactness."""
        # 1. PDB MODRES keeps arbitrary custom modified amino acid inside polymer chain (not as a ligand)
        mod_pdb = tmp_path / "modres.pdb"
        mod_pdb.write_text(
            "MODRES 1ABC XCS A    2  CYS  CUSTOM MODIFIED CYS\n"
            "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
            "HETATM    2  CA  XCS A   2       3.800   0.000   0.000  1.00 25.00           C\n"
            "HETATM    3  CB  XCS A   2       3.800   1.500   0.000  1.00 25.00           C\n"
            "ATOM      4  CA  GLY A   3       7.600   0.000   0.000  1.00 30.00           C\n"
            "END\n",
            encoding="utf-8",
        )
        p_mod = load_protein(mod_pdb)
        assert [r.resname for r in p_mod.chains["A"]] == ["ALA", "XCS", "GLY"]
        assert p_mod.ligands == []

        # 2. pLDDT validation: all-zero & >100 raise ValueError; 0-1 fractional auto-scales; <50 logs warning
        apo_pdb = _write_synthetic_protein_pdb(tmp_path / "bf_test.pdb", include_ligand=False)
        p_base = load_protein(apo_pdb)
        cols_100 = protein_residue_colors(p_base, "plddt")

        p_frac = load_protein(apo_pdb)
        for r in p_frac.chains["A"]:
            r.bfactor /= 100.0
        assert protein_residue_colors(p_frac, "plddt") == cols_100

        p_zero = load_protein(apo_pdb)
        for r in p_zero.chains["A"]:
            r.bfactor = 0.0
        with pytest.raises(ValueError, match="no positive values"):
            protein_residue_colors(p_zero, "plddt")
        with pytest.raises(ValueError, match="positive per-residue B-factor"):
            protein_residue_colors(p_zero, "bfactor")

        p_hi = load_protein(apo_pdb)
        p_hi.chains["A"][0].bfactor = 125.0
        with pytest.raises(ValueError, match="bfactor"):
            protein_residue_colors(p_hi, "plddt")

        p_cryst = load_protein(apo_pdb)
        for i, r in enumerate(p_cryst.chains["A"]):
            r.bfactor = 12.0 + i * 2.0
        with caplog.at_level("WARNING", logger="xyzrender.protein"):
            protein_residue_colors(p_cryst, "plddt")
        assert any("crystallographic B-factors" in rec.message for rec in caplog.records)

        # 3. Continuous bfactor colouring + SVG <style> classes + creased ribbon shading
        bf_cols = protein_residue_colors(p_cryst, "bfactor", palette_name="batlow")
        assert len(set(bf_cols.values())) > 3
        svg_def = str(xr.render(xr.load(apo_pdb), protein_color="bfactor", canvas_size=220))
        assert "<style>" in svg_def
        assert 'class="rf"' in svg_def
        svg_cr = str(xr.render(xr.load(apo_pdb), surface_style="creased", fog=False, canvas_size=220))
        assert "<svg" in svg_cr

    def test_overlay_alignment_renumbered_and_swapped_chains(self) -> None:
        """align_protein_overlay verifies sequence correspondence so +5/+500 shifts and chain swaps give 0 RMSD."""
        from dataclasses import replace

        kras = load_protein("examples/structures/7rpz.pdb")
        base_ca = kras.all_ca_positions()

        # 1. Copy KRAS with +0, +5, and +500 residue renumbering + arbitrary rigid motion
        ang = 0.7
        rot = np.array(
            [
                [np.cos(ang), -np.sin(ang), 0.0],
                [np.sin(ang), np.cos(ang), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        shift_vec = np.array([12.0, -7.5, 4.2], dtype=float)
        for offset in (0, 5, 500):
            shifted_res = [
                replace(
                    r,
                    resseq=r.resseq + offset,
                    atoms={k: v @ rot.T + shift_vec for k, v in r.atoms.items()},
                )
                for r in kras.chains["A"]
            ]
            ov = ProteinData(name=f"kras_plus_{offset}", chains={"A": shifted_res})
            pose = align_protein_overlay(kras, None, ov)
            aligned_ca = pose.points(ov.all_ca_positions())
            rmsd = float(np.sqrt(np.mean(np.sum((aligned_ca - base_ca) ** 2, axis=1))))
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
        pri = ProteinData(name="hetero_pri", chains={"A": ch_a, "B": ch_b})
        # Swap chain labels A <-> B and apply rigid motion
        sw_a = [replace(r, chain="B", atoms={"CA": r.atoms["CA"] @ rot.T + shift_vec}) for r in ch_a]
        sw_b = [replace(r, chain="A", atoms={"CA": r.atoms["CA"] @ rot.T + shift_vec}) for r in ch_b]
        ov_sw = ProteinData(name="hetero_sw", chains={"A": sw_b, "B": sw_a})
        pose_sw = align_protein_overlay(pri, None, ov_sw)
        # Match chain B (originally A) onto pri.chains["A"] and chain A (originally B) onto pri.chains["B"]
        ca_pri_ord = np.vstack([np.array([r.ca for r in ch_a]), np.array([r.ca for r in ch_b])])
        ca_ov_ord = np.vstack([np.array([r.ca for r in sw_a]), np.array([r.ca for r in sw_b])])
        rmsd_sw = float(np.sqrt(np.mean(np.sum((pose_sw.points(ca_ov_ord) - ca_pri_ord) ** 2, axis=1))))
        assert rmsd_sw < 1e-6

    def test_mixed_protein_dna_warns_and_atomistic_fallback_keeps_all(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Non-protein ATOM chains (e.g. DNA) log an explicit warning in ribbon mode and render under protein=False."""
        raw_lines = (
            _write_synthetic_protein_pdb(tmp_path / "base.pdb", include_ligand=False)
            .read_text(encoding="utf-8")
            .splitlines()
        )
        end_m1 = raw_lines.index("ENDMDL") if "ENDMDL" in raw_lines else len(raw_lines)
        base_lines = [ln for ln in raw_lines[:end_m1] if ln.startswith(("ATOM", "HETATM"))]
        dna_res = ["DA", "DC", "DG", "DT", "DA", "DG"]
        serial = 500
        for idx, rname in enumerate(dna_res, 1):
            x = 20.0 + idx * 3.4
            base_lines.append(
                f"ATOM  {serial:5d}  P   {rname:>3s} D{idx:4d}    {x:8.3f}{5.0:8.3f}{0.0:8.3f}  1.00 20.00           P"
            )
            serial += 1
            base_lines.append(
                f"ATOM  {serial:5d}  C1' {rname:>3s} D{idx:4d}    {x:8.3f}{6.5:8.3f}{0.0:8.3f}  1.00 20.00           C"
            )
            serial += 1
        base_lines.append("END")
        mixed_pdb = tmp_path / "protein_dna.pdb"
        mixed_pdb.write_text("\n".join(base_lines) + "\n", encoding="utf-8")

        with caplog.at_level("WARNING", logger="xyzrender.protein_io"):
            pdata = load_protein(mixed_pdb)
        assert "A" in pdata.chains
        assert "D" not in pdata.chains
        assert any("Skipped 6 non-protein ATOM residue(s) in chain(s) D" in rec.message for rec in caplog.records)
        assert any("--no-protein" in rec.message for rec in caplog.records)

        # Atomistic fallback retains both polypeptide and DNA atoms
        mol_atom = xr.load(mixed_pdb, protein=False)
        assert mol_atom.protein is None
        elems = {d["symbol"] for _, d in mol_atom.graph.nodes(data=True)}
        assert "P" in elems
        assert "<svg" in str(xr.render(mol_atom, canvas_size=220))

    def test_protein_nci_classification_and_unsupported_type_rejection(self) -> None:
        """Protein pocket NCI filtering rejects unsupported types and preserves exact nci_type labels."""
        from xyzrender.nci_filter import resolve_nci_types

        pdb_7rpz = Path(__file__).resolve().parent.parent / "examples" / "structures" / "7rpz.pdb"
        mol = xr.load(pdb_7rpz)
        assert mol.protein is not None

        for bad in ("pi", "hb_pi", "hbond_bifurcated", "hbond,pi"):
            with pytest.raises(ValueError, match="Protein pocket NCI detection does not support"):
                xr.render(mol, focus="6IC", pocket=4.0, detect_nci=bad)
            with pytest.raises(ValueError, match="Protein pocket NCI detection does not support"):
                xr.load(pdb_7rpz, nci_detect=bad)

        g_hb, _ = build_protein_graph(
            mol.protein, focus_ligand="6IC", pocket=4.0, detect_ncis=True, nci_types=resolve_nci_types("hbond")
        )
        hb_types = [d.get("nci_type") for _, _, d in g_hb.edges(data=True) if d.get("NCI")]
        assert len(hb_types) > 0
        assert set(hb_types) == {"hbond"}

        g_salt, _ = build_protein_graph(
            mol.protein, focus_ligand="6IC", pocket=4.0, detect_ncis=True, nci_types=resolve_nci_types("salt_bridge")
        )
        salt_types = [d.get("nci_type") for _, _, d in g_salt.edges(data=True) if d.get("NCI")]
        assert len(salt_types) > 0
        assert set(salt_types) == {"salt_bridge"}
        assert len(salt_types) < len(hb_types)

        g_all, _ = build_protein_graph(mol.protein, focus_ligand="6IC", pocket=4.0, detect_ncis=True, nci_types=None)
        all_types = {d.get("nci_type") for _, _, d in g_all.edges(data=True) if d.get("NCI")}
        assert {"hbond", "salt_bridge"} <= all_types

    def test_measure_and_to_xyz_protein_owned_in_memory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """measure() and to_xyz() use owned in-memory protein atoms, independent of later source file changes."""
        import shutil

        pdb_7rpz = Path(__file__).resolve().parent.parent / "examples" / "structures" / "7rpz.pdb"
        copy_pdb = tmp_path / "copied_7rpz.pdb"
        shutil.copy2(pdb_7rpz, copy_pdb)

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

        out_svg = tmp_path / "measured.svg"
        _run_cli(monkeypatch, str(pdb_7rpz), "--measure", "d", "-o", str(out_svg))
        captured = capsys.readouterr().out
        assert "Bond lengths" in captured or "Å" in captured

    def test_dssp_lite_ca_only_fast_path_and_spatial_hash_parity(self) -> None:
        """assign_dssp_lite exits immediately on Ca-only chains and matches across replicated all-atom copies."""
        import copy

        from xyzrender.protein_io import assign_dssp_lite

        ca_only = [
            Residue(
                chain="A",
                resseq=i + 1,
                resname="ALA",
                atoms={"CA": np.array([i * 3.8, 0.0, 0.0])},
                elements={"CA": "C"},
                ss="H",
            )
            for i in range(1500)
        ]
        assign_dssp_lite(ca_only)
        assert all(r.ss == "C" for r in ca_only)

        pdb_7rpz = Path(__file__).resolve().parent.parent / "examples" / "structures" / "7rpz.pdb"
        base = [r for ch in load_protein(pdb_7rpz).chains.values() for r in ch]
        replicated: list[Residue] = []
        for k in range(6):
            shift = np.array([k * 60.0, 0.0, 0.0])
            for r in base:
                rc = copy.copy(r)
                rc.chain = chr(65 + k)
                rc.atoms = {nm: c + shift for nm, c in r.atoms.items()}
                rc.ss = "C"
                replicated.append(rc)
        assign_dssp_lite(replicated)
        n0 = len(base)
        ref_ss = [r.ss for r in replicated[:n0]]
        assert ref_ss.count("H") > 40
        assert ref_ss.count("E") > 20
        for k in range(1, 6):
            assert [r.ss for r in replicated[k * n0 : (k + 1) * n0]] == ref_ss

    def test_protein_gif_spool_strips_immutable_protein_data(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Protein GIF spool pickles omit immutable ProteinData payloads and share them via pool state."""
        import xyzrender.gif as gif_mod

        pdb_7rpz = Path(__file__).resolve().parent.parent / "examples" / "structures" / "7rpz.pdb"
        pdb_af = Path(__file__).resolve().parent.parent / "examples" / "structures" / "af_kras.pdb"
        spool_sizes: list[int] = []
        orig_prepare = gif_mod._prepare_frame

        def _record_prepare(idx, *args, **kwargs):
            out = orig_prepare(idx, *args, **kwargs)
            spool_sizes.append((Path(kwargs["spool_dir"]) / f"{idx}.pickle").stat().st_size)
            return out

        monkeypatch.setattr(gif_mod, "_prepare_frame", _record_prepare)
        monkeypatch.setattr(
            gif_mod, "_collect_jobs", lambda _pool, fn, items, _total: [v for _, v in sorted(fn(x) for x in items)]
        )
        out_gif = tmp_path / "kras_overlay.gif"
        res = xr.render_gif(
            pdb_7rpz,
            overlay=pdb_af,
            gif_rot="y",
            rot_frames=3,
            orient=False,
            canvas_size=220,
            output=out_gif,
        )
        assert res.path.is_file()
        assert res.path.read_bytes()[:6] == b"GIF89a"
        assert len(spool_sizes) == 3
        assert max(spool_sizes) < 60_000
        assert gif_mod._POOL_SHARED_PROTEINS.get() is None

    def test_concurrent_inline_protein_gifs_stay_isolated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Concurrent inline protein GIF renders do not corrupt each other via shared worker context."""
        import sys
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from PIL import Image

        import xyzrender.gif as gif_mod

        pdb_a = _write_synthetic_protein_pdb(tmp_path / "prot_a.pdb", include_ligand=True)
        pdb_b = _write_synthetic_protein_pdb(tmp_path / "prot_b.pdb", include_ligand=False)
        mol_a = xr.load(pdb_a)
        mol_b = xr.load(pdb_b)

        # Force inline execution path (pool is None) to exercise concurrent in-process threads.
        monkeypatch.setattr("multiprocessing.get_start_method", lambda: "spawn")
        monkeypatch.setitem(sys.modules, "__main__", type("_M", (), {"__file__": "/nonexistent"})())

        def _render_pair(tag: str, barrier: threading.Barrier | None) -> tuple[bytes, bytes]:
            orig_paint = gif_mod._paint_frame
            if barrier is not None:

                def _synced_paint(idx, **kwargs):
                    if idx == 0:
                        barrier.wait(timeout=10.0)
                    return orig_paint(idx, **kwargs)

                monkeypatch.setattr(gif_mod, "_paint_frame", _synced_paint)
            out_a = tmp_path / f"{tag}_a.gif"
            out_b = tmp_path / f"{tag}_b.gif"

            def _run_a() -> bytes:
                xr.render_gif(
                    mol_a,
                    protein_color="crimson",
                    gif_rot="y",
                    rot_frames=2,
                    orient=False,
                    canvas_size=140,
                    output=out_a,
                )
                return out_a.read_bytes()

            def _run_b() -> bytes:
                xr.render_gif(
                    mol_b,
                    protein_color="teal",
                    gif_rot="y",
                    rot_frames=2,
                    orient=False,
                    canvas_size=140,
                    output=out_b,
                )
                return out_b.read_bytes()

            if barrier is None:
                return _run_a(), _run_b()
            with ThreadPoolExecutor(max_workers=2) as ex:
                fa = ex.submit(_run_a)
                fb = ex.submit(_run_b)
                return fa.result(), fb.result()

        ser_a, ser_b = _render_pair("serial", None)
        conc_a, conc_b = _render_pair("concurrent", threading.Barrier(2))
        assert gif_mod._POOL_SHARED_PROTEINS.get() is None

        def _frames(data: bytes) -> list[np.ndarray]:
            from io import BytesIO

            with Image.open(BytesIO(data)) as im:
                out = []
                for fi in range(getattr(im, "n_frames", 1)):
                    im.seek(fi)
                    out.append(np.asarray(im.convert("RGBA")))
                return out

        for f_s, f_c in zip(_frames(ser_a), _frames(conc_a), strict=True):
            assert np.array_equal(f_s, f_c)
        for f_s, f_c in zip(_frames(ser_b), _frames(conc_b), strict=True):
            assert np.array_equal(f_s, f_c)

    def test_pocket_labels_false_overrides_preset(self, tmp_path: Path) -> None:
        """Explicit pocket_labels=False overrides a preset that enables protein_pocket_labels."""
        pdb = _write_synthetic_protein_pdb(tmp_path / "pl_override.pdb", include_ligand=True)
        mol = xr.load(pdb)
        preset = {"protein_pocket_labels": True}
        svg_on = str(xr.render(mol, config=preset, focus="LIG", pocket=4.5, canvas_size=240))
        svg_off = str(xr.render(mol, config=preset, focus="LIG", pocket=4.5, pocket_labels=False, canvas_size=240))
        assert "<text " in svg_on
        assert "<text " not in svg_off

    def test_rebuild_propagates_to_protein_measure_and_cli(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """load(..., rebuild=True) and CLI --measure --rebuild propagate to protein measurements."""
        pdb = _write_synthetic_protein_pdb(tmp_path / "partial_conect.pdb", include_ligand=False)
        text = pdb.read_text(encoding="utf-8").replace("END\n", "CONECT    1    2\nEND\n")
        pdb.write_text(text, encoding="utf-8")

        d_default = xr.measure(xr.load(pdb), "d")["distances"]
        d_rebuilt = xr.measure(xr.load(pdb, rebuild=True), "d")["distances"]
        d_atomistic = xr.measure(xr.load(pdb, protein=False, rebuild=True), "d")["distances"]
        assert len(d_default) == 1
        assert len(d_rebuilt) == len(d_atomistic) > 10

        out_svg = tmp_path / "out.svg"
        monkeypatch.setattr(
            "sys.argv",
            ["xyzrender", str(pdb), "--measure", "d", "--rebuild", "--no-orient", "-o", str(out_svg)],
        )
        caplog.clear()
        with caplog.at_level("WARNING"):
            cli_main()
        captured = capsys.readouterr().out
        assert "use --rebuild" not in caplog.text
        assert len([ln for ln in captured.splitlines() if "Å" in ln or "A" in ln]) >= len(d_rebuilt)

    def test_altloc_b_before_a_matches_atomistic_parser(self, tmp_path: Path) -> None:
        """Both PDB parsers prefer blank/'A'/'1' over 'B' regardless of file order and keep B-only atoms."""
        base = _write_synthetic_protein_pdb(tmp_path / "base.pdb", include_ligand=False)
        lines = base.read_text(encoding="utf-8").splitlines()
        out_lines: list[str] = []
        ca_replaced = False
        for ln in lines:
            if not ca_replaced and ln.startswith("ATOM") and ln[12:16].strip() == "CA":
                # Put conformer B (+0.15 A in x) BEFORE conformer A so first-seen would differ from 'A',
                # AND add a B-only CB atom in the SAME residue (matches parse_pdb per-site selection).
                x_a = float(ln[30:38])
                ln_b = ln[:16] + "B" + ln[17:30] + f"{x_a + 0.15:8.3f}" + ln[38:]
                ln_a = ln[:16] + "A" + ln[17:]
                cb_same_res = f"ATOM  9998  CB B{ln[17:26]}    {x_a + 1.52:8.3f}{ln[38:54]}  1.00 20.00           C  "
                out_lines.extend([ln_b, ln_a, cb_same_res])
                ca_replaced = True
                continue
            out_lines.append(ln)
            if ln.startswith("ATOM") and ln[12:16].strip() == "CA" and int(ln[22:26]) == 2:
                # Add a B-only CB atom on residue 2.
                x_cb = float(ln[30:38]) + 1.52
                cb_b = f"ATOM  9999  CB B{ln[17:26]}    {x_cb:8.3f}{ln[38:54]}  1.00 20.00           C  "
                out_lines.append(cb_b)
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
            "data_alt\nloop_\n"
            "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n"
            "_atom_site.label_comp_id\n_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n"
            "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.type_symbol\n"
            "ATOM CA B ALA A 1 9.0 0.0 0.0 C\n"
            "ATOM CA A ALA A 1 1.0 0.0 0.0 C\n",
            encoding="utf-8",
        )
        pdata_cif = load_protein(cif)
        assert pdata_cif.chains["A"][0].ca is not None
        assert float(pdata_cif.chains["A"][0].ca[0]) == pytest.approx(1.0)

    def test_protein_measure_caches_graph_across_repeated_calls(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Protein connectivity cache survives repeated measure(), orient(), and mol.copy()."""
        import xyzrender.readers as readers_mod

        pdb = _write_synthetic_protein_pdb(tmp_path / "cache.pdb", include_ligand=False)
        calls = 0
        orig_build = readers_mod.build_source

        def _counting_build(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            return orig_build(*args, **kwargs)

        monkeypatch.setattr(readers_mod, "build_source", _counting_build)

        mol = xr.load(pdb)
        assert calls == 0
        m1 = xr.measure(mol, "d")
        m2 = xr.measure(mol, "d")
        m3 = xr.measure(mol, "d")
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

    def test_rebuild_propagates_to_ligand_rendering(self, tmp_path: Path) -> None:
        """load(..., rebuild=True) ignores incomplete CONECT in ligand rendering as well as measure()."""
        base = _write_synthetic_protein_pdb(tmp_path / "base_lig.pdb", include_ligand=False)
        raw_lines = base.read_text(encoding="utf-8").splitlines()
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
        lines = [*raw_lines[:endmdl_idx], *lig_lines, *raw_lines[endmdl_idx:]]
        pdb = tmp_path / "incomplete_lig_conect.pdb"
        pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")

        mol_def = xr.load(pdb)
        mol_reb = xr.load(pdb, rebuild=True)
        assert mol_def.protein is not None
        assert mol_reb.protein is not None
        assert len(mol_def.protein.ligands[0].bonds) == 2
        assert len(xr.measure(mol_def, "d")["distances"]) == 2
        assert len(mol_reb.protein.ligands[0].bonds) == 3
        assert len(xr.measure(mol_reb, "d")["distances"]) > 3

        svg_def = str(xr.render(mol_def, protein_opacity=0.0, fog=False, orient=False, canvas_size=200))
        svg_reb = str(xr.render(mol_reb, protein_opacity=0.0, fog=False, orient=False, canvas_size=200))
        assert svg_def.count("<line ") == 2
        assert svg_reb.count("<line ") == 3

    def test_protein_source_atom_identity_only_idx_and_cli_measure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Protein display nodes keep 1-based source identity across only=, idx=True, and CLI --only --measure."""
        pdb_7rpz = Path(__file__).resolve().parents[1] / "examples" / "structures" / "7rpz.pdb"
        mol = xr.load(pdb_7rpz)
        assert mol.protein is not None
        assert mol.protein.source_symbols[0] == "N"
        assert mol.protein.source_symbols[1342] == "P"  # 1-based atom 1343 (GDP phosphorus)

        # only="1343" selects source atom 1343 (P) and labels it P1343, never P1.
        svg_p = str(xr.render(mol, only="1343", idx=True, orient=False, canvas_size=220))
        assert ">P1343<" in svg_p
        assert ">P1<" not in svg_p

        # only="1" targets polymer atom 1 (N on ribbon), NOT ligand atom 1343 (P) or Mg (1371).
        svg_n = str(xr.render(mol, only="1", idx=True, orient=False, canvas_size=220))
        assert ">P" not in svg_n
        assert ">Mg" not in svg_n

        svg_nolig = str(xr.render(mol, only="1", show_ligands=False, idx=True, orient=False, canvas_size=220))
        assert ">Mg" not in svg_nolig

        with pytest.raises(ValueError, match="outside the molecule"):
            xr.render(mol, only="99999", orient=False)

        # CLI --only 1 --measure d filters measurements consistently (0 bonds instead of 87).
        out_svg = tmp_path / "only1.svg"
        monkeypatch.setattr(
            "sys.argv",
            ["xyzrender", str(pdb_7rpz), "--only", "1", "--measure", "d", "--no-orient", "-o", str(out_svg)],
        )
        cli_main()
        out_only1 = capsys.readouterr().out
        assert "Bond Distances:" not in out_only1

        # CLI --only 1343-1370 --measure d measures only the GDP subset with canonical source labels.
        monkeypatch.setattr(
            "sys.argv",
            ["xyzrender", str(pdb_7rpz), "--only", "1343-1370", "--measure", "d", "--no-orient", "-o", str(out_svg)],
        )
        cli_main()
        out_gdp = capsys.readouterr().out
        assert "Bond Distances:" in out_gdp
        assert "P1343" in out_gdp

    def test_ordinary_molecule_only_filter_skips_full_graph_deepcopy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Atomistic render(mol, only=...) selects before copying instead of deepcopying the full graph."""
        import copy as copy_mod

        import networkx as nx

        g = nx.Graph()
        for i in range(120):
            g.add_node(i, symbol="C", position=(float(i) * 1.5, 0.0, 0.0))
            if i > 0:
                g.add_edge(i - 1, i, bond_order=1.0)
        mol = xr.Molecule(graph=g)

        copied_sizes: list[int] = []
        orig_deepcopy = copy_mod.deepcopy

        def _spy_deepcopy(obj: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(obj, nx.Graph):
                copied_sizes.append(obj.number_of_nodes())
            return orig_deepcopy(obj, *args, **kwargs)

        monkeypatch.setattr(copy_mod, "deepcopy", _spy_deepcopy)
        svg = str(xr.render(mol, only="1-5", orient=False, canvas_size=160))
        assert "<svg" in svg
        assert max(copied_sizes, default=0) <= 5

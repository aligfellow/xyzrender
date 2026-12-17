"""Tests for xyzrender.formats and io loader functions.

All fixtures use checked-in example files — no rdkit or ase generation needed.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import re
import shutil
import sys
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import xyzrender as xr
from tests.conftest import STRUCTURES
from xyzrender.inputs import parse_abinit_input, parse_poscar, parse_qe_input, parse_qm_input, parse_siesta_fdf
from xyzrender.parsers import (
    _abc_angles_to_cell,
    parse,
    parse_cif,
    parse_cjson,
    parse_cjson_dict,
    parse_mol,
    parse_mol2,
    parse_pdb,
    parse_sdf,
    parse_shelxl,
    parse_smiles,
)
from xyzrender.readers import _parse_extxyz_charge_mult, load_molecule, load_trajectory_frames
from xyzrender.types import CellData

# ---------------------------------------------------------------------------
# Paths to checked-in test files
# ---------------------------------------------------------------------------

_INPUTS = Path(__file__).parent.parent / "examples" / "inputs"

_CAFFEINE_SDF = STRUCTURES / "caffeine_sdf.sdf"
_MULTI_SDF = STRUCTURES / "multi_mol.sdf"
_WATER_MOL2 = STRUCTURES / "water_mol2.mol2"
_WATER_PDB = STRUCTURES / "water.pdb"
_WATER_PDB_CRYST = STRUCTURES / "water_cryst.pdb"
_CIF_FILE = STRUCTURES / "caffeine_cif.cif"
_SHELXL_FILE = STRUCTURES / "roy.res"
_CORONENE_CJSON = STRUCTURES / "coronene_colors.cjson"
_SILICON_CJSON = STRUCTURES / "silicon.cjson"

_CAFFEINE_ATOMS = 24  # C8N4O2 + 10H
_CORONENE_ATOMS = 36  # C24H12


# ---------------------------------------------------------------------------
# parse_mol (SDF V2000 is the same block format as .mol)
# ---------------------------------------------------------------------------


class TestParseMol:
    def test_parse_mol_caffeine(self):
        d = parse_mol(_CAFFEINE_SDF)
        assert len(d.atoms) == _CAFFEINE_ATOMS
        assert {sym for sym, _ in d.atoms} == {"C", "N", "O", "H"}
        assert d.bonds is not None
        assert len(d.bonds) > 0
        assert d.pbc_cell is None

    def test_v2000_fixed_width_bonds_over_99_atoms(self, tmp_path):
        lines = ["chain101", "  test", "", "101100  0  0  0  0  0  0  0  0999 V2000"]
        for i in range(101):
            lines.append(f"{i * 1.5:10.4f}{0.0:10.4f}{0.0:10.4f} C   0  0  0  0  0  0  0  0  0  0  0  0")
        for i in range(1, 101):
            btype = 2 if i == 100 else 1
            lines.append(f"{i:3d}{i + 1:3d}{btype:3d}  0  0  0  0")
        lines.append("M  END")

        mol_path = tmp_path / "chain101.mol"
        mol_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        d = parse_mol(mol_path)
        assert len(d.atoms) == 101
        assert d.bonds is not None
        assert len(d.bonds) == 100
        assert d.bonds[-2:] == [(98, 99, 1.0), (99, 100, 2.0)]

        mol = xr.load(mol_path)
        assert mol.graph.number_of_nodes() == 101
        assert mol.graph.number_of_edges() == 100
        assert mol.graph.edges[99, 100]["bond_order"] == 2.0


# ---------------------------------------------------------------------------
# parse_sdf
# ---------------------------------------------------------------------------


class TestParseSdf:
    def test_parse_sdf_single_and_multiframe(self):
        d = parse_sdf(_CAFFEINE_SDF, frame=0)
        assert len(d.atoms) == _CAFFEINE_ATOMS
        assert d.bonds is not None
        assert len(d.bonds) > 0

        d0 = parse_sdf(_MULTI_SDF, frame=0)
        d1 = parse_sdf(_MULTI_SDF, frame=1)
        assert len(d0.atoms) == _CAFFEINE_ATOMS
        assert len(d1.atoms) == 3  # water

    def test_frame_out_of_range(self):
        with pytest.raises(IndexError):
            parse_sdf(_CAFFEINE_SDF, frame=99)


# ---------------------------------------------------------------------------
# parse_mol2
# ---------------------------------------------------------------------------


class TestParseMol2:
    def test_parse_mol2_water(self):
        d = parse_mol2(_WATER_MOL2)
        assert len(d.atoms) == 3
        assert {sym for sym, _ in d.atoms} == {"O", "H"}
        assert d.bonds is not None
        assert len(d.bonds) == 2


# ---------------------------------------------------------------------------
# parse_pdb
# ---------------------------------------------------------------------------


class TestParsePdb:
    def test_parse_pdb_and_cryst1(self):
        d = parse_pdb(_WATER_PDB)
        assert len(d.atoms) == 3
        assert {sym for sym, _ in d.atoms} == {"O", "H"}
        assert d.pbc_cell is None

        dc = parse_pdb(_WATER_PDB_CRYST)
        assert dc.pbc_cell is not None
        assert dc.pbc_cell.shape == (3, 3)
        np.testing.assert_allclose(np.diag(dc.pbc_cell), [10.0, 10.0, 10.0], atol=1e-2)


# ---------------------------------------------------------------------------
# parse_cjson
# ---------------------------------------------------------------------------


# 90 degrees about z — used to check that a camera rotation is actually applied
_ROT_Z90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def _minimal_cjson(**extra):
    """Two-carbon CJSON skeleton; *extra* keys are merged into the root."""
    root = {
        "chemicalJson": 1,
        "atoms": {
            "coords": {"3d": [0.0, 0.0, 0.0, 1.5, 0.0, 0.0]},
            "elements": {"number": [6, 6]},
        },
        "bonds": {"connections": {"index": [0, 1]}, "order": [1]},
    }
    root.update(extra)
    return root


def _model_view(rotation: np.ndarray) -> list:
    """A 4x4 modelView matrix carrying *rotation*, as CJSON nested rows."""
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    return matrix.tolist()


def _dummy_atom_cjson():
    """CJSON with a dummy atom (O, dummy, N) sitting between two real ones."""
    root = _minimal_cjson()
    root["atoms"]["elements"]["number"] = [8, 0, 7]
    root["atoms"]["coords"]["3d"] = [0.0, 0.0, 0.0, 9.0, 9.0, 9.0, 1.2, 0.0, 0.0]
    return root


class TestParseCjson:
    @pytest.fixture(scope="class")
    def coronene(self):
        return parse_cjson(_CORONENE_CJSON)

    def test_atom_count(self, coronene):
        assert len(coronene.atoms) == _CORONENE_ATOMS

    def test_element_symbols(self, coronene):
        assert {sym for sym, _ in coronene.atoms} == {"C", "H"}

    def test_bonds_from_file(self, coronene):
        assert coronene.bonds is not None
        assert len(coronene.bonds) == 42
        # Coronene is aromatic — the file carries alternating Kekulé orders
        assert {order for _, _, order in coronene.bonds} == {1.0, 2.0}

    def test_name_and_no_cell(self, coronene):
        assert coronene.name == "coronene"
        assert coronene.pbc_cell is None

    def test_colors(self, coronene):
        assert coronene.colors is not None
        assert len(coronene.colors) == _CORONENE_ATOMS
        assert coronene.colors[0] == "#30123b"  # first entry is 48, 18, 59
        assert all(re.fullmatch(r"#[0-9a-f]{6}", c) for c in coronene.colors)

    def test_camera(self, coronene):
        assert coronene.camera is not None
        # This file was saved from the default (unrotated) Avogadro view
        np.testing.assert_allclose(coronene.camera.rotation, np.eye(3), atol=1e-6)
        assert coronene.camera.perspective is True

    def test_camera_rotation_orthonormalised(self):
        # A uniform scale on top of the rotation must be divided out
        d = parse_cjson_dict(_minimal_cjson(properties={"modelView": _model_view(_ROT_Z90 * 2.0)}))
        assert d.camera is not None
        np.testing.assert_allclose(d.camera.rotation, _ROT_Z90, atol=1e-9)

    def test_camera_accepts_flat_matrix(self):
        # Nested rows are what Avogadro writes; a flat 16 is also valid JSON-wise
        flat = [v for row in _model_view(_ROT_Z90) for v in row]
        d = parse_cjson_dict(_minimal_cjson(properties={"modelView": flat}))
        assert d.camera is not None
        np.testing.assert_allclose(d.camera.rotation, _ROT_Z90, atol=1e-9)

    def test_legacy_space_separated_keys(self):
        # cjsonformat.cpp accepts both spellings for these three keys
        root = _minimal_cjson()
        root["chemical json"] = root.pop("chemicalJson")
        root["atoms"]["coords"] = {"3d fractional": [0.0, 0.0, 0.0, 0.5, 0.5, 0.5]}
        root["unit cell"] = {"cellVectors": [4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 4.0]}
        d = parse_cjson_dict(root)
        assert d.pbc_cell is not None
        np.testing.assert_allclose(d.atoms[1][1], [2.0, 2.0, 2.0], atol=1e-9)

    def test_mirrored_camera_rejected(self):
        # A reflection would render the enantiomer — it must be dropped
        model_view = np.eye(4)
        model_view[0, 0] = -1.0
        assert parse_cjson_dict(_minimal_cjson(properties={"modelView": model_view.tolist()})).camera is None

    def test_orthographic_projection_flag(self):
        d = parse_cjson_dict(
            _minimal_cjson(properties={"modelView": np.eye(4).tolist(), "projection": np.eye(4).tolist()})
        )
        assert d.camera is not None
        assert d.camera.perspective is False

    def test_no_camera_without_modelview(self):
        assert parse_cjson_dict(_minimal_cjson()).camera is None

    def test_total_charge(self):
        assert parse_cjson_dict(_minimal_cjson(properties={"totalCharge": -2})).charge == -2

    def test_bond_order_defaults_to_single(self):
        root = _minimal_cjson()
        del root["bonds"]["order"]
        assert parse_cjson_dict(root).bonds == [(0, 1, 1.0)]

    def test_self_and_out_of_range_bonds_dropped(self):
        root = _minimal_cjson()
        root["bonds"] = {"connections": {"index": [0, 0, 0, 7, 0, 1]}, "order": [1, 1, 2]}
        assert parse_cjson_dict(root).bonds == [(0, 1, 2.0)]

    def test_mismatched_colors_ignored(self):
        root = _minimal_cjson()
        root["atoms"]["colors"] = [255, 0, 0]  # 1 colour for 2 atoms
        assert parse_cjson_dict(root).colors is None

    def test_unit_cell_from_vectors(self):
        root = _minimal_cjson(unitCell={"cellVectors": [4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 6.0]})
        d = parse_cjson_dict(root)
        assert d.pbc_cell is not None
        np.testing.assert_allclose(np.diag(d.pbc_cell), [4.0, 5.0, 6.0])

    def test_cell_vectors_preferred_over_parameters(self):
        root = _minimal_cjson(
            unitCell={
                "cellVectors": [4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 6.0],
                "a": 1.0,
                "b": 1.0,
                "c": 1.0,
                "alpha": 90.0,
                "beta": 90.0,
                "gamma": 90.0,
            }
        )
        d = parse_cjson_dict(root)
        assert d.pbc_cell is not None
        np.testing.assert_allclose(np.diag(d.pbc_cell), [4.0, 5.0, 6.0])

    def test_fractional_coords_converted(self):
        # silicon.cjson has only 3dFractional plus a/b/c/angles
        d = parse_cjson(_SILICON_CJSON)
        assert d.pbc_cell is not None
        assert len(d.atoms) == 2
        # (0.25, 0.25, 0.25) fractional = a quarter of (a + b + c)
        np.testing.assert_allclose(d.atoms[0][1], 0.25 * d.pbc_cell.sum(axis=0), atol=1e-9)

    def test_fractional_without_cell_raises(self):
        root = _minimal_cjson()
        root["atoms"]["coords"] = {"3dFractional": [0.0, 0.0, 0.0, 0.5, 0.5, 0.5]}
        with pytest.raises(ValueError, match="no unit cell"):
            parse_cjson_dict(root)

    def test_coordinate_sets_frame(self):
        root = _minimal_cjson()
        root["atoms"]["coords"]["3dSets"] = [
            [0.0, 0.0, 0.0, 1.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 2.5, 0.0],
        ]
        assert parse_cjson_dict(root, frame=1).atoms[1][1] == (0.0, 2.5, 0.0)

    def test_out_of_range_frame_raises(self):
        with pytest.raises(IndexError):
            parse_cjson_dict(_minimal_cjson(), frame=3)

    def test_missing_version_key_raises(self):
        root = _minimal_cjson()
        del root["chemicalJson"]
        with pytest.raises(ValueError, match="Not a CJSON file"):
            parse_cjson_dict(root)

    def test_dummy_atoms_ignored(self):
        root = _dummy_atom_cjson()
        root["bonds"] = {"connections": {"index": [0, 2]}, "order": [3]}
        d = parse_cjson_dict(root)
        assert [sym for sym, _ in d.atoms] == ["O", "N"]
        assert d.atoms[1][1] == (1.2, 0.0, 0.0)

    def test_dummy_atoms_remap_bond_indices(self):
        root = _dummy_atom_cjson()
        # Bond 0-2 survives (renumbered 0-1); bonds touching the dummy do not
        root["bonds"] = {"connections": {"index": [0, 1, 0, 2, 1, 2]}, "order": [1, 3, 1]}
        assert parse_cjson_dict(root).bonds == [(0, 1, 3.0)]

    def test_dummy_atoms_drop_matching_colors(self):
        root = _dummy_atom_cjson()
        root["atoms"]["colors"] = [255, 0, 0, 0, 255, 0, 0, 0, 255]
        assert parse_cjson_dict(root).colors == ["#ff0000", "#0000ff"]

    def test_dispatcher(self):
        assert len(parse(_CORONENE_CJSON).atoms) == _CORONENE_ATOMS


# ---------------------------------------------------------------------------
# io loaders -- graph structure
# ---------------------------------------------------------------------------


class TestLoaders:
    def test_load_sdf_graph_and_rebuild(self):
        g, _ = load_molecule(_CAFFEINE_SDF)
        assert g.number_of_nodes() == _CAFFEINE_ATOMS
        assert g.number_of_edges() > 0
        for i in g.nodes:
            assert "symbol" in g.nodes[i]
            assert len(g.nodes[i]["position"]) == 3
        for _, _, d in g.edges(data=True):
            assert d["bond_order"] > 0

        g_rebuilt, _ = load_molecule(_CAFFEINE_SDF, rebuild=True)
        assert g_rebuilt.number_of_nodes() == _CAFFEINE_ATOMS

    def test_load_mol2_and_pdb(self):
        g_mol2, _ = load_molecule(_WATER_MOL2)
        assert g_mol2.number_of_nodes() == 3

        g_pdb, crystal = load_molecule(_WATER_PDB)
        assert g_pdb.number_of_nodes() == 3
        assert crystal is None

        g_cryst, cell = load_molecule(_WATER_PDB_CRYST)
        assert g_cryst.number_of_nodes() == 3
        assert isinstance(cell, CellData)
        assert cell.lattice.shape == (3, 3)
        np.testing.assert_allclose(np.diag(cell.lattice), [10.0, 10.0, 10.0], atol=1e-2)

    def test_load_cjson_graph_and_colors(self):
        g, crystal = load_molecule(_CORONENE_CJSON)
        assert g.number_of_nodes() == _CORONENE_ATOMS
        assert g.number_of_edges() == 42
        assert crystal is None
        assert g.nodes[0]["file_color"] == "#30123b"
        assert all("file_color" in g.nodes[i] for i in g.nodes)

    def test_load_cjson_crystal(self):
        g, crystal = load_molecule(_SILICON_CJSON)
        assert g.number_of_nodes() == 2
        assert isinstance(crystal, CellData)
        np.testing.assert_allclose(crystal.lattice[0], [3.84, 0.0, 0.0], atol=1e-9)


# ---------------------------------------------------------------------------
# CJSON camera -> orientation
# ---------------------------------------------------------------------------


class TestCjsonCamera:
    @pytest.fixture(scope="class")
    def coronene(self):
        return xr.load(_CORONENE_CJSON)

    def test_camera_marks_molecule_oriented(self, coronene):
        assert coronene.oriented is True

    def test_camera_can_be_disabled(self):
        assert xr.load(_CORONENE_CJSON, camera=False).oriented is False

    def test_camera_rotation_applied(self, coronene, tmp_path):
        raw = json.loads(_CORONENE_CJSON.read_text())
        # 90 degrees about z on top of the file's identity modelView
        raw["properties"]["modelView"] = _model_view(_ROT_Z90)
        rotated_file = tmp_path / "rotated.cjson"
        rotated_file.write_text(json.dumps(raw))

        turned = xr.load(rotated_file)
        plain_pos = np.array([coronene.graph.nodes[i]["position"] for i in coronene.graph.nodes])
        turned_pos = np.array([turned.graph.nodes[i]["position"] for i in turned.graph.nodes])
        np.testing.assert_allclose(turned_pos, plain_pos @ _ROT_Z90.T, atol=1e-9)

    def test_camera_centres_molecule(self, coronene):
        pos = np.array([coronene.graph.nodes[i]["position"] for i in coronene.graph.nodes])
        np.testing.assert_allclose(pos.mean(axis=0), np.zeros(3), atol=1e-9)

    def test_camera_rotates_lattice_with_atoms(self, tmp_path):
        raw = json.loads(_SILICON_CJSON.read_text())
        raw["properties"] = {"modelView": _model_view(_ROT_Z90)}
        turned_file = tmp_path / "turned.cjson"
        turned_file.write_text(json.dumps(raw))

        plain = xr.load(_SILICON_CJSON)
        turned = xr.load(turned_file)
        assert plain.cell_data is not None
        assert turned.cell_data is not None
        np.testing.assert_allclose(turned.cell_data.lattice, plain.cell_data.lattice @ _ROT_Z90.T, atol=1e-9)

    def test_file_colors_reach_the_svg(self, coronene):
        svg = str(xr.render(coronene, gradient=False, fog=False, output=None))
        assert "#30123b" in svg.lower()

    def test_mol_color_overrides_file_colors(self, coronene):
        svg = str(xr.render(coronene, mol_color="blue", gradient=False, fog=False, output=None))
        assert "#30123b" not in svg.lower()

    def test_cmap_overrides_file_colors(self, coronene):
        values = {i: float(i) for i in range(1, coronene.graph.number_of_nodes() + 1)}
        svg = str(xr.render(coronene, cmap=values, cmap_palette="viridis", gradient=False, fog=False, output=None))
        assert "#30123b" not in svg.lower()
        assert "#440154" in svg.lower()


# ---------------------------------------------------------------------------
# parse_smiles
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    importlib.util.find_spec("rdkit") is None,
    reason="rdkit required for SMILES tests",
)
class TestParseSmiles:
    def test_water(self):
        d = parse_smiles("O")
        assert len(d.atoms) == 3  # O + 2H
        assert {sym for sym, _ in d.atoms} == {"O", "H"}
        assert d.bonds is not None
        assert len(d.bonds) == 2
        for _, pos in d.atoms:
            assert len(pos) == 3
            assert all(isinstance(v, float) for v in pos)
        assert d.pbc_cell is None

    def test_benzene_heavy_atoms(self):
        d = parse_smiles("c1ccccc1")  # benzene, no explicit H in SMILES
        # AddHs gives 12 atoms total (6C + 6H)
        assert len(d.atoms) == 12


# ---------------------------------------------------------------------------
# parse_cif / load_molecule(.cif) -- uses examples/structures/caffeine_cif.cif
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    importlib.util.find_spec("ase") is None,
    reason="ase required for CIF tests",
)
@pytest.mark.filterwarnings("ignore::UserWarning:ase")
class TestParseCif:
    def test_parse_cif(self):
        d = parse_cif(_CIF_FILE)
        assert len(d.atoms) > 0
        assert d.pbc_cell is not None
        assert d.pbc_cell.shape == (3, 3)

    def test_load_molecule_cif_graph(self):
        g, crystal = load_molecule(_CIF_FILE)
        assert g.number_of_nodes() > 0
        assert isinstance(crystal, CellData)
        assert crystal.lattice.shape == (3, 3)


# ---------------------------------------------------------------------------
# parse_shelxl / load_molecule(.res/.ins) -- uses examples/structures/roy.res
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    importlib.util.find_spec("shelxfile") is None,
    reason="shelxfile required for SHELXL tests",
)
class TestParseShelxl:
    # roy.res is the ROY polymorph: UNIT C48 H36 N12 O8 S4 -> 108 atoms per cell
    def test_parse_shelxl(self):
        d = parse_shelxl(_SHELXL_FILE)
        assert len(d.atoms) == 108
        assert Counter(sym for sym, _ in d.atoms) == {"C": 48, "H": 36, "N": 12, "O": 8, "S": 4}
        assert d.pbc_cell is not None
        assert d.pbc_cell.shape == (3, 3)
        # CELL 3.9453 18.685 16.3948 -> row norms recover the a/b/c lengths
        np.testing.assert_allclose(np.linalg.norm(d.pbc_cell, axis=1), [3.9453, 18.685, 16.3948], atol=1e-3)

    def test_load_molecule_shelxl_graph(self):
        g, crystal = load_molecule(_SHELXL_FILE)
        assert g.number_of_nodes() == 108
        assert isinstance(crystal, CellData)
        assert crystal.lattice.shape == (3, 3)
        # lattice must be published on the graph so the interactive viewer and
        # rotation code keep the cell box aligned with the atoms.
        assert "lattice" in g.graph
        assert "lattice_origin" in g.graph


# ---------------------------------------------------------------------------
# QM input file parsers (inputs.py)
# ---------------------------------------------------------------------------


class TestQmInputs:
    """Test generic coordinate / charge-mult parsing for QM input files."""

    @pytest.mark.parametrize("ext", ["com", "inp", "nw", "psi4", "qcin"])
    def test_parse_qm_input_caffeine(self, ext):
        path = _INPUTS / f"caffeine.{ext}"
        if not path.exists():
            pytest.skip(f"Missing test file: {path}")
        atoms, charge, mult = parse_qm_input(str(path))
        assert len(atoms) == _CAFFEINE_ATOMS
        assert charge == 0
        assert mult == 1

    @pytest.mark.parametrize("ext", ["com", "inp", "nw"])
    def test_load_molecule_qm_input(self, ext):
        path = _INPUTS / f"caffeine.{ext}"
        if not path.exists():
            pytest.skip(f"Missing test file: {path}")
        g, crystal = load_molecule(path)
        assert g.number_of_nodes() == _CAFFEINE_ATOMS
        assert crystal is None

    def test_get_coords_no_match(self, tmp_path):
        path = tmp_path / "empty.inp"
        path.write_text("! some route line\n%maxcore 500\nend\n")
        with pytest.raises(ValueError, match="No coordinate block found"):
            parse_qm_input(str(path))

    @pytest.mark.parametrize(
        ("filename", "content", "expected_charge", "expected_mult"),
        [
            ("test.inp", "! HF\n* xyz -2 3\nH 0 0 0\nH 0 0 1\n*\n", -2, 3),
            ("test.qcin", "$molecule\n1 2\nH 0 0 0\nH 0 0 1\n$end\n", 1, 2),
            ("test.com", "#p HF/STO-3G\n\nTitle\n\n-1 4\nH 0 0 0\nH 0 0 1\n\n", -1, 4),
            ("test.nw", "charge 2\ngeometry\nH 0 0 0\nH 0 0 1\nend\n", 2, None),
            ("test.psi4", "molecule {\n3 2\nH 0 0 0\nH 0 0 1\n}\n", 3, 2),
        ],
        ids=["orca", "qchem", "gaussian", "nwchem", "psi4"],
    )
    def test_charge_mult(self, tmp_path, filename, content, expected_charge, expected_mult):
        path = tmp_path / filename
        path.write_text(content)
        atoms, charge, mult = parse_qm_input(str(path))
        assert len(atoms) == 2
        assert charge == expected_charge
        if expected_mult is not None:
            assert mult == expected_mult


def _fake_cclib(monkeypatch, n_frames: int, parser_name: str) -> None:
    """Install a fake cclib in sys.modules.  Avoids importing real cclib
    (~0.4s) just to monkeypatch it."""
    data = types.SimpleNamespace(
        atomnos=np.array([1, 1, 1]),
        atomcoords=np.zeros((n_frames, 3, 3)),
    )
    parser = type(parser_name, (), {"parse": lambda self: data})()
    fake_io = types.SimpleNamespace(ccopen=lambda path, loglevel=None: parser)
    monkeypatch.setitem(sys.modules, "cclib", types.SimpleNamespace(io=fake_io, __version__="mock"))
    monkeypatch.setitem(sys.modules, "cclib.io", fake_io)


@pytest.mark.parametrize(
    ("n_frames", "parser_name", "filename", "expected_substrings"),
    [
        (5, "Gaussian", "dummy.log", ["parsed 5 frame(s)", "parser=Gaussian"]),
        (1, "ORCA", "dummy.out", ["may not contain the expected multistep data"]),
    ],
    ids=["multi-frame", "single-frame-warning"],
)
def test_trajectory_diagnostics(caplog, monkeypatch, n_frames, parser_name, filename, expected_substrings):
    """_load_qm_frames logs cclib frame count/parser and warns on <=1 frame trajectories."""
    _fake_cclib(monkeypatch, n_frames=n_frames, parser_name=parser_name)
    with caplog.at_level(logging.INFO, logger="xyzrender.readers"):
        load_trajectory_frames(filename)
    msgs = [r.getMessage() for r in caplog.records]
    for expected in expected_substrings:
        assert any(expected in m for m in msgs)


_UNIFORM_XYZ = """2
frame 0
H 0.0 0.0 0.0
H 0.0 0.0 0.74
2
frame 1
H 0.0 0.0 0.0
H 0.0 0.0 0.80
"""

_NON_UNIFORM_XYZ = """2
frame 0
H 0.0 0.0 0.0
H 0.0 0.0 0.74
3
frame 1
H 0.0 0.0 0.0
H 0.0 0.0 0.80
H 0.0 0.0 1.60
"""


def test_load_trajectory_frames_uniform_atom_counts(tmp_path):
    """A fixed-atom-count trajectory loads normally with no error."""
    p = tmp_path / "uniform.xyz"
    p.write_text(_UNIFORM_XYZ)

    frames = load_trajectory_frames(str(p))
    assert len(frames) == 2
    assert [len(f["symbols"]) for f in frames] == [2, 2]
    assert frames[1]["positions"][1] == [0.0, 0.0, 0.80]


def test_load_trajectory_frames_non_uniform_raises(tmp_path):
    """A trajectory whose frames have differing atom counts is rejected by
    default with a clear, early ValueError."""
    p = tmp_path / "non_uniform.xyz"
    p.write_text(_NON_UNIFORM_XYZ)

    message = (
        "Trajectory has non-uniform atom counts: first frame has 2 atoms, "
        "frame 1 has 3. If this is intentional, use --var-atoms"
    )
    with pytest.raises(ValueError, match=re.escape(message)) as exc_info:
        load_trajectory_frames(str(p))
    assert str(exc_info.value) == message


def test_load_trajectory_frames_non_uniform_allowed_with_flag(tmp_path):
    """var_atoms=True opts into loading a non-uniform trajectory instead of raising."""
    p = tmp_path / "non_uniform.xyz"
    p.write_text(_NON_UNIFORM_XYZ)

    frames = load_trajectory_frames(str(p), var_atoms=True)
    assert [len(f["symbols"]) for f in frames] == [2, 3]


class TestPoscar:
    """Test VASP POSCAR parser."""

    def test_parse_poscar(self):
        atoms, lattice = parse_poscar(str(STRUCTURES / "NV63.vasp"))
        assert len(atoms) == 63
        assert lattice.shape == (3, 3)
        np.testing.assert_allclose(np.diag(lattice), [7.14, 7.14, 7.14], atol=0.01)

    def test_load_crystal_vasp(self):
        g, crystal = load_molecule(STRUCTURES / "NV63.vasp")
        assert g.number_of_nodes() == 63
        assert isinstance(crystal, CellData)
        np.testing.assert_allclose(np.diag(crystal.lattice), [7.14, 7.14, 7.14], atol=0.01)


class TestQeInput:
    """Test QE pw.in parser."""

    def test_parse_qe_input(self):
        atoms, lattice, charge = parse_qe_input(str(STRUCTURES / "NV63.in"))
        assert len(atoms) == 63
        assert charge == -1
        assert lattice is not None
        assert lattice.shape == (3, 3)
        np.testing.assert_allclose(np.diag(lattice), [7.14, 7.14, 7.14], atol=0.01)

    def test_load_crystal_qe(self):
        g, crystal = load_molecule(STRUCTURES / "NV63.in")
        assert g.number_of_nodes() == 63
        assert isinstance(crystal, CellData)
        np.testing.assert_allclose(np.diag(crystal.lattice), [7.14, 7.14, 7.14], atol=0.01)


class TestExtxyzChargeMult:
    """Test charge/mult parsing from extXYZ comment lines."""

    @pytest.mark.parametrize(
        ("comment", "expected"),
        [
            ("charge=2 mult=3", (2, 3)),
            ("crg=-1 m=2", (-1, 2)),
            ('Lattice="1 0 0 0 1 0 0 0 1"', (None, None)),
            ("a=5.0 b=5.0 c=10.5 m=1.5", (None, None)),
            ('Lattice="10 0 0 0 10 0 0 0 10" c=-1 m=2', (-1, 2)),
            ('charge="+2" mult="3"', (2, 3)),
        ],
    )
    def test_parse_extxyz_charge_mult(self, comment, expected):
        assert _parse_extxyz_charge_mult(comment) == expected


class TestPeriodicInputsConsistent:
    """All periodic caffeine inputs should parse to 24 atoms with the same box."""

    @pytest.mark.parametrize(
        ("fmt", "path"),
        [
            ("vasp", _INPUTS / "caffeine.vasp"),
            ("qe", _INPUTS / "caffeine_qe.in"),
            ("siesta", _INPUTS / "caffeine.fdf"),
            ("siesta_bohr", _INPUTS / "caffeine_bohr.fdf"),
            ("abinit", _INPUTS / "caffeine.abi"),
        ],
    )
    def test_consistent_atoms_and_lattice(self, fmt, path):
        if not path.exists():
            pytest.skip(f"Missing: {path}")
        g, crystal = load_molecule(path)
        assert g.number_of_nodes() == _CAFFEINE_ATOMS
        assert crystal is not None
        assert crystal.lattice.shape == (3, 3)
        np.testing.assert_allclose(np.diag(crystal.lattice), [16.89, 16.47, 15.44], atol=0.1)


class TestAdmissionHardening:
    """Format-admission hardening for extensions, QM coords, periodic inputs, MOL/MOL2, and PDB."""

    def test_case_insensitive_extensions_and_bohr_forwarding(self, tmp_path):
        upper_pdb = tmp_path / "WATER.PDB"
        shutil.copy(_WATER_PDB, upper_pdb)
        g, _ = load_molecule(upper_pdb)
        assert g.number_of_nodes() == 3

        upper_xyz = tmp_path / "H2.XYZ"
        upper_xyz.write_text("2\nh2\nH 0 0 0\nH 0 0 0.74\n")
        g_xyz, _ = load_molecule(upper_xyz)
        assert g_xyz.number_of_nodes() == 2

        # Unknown-extension QM input must forward bohr=True
        unknown = tmp_path / "h2.customqm"
        unknown.write_text("H 0.0 0.0 0.0\nH 0.0 0.0 2.0\n")
        g_bohr, _ = load_molecule(unknown, bohr=True)
        np.testing.assert_allclose(g_bohr.nodes[1]["position"][2], 2.0 * 0.529177210903, atol=1e-5)

    def test_qm_coord_formats_and_charge_mult(self, tmp_path):
        # Standard 5-column line with C at x=6.0 + partial charge must NOT shift coords
        p_chg = tmp_path / "charges.inp"
        p_chg.write_text("! HF\n*xyz -2 3\nC 6.0 1.0 2.0 -0.25\nO 0.0 0.0 0.117 -0.834\n*\n")
        atoms, charge, mult = parse_qm_input(str(p_chg))
        assert (charge, mult) == (-2, 3)
        np.testing.assert_allclose(atoms[0][1], (6.0, 1.0, 2.0))
        np.testing.assert_allclose(atoms[1][1], (0.0, 0.0, 0.117))

        # GAMESS $DATA parses SYMBOL ZNUC X Y Z
        p_gamess = tmp_path / "gamess.inp"
        p_gamess.write_text(" $DATA\ntitle\nC1\nC 6.0 1.0 2.0 3.0\nH 1.0 0.0 0.0 0.0\n $END\n")
        g_atoms, _, g_mult = parse_qm_input(str(p_gamess))
        np.testing.assert_allclose(g_atoms[0][1], (1.0, 2.0, 3.0))
        assert g_mult is None

        # MOPAC .mop Cartesian with optimization flags; Z-matrix lines are not misread as Cartesian
        p_mop = tmp_path / "mol.mop"
        p_mop.write_text("PM7\ntitle\ncomment\nC 1.0 1 2.0 1 3.0 1\nH 0.0 0 0.0 0 0.0 0\n")
        m_atoms, _, _ = parse_qm_input(str(p_mop))
        np.testing.assert_allclose(m_atoms[0][1], (1.0, 2.0, 3.0))

        p_zmat = tmp_path / "zmat.mop"
        p_zmat.write_text(
            "PM7\ntitle\ncomment\n"
            "O 0.0 0 0.0 0 0.0 0\n"
            "H 0.96 1 1\n"
            "H 0.96 1 104.5 1 1 2\n"
            "C 1.5 1 109.5 1 180.0 1 1 2 3\n"
        )
        with pytest.raises(ValueError, match="MOPAC Z-matrix"):
            parse_qm_input(str(p_zmat))

        # Bare-atom MOPAC Z-matrix start lines are also rejected wholesale
        p_zmat2 = tmp_path / "zmat_short.mop"
        p_zmat2.write_text("PM7\ntitle\ncomment\nO\nH 0.96 1\nH 0.96 1 104.5 1\n")
        with pytest.raises(ValueError, match="MOPAC Z-matrix"):
            parse_qm_input(str(p_zmat2))

        # Gaussian title containing "DFT triplet" / "mult 3" must NOT override explicit "0 1"
        p_gau = tmp_path / "gaussian.gjf"
        p_gau.write_text("# B3LYP/6-31G*\n\nDFT triplet mult 3 test\n\n0 1\nC 0.0 0.0 0.0\nH 1.0 0.0 0.0\n")
        _, gau_chg, gau_mult = parse_qm_input(str(p_gau))
        assert (gau_chg, gau_mult) == (0, 1)

        # NWChem mult without charge preserves mult
        p_nw = tmp_path / "triplet.nw"
        p_nw.write_text("geometry\nO 0 0 0\nO 0 0 1.2\nend\ndft\n  mult 3\nend\n")
        _, nw_chg, nw_mult = parse_qm_input(str(p_nw))
        assert (nw_chg, nw_mult) == (0, 3)

    def test_periodic_input_edge_cases(self, tmp_path):
        # POSCAR negative volume scale (-1000 Å³ on unit cube -> 10x10x10 Å)
        poscar = tmp_path / "POSCAR"
        poscar.write_text("cube\n-1000.0\n1 0 0\n0 1 0\n0 0 1\nC\n1\nDirect\n0.5 0.5 0.5\n")
        atoms, lat = parse_poscar(str(poscar))
        np.testing.assert_allclose(np.diag(lat), [10.0, 10.0, 10.0], atol=1e-6)
        np.testing.assert_allclose(atoms[0][1], (5.0, 5.0, 5.0), atol=1e-6)

        # Truncated POSCAR raises ValueError (not IndexError)
        bad_poscar = tmp_path / "BAD_POSCAR"
        bad_poscar.write_text("short\n1.0\n1 0 0\n")
        with pytest.raises(ValueError, match="Truncated POSCAR"):
            parse_poscar(str(bad_poscar))

        # QE unsupported unit / missing CELL_PARAMETERS raises ValueError (also via load())
        qe_alat = tmp_path / "alat.in"
        qe_alat.write_text("&SYSTEM\n ibrav=0\n/\nATOMIC_POSITIONS alat\nC 0 0 0\n")
        with pytest.raises(ValueError, match="Unsupported QE"):
            parse_qe_input(str(qe_alat))
        with pytest.raises(ValueError, match="Unsupported QE"):
            xr.load(qe_alat)
        qe_cell_alat = tmp_path / "cell_alat.in"
        qe_cell_alat.write_text(
            "&SYSTEM\n ibrav=0\n/\nCELL_PARAMETERS alat\n1 0 0\n0 1 0\n0 0 1\nATOMIC_POSITIONS angstrom\nC 0 0 0\n"
        )
        with pytest.raises(ValueError, match="CELL_PARAMETERS unit 'alat'"):
            parse_qe_input(str(qe_cell_alat))
        qe_nocell = tmp_path / "nocell.in"
        qe_nocell.write_text("&SYSTEM\n ibrav=0\n/\nATOMIC_POSITIONS crystal\nC 0.5 0.5 0.5\n")
        with pytest.raises(ValueError, match="CELL_PARAMETERS"):
            parse_qe_input(str(qe_nocell))
        with pytest.raises(ValueError, match="CELL_PARAMETERS"):
            xr.load(qe_nocell)

        # SIESTA ScaledCartesian multiplies by LatticeConstant (not full lattice matrix)
        fdf = tmp_path / "cell.fdf"
        fdf.write_text(
            "LatticeConstant 2.0 Ang\n"
            "%block LatticeVectors\n"
            "  5.0 0.0 0.0\n"
            "  0.0 5.0 0.0\n"
            "  0.0 0.0 5.0\n"
            "%endblock LatticeVectors\n"
            "%block ChemicalSpeciesLabel\n"
            "  1 6 C\n"
            "%endblock ChemicalSpeciesLabel\n"
            "AtomicCoordinatesFormat ScaledCartesian\n"
            "%block AtomicCoordinatesAndAtomicSpecies\n"
            "  1.5 0.0 0.0 1\n"
            "%endblock AtomicCoordinatesAndAtomicSpecies\n"
        )
        s_atoms, _ = parse_siesta_fdf(str(fdf))
        np.testing.assert_allclose(s_atoms[0][1], (3.0, 0.0, 0.0), atol=1e-6)

        # ABINIT truncated keyword stops at next keyword; typat=0 raises ValueError
        abi = tmp_path / "bad.abi"
        abi.write_text("natom 2\nntypat 1\nznucl 6\ntypat 0 1\nxangst 0 0 0 1 0 0\n")
        with pytest.raises(ValueError, match="typat index 0"):
            parse_abinit_input(str(abi))

    def test_mol_v2000_v3000_mol2_validation(self, tmp_path):
        # V2000 M  CHG supersedes atom-block charge code
        v2k = tmp_path / "chg.mol"
        v2k.write_text(
            "test\n\n\n"
            "  2  1  0  0  0  0  0  0  0  0999 V2000\n"
            "    0.0000    0.0000    0.0000 C   0  3  0  0  0  0  0  0  0  0  0  0\n"
            "    1.2000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n"
            "  1  2  1  0\n"
            "M  CHG  1   2  -1\n"
            "M  END\n"
        )
        d = parse_mol(v2k)
        assert d.formal_charges == [0, -1]
        assert d.charge == -1

        # V2000 out-of-range bond raises ValueError
        bad_v2k = tmp_path / "bad.mol"
        bad_v2k.write_text(
            "bad\n\n\n"
            "  1  1  0  0  0  0  0  0  0  0999 V2000\n"
            "    0.0000    0.0000    0.0000 C   0  0\n"
            "  1  5  1  0\n"
            "M  END\n"
        )
        with pytest.raises(ValueError, match="out-of-range"):
            parse_mol(bad_v2k)

        # V3000 maps non-contiguous atom IDs (10, 20) properly and rejects missing IDs
        v3k = tmp_path / "v3k.mol"
        v3k.write_text(
            "v3k\n\n\n"
            "  0  0  0     0  0            999 V3000\n"
            "M  V30 BEGIN CTAB\n"
            "M  V30 BEGIN ATOM\n"
            "M  V30 10 C 0.0 0.0 0.0 0\n"
            "M  V30 20 O 1.2 0.0 0.0 0 CHG=-1\n"
            "M  V30 END ATOM\n"
            "M  V30 BEGIN BOND\n"
            "M  V30 1 2 10 20\n"
            "M  V30 END BOND\n"
            "M  V30 END CTAB\n"
            "M  END\n"
        )
        d3 = parse_mol(v3k)
        assert len(d3.atoms) == 2
        assert d3.bonds == [(0, 1, 2.0)]
        assert d3.charge == -1

        # MOL2 out-of-range bond raises ValueError
        bad_mol2 = tmp_path / "bad.mol2"
        bad_mol2.write_text(
            "@<TRIPOS>MOLECULE\nbad\n1 1\n@<TRIPOS>ATOM\n1 C1 0.0 0.0 0.0 C.3\n@<TRIPOS>BOND\n1 1 9 1\n"
        )
        with pytest.raises(ValueError, match="invalid atom IDs"):
            parse_mol2(bad_mol2)

    def test_pdb_multimodel_altloc_elements_and_degenerate_cell(self, tmp_path):
        pdb = tmp_path / "protein.pdb"
        pdb.write_text(
            "MODEL        1\n"
            "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00\n"
            "ATOM      2  CD1ALEU A   1       2.000   2.000   3.000  0.50  0.00\n"
            "ATOM      3  CD1BLEU A   1       2.500   2.000   3.000  0.50  0.00\n"
            "ATOM      4  NE2BGLN A   1       3.000   2.000   3.000  1.00  0.00\n"
            "ATOM      5 HG21 VAL A   1       4.000   2.000   3.000  1.00  0.00\n"
            "HETATM    6 CA    CA A   2       5.000   2.000   3.000  1.00  0.00\n"
            "ENDMDL\n"
            "MODEL        2\n"
            "ATOM      1  CA  ALA A   1       9.000   9.000   9.000  1.00  0.00\n"
            "ENDMDL\n"
            "CONECT    1    2\n"
        )
        d = parse_pdb(pdb)
        # CD1 keeps A (drops B), while B-only NE2 is preserved instead of dropped
        assert [sym for sym, _ in d.atoms] == ["C", "C", "N", "H", "Ca"]
        np.testing.assert_allclose(d.atoms[0][1], (1.0, 2.0, 3.0))
        np.testing.assert_allclose(d.atoms[1][1], (2.0, 2.0, 3.0))
        np.testing.assert_allclose(d.atoms[2][1], (3.0, 2.0, 3.0))
        assert d.bonds == [(0, 1, 1.0)]

        with pytest.raises(ValueError, match="Lattice angles"):
            _abc_angles_to_cell(10.0, 10.0, 10.0, 90.0, 90.0, 180.0)


def test_empty_smi_and_missing_abinit_keywords_raise_value_error(tmp_path):
    empty_smi = tmp_path / "empty.smi"
    empty_smi.write_text("\n")
    with pytest.raises(ValueError, match="Empty SMILES file"):
        load_molecule(str(empty_smi))

    bad_abinit = tmp_path / "bad.abi"
    bad_abinit.write_text("# missing natom/ntypat\nacell 5 5 5\n")
    with pytest.raises(ValueError, match="missing required"):
        parse_abinit_input(str(bad_abinit))

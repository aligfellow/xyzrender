"""Tests for viewer integration.

Includes orientation invariants — atom/lattice fractional coords must stay
co-registered through every rotation path. If a `orient_hkl_to_view` or
`rotate_with_viewer` test fails, the cell box has drifted relative to the atoms
(a class of bug that's been seen in earlier versions and is now pinned down).
"""

import numpy as np
import pytest


def test_rotate_with_viewer_missing_vmol(monkeypatch):
    """ImportError with helpful message when vmol is not installed."""
    import builtins

    import networkx as nx

    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == "vmol":
            raise ImportError
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", mock_import)

    from xyzrender.viewer import rotate_with_viewer

    g = nx.Graph()
    g.add_node(0, symbol="H", position=(0.0, 0.0, 0.0))

    with pytest.raises(ImportError, match="Interactive viewer requires vmol"):
        rotate_with_viewer(g)


# ---------------------------------------------------------------------------
# Orientation invariants — atom ↔ lattice fractional-coord preservation
# ---------------------------------------------------------------------------


def _triclinic_graph_with_lattice():
    """Build a small graph with a non-orthogonal lattice — orthorhombic would
    accidentally pass tests that lose the off-diagonal structure."""
    import networkx as nx

    g = nx.Graph()
    lattice = np.array(
        [
            [5.0, 0.0, 0.0],
            [1.0, 5.0, 0.0],
            [0.5, 0.3, 4.5],
        ],
        dtype=float,
    )
    origin = np.array([0.2, -0.1, 0.05], dtype=float)
    frac = np.array(
        [
            [0.10, 0.25, 0.40],
            [0.60, 0.55, 0.30],
            [0.30, 0.80, 0.70],
        ],
        dtype=float,
    )
    cart = frac @ lattice + origin
    for i, (s, p) in enumerate(zip(["C", "O", "N"], cart, strict=True)):
        g.add_node(i, symbol=s, position=tuple(p.tolist()))
    g.add_edges_from([(0, 1), (1, 2)])
    g.graph["lattice"] = lattice
    g.graph["lattice_origin"] = origin
    return g, frac.copy()


def _fractional_coords(graph) -> np.ndarray:
    lat = np.asarray(graph.graph["lattice"], dtype=float)
    origin = np.asarray(graph.graph.get("lattice_origin", np.zeros(3)), dtype=float)
    pos = np.array([graph.nodes[n]["position"] for n in graph.nodes()], dtype=float)
    return (pos - origin) @ np.linalg.inv(lat)


def test_orient_hkl_to_view_co_rotates_cfg_vectors():
    """The pure HKL pose and public adapter keep atoms, cell and arrows together."""
    from xyzrender.align import hkl_view_pose
    from xyzrender.types import CellData, RenderConfig, VectorArrow
    from xyzrender.viewer import orient_hkl_to_view

    g, fractional = _triclinic_graph_with_lattice()
    cell = CellData(lattice=g.graph["lattice"].copy(), cell_origin=g.graph["lattice_origin"].copy())

    arrow = VectorArrow(vector=np.array([1.0, 0.0, 0.0]), origin=np.array([0.0, 0.0, 0.0]), color="red")
    cfg = RenderConfig()
    cfg.vectors = [arrow]

    pos_before = np.array([g.nodes[n]["position"] for n in g.nodes()], dtype=float)
    lattice_before = cell.lattice.copy()
    origin_before = cell.cell_origin.copy()
    pose = hkl_view_pose(g, cell, "110")
    assert np.array_equal([g.nodes[n]["position"] for n in g], pos_before)
    assert np.array_equal(cell.lattice, lattice_before)
    assert np.array_equal(cell.cell_origin, origin_before)
    hkl_direction = pose.directions(lattice_before[0] + lattice_before[1])
    assert np.allclose(hkl_direction / np.linalg.norm(hkl_direction), [0, 0, 1], atol=1e-9)

    orient_hkl_to_view(g, cell, "110", cfg)

    assert np.allclose(_fractional_coords(g), fractional, atol=1e-9)
    assert np.array_equal(g.graph["lattice"], cell.lattice)
    assert np.array_equal(g.graph["lattice_origin"], cell.cell_origin)

    pos_after = np.array([g.nodes[n]["position"] for n in g.nodes()], dtype=float)
    assert np.allclose(pos_after, pose.points(pos_before), atol=1e-9)

    expected_vec = pose.directions(np.array([1.0, 0.0, 0.0]))
    assert np.allclose(cfg.vectors[0].vector, expected_vec, atol=1e-9), (
        f"cfg.vectors[0].vector not co-rotated — expected ≈ {expected_vec.tolist()}, "
        f"got {cfg.vectors[0].vector.tolist()}"
    )
    assert np.allclose(cfg.vectors[0].origin, pose.points(np.zeros(3)), atol=1e-9)


def _make_fake_viewer_output(symbols, original_pos, rot, centroid):
    """Build a fake vmol output string for a known rotation matrix."""
    rotated = (rot @ (original_pos - centroid).T).T + centroid
    rot_flat = ",".join(f"{v:.10f}" for v in rot.ravel())
    lines = [f"rot:{rot_flat}", f"{len(symbols)}", "comment"]
    lines.extend(f"{s} {x:.10f} {y:.10f} {z:.10f}" for s, (x, y, z) in zip(symbols, rotated, strict=True))
    return "\n".join(lines)


def test_rotate_with_viewer_preserves_atom_lattice_fractional_coords(monkeypatch):
    """rotate_with_viewer must rotate the lattice by the same matrix it applies to atoms
    (viewer.py:114-120)."""
    from xyzrender import viewer as viewer_mod
    from xyzrender.api import Molecule, orient
    from xyzrender.types import CellData

    g, frac_before = _triclinic_graph_with_lattice()
    symbols = [g.nodes[n]["symbol"] for n in g.nodes()]
    pos = np.array([g.nodes[n]["position"] for n in g.nodes()], dtype=float)
    centroid = pos.mean(axis=0)

    axis = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
    theta = np.radians(60.0)
    c, s = np.cos(theta), np.sin(theta)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rot = c * np.eye(3) + s * k + (1 - c) * np.outer(axis, axis)

    fake_output = _make_fake_viewer_output(symbols, pos, rot, centroid)
    monkeypatch.setattr(viewer_mod, "_run_viewer_with_atoms", lambda *_a, **_kw: fake_output)
    monkeypatch.setitem(__import__("sys").modules, "vmol", type("FakeVmol", (), {"vmol": object()}))

    companion_graph, _ = _triclinic_graph_with_lattice()
    companion_cell = CellData(
        lattice=companion_graph.graph["lattice"].copy(),
        cell_origin=companion_graph.graph["lattice_origin"].copy(),
    )
    companion = Molecule(companion_graph, cell_data=companion_cell)
    orient(Molecule(g), also=[companion])
    assert companion.oriented
    assert np.allclose(_fractional_coords(companion_graph), frac_before, atol=1e-9)
    assert np.array_equal(companion_graph.graph["lattice"], companion_cell.lattice)
    assert np.array_equal(companion_graph.graph["lattice_origin"], companion_cell.cell_origin)
    assert np.allclose(
        [companion_graph.nodes[n]["position"] for n in companion_graph], [g.nodes[n]["position"] for n in g], atol=1e-9
    )
    frac_after = _fractional_coords(g)
    assert np.allclose(frac_after, frac_before, atol=1e-9), (
        f"rotate_with_viewer drifted atoms relative to lattice. "
        f"before={frac_before.tolist()}, after={frac_after.tolist()}"
    )


@pytest.mark.parametrize("ensemble", [False, True])
def test_viewer_wrapping_rebases_source_without_losing_known_view(tmp_path, monkeypatch, ensemble):
    import copy

    from xyzrender import load, orient
    from xyzrender.cube import CubeData
    from xyzrender.utils import RigidTransform

    path = tmp_path / "hydrogen.xyz"
    comment = 'Lattice="10 0 0 0 10 0 0 0 10" charge=0 multiplicity=1'
    path.write_text(f"2\n{comment}\nH 0 0 -.37\nH 0 0 .37\n2\n{comment}\nH 1 0 -.37\nH 1 0 .37\n")
    mol = load(
        path,
        ensemble=ensemble,
        reference_frame=1 if ensemble else 0,
        auto_align=False,
        charge=0,
        kekule=True,
        rebuild=True,
        nci_detect="hb",
    )
    assert mol._input is not None
    parsed = mol._input
    mol.graph.nodes[0]["custom"] = "kept"
    atoms = copy.deepcopy(mol._input.data.atoms)
    cube = CubeData(atoms, np.zeros(3), np.eye(3), (1, 1, 1), np.ones((1, 1, 1)), None)
    mol.cube_data = cube
    mol.orient(tilt_degrees=17)
    before = mol.copy()
    source = mol._source()
    positions = np.array([data["position"] for _, data in mol.graph.nodes(data=True)])
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert mol.cell_data is not None
    wrapped = (positions - positions.mean(axis=0)) @ rotation.T + positions.mean(axis=0)
    wrapped[0] += mol.cell_data.lattice[0] @ rotation.T
    pose = RigidTransform(rotation, positions.mean(axis=0), wrapped.mean(axis=0))
    output = "rot:" + ",".join(str(v) for v in rotation.ravel()) + "\n2\nviewer\n"
    output += "".join(f"H {p[0]} {p[1]} {p[2]}\n" for p in wrapped)
    monkeypatch.setattr("xyzrender.viewer._run_ase_viewer", lambda *_a, **_kw: output)

    orient(mol, viewer="ase")

    frame = mol._source()
    assert mol._input is not None
    assert mol._input.charge == 0
    assert mol._input.chemistry == parsed.chemistry
    assert mol._input.rebuild == parsed.rebuild
    assert mol._input.data.bonds == parsed.data.bonds
    assert mol._input.data.formal_charges == parsed.data.formal_charges
    assert mol._input.nci_types == parsed.nci_types
    assert mol._input.data.atoms == list(frame.atoms)
    assert mol.graph.nodes[0]["custom"] == "kept"
    assert list(mol.graph.edges(data=True)) == list(before.graph.edges(data=True))
    assert not frame.volume_compatible
    np.testing.assert_allclose(frame.pose.rotation, rotation @ source.pose.rotation, atol=1e-9)
    np.testing.assert_allclose(frame.pose.points(np.array([p for _, p in frame.atoms])), wrapped, atol=1e-9)
    assert source.volume_compatible
    assert parsed.data.atoms == atoms
    assert cube.atoms == atoms
    assert before._source() is source
    before._surface_pose(cube)
    with pytest.raises(ValueError, match="non-rigid physical preparation"):
        mol._surface_pose(cube)
    if ensemble:
        assert mol.ensemble is not None
        assert before.ensemble is not None
        ref = mol.ensemble.reference_idx
        other = 1 - ref
        np.testing.assert_allclose(mol.ensemble.positions[ref], wrapped, atol=1e-9)
        np.testing.assert_allclose(
            mol.ensemble.positions[other], pose.points(before.ensemble.positions[other]), atol=1e-9
        )
        assert mol.ensemble._sources[ref].data.atoms == list(frame.atoms)
        assert mol.ensemble._sources[other] is before.ensemble._sources[other]
        assert mol.ensemble._nci_types == before.ensemble._nci_types


def test_rotate_with_viewer_skips_nci_dummies_and_handles_non_contiguous_ids(monkeypatch):
    """rotate_with_viewer filters '*' dummy nodes and supports non-contiguous node IDs."""
    import networkx as nx
    import numpy as np

    import xyzrender.viewer as viewer_mod

    graph = nx.Graph()
    graph.add_node(2, symbol="C", position=(1.0, 0.0, 0.0))
    graph.add_node(5, symbol="O", position=(0.0, 1.0, 0.0))
    graph.add_node(9, symbol="*", position=(0.5, 0.5, 0.0))
    graph.add_edge(2, 5, bond_order=1.0)
    graph.add_edge(2, 9, bond_order=1.0, NCI=True)

    # 90-degree rotation around z: (x, y, z) -> (-y, x, z)
    rot_90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    seen_atoms: list = []

    def fake_ase_viewer(atoms, lattice=None):
        seen_atoms.extend(atoms)
        pos = np.array([p for _, p in atoms], dtype=float)
        c = pos.mean(axis=0)
        new_pos = (pos - c) @ rot_90.T + c
        lines = ["rot:" + ",".join(f"{v:.10f}" for v in rot_90.flatten()), str(len(atoms)), "test"]
        for (sym, _), p in zip(atoms, new_pos, strict=True):
            lines.append(f"{sym} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}")
        return "\n".join(lines)

    monkeypatch.setattr(viewer_mod, "_run_ase_viewer", fake_ase_viewer)
    rot, c1, c2 = viewer_mod.rotate_with_viewer(graph, backend="ase")
    assert rot is not None
    assert c1 is not None
    assert c2 is not None
    assert [sym for sym, _ in seen_atoms] == ["C", "O"]
    np.testing.assert_allclose(graph.nodes[2]["position"], (1.0, 1.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(graph.nodes[5]["position"], (0.0, 0.0, 0.0), atol=1e-6)
    # Dummy '*' centroid stays at centroid (0.5, 0.5, 0.0) under rotation around (0.5, 0.5, 0.0)
    np.testing.assert_allclose(graph.nodes[9]["position"], (0.5, 0.5, 0.0), atol=1e-6)


def test_orient_recomputes_nci_centroid_after_wrapping(monkeypatch):
    """Public orient() recomputes derived '*' NCI centroids when the viewer wraps atoms."""
    import networkx as nx
    import numpy as np

    import xyzrender as xr
    import xyzrender.viewer as viewer_mod

    graph = nx.Graph()
    graph.add_node(0, symbol="C", position=(0.0, 0.0, 0.0))
    graph.add_node(1, symbol="C", position=(2.0, 0.0, 0.0))
    graph.add_node(2, symbol="O", position=(1.0, 2.0, 0.0))
    graph.add_node(3, symbol="*", position=(1.0, 0.0, 0.0))
    graph.add_edge(0, 1, bond_order=1.0)
    graph.add_edge(2, 3, bond_order=0.0, NCI=True)
    graph.graph["nci_centroid"] = [3]
    graph.graph["nci_centroid_sites"] = {3: (0, 1)}

    mol = xr.Molecule(graph=graph)
    rot_id = np.eye(3)

    # Viewer wraps atom 0 by +5 Å along x (RMSD > 0.1 triggers wrapped path)
    wrapped_pos = np.array([[5.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 2.0, 0.0]])

    def fake_ase_viewer(atoms, lattice=None):
        lines = ["rot:" + ",".join(f"{v:.10f}" for v in rot_id.flatten()), str(len(atoms)), "wrapped"]
        for (sym, _), p in zip(atoms, wrapped_pos, strict=True):
            lines.append(f"{sym} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}")
        return "\n".join(lines)

    monkeypatch.setattr(viewer_mod, "_run_ase_viewer", fake_ase_viewer)
    xr.orient(mol, viewer="ase")

    # Derived NCI centroid must follow the wrapped member midpoint (3.5, 0, 0), not rigid shift
    np.testing.assert_allclose(mol.graph.nodes[3]["position"], (3.5, 0.0, 0.0), atol=1e-6)

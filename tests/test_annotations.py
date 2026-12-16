"""Tests for annotations.py — labels and colormap file loaders."""

from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from xyzrender.annotations import AtomValueLabel, BondLabel, load_bond_cmap, parse_annotations

STRUCTURES = Path(__file__).parent.parent / "examples" / "structures"


def _two_atom_graph():
    g = nx.Graph()
    g.add_node(0, symbol="O", position=(0.0, 0.0, 0.0))
    g.add_node(1, symbol="H", position=(1.0, 0.0, 0.0))
    g.add_edge(0, 1, bond_order=1.0)
    return g


# ---------------------------------------------------------------------------
# Custom label case preservation
# ---------------------------------------------------------------------------


def test_atom_value_label_preserves_case():
    """Custom atom labels must keep their original case — e.g. '1 HOH' stays 'HOH'."""
    [lab] = parse_annotations([["1", "HOH"]], None, _two_atom_graph())
    assert isinstance(lab, AtomValueLabel)
    assert lab.text == "HOH"


def test_bond_label_preserves_case():
    """Custom bond labels must keep their original case."""
    [lab] = parse_annotations([["1", "2", "C-alpha-N"]], None, _two_atom_graph())
    assert isinstance(lab, BondLabel)
    assert lab.text == "C-alpha-N"


# ---------------------------------------------------------------------------
# Bond property colormap file loader
# ---------------------------------------------------------------------------


def test_load_bond_cmap_valid(ethanol, tmp_path):
    path = tmp_path / "bonds.txt"
    path.write_text("2 3 0.5\n# comment\n1 2 1.0\n")
    result = load_bond_cmap(str(path), ethanol.graph)
    assert result[(1, 2)] == 0.5  # 0-indexed 1-2 from line "2 3"
    assert result[(0, 1)] == 1.0


def test_load_bond_cmap_canonicalizes_pair(ethanol, tmp_path):
    path = tmp_path / "bonds.txt"
    path.write_text("3 2 0.25\n")
    assert load_bond_cmap(str(path), ethanol.graph)[(1, 2)] == 0.25


def test_load_bond_cmap_missing_atom(ethanol, tmp_path):
    path = tmp_path / "bonds.txt"
    path.write_text("2 99 1.0\n")
    with pytest.raises(ValueError, match="not found"):
        load_bond_cmap(str(path), ethanol.graph)


def test_load_bond_cmap_adds_missing_edge(ethanol, tmp_path, caplog):
    import logging

    path = tmp_path / "bonds.txt"
    path.write_text("3 4 1.0\n")
    graph = ethanol.graph
    assert not graph.has_edge(2, 3)
    with caplog.at_level(logging.WARNING):
        result = load_bond_cmap(str(path), graph)
    assert result[(2, 3)] == 1.0
    assert graph.has_edge(2, 3)
    assert graph.edges[2, 3].get("NCI") is True
    assert any("adding NCI-style edge" in r.message for r in caplog.records)


def test_load_bond_cmap_same_atom(ethanol, tmp_path):
    path = tmp_path / "bonds.txt"
    path.write_text("2 2 1.0\n")
    with pytest.raises(ValueError, match="must differ"):
        load_bond_cmap(str(path), ethanol.graph)


# ---------------------------------------------------------------------------
# Geometry measurements (measure.py)
# ---------------------------------------------------------------------------


def test_measure_bond_length_angle_and_dihedral():
    from xyzrender.measure import (
        all_bond_angles,
        all_bond_lengths,
        all_dihedrals,
        bond_angle,
        bond_length,
        dihedral_angle,
    )

    p0 = np.array([1.0, 0.0, 0.0])
    p1 = np.array([0.0, 0.0, 0.0])
    p2 = np.array([0.0, 1.0, 0.0])
    p3_cis = np.array([1.0, 1.0, 0.0])
    p3_trans = np.array([-1.0, 1.0, 0.0])
    p3_plus90 = np.array([0.0, 1.0, 1.0])

    assert bond_length(p0, p1) == pytest.approx(1.0)
    assert bond_angle(p0, p1, p2) == pytest.approx(90.0)
    assert bond_angle(p0, p1, np.array([-1.0, 0.0, 0.0])) == pytest.approx(180.0)
    assert bond_angle(p1, p1, p2) == 0.0  # degenerate zero-length arm

    assert dihedral_angle(p0, p1, p2, p3_cis) == pytest.approx(0.0, abs=1e-6)
    assert abs(dihedral_angle(p0, p1, p2, p3_trans)) == pytest.approx(180.0, abs=1e-6)
    assert abs(dihedral_angle(p0, p1, p2, p3_plus90)) == pytest.approx(90.0, abs=1e-6)

    g = nx.Graph()
    coords = [(1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 1.0, 1.0)]
    for i, pos in enumerate(coords):
        g.add_node(i, symbol="C", position=pos)
    g.add_edges_from([(0, 1), (1, 2), (2, 3)])

    assert [d for _, _, d in all_bond_lengths(g)] == pytest.approx([1.0, 1.0, 1.0])
    assert [theta for _, _, _, theta in all_bond_angles(g)] == pytest.approx([90.0, 90.0])
    assert [abs(phi) for *_, phi in all_dihedrals(g)] == pytest.approx([90.0], abs=1e-6)


def test_load_cmap_linear_time_and_dummy_guard(tmp_path):
    """Unfiltered load_cmap stays O(N) on large graphs while still rejecting '*' dummies when real atoms exist."""
    import time

    from xyzrender.annotations import check_atom, load_cmap

    n = 4000
    g = nx.Graph()
    for i in range(n):
        g.add_node(i, symbol="C", position=(float(i), 0.0, 0.0))
    g.add_node(n, symbol="*", position=(0.0, 0.0, 0.0))

    cmap_file = tmp_path / "large_cmap.txt"
    cmap_file.write_text("\n".join(f"{i + 1} {i * 0.001:.4f}" for i in range(n)) + "\n")

    t0 = time.perf_counter()
    loaded = load_cmap(str(cmap_file), g)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(loaded) == n
    assert elapsed_ms < 250.0  # was ~2,050 ms under O(N^2) real-atom recount

    with pytest.raises(ValueError, match="4000 atoms"):
        check_atom(n + 1, g, None)

    all_dummy = nx.Graph()
    all_dummy.add_node(0, symbol="*", position=(0.0, 0.0, 0.0))
    assert check_atom(1, all_dummy, None) == 0

"""Unit tests for bond_rules.py (category unbond/bond filters and haptic mode)."""

import networkx as nx
import numpy as np
import pytest

from xyzrender.bond_rules import apply_bond_rules
from xyzrender.types import RenderConfig


def _organometallic_graph() -> nx.Graph:
    """Build a small Fe complex with a Cp-like 5-ring (pi-coord), a Cl ligand, and an N ligand."""
    g = nx.Graph()
    g.add_node(0, symbol="Fe", position=(0.0, 0.0, 0.0))
    angles = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)
    for k, ang in enumerate(angles, start=1):
        g.add_node(k, symbol="C", position=(1.2 * float(np.cos(ang)), 1.2 * float(np.sin(ang)), 1.7))
        g.add_edge(0, k, bond_order=1.0)
    for k in range(1, 6):
        g.add_edge(k, 1 if k == 5 else k + 1, bond_order=1.5)
    g.add_node(6, symbol="Cl", position=(0.0, 0.0, -2.2))
    g.add_node(7, symbol="N", position=(2.0, 0.0, -0.5))
    g.add_edge(0, 6, bond_order=1.0)
    g.add_edge(0, 7, bond_order=1.0)
    g.add_edge(6, 7, bond_order=1.0, NCI=True)
    g.graph["aromatic_rings"] = [{1, 2, 3, 4, 5}]
    return g


def test_unbond_all_preserves_nci_and_ts_edges():
    g = _organometallic_graph()
    g.add_edge(1, 7, bond_order=1.0, TS=True)
    apply_bond_rules(g, RenderConfig(unbond=["all"]))
    assert set(g.edges()) == {(6, 7), (1, 7)}


def test_unbond_category_and_pair_rules():
    g = _organometallic_graph()
    apply_bond_rules(g, RenderConfig(unbond=["Fe-het"]))
    assert not g.has_edge(0, 6)
    assert not g.has_edge(0, 7)
    # Metal-carbon pi bonds remain untouched
    assert g.has_edge(0, 1)
    # NCI edge between Cl and N is preserved
    assert g.has_edge(6, 7)


def test_unbond_standalone_index_and_bond_override():
    g = _organometallic_graph()
    # Unbond all metal bonds, but force-keep Fe-Cl (1-7, 1-indexed) and add new bond 2-8 (C1-N)
    apply_bond_rules(g, RenderConfig(unbond=["1"], bond=["1-7", "2-8"]))
    assert g.has_edge(0, 6)
    assert not g.has_edge(0, 7)
    assert not g.has_edge(0, 1)
    assert g.has_edge(1, 7)


def test_unbond_pi_removes_only_eta_coordination():
    g = _organometallic_graph()
    apply_bond_rules(g, RenderConfig(unbond=["M-pi"]))
    for k in range(1, 6):
        assert not g.has_edge(0, k)
    # Ring C-C bonds and non-pi Fe-Cl / Fe-N bonds stay
    assert g.has_edge(1, 2)
    assert g.has_edge(0, 6)
    assert g.has_edge(0, 7)


def test_haptic_replaces_pi_fan_with_centroid_bond():
    g = _organometallic_graph()
    apply_bond_rules(g, RenderConfig(haptic=True))
    # All 5 Fe-C ring bonds replaced by 1 Fe-centroid edge to a new '*' node
    for k in range(1, 6):
        assert not g.has_edge(0, k)
    star_nodes = [n for n, d in g.nodes(data=True) if d.get("symbol") == "*"]
    assert len(star_nodes) == 1
    assert g.has_edge(0, star_nodes[0])
    np.testing.assert_allclose(g.nodes[star_nodes[0]]["position"], (0.0, 0.0, 1.7), atol=1e-6)


def test_invalid_unbond_spec_raises_value_error():
    g = _organometallic_graph()
    with pytest.raises(ValueError, match="Invalid unbond spec"):
        apply_bond_rules(g, RenderConfig(unbond=["a-b-c"]))

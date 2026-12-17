"""Unit tests for bond_rules.py (category unbond/bond filters and haptic mode)."""

import networkx as nx
import numpy as np
import pytest

from xyzrender import render
from xyzrender.bond_rules import apply_bond_rules
from xyzrender.selectors import _ORIGINAL_INDEX_ATTR
from xyzrender.types import STYLE_SOURCE, RenderConfig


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


def test_numeric_rules_use_original_source_indices_on_filtered_and_overlay_graphs():
    """Filtered graphs resolve 1-based original IDs; overlay nodes (molecule_index > 0) are untouched."""
    g = nx.Graph()
    # Relabelled drawing IDs 0..2 representing original 1-based atoms 5, 6, 7
    for nid, orig in ((0, 4), (1, 5), (2, 6)):
        g.add_node(nid, symbol="C", position=(float(nid), 0.0, 0.0), **{_ORIGINAL_INDEX_ATTR: orig})
    g.add_edges_from([(0, 1, {"bond_order": 1.0}), (1, 2, {"bond_order": 1.0})])
    # Overlay molecule with colliding original IDs 4, 5
    g.add_node(3, symbol="C", position=(0.0, 2.0, 0.0), molecule_index=1, **{_ORIGINAL_INDEX_ATTR: 4})
    g.add_node(4, symbol="C", position=(1.0, 2.0, 0.0), molecule_index=1, **{_ORIGINAL_INDEX_ATTR: 5})
    g.add_edge(3, 4, bond_order=1.0, molecule_index=1)

    apply_bond_rules(g, RenderConfig(unbond=["5-6"], bond=["5-7"]))
    assert not g.has_edge(0, 1)  # original 5-6 removed
    assert g.has_edge(1, 2)  # original 6-7 untouched
    assert g.has_edge(0, 2)  # original 5-7 added
    assert g.has_edge(3, 4)  # overlay molecule untouched

    with pytest.raises(ValueError, match="out of range"):
        apply_bond_rules(g, RenderConfig(bond=["1-2"]))


def test_numeric_rules_are_replica_aware_on_supercells_and_ghosts():
    """Supercell replicas and ghosts share unbond and bond-keep rules without cross-replica additions."""
    g = nx.Graph()
    # Primary cell: nodes 0, 1, 2 (orig 0, 1, 2)
    for n in range(3):
        g.add_node(n, symbol="C", position=(float(n), 0.0, 0.0))
    g.add_edges_from([(0, 1, {"bond_order": 1.0}), (1, 2, {"bond_order": 1.0})])
    # Replica cell: nodes 3, 4, 5 -> STYLE_SOURCE 0, 1, 2; plus ghost node 6 -> STYLE_SOURCE 1
    for n, src in ((3, 0), (4, 1), (5, 2)):
        g.add_node(n, symbol="C", position=(float(n), 5.0, 0.0), **{STYLE_SOURCE: src})
    g.add_node(6, symbol="C", position=(-1.0, 0.0, 0.0), image=True, **{STYLE_SOURCE: 1})
    g.add_edges_from([(3, 4, {"bond_order": 1.0}), (4, 5, {"bond_order": 1.0}), (0, 6, {"bond_order": 1.0})])

    # Unbond all, keep 1-2 across every replica & ghost, and add new bond 1-3 on primary only
    apply_bond_rules(g, RenderConfig(unbond=["all"], bond=["1-2", "1-3"]))
    assert g.has_edge(0, 1)  # primary 1-2 kept
    assert g.has_edge(3, 4)  # replica 1-2 kept
    assert g.has_edge(0, 6)  # ghost 1-2 kept
    assert not g.has_edge(1, 2)
    assert not g.has_edge(4, 5)
    assert g.has_edge(0, 2)  # primary 1-3 added
    assert not g.has_edge(0, 5)  # no cross-replica bond added

    # Now unbond 1-2 removes primary, replica, and ghost bonds together
    apply_bond_rules(g, RenderConfig(unbond=["1-2"]))
    assert not g.has_edge(0, 1)
    assert not g.has_edge(3, 4)
    assert not g.has_edge(0, 6)


def test_render_only_with_numeric_unbond_uses_original_indices(ethanol):
    """End-to-end render(only='2-4', unbond='2-3') targets original atoms 2 and 3."""
    svg_bonded = str(render(ethanol, only="2-4", hy=True, orient=False, gradient=False, canvas_size=200))
    svg_unbonded = str(
        render(ethanol, only="2-4", hy=True, unbond="2-3", orient=False, gradient=False, canvas_size=200)
    )
    assert svg_unbonded.count("<line") < svg_bonded.count("<line")

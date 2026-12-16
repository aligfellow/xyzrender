"""Tests for crystal structure loading and rendering."""

from __future__ import annotations

import copy
import logging
from typing import Any

import networkx as nx
import numpy as np
import pytest

from tests.conftest import STRUCTURES, apply_hkl, make_graph
from xyzrender import api, build_config, load, render
from xyzrender.api import _resolve_render_molecule
from xyzrender.crystal import (
    _add_crystal_images_generic,
    _add_crystal_images_supercell,
    _build_elem_thresh,
    _find_bonded_pairs,
    add_crystal_images,
    build_supercell,
    unwrap_molecules,
)
from xyzrender.readers import load_molecule
from xyzrender.renderer import render_svg
from xyzrender.types import (
    ATOM_APPEARANCE,
    BOND_APPEARANCE,
    STYLE_SOURCE,
    BondStyle,
    CellData,
    Molecule,
    RenderConfig,
    SceneState,
)
from xyzrender.utils import RigidTransform, axis_angle_matrix

VASP_FILE = STRUCTURES / "NV63.vasp"
QE_FILE = STRUCTURES / "NV63.in"
EXTXYZ_FILE = STRUCTURES / "caffeine_cell.xyz"


@pytest.fixture(scope="module")
def vasp_crystal():
    mol = load(VASP_FILE)
    assert mol.cell_data is not None
    return mol.graph, mol.cell_data


@pytest.fixture(scope="module")
def qe_crystal():
    mol = load(QE_FILE)
    assert mol.cell_data is not None
    return mol.graph, mol.cell_data


@pytest.fixture(scope="module")
def extxyz_graph():
    graph, _ = load_molecule(EXTXYZ_FILE)
    return graph


def _capture_scenes(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Spy on ``api._finish_scene`` and collect prepared scene objects."""
    finish = api._finish_scene
    prepared: list[Any] = []

    def capture(*args: Any, **kwargs: Any) -> Any:
        scene = finish(*args, **kwargs)
        prepared.append(scene)
        return scene

    monkeypatch.setattr(api, "_finish_scene", capture)
    return prepared


# ---------------------------------------------------------------------------
# I/O tests
# ---------------------------------------------------------------------------


def test_load_crystal_vasp_and_qe(vasp_crystal, qe_crystal):
    """VASP and QE files load 63 atoms and describe the same (3, 3) lattice."""
    for graph, cell_data in (vasp_crystal, qe_crystal):
        assert graph.number_of_nodes() == 63
        assert cell_data.lattice.shape == (3, 3)
    np.testing.assert_allclose(vasp_crystal[1].lattice, qe_crystal[1].lattice, atol=1e-3)


def test_crystal_images(vasp_crystal):
    """add_crystal_images produces image nodes each linked by an image_bond=True edge to a cell atom."""
    graph, cell_data = copy.deepcopy(vasp_crystal)
    n_cell = graph.number_of_nodes()
    n_added = add_crystal_images(graph, cell_data)

    assert n_added > 0, "Expected at least some image atoms"
    cell_ids = set(range(n_cell))

    for node_id, attrs in graph.nodes(data=True):
        if not attrs.get("image", False):
            continue
        # Every image atom must have at least one image_bond=True edge to a cell atom (no orphans).
        image_bonds_to_cell = [
            nb
            for nb in graph.neighbors(node_id)
            if nb in cell_ids and graph.edges[node_id, nb].get("image_bond", False)
        ]
        assert image_bonds_to_cell, (
            f"Image node {node_id} (sym={attrs['symbol']}) has no image_bond edge to a cell atom"
        )


def test_build_supercell_2x1x1(vasp_crystal):
    """build_supercell replicates atoms, preserves intra-replica edges, and adds cross-boundary bonds."""
    graph, cell_data = copy.deepcopy(vasp_crystal)
    n0 = graph.number_of_nodes()
    e0 = graph.number_of_edges()
    a = cell_data.lattice[0].copy()

    g2 = build_supercell(graph, cell_data, (2, 1, 1))
    assert g2.number_of_nodes() == 2 * n0

    # Atom 0 must have a replicated copy at +a.
    p0 = np.array(g2.nodes[0]["position"], dtype=float)
    pos_all = np.array([g2.nodes[i]["position"] for i in g2.nodes()], dtype=float)
    dists = np.linalg.norm(pos_all - (p0 + a)[None, :], axis=1)
    assert float(dists.min()) < 1e-6, "Expected a replicated atom at +a in the (2,1,1) supercell"

    # Must have at least 2x original edges (intra-replica) plus cross-boundary edges.
    assert g2.number_of_edges() >= 2 * e0
    replica0_edges = [(u, v) for u, v in g2.edges() if u < n0 and v < n0]
    assert len(replica0_edges) == e0

    cross_edges = [(u, v) for u, v in g2.edges() if (u < n0) != (v < n0)]
    assert len(cross_edges) > 0, "Expected cross-boundary bonds between replicas"


def test_build_supercell_different_axes(extxyz_graph):
    """Non-trivial supercell along different axes produces correct atom counts."""
    n0 = extxyz_graph.number_of_nodes()
    cd = CellData(lattice=np.array(extxyz_graph.graph["lattice"], dtype=float))

    for repeats, factor in [((1, 2, 1), 2), ((1, 1, 3), 3), ((2, 2, 2), 8)]:
        g2 = build_supercell(extxyz_graph, cd, repeats)
        assert g2.number_of_nodes() == factor * n0, f"repeats={repeats}"


def _reference_bonded_pairs(
    pos_a: np.ndarray,
    pos_b: np.ndarray,
    eidx_a: np.ndarray,
    eidx_b: np.ndarray,
    elem_thresh: np.ndarray,
) -> set[tuple[int, int]]:
    """All-pairs distance check (ground truth for _find_bonded_pairs tests)."""
    dists = np.linalg.norm(pos_a[:, None, :] - pos_b[None, :, :], axis=2)
    thresh_mat = elem_thresh[eidx_a[:, None], eidx_b[None, :]]
    ii, jj = np.where(dists < thresh_mat)
    return set(zip(ii.tolist(), jj.tolist(), strict=False))


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_find_bonded_pairs_spatial_hash_square_grid(seed: int):
    """_find_bonded_pairs uses the cell-list path when na * nb > 50_000 (square na == nb).

    Covers the bulk of that function: B key sort, 27-offset key lookup, repeat /
    b_order expansion, and final d² threshold filter.  Regression for MOF-scale
    cells where a broken mask broadcast raised ValueError.
    """
    rng = np.random.default_rng(seed)
    n = 240
    assert n * n > 50_000
    pos = rng.uniform(0.0, 50.0, size=(n, 3))
    elem_thresh, eidx, max_cutoff = _build_elem_thresh(["C"] * n)
    pos_a = pos + np.array([0.05, 0.0, 0.0], dtype=float)

    pairs_cell = set(_find_bonded_pairs(pos_a, pos, eidx, eidx, elem_thresh, max_cutoff))
    pairs_ref = _reference_bonded_pairs(pos_a, pos, eidx, eidx, elem_thresh)
    assert pairs_cell == pairs_ref


def test_find_bonded_pairs_spatial_hash_rectangular_na_nb():
    """Same spatial-hash branch with na != nb but na * nb still > 50_000."""
    rng = np.random.default_rng(7)
    na, nb = 300, 200
    assert na * nb > 50_000
    pos_a = rng.uniform(0.0, 40.0, size=(na, 3))
    pos_b = rng.uniform(0.0, 40.0, size=(nb, 3))
    # One (E, E) matrix for C/O pairs; indices match a=all C, b=all O.
    elem_thresh, eidx_stacked, max_cutoff = _build_elem_thresh(["C"] * na + ["O"] * nb)
    eidx_a, eidx_b = eidx_stacked[:na], eidx_stacked[na:]

    pairs_cell = set(_find_bonded_pairs(pos_a, pos_b, eidx_a, eidx_b, elem_thresh, max_cutoff))
    pairs_ref = _reference_bonded_pairs(pos_a, pos_b, eidx_a, eidx_b, elem_thresh)
    assert pairs_cell == pairs_ref


# ---------------------------------------------------------------------------
# build_supercell node ordering contract + ghost generation consistency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reverse", [False, True])
def test_build_supercell_node_ordering_matches_ids(extxyz_graph, reverse):
    """Nodes must be inserted in ascending-id order so list(graph.nodes())[:n_base]
    is the unit cell. _add_crystal_images_supercell slices that to find base positions."""
    g = extxyz_graph
    if reverse:
        ordered = nx.Graph()
        ordered.graph.update(g.graph)
        ordered.add_nodes_from(reversed(list(g.nodes(data=True))))
        ordered.add_edges_from(g.edges(data=True))
        g = ordered
    cd = CellData(lattice=np.array(g.graph["lattice"], dtype=float))

    sc = build_supercell(g, cd, (2, 2, 1))
    nodes = list(sc.nodes())
    assert nodes == sorted(nodes), "node insertion order must be ascending id"
    assert [sc.nodes[node][STYLE_SOURCE] for node in nodes] == list(g) * 4

    # Public helper output can be declared as a new primary, including without
    # a cell. Old display origins must not redirect newly bound input requests.
    for only in (None, "2,3"):
        primary = _resolve_render_molecule(Molecule(sc), unwrap=False, only=only)
        assert all(STYLE_SOURCE not in data for data in primary.graph.nodes.values())
    assert all(STYLE_SOURCE in data for data in sc.nodes.values())


def test_add_crystal_images_supercell_matches_generic():
    """Supercell-optimized and generic ghost paths must agree on a real crystal."""
    g, _ = load_molecule(STRUCTURES / "NV63_cell.xyz")
    lat = np.array(g.graph["lattice"], dtype=float)
    cd = CellData(lattice=lat)

    repeats = (2, 2, 1)
    sc_cell = CellData(lattice=lat * np.array(repeats)[:, None])

    sc_generic = build_supercell(g, cd, repeats)
    n_generic = _add_crystal_images_generic(sc_generic, sc_cell)

    sc_opt = build_supercell(g, cd, repeats)
    n_opt = _add_crystal_images_supercell(sc_opt, sc_cell, repeats, cd, g.number_of_nodes())

    assert n_opt == n_generic, f"ghost count mismatch: optimized={n_opt}, generic={n_generic}"
    assert sc_opt.number_of_nodes() == sc_generic.number_of_nodes()
    assert sc_opt.number_of_edges() == sc_generic.number_of_edges()


# ---------------------------------------------------------------------------
# Renderer tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("show_cell", "with_cell_data", "expected_edges"),
    [(True, True, 12), (False, True, 0), (True, False, 0)],
    ids=["shown", "hidden", "no-cell-data"],
)
def test_render_crystal_cell_box(vasp_crystal, show_cell, with_cell_data, expected_edges):
    """render_svg emits 12 cell-edge lines iff cell_data is present and show_cell=True."""
    graph, cell_data = vasp_crystal
    cfg = RenderConfig(show_cell=show_cell)
    state = SceneState(cell_data=cell_data) if with_cell_data else None
    svg = render_svg(graph, cfg, state=state)
    cell_lines = [ln for ln in svg.splitlines() if 'class="cell-edge"' in ln]
    assert len(cell_lines) == expected_edges


@pytest.mark.parametrize("with_images", [True, False], ids=["with-images", "no-images"])
def test_render_crystal_images_opacity(vasp_crystal, with_images):
    """Image atoms render with configured opacity; absent images emit no image opacity."""
    graph, cell_data = copy.deepcopy(vasp_crystal) if with_images else vasp_crystal
    if with_images:
        add_crystal_images(graph, cell_data)
    cfg = RenderConfig(show_cell=True, periodic_image_opacity=0.5)
    svg = render_svg(graph, cfg, state=SceneState(cell_data=cell_data))
    assert svg.startswith("<svg")
    assert "</svg>" in svg
    assert ('opacity="0.50"' in svg) is with_images


# ---------------------------------------------------------------------------
# extXYZ Lattice= tests (--cell path)
# ---------------------------------------------------------------------------


def test_extxyz_lattice_parsed(extxyz_graph):
    """extXYZ file with Lattice= stores a (3, 3) row-major lattice on graph.graph."""
    lat = np.array(extxyz_graph.graph["lattice"])
    assert lat.shape == (3, 3)
    # caffeine_cell.xyz: Lattice="14.8 0.0 0.0  0.0 16.7 0.0  -0.484 0.0 3.940"
    np.testing.assert_allclose(lat[0, 0], 14.8, atol=1e-3)
    np.testing.assert_allclose(lat[1, 1], 16.7, atol=1e-3)
    np.testing.assert_allclose(lat[2, 2], 3.940, atol=1e-3)


def test_extxyz_cell_box_renders(extxyz_graph):
    """extXYZ --cell path: CellData from graph.graph produces 12 cell edges."""
    cfg = RenderConfig(show_cell=True)
    state = SceneState(cell_data=CellData(lattice=np.array(extxyz_graph.graph["lattice"], dtype=float)))
    svg = render_svg(extxyz_graph, cfg, state=state)
    cell_lines = [ln for ln in svg.splitlines() if 'class="cell-edge"' in ln]
    assert len(cell_lines) == 12


def test_extxyz_supercell_builds(extxyz_graph):
    """Supercell expansion works for any input that carries a lattice (extXYZ)."""
    g = extxyz_graph
    lat = np.array(g.graph["lattice"], dtype=float)
    origin = np.array(g.graph.get("lattice_origin", np.zeros(3)), dtype=float)
    g2 = build_supercell(g, CellData(lattice=lat, cell_origin=origin), (2, 2, 1))
    assert g2.number_of_nodes() == 4 * g.number_of_nodes()


def test_supercell_ghosts_no_overlap(extxyz_graph):
    """Ghost atoms on a supercell must not overlap with real supercell atoms."""
    lat = np.array(extxyz_graph.graph["lattice"], dtype=float)
    cd = CellData(lattice=lat)

    repeats = (2, 1, 1)
    g2 = build_supercell(extxyz_graph, cd, repeats)
    real_pos = np.array([g2.nodes[i]["position"] for i in g2.nodes()], dtype=float)

    # Use supercell lattice for ghosts (as api.py now does)
    sc_lat = np.vstack([repeats[0] * lat[0], repeats[1] * lat[1], repeats[2] * lat[2]])
    add_crystal_images(g2, CellData(lattice=sc_lat, cell_origin=cd.cell_origin))

    # Check no ghost overlaps with any real atom
    for nid in g2.nodes():
        if not g2.nodes[nid].get("image", False):
            continue
        gpos = np.array(g2.nodes[nid]["position"], dtype=float)
        dists = np.linalg.norm(real_pos - gpos[None, :], axis=1)
        assert dists.min() > 0.1, f"Ghost {nid} at {gpos} overlaps with real atom (min dist {dists.min():.3f})"


def test_orient_hkl_cell_corotates_with_atoms(vasp_crystal):
    """hkl_view_pose + apply_view rotates lattice and cell_origin consistently and keeps 12 edges."""
    graph, cell_data = copy.deepcopy(vasp_crystal)
    lat_before = cell_data.lattice.copy()
    assert np.allclose(cell_data.cell_origin, np.zeros(3))

    cfg = RenderConfig(show_cell=True)
    apply_hkl(graph, cell_data, "100", cfg)

    assert not np.allclose(cell_data.lattice, lat_before, atol=1e-6)
    # cell_origin is rotated around the atom centroid; since the centroid is
    # not at the origin the rotated zero-origin is non-zero
    assert not np.allclose(cell_data.cell_origin, np.zeros(3), atol=1e-6), (
        f"cell_origin should be non-zero after HKL rotation (got {cell_data.cell_origin})"
    )
    svg = render_svg(graph, cfg, state=SceneState(cell_data=cell_data))
    cell_lines = [ln for ln in svg.splitlines() if 'class="cell-edge"' in ln]
    assert len(cell_lines) == 12


def test_orient_hkl_fractional_coords_preserved(vasp_crystal):
    """hkl_view_pose + apply_view preserves the fractional coordinates of all atoms."""
    graph, cell_data = copy.deepcopy(vasp_crystal)
    node_ids = list(graph.nodes())
    pos0 = np.array([graph.nodes[i]["position"] for i in node_ids], dtype=float)
    frac_before = np.linalg.solve(cell_data.lattice.T, (pos0 - cell_data.cell_origin).T).T

    apply_hkl(graph, cell_data, "111", RenderConfig())

    pos1 = np.array([graph.nodes[i]["position"] for i in node_ids], dtype=float)
    frac_after = np.linalg.solve(cell_data.lattice.T, (pos1 - cell_data.cell_origin).T).T

    np.testing.assert_allclose(
        frac_after,
        frac_before,
        atol=1e-9,
        err_msg="Fractional coordinates must be preserved after HKL orientation",
    )


def test_orient_hkl_cell_corotates_with_ghost_atoms(vasp_crystal):
    """hkl_view_pose + apply_view rotates all ghost atoms and keeps 12 cell edges."""
    graph, cell_data = copy.deepcopy(vasp_crystal)
    n_real = graph.number_of_nodes()
    add_crystal_images(graph, cell_data)
    assert graph.number_of_nodes() > n_real, "Ghost atoms must have been added"

    cfg = RenderConfig(show_cell=True, auto_orient=False)
    apply_hkl(graph, cell_data, "110", cfg)

    svg = render_svg(graph, cfg, state=SceneState(cell_data=cell_data))
    cell_lines = [ln for ln in svg.splitlines() if 'class="cell-edge"' in ln]
    assert len(cell_lines) == 12

    # COM of real atoms must be inside the cell (fractional coords in [0, 1])
    real_pos = np.array([graph.nodes[i]["position"] for i in range(n_real)], dtype=float)
    com = real_pos.mean(axis=0)
    frac = np.linalg.solve(cell_data.lattice.T, com - cell_data.cell_origin)
    assert np.all(frac > -0.5), f"COM fractional coords {frac} are far outside the cell after rotation"
    assert np.all(frac < 1.5), f"COM fractional coords {frac} are far outside the cell after rotation"


def test_rigid_transform_axis_angle_keeps_ghost_atoms_with_parent_offset():
    """After rotation, each ghost atom's offset from its source atom must equal the
    pre-rotation offset rotated by the same matrix (i.e. ghosts move rigidly with
    their source). Catches a class of bug where ghosts get treated as independent
    atoms during rotation rather than rigid extensions of their unit-cell parent."""
    # Tight periodic chain — two carbons inside a 1.5 Å cell so the
    # nearest-image bond crosses every face → guaranteed ghost atoms.
    lat = np.diag([1.5, 1.5, 1.5])
    g = make_graph(
        [("C", (0.2, 0.2, 0.2)), ("C", (0.5, 0.5, 0.5))],
        [(0, 1)],
        lattice=lat,
        lattice_origin=np.zeros(3),
    )
    _add_crystal_images_generic(g, CellData(lattice=lat.copy(), cell_origin=np.zeros(3)))

    ghosts = [n for n in g.nodes() if g.nodes[n].get("image", False)]
    if not ghosts:
        pytest.skip("Periodic chain fixture failed to produce ghost atoms")

    offsets_before = {
        gh: np.asarray(g.nodes[gh]["position"], dtype=float)
        - np.asarray(g.nodes[g.nodes[gh]["source"]]["position"], dtype=float)
        for gh in ghosts
    }

    axis = np.array([1.0, 2.0, -1.0]) / np.sqrt(6.0)
    angle = 47.0
    pos = np.array([g.nodes[n]["position"] for n in g.nodes()], dtype=float)
    centroid = pos.mean(axis=0)
    RigidTransform(axis_angle_matrix(axis, angle), centroid, centroid).apply(g, positions=pos)

    theta = np.radians(angle)
    c, s = np.cos(theta), np.sin(theta)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rot = c * np.eye(3) + s * k + (1 - c) * np.outer(axis, axis)

    for gh, off_before in offsets_before.items():
        src = g.nodes[gh]["source"]
        off_after = np.asarray(g.nodes[gh]["position"], dtype=float) - np.asarray(g.nodes[src]["position"], dtype=float)
        expected = rot @ off_before
        assert np.allclose(off_after, expected, atol=1e-9), (
            f"Ghost atom {gh} (source={src}) drifted relative to its source under rotation. "
            f"expected offset={expected.tolist()}, got={off_after.tolist()}"
        )


# ---------------------------------------------------------------------------
# unwrap_molecules (--unwrap) tests — small mock cells, no rendering
# ---------------------------------------------------------------------------

_CUBE10 = np.diag([10.0, 10.0, 10.0])


def test_unwrap_reassembles_split_molecule():
    """A diatomic split across the x boundary is reassembled to its true bond."""
    # Atoms at x=0.2 and x=9.8: in-cell gap is 9.6 Å, but the image at -0.2 is
    # 0.4 Å from atom 0, so they are one molecule split across the boundary.
    g = make_graph([("Cl", (0.2, 5.0, 5.0)), ("Cl", (9.8, 5.0, 5.0))])
    unwrap_molecules(g, CellData(lattice=_CUBE10))

    bond = np.linalg.norm(np.subtract(g.nodes[0]["position"], g.nodes[1]["position"]))
    assert bond == pytest.approx(0.4, abs=1e-6)
    assert g.has_edge(0, 1)  # cross-boundary bond recorded for the renderer


def test_unwrap_anchors_at_majority_position():
    """The majority of atoms stay put; only the minority (wrapped) atom moves.

    Two atoms sit near the far x face (9.6, 9.9); one is wrapped to 0.2. Anchoring
    keeps the majority in place and moves the wrapped atom out to 10.2 — this is
    modal-shift anchoring, not a centre-of-mass wrap.
    """
    g = make_graph([("Cl", (9.6, 5.0, 5.0)), ("Cl", (9.9, 5.0, 5.0)), ("Cl", (0.2, 5.0, 5.0))], [(0, 1)])
    unwrap_molecules(g, CellData(lattice=_CUBE10))

    assert g.nodes[0]["position"][0] == pytest.approx(9.6, abs=1e-6)
    assert g.nodes[1]["position"][0] == pytest.approx(9.9, abs=1e-6)
    assert g.nodes[2]["position"][0] == pytest.approx(10.2, abs=1e-6)
    assert g.has_edge(1, 2)


@pytest.mark.parametrize(
    ("atoms", "edges"),
    [
        ([("Cl", (4.9, 5.0, 5.0)), ("Cl", (5.3, 5.0, 5.0))], [(0, 1)]),
        ([("Na", (1.0, 1.0, 1.0)), ("Cl", (5.0, 5.0, 5.0))], []),
    ],
    ids=["already-whole", "disconnected"],
)
def test_unwrap_noop(atoms, edges):
    """Contiguous in-cell molecules and disconnected atoms are left unchanged."""
    g = make_graph(atoms, edges)
    pos0 = {n: g.nodes[n]["position"] for n in g.nodes()}
    unwrap_molecules(g, CellData(lattice=_CUBE10))

    assert g.number_of_edges() == len(edges)
    for n in g.nodes():
        assert np.allclose(g.nodes[n]["position"], pos0[n])


def test_unwrap_framework_is_noop_and_warns(caplog):
    """A fully-connected periodic network (1D chain bonding to its own image) is
    detected as a framework: positions unchanged, no edges added, warning logged."""
    # Cell edge 2 Å along x: atom 1 bonds atom 0's +x image → infinite chain.
    lat = np.diag([2.0, 20.0, 20.0])
    g = make_graph([("C", (0.0, 0.0, 0.0)), ("C", (1.0, 0.0, 0.0))], [(0, 1)])
    pos0 = {n: g.nodes[n]["position"] for n in g.nodes()}

    with caplog.at_level(logging.WARNING, logger="xyzrender.crystal"):
        unwrap_molecules(g, CellData(lattice=lat))

    assert g.number_of_edges() == 1  # no image bonds added
    for n in g.nodes():
        assert np.allclose(g.nodes[n]["position"], pos0[n])
    assert any("periodic" in rec.message for rec in caplog.records)


@pytest.mark.parametrize(("repeats", "reverse"), [((1, 1, 1), False), ((2, 1, 1), False), ((2, 1, 1), True)])
@pytest.mark.parametrize("filtered", [False, True])
def test_periodic_copies_inherit_source_appearance(monkeypatch, repeats, reverse, filtered):
    """Source requests survive filtering, replication and periodic ghosting."""
    graph = nx.Graph()
    atoms = [("C", (0.2, 3.0, 2.0)), ("C", (2.8, 3.5, 2.0)), ("H", (0.3, 3.9, 2.0))]
    if filtered:
        atoms.insert(0, ("N", (1.5, 6.0, 3.0)))
    entries = list(enumerate(atoms))
    for node, (symbol, position) in reversed(entries) if reverse else entries:
        graph.add_node(node, symbol=symbol, position=position, source="external metadata")
    first = 2 if filtered else 1
    graph.add_edge(first - 1, first + 1, bond_order=1.0)
    lattice = np.diag([3.0, 8.0, 8.0])
    graph.graph.update(lattice=lattice, lattice_origin=np.zeros(3))
    molecule = Molecule(graph, cell_data=CellData(lattice=lattice))
    region = build_config("flat", atom_scale=1.3, atom_stroke_width=3.0)
    prepared = _capture_scenes(monkeypatch)
    svg = str(
        render(
            molecule,
            config="flat",
            only="2-4" if filtered else None,
            supercell=repeats,
            ghosts=True,
            axes=False,
            no_cell=True,
            orient=False,
            cmap={first: -1.0, first + 1: 1.0},
            cmap_palette="coolwarm",
            atom_opacity={first: 0.2, first + 1: 0.75},
            regions=[(str(first), region)],
            hy=[first + 2],
            glow=str(first),
            vdw=[first],
            radius_scale=[(str(first), 1.7)],
            ts_bonds=[(first, first + 2)],
            highlight=[(str(first + 1), "#22cc55")],
        )
    )
    scene = prepared[0]
    assert svg.startswith("<svg")
    assert len(scene.model.graph) == 3 * repeats[0] + 2
    assert sum(bool(data.get("image")) for _, data in scene.model.graph.nodes(data=True)) == 2
    primary = {
        round(data["position"][0], 1): data[ATOM_APPEARANCE]
        for _, data in scene.model.graph.nodes(data=True)
        if not data.get("image") and 0 <= data["position"][0] < 3
    }
    bases = [primary[x] for x in (0.2, 2.8)]
    assert [atom.color.hex for atom in bases] == ["#b40426", "#22cc55"]
    assert [atom.opacity for atom in bases] == [0.2, 0.75]
    assert bases[0].atom_scale == 1.3
    assert bases[0].stroke_width == 3.0
    assert np.isclose(bases[0].radius / bases[1].radius, (1.3 * 1.7) / bases[1].atom_scale)
    for _node, data in scene.model.graph.nodes(data=True):
        atom = data[ATOM_APPEARANCE]
        if data["symbol"] == "H":
            assert not atom.hidden
            continue
        # Coordinates identify the physical atom, independently of relabeling.
        source = 0 if np.isclose(data["position"][0] % 3, 0.2) else 1
        base = bases[source]
        assert atom.glow is (source == 0)
        assert atom.vdw is (source == 0)
        assert atom.color == base.color
        assert atom.atom_scale == base.atom_scale
        assert atom.stroke_width == base.stroke_width
        assert np.isclose(atom.radius, base.radius)
        assert np.isclose(atom.vdw_radius, base.vdw_radius)
        assert atom.opacity == (min(0.5, base.opacity) if data.get("image") else base.opacity)

    first_src = next(
        data.get(STYLE_SOURCE, node)
        for node, data in scene.model.graph.nodes(data=True)
        if not data.get("image") and np.isclose(data["position"][0], 0.2)
    )
    h_src = next(
        data.get(STYLE_SOURCE, node) for node, data in scene.model.graph.nodes(data=True) if data["symbol"] == "H"
    )
    ts_source_pair = {first_src, h_src}
    ch_bonds = [
        (
            {
                scene.model.graph.nodes[u].get(STYLE_SOURCE, u),
                scene.model.graph.nodes[v].get(STYLE_SOURCE, v),
            },
            edge[BOND_APPEARANCE],
        )
        for u, v, edge in scene.model.graph.edges(data=True)
        if {scene.model.graph.nodes[u]["symbol"], scene.model.graph.nodes[v]["symbol"]} == {"C", "H"}
    ]
    assert sum(pair == ts_source_pair for pair, _ in ch_bonds) >= repeats[0]
    for pair, bond in ch_bonds:
        assert bond.style == (BondStyle.DASHED if pair == ts_source_pair else BondStyle.SOLID)


def test_periodic_copies_inherit_bond_cmap(monkeypatch):
    """bond_cmap colors carry across supercell replicas via STYLE_SOURCE."""
    lattice = np.diag([3.0, 8.0, 8.0])
    graph = make_graph(
        [("C", (0.2, 3.0, 2.0)), ("H", (0.3, 3.9, 2.0))],
        [(0, 1)],
        lattice=lattice,
        lattice_origin=np.zeros(3),
    )
    molecule = Molecule(graph, cell_data=CellData(lattice=lattice))
    prepared = _capture_scenes(monkeypatch)
    render(
        molecule,
        config="flat",
        supercell=(2, 1, 1),
        ghosts=False,
        axes=False,
        no_cell=True,
        orient=False,
        bond_cmap={(1, 2): 1.0},
        cmap_range=(0.0, 1.0),
    )
    bonds = [edge[BOND_APPEARANCE] for _, _, edge in prepared[0].model.graph.edges(data=True)]
    assert len(bonds) == 2
    assert bonds[0].color is not None
    assert bonds[0].color == bonds[1].color

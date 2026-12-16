"""Cross-cutting orientation invariants.

System-wide invariants for orient / lattice / PCA that span multiple modules.
Feature-level orientation tests live with their feature (test_gif.py,
test_crystal.py, test_overlay.py, test_api.py).
"""

from __future__ import annotations

import copy
import re
from unittest.mock import patch

import networkx as nx
import numpy as np
import pytest

from tests.conftest import STRUCTURES
from xyzrender import load, render, render_gif
from xyzrender.align import prepare_view
from xyzrender.types import CellData, Molecule, RenderConfig
from xyzrender.utils import pca_matrix, pca_orient

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_periodic_graph() -> tuple[nx.Graph, np.ndarray, np.ndarray]:
    """3-atom triclinic graph with a non-zero lattice origin.

    Returns ``(graph, lattice, origin)`` so callers can recompute fractional
    coords after a rotation.
    """
    g = nx.Graph()
    lattice = np.array([[5.0, 0.0, 0.0], [1.0, 5.0, 0.0], [0.5, 0.3, 4.5]], dtype=float)
    origin = np.array([0.2, -0.1, 0.05], dtype=float)
    frac = np.array(
        [[0.10, 0.25, 0.40], [0.60, 0.55, 0.30], [0.30, 0.80, 0.70]],
        dtype=float,
    )
    cart = frac @ lattice + origin
    for i, (s, p) in enumerate(zip(["C", "O", "N"], cart, strict=True)):
        g.add_node(i, symbol=s, position=tuple(p.tolist()))
    g.add_edges_from([(0, 1), (1, 2)])
    g.graph["lattice"] = lattice.copy()
    g.graph["lattice_origin"] = origin.copy()
    return g, lattice, origin


def _positions(graph: nx.Graph) -> np.ndarray:
    return np.array([graph.nodes[n]["position"] for n in graph.nodes()], dtype=float)


# ---------------------------------------------------------------------------
# PCA primitives
# ---------------------------------------------------------------------------


def test_pca_orient_double_application_stable():
    """After one PCA orient the variance axes are already aligned; applying
    PCA again must give back the same positions (up to per-axis sign)."""
    rng = np.random.default_rng(0)
    pos = rng.standard_normal((20, 3)) * np.array([4.0, 2.0, 0.5])
    once = pca_orient(pos)
    twice = pca_orient(once)
    assert np.allclose(np.abs(twice), np.abs(once), atol=1e-9)


def test_pca_matrix_and_pca_orient_agree():
    """``pca_matrix(pos)`` and ``pca_orient(pos, return_matrix=True)`` must
    return the same rotation, so callers can mix the two primitives safely."""
    rng = np.random.default_rng(1)
    pos = rng.standard_normal((10, 3)) * np.array([3.0, 1.5, 0.5])
    vt_only = pca_matrix(pos)
    _, vt_with_orient = pca_orient(pos, return_matrix=True)
    assert np.allclose(vt_only, vt_with_orient, atol=1e-9)


def test_priority_pairs_use_full_rows_and_graph_identity():
    """Graph node pairs bind to full position rows before the masked PCA fit."""
    pos = np.array(
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 5.0]],
        dtype=float,
    )
    out_no_pp = pca_orient(pos)
    out_with_pp = pca_orient(pos, priority_pairs=[(0, 3)])
    assert not np.allclose(out_no_pp, out_with_pp, atol=1e-6)
    positions = np.insert(pos, 1, [20.0, 40.0, 70.0], axis=0)
    real_nodes = [0, 2, 3, 4]
    for shared_view in (False, True):
        for order in ((0, 1, 2, 3, 4), (4, 2, 1, 0, 3)):
            graph = nx.Graph()
            graph.add_nodes_from(
                (node, {"symbol": "*" if node == 1 else "C", "position": positions[node]}) for node in order
            )
            graph.add_edge(0, 4, TS=True)
            model = Molecule(graph)
            if shared_view:
                prepare_view(model, RenderConfig(auto_orient=True))
            else:
                model.orient(priority_pairs=[(0, 4)])
            actual = np.array([graph.nodes[node]["position"] for node in real_nodes])
            # An undirected TS edge can reverse; PCA axis signs may follow it.
            np.testing.assert_allclose(np.abs(actual), np.abs(out_with_pp), atol=1e-10)
            assert abs(actual[-1, 1] - actual[0, 1]) < 1e-10
            assert list(graph) == list(order)


# ---------------------------------------------------------------------------
# Molecule.orient() — the canonical orientation method
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_cell", [False, True])
@pytest.mark.parametrize("saved_camera", [False, True])
def test_molecule_pose_preserves_fractional_coordinates(with_cell, saved_camera):
    """PCA and saved cameras keep atoms and both lattice stores in one frame."""
    graph, lattice, origin = _build_periodic_graph()
    fractional = (_positions(graph) - origin) @ np.linalg.inv(lattice)
    cell = CellData(lattice=lattice.copy(), cell_origin=origin.copy()) if with_cell else None
    mol = Molecule(graph=graph, cell_data=cell)
    if saved_camera:
        mol._apply_camera(np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
    else:
        mol.orient()
    after = (_positions(graph) - graph.graph["lattice_origin"]) @ np.linalg.inv(graph.graph["lattice"])
    assert np.allclose(after, fractional, atol=1e-9)
    if cell is not None:
        assert np.array_equal(cell.lattice, graph.graph["lattice"])
        assert np.array_equal(cell.cell_origin, graph.graph["lattice_origin"])


def test_molecule_orient_syncs_lattice_storage_locations():
    """``cell_data.lattice`` and ``graph.graph['lattice']`` must agree after orient."""
    graph, lat0, _ = _build_periodic_graph()
    mol = Molecule(graph=graph, cell_data=CellData(lattice=lat0.copy()))

    mol.orient()
    assert mol.cell_data is not None
    assert np.allclose(
        np.asarray(mol.cell_data.lattice, dtype=float),
        np.asarray(mol.graph.graph["lattice"], dtype=float),
        atol=1e-12,
    )


def test_molecule_orient_centers_atoms_at_origin():
    """Atoms are written back centred at the origin (mean = 0)."""
    graph, _, _ = _build_periodic_graph()
    mol = Molecule(graph=graph)
    mol.orient()

    centroid_after = _positions(mol.graph).mean(axis=0)
    assert np.allclose(centroid_after, np.zeros(3), atol=1e-9)


def test_molecule_orient_with_tilt_changes_z():
    """``tilt_degrees=-30`` applies an extra x-axis rotation after PCA: x is preserved, z is not."""
    graph_a, _, _ = _build_periodic_graph()
    graph_b, _, _ = _build_periodic_graph()
    Molecule(graph=graph_a).orient(tilt_degrees=None)
    Molecule(graph=graph_b).orient(tilt_degrees=-30.0)

    pos_a = _positions(graph_a)
    pos_b = _positions(graph_b)
    assert np.allclose(pos_a[:, 0], pos_b[:, 0], atol=1e-9)
    assert not np.allclose(pos_a[:, 2], pos_b[:, 2], atol=1e-6)


def test_molecule_orient_is_idempotent():
    """Second ``orient()`` is a no-op once ``mol.oriented`` is True."""
    graph, lat0, _ = _build_periodic_graph()
    mol = Molecule(graph=graph, cell_data=CellData(lattice=lat0.copy()))

    mol.orient()
    assert mol.lattice is not None
    pos_first = _positions(mol.graph)
    lat_first = mol.lattice.copy()

    mol.orient()
    assert np.allclose(_positions(mol.graph), pos_first, atol=1e-12)
    assert np.allclose(mol.lattice, lat_first, atol=1e-12)


def test_molecule_orient_force_reorients():
    """``force=True`` overrides the idempotence check."""
    graph, _, _ = _build_periodic_graph()
    mol = Molecule(graph=graph, oriented=True)
    pos_before = _positions(mol.graph)

    mol.orient()
    assert np.allclose(_positions(mol.graph), pos_before, atol=1e-12)

    mol.orient(force=True)
    assert not np.allclose(_positions(mol.graph), pos_before, atol=1e-3)


def test_molecule_copy_isolates_mutations():
    """``mol.copy()`` deep-copies graph and cell_data so orienting the copy does not leak back."""
    graph, lat0, _ = _build_periodic_graph()
    mol = Molecule(graph=graph, cell_data=CellData(lattice=lat0.copy()))
    assert mol.lattice is not None
    pos_orig = _positions(mol.graph)
    lat_orig = mol.lattice.copy()

    mol.copy().orient()

    assert np.allclose(_positions(mol.graph), pos_orig, atol=1e-12)
    assert np.allclose(mol.lattice, lat_orig, atol=1e-12)


# ---------------------------------------------------------------------------
# render() — orient state contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("orient", [None, False, True])
@pytest.mark.parametrize("surface", [False, True])
def test_render_resolves_view_request_before_drawing(orient, surface):
    """Known views survive omission; an explicit automatic request applies."""
    mol = load(STRUCTURES / "caffeine_dens.cube")
    mol._apply_camera(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    before = _positions(mol.graph)

    with patch("xyzrender.renderer._paint_svg", return_value="<svg />") as painter:
        render(mol, dens=surface, orient=orient)

    expected = pca_orient(before) if orient else before
    np.testing.assert_allclose(_positions(painter.call_args.args[0].graph), expected, atol=1e-10)
    np.testing.assert_array_equal(_positions(mol.graph), before)
    assert mol.oriented


def test_render_does_not_mutate_caller_molecule_graph(caffeine):
    """render() deep-copies at entry so PCA/ghost additions never leak back to caller's mol."""
    pos_before = _positions(caffeine.graph).copy()
    render(caffeine)
    assert np.allclose(_positions(caffeine.graph), pos_before, atol=1e-12)


# ---------------------------------------------------------------------------
# Integration: static render vs GIF frame 0 (full pipeline, ~0.5s each).
# Covers applicable surface/overlay view policies through actual consumers.
# ---------------------------------------------------------------------------

_CIRCLE_CXY = re.compile(r'<circle\s+cx="([\d.\-]+)"\s+cy="([\d.\-]+)"')


def _atom_xy(svg: str) -> np.ndarray:
    return np.array([(float(x), float(y)) for x, y in _CIRCLE_CXY.findall(svg)], dtype=float)


def _normalise_layout(xy: np.ndarray) -> np.ndarray:
    """Centre on centroid, scale so max-norm = 1, sort lexicographically.

    Invariant to viewport translation + uniform scale (static auto-fit vs
    GIF bounding-sphere) and to SVG draw order (z-sort tie-breaking).
    """
    centred = xy - xy.mean(axis=0)
    scale = float(np.linalg.norm(centred, axis=1).max())
    normed = centred / max(scale, 1e-12)
    return normed[np.lexsort((normed[:, 1], normed[:, 0]))]


def _capture_gif_frame_svg(molecule: str | Molecule, tmp_path, **render_gif_kw) -> str:
    """Render a 1-frame rotation GIF and capture the frame SVG before PNG conversion."""
    captured: list[str] = []

    def _capture(svg: str, *, size=None, fit_viewbox=False, **kwargs):
        captured.append(svg)
        return b""

    def _serial(_pool, worker, items, total):
        results = [None] * total
        for item in items:
            owned_worker, owned_item = copy.deepcopy((worker, item))
            idx, value = owned_worker(owned_item)
            results[idx] = value
        return results

    with (
        patch("xyzrender.gif.svg_to_png_bytes", side_effect=_capture),
        patch("xyzrender.gif._collect_jobs", side_effect=_serial),
        patch("xyzrender.gif._stitch_gif", lambda *a, **kw: None),
    ):
        render_gif(molecule, gif_rot="y", rot_frames=1, output=str(tmp_path / "unused.gif"), **render_gif_kw)
    assert captured, "no SVG captured from GIF frame 0"
    return captured[0]


def _assert_static_matches_gif_frame0(molecule: str | Molecule, tmp_path, **kw) -> None:
    static_svg = str(render(molecule, **kw))
    frame_svg = _capture_gif_frame_svg(molecule, tmp_path, **kw)
    s = _normalise_layout(_atom_xy(static_svg))
    f = _normalise_layout(_atom_xy(frame_svg))
    assert s.shape == f.shape, f"atom count differs: static={s.shape}, frame={f.shape}"
    diff = float(np.abs(s - f).max())
    assert diff < 1e-3, f"static / GIF-frame-0 atom layout diverged (max diff {diff:.4g})"


def test_integration_static_matches_gif_frame0_mo_surface(tmp_path):
    """MO surface with -30° tilt applies identically in static render and GIF frame 0."""
    _assert_static_matches_gif_frame0(str(STRUCTURES / "caffeine_homo.cube"), tmp_path, mo=True)


def test_integration_static_matches_gif_frame0_dens_surface(tmp_path):
    """An explicit new view is shared by static and GIF surface consumers."""
    mol = load(STRUCTURES / "caffeine_dens.cube")
    mol._apply_camera(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    _assert_static_matches_gif_frame0(mol, tmp_path, dens=True, orient=True)


def test_integration_static_matches_gif_frame0_overlay_with_align_atoms(tmp_path):
    """Overlay + ``align_atoms`` (Kabsch alignment) applies identically in static and GIF."""
    main = str(STRUCTURES / "caffeine.xyz")
    _assert_static_matches_gif_frame0(main, tmp_path, overlay=main, align_atoms=[1, 2, 3])


def test_integration_static_matches_gif_frame0_overlay_auto_path(tmp_path):
    """Overlay with auto MCS/best-fit uses base's pre-merge PCA in both static and GIF."""
    _assert_static_matches_gif_frame0(
        str(STRUCTURES / "benzene.xyz"), tmp_path, overlay=str(STRUCTURES / "caffeine.xyz")
    )

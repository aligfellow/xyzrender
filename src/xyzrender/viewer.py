"""Interactive viewer integration for xyzrender.

Provides :func:`rotate_with_viewer` which opens the molecule in an
interactive viewer (vmol or ASE GUI), lets the user rotate it, then reads
back the new coordinates so subsequent rendering uses the chosen orientation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeAlias

import numpy as np

from xyzrender.utils import RigidTransform

if TYPE_CHECKING:
    import networkx as nx
    from vmol import Vmol

    from xyzrender.config import RenderConfig
    from xyzrender.types import CellData

_Atoms: TypeAlias = list[tuple[str, tuple[float, float, float]]]


def rotate_with_viewer(
    graph: nx.Graph,
    backend: str = "vmol",
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[None, None, None]:
    """Open graph in an interactive viewer for rotation, update positions in-place.

    Writes a temp XYZ from current positions, launches the viewer, and reads
    back the rotated coordinates.  All edge attributes (TS labels, bond orders,
    etc.) are preserved.  If the graph has a lattice, it is rotated by the same
    transformation and the cell origin is updated accordingly.

    Parameters
    ----------
    graph:
        Molecular graph whose node positions are updated in-place.
    backend:
        Viewer backend to use: ``"vmol"`` (default) or ``"ase"``.

    Returns
    -------
    tuple of (rot, c1, c2) : (ndarray, ndarray, ndarray)
        Kabsch rotation matrix and centroid before/after rotation (in Å).
        Returns ``(None, None, None)`` if the user quit without confirming.
    """
    import logging

    logger = logging.getLogger(__name__)

    all_nodes = list(graph.nodes())
    real_nodes = [node for node in all_nodes if graph.nodes[node].get("symbol") != "*"]
    dummy_nodes = [node for node in all_nodes if graph.nodes[node].get("symbol") == "*"]
    if not real_nodes:
        logger.warning("No non-dummy atoms to orient in viewer.")
        return None, None, None
    symbols = [graph.nodes[node]["symbol"] for node in real_nodes]
    orig_pos = np.array([graph.nodes[node]["position"] for node in real_nodes], dtype=float)
    lattice = graph.graph.get("lattice")

    atoms: _Atoms = list(zip(symbols, [tuple(row) for row in orig_pos], strict=True))

    if backend == "ase":
        rotated_text = _run_ase_viewer(atoms, lattice=lattice)
    else:
        try:
            from vmol import vmol as viewer
        except ImportError:
            msg = "Interactive viewer requires vmol: `pip install xyzrender[v]` or pip install vmol"
            raise ImportError(msg) from None
        logger.info("Using viewer: %s", viewer)
        rotated_text = _run_viewer_with_atoms(viewer, atoms, lattice=lattice)

    if not rotated_text or not rotated_text.strip():
        logger.warning("No output from viewer.")
        return None, None, None

    # Extract rotation matrix (rot:r00,r01,...,r22) emitted by both backends
    # and strip any verbose rotation lines so _parse_auto sees clean XYZ.
    rot = None
    xyz_lines: list[str] = []
    for line in rotated_text.splitlines():
        if line.startswith("rot:"):
            vals = [float(v) for v in line[4:].split(",")]
            rot = np.array(vals, dtype=float).reshape(3, 3)
        elif line.startswith("rotation>"):
            continue  # skip verbose rotation lines
        else:
            xyz_lines.append(line)

    from xyzrender.readers import _parse_auto

    rotated_atoms = _parse_auto("\n".join(xyz_lines))
    if not rotated_atoms or len(rotated_atoms) != len(real_nodes):
        logger.warning("Could not parse viewer output.")
        return None, None, None

    new_pos = np.array([pos for _sym, pos in rotated_atoms], dtype=float)
    for idx, node in enumerate(real_nodes):
        graph.nodes[node]["position"] = tuple(new_pos[idx])

    if rot is None:
        logger.warning("No rotation matrix from viewer.")
        return None, None, None

    c1 = orig_pos.mean(axis=0)
    c2 = new_pos.mean(axis=0)

    # Check if the viewer applied cell wrapping (atoms moved relative to
    # each other, not just rotated).
    pose = RigidTransform(rot, c1, c2)
    if dummy_nodes:
        dummy_pos = pose.points(np.array([graph.nodes[node]["position"] for node in dummy_nodes], dtype=float))
        for idx, node in enumerate(dummy_nodes):
            graph.nodes[node]["position"] = tuple(dummy_pos[idx])
    rotated_orig = pose.points(orig_pos)
    rmsd = float(np.sqrt(np.mean(np.sum((new_pos - rotated_orig) ** 2, axis=1))))
    wrapped = rmsd > 0.1

    # Viewer coordinates may be wrapped; apply its known pose only to the cell.
    pose.apply_lattice(graph)

    if wrapped:
        logger.info("Cell wrapping detected (RMSD=%.3f Å), rebuilding bonds", rmsd)
        from xyzgraph import build_graph as _build_graph

        new_graph = _build_graph(
            list(zip(symbols, [tuple(row) for row in new_pos], strict=True)),
            charge=0,
            multiplicity=None,
            kekule=False,
            quick=True,
        )
        real_set = set(real_nodes)
        graph.remove_edges_from([(u, v) for u, v in list(graph.edges()) if u in real_set and v in real_set])
        graph.add_edges_from((real_nodes[u], real_nodes[v], data) for u, v, data in new_graph.edges(data=True))

        # Recompute derived '*' centroid nodes (NCI/haptic) from wrapped member positions.
        centroid_sites = {
            **graph.graph.get("nci_centroid_sites", {}),
            **graph.graph.get("haptic_centroid_sites", {}),
        }
        for node in dummy_nodes:
            members = centroid_sites.get(node)
            if members and all(m in graph for m in members):
                member_pos = np.array([graph.nodes[m]["position"] for m in members], dtype=float)
                graph.nodes[node]["position"] = tuple(member_pos.mean(axis=0))

    return rot, c1, c2


def orient_hkl_to_view(graph: nx.Graph, cell_data: "CellData", axis_str: str, cfg: "RenderConfig") -> None:
    """Rotate *graph* and *cell_data* so that the [hkl] direction points along +z.

    Parameters
    ----------
    graph:
        Molecular graph whose node positions are updated in-place.
    cell_data:
        Crystal cell data whose lattice and origin are updated in-place.
    axis_str:
        3-digit Miller index string, optionally prefixed with ``-`` (e.g. ``'111'``, ``'-110'``).
    cfg:
        Render configuration object.

    Raises
    ------
    ValueError
        If *axis_str* is not a valid 3-digit Miller index or resolves to a zero vector.
    """
    from xyzrender.align import hkl_view_pose

    pose = hkl_view_pose(graph, cell_data, axis_str)
    pose.apply(graph, cell_data)
    if hasattr(cfg, "vectors"):
        for vec in cfg.vectors:
            vec.vector, vec.origin = pose.directions(vec.vector), pose.points(vec.origin)


def _run_ase_viewer(atoms: _Atoms, lattice: np.ndarray | None = None) -> str:
    r"""Open ASE GUI in-process and return vmol-compatible rotation output.

    Parameters
    ----------
    atoms:
        List of ``(symbol, (x, y, z))`` tuples.
    lattice:
        Optional ``(3, 3)`` lattice matrix.  When provided, the periodic cell
        is shown in ASE GUI.

    Returns
    -------
    str
        ``rot:<9 floats>\\n<XYZ block>`` matching vmol output format.
        Returns ``""`` only if ``gui.axes`` is inaccessible after the window
        closes (should not occur in normal use).
    """
    try:
        from ase import Atoms as AseAtoms
        from ase.gui.gui import GUI
        from ase.gui.images import Images
    except ImportError as exc:
        msg = "ASE GUI viewer requires ase: `pip install ase` or `pip install xyzrender[cif]`"
        raise ImportError(msg) from exc

    symbols = [s for s, _ in atoms]
    positions = [list(p) for _, p in atoms]
    ase_atoms = AseAtoms(symbols=symbols, positions=positions)

    if lattice is not None:
        ase_atoms.cell = np.asarray(lattice, dtype=float)
        ase_atoms.pbc = True

    gui = GUI(Images([ase_atoms]))
    gui.run()  # blocks until user closes the window

    try:
        axes = gui.axes  # 3x3: screen_coords = world_coords @ axes
    except AttributeError:
        return ""

    pos = ase_atoms.positions
    centroid = pos.mean(axis=0)
    new_pos = RigidTransform(axes.T, centroid, centroid).points(pos)

    # vmol convention: new_pos = (rot @ (orig - c1).T).T + c2
    # => rot = axes.T
    rot = axes.T
    lines = ["rot:" + ",".join(f"{v:.10f}" for v in rot.flatten())]
    lines.append(str(len(atoms)))
    lines.append("xyzrender ase-gui")
    for (sym, _), p in zip(atoms, new_pos, strict=True):
        lines.append(f"{sym} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}")
    return "\n".join(lines)


def _run_viewer(viewer: Vmol, mol: dict, extra_args: list[str] | None = None) -> str:
    """Launch v on an input mol and capture stdout."""
    return viewer.capture(mols=mol, args=(extra_args or []))


def _run_viewer_with_atoms(viewer: Vmol, atoms: _Atoms, lattice: np.ndarray | None = None) -> str:
    """Launch v and capture stdout.

    If *lattice* is a diagonal (orthogonal) box, passes ``cell:b{a},{b},{c}``
    to v so the cell frame is shown in the viewer too.

    Parameters
    ----------
    viewer:
        v-viewer instance.
    atoms:
        List of ``(symbol, (x, y, z))`` tuples.
    lattice:
        Optional ``(3, 3)`` lattice matrix to pass as a cell argument.

    Returns
    -------
    str
        Captured stdout from the viewer.
    """
    q, r = zip(*atoms, strict=True)
    mol = {"q": q, "r": r, "name": "Rotate molecule with mouse / arrows and press q / Esc to confirm"}

    # print rotation matrix (u) then coordinates (z) before exiting
    extra: list[str] = ["exitcom:uz", "colors:cpk"]

    if lattice is not None:
        # v accepts the 3x3 matrix as 9 comma-separated values
        flat = lattice.flatten()
        extra.append("cell:" + ",".join(f"{v:.6f}" for v in flat))
    return _run_viewer(viewer, mol, extra)

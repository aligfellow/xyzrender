"""High-level Python API for xyzrender.

Typical usage in a Jupyter notebook::

    from xyzrender import load, render, render_gif

    mol = load("mol.xyz")
    render(mol)  # displays inline in Jupyter
    render(mol, hy=True)  # show all hydrogens
    render(mol, atom_scale=1.5, bond_width=8)
    render(mol, mo=True, iso=0.05)  # MO surface (mol loaded from .cube)
    render(mol, nci="grad.cube")  # NCI surface

    # Short-form path string (loads with defaults):
    render("mol.xyz")

    # Reuse a style config:
    cfg = build_config("flat", atom_scale=1.5)
    render(mol1, config=cfg)
    render(mol2, config=cfg)

For GIFs use :func:`render_gif`::

    render_gif("mol.xyz", gif_rot="y")
    render_gif("trajectory.xyz", gif_trj=True)
    render_gif("ts.xyz", gif_ts=True)
    render_gif("frequency.out", gif_vib=7, vib_scale=1.5)
"""

from __future__ import annotations

import copy
import logging
from dataclasses import replace
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import networkx as nx
import numpy as np

from xyzrender.cmap import validate_cmap_selection
from xyzrender.colors import resolve_color
from xyzrender.config import SurfaceOverrides, validate_gradient
from xyzrender.types import (
    EnsembleFrames,
    GIFResult,
    Molecule,
    OverlayConfig,
    RenderConfig,
    SourceFrame,
    SourceInput,
    SVGResult,
)
from xyzrender.utils import RigidTransform, parse_atom_indices

if TYPE_CHECKING:
    import os

    from xyzrender.cube import CubeData
    from xyzrender.types import CellData, VectorArrow


logger = logging.getLogger(__name__)

_ORIGINAL_INDEX_ATTR = "_xyzrender_original_index"
_AtomSelector = str | list[int]


# ---------------------------------------------------------------------------
# Public API functions
# ---------------------------------------------------------------------------


def load(
    molecule: "str | os.PathLike | Any",
    *,
    smiles: bool = False,
    charge: int = 0,
    multiplicity: int | None = None,
    kekule: bool = False,
    rebuild: bool = False,
    mol_frame: int = 0,
    ts_detect: bool = False,
    ts_frame: int = 0,
    nci_detect: bool | str | list[str] = False,
    cell: bool = False,
    quick: bool = False,
    bohr: bool | None = None,
    camera: bool = True,
    # --- Ensemble (multi-frame trajectory) ---
    ensemble: bool = False,
    reference_frame: int = 0,
    max_frames: int | None = None,
    align_atoms: str | list[int] | None = None,
    ensemble_color: str | list[str] | None = None,
    ensemble_opacity: float | None = None,
    auto_align: bool = True,
    reference_mol: Molecule | None = None,
) -> Molecule:
    """Load a molecule from file, SMILES string, or RDKit Mol and return a :class:`Molecule`.

    Parameters
    ----------
    molecule:
        Path to the input file, a SMILES string when *smiles* is ``True``, or
        an RDKit ``Mol`` with embedded conformers.
        Supported extensions: ``.xyz``, ``.cube``, ``.cub``, ``.mol``, ``.sdf``,
        ``.mol2``, ``.pdb``, ``.smi``, ``.cif``, ``.cjson``, and any QM output
        supported by cclib.
    smiles:
        Treat *molecule* as a SMILES string and generate 3-D geometry.
    charge:
        Formal molecular charge (0 = read from file when available).
    multiplicity:
        Spin multiplicity (``None`` = read from file).
    kekule:
        Convert aromatic bonds to alternating single/double (Kekulé form).
    rebuild:
        Force xyzgraph distance-based bond detection even when the file
        provides explicit connectivity.  When used with ``ensemble=True``,
        each frame's graph is rebuilt independently (for trajectories where
        bonding changes between frames).
    mol_frame:
        Zero-based frame index for multi-record SDF files and CJSON
        ``3dSets`` coordinate sets.
    camera:
        Honour a camera saved in the file (CJSON ``properties.modelView``,
        written by Avogadro) by rotating the molecule into that view and
        skipping PCA auto-orientation.  Set ``False`` to keep the file's raw
        coordinate frame.  Only the orientation is reproduced — xyzrender
        renders orthographically, so a perspective projection is not.
    ts_detect:
        Run graphRC transition-state detection (requires ``xyzrender[ts]``).
    ts_frame:
        Reference frame index for TS detection in multi-frame files.
    nci_detect:
        Detect non-covalent interactions with xyzgraph after loading.
        ``True`` selects all interactions; an exact type/group name or list
        selects only those interactions.  Groups are ``hb``, ``pi``, and
        ``ion``.
        When used with ``ensemble=True``, NCI detection is run on
        each frame independently.
    cell:
        Read the periodic cell box from an extXYZ ``Lattice=`` header and
        store it on the returned :class:`Molecule`.
    quick:
        Skip bond-order optimisation (``build_graph(quick=True)``).  Use
        when you know bond orders will be suppressed at render time (e.g.
        ``render(mol, bo=False)``).  CIF and PDB-with-cell always use
        ``quick=True`` automatically regardless of this flag.  Ignored when
        *nci_detect* is set: NCI detection needs the formal charges this step
        assigns.
    ensemble:
        Load as a multi-frame trajectory (or RDKit Mol conformer) ensemble.
        All frames are RMSD-aligned onto *reference_frame* and merged into a
        single graph.
    reference_frame:
        Index of the reference frame for ensemble alignment (default: 0).
    max_frames:
        Maximum number of frames to include (default: all).
    align_atoms:
        1-indexed atom indices for Kabsch alignment subset (min 3).
        When given, the rotation is computed from this subset only
        but applied to all atoms.
    ensemble_color:
        Conformer colour spec.  May be a palette name from
        :data:`xyzrender.colors.PALETTE_NAMES` (sampled across frames),
        a single hex/named colour (broadcast to every conformer), a
        comma-separated list, or an explicit list of colours.  Pass
        ``"cpk"`` to render each conformer with standard per-element atom
        colours.  When unspecified (``None``), the default palette
        (:data:`xyzrender.colors.DEFAULT_ENSEMBLE_PALETTE`, ``spectral``)
        is used.
    ensemble_opacity:
        Opacity for non-reference conformer atoms (0-1).
    auto_align:
        ``True`` (default) runs Kabsch alignment onto *reference_frame*.
        ``False`` keeps each frame's raw coordinates — useful when absolute
        geometry matters (e.g. IRC paths).
    reference_mol:
        Optional pre-loaded (and possibly oriented) :class:`Molecule` for the
        reference frame.  When given, its graph and positions are used directly
        instead of loading the reference frame from *molecule*.  This lets
        interactive orientation be applied before ensemble alignment.

    Returns
    -------
    Molecule
    """
    supports_mol_frame = not (smiles or ensemble or ts_detect) and Path(str(molecule)).suffix.lower() in {
        ".sdf",
        ".cjson",
    }
    if mol_frame != 0 and not supports_mol_frame:
        logger.warning("mol_frame has no effect unless loading an SDF or CJSON file")
    if quick and nci_detect:
        # Bond-order optimisation is where formal charges come from; without them
        # charge-based NCIs (cation-pi, ionic) vanish.  bo=False still hides orders.
        logger.info("quick ignored: nci_detect needs full bond-order/charge perception")
        quick = False

    # A complete canonical source collection owns frame selection and chemistry.
    if ensemble:
        from xyzrender.readers import _read_frame_sources

        sources = _read_frame_sources(
            molecule,
            charge=charge,
            multiplicity=multiplicity,
            kekule=kekule,
            rebuild=rebuild,
            quick=quick,
        )
        if len(sources) < 2:
            raise ValueError("ensemble: trajectory must contain at least two frames")
        if not 0 <= reference_frame < len(sources):
            raise ValueError(f"ensemble: reference_frame {reference_frame} out of range for {len(sources)} frames")
        if max_frames is not None:
            if max_frames < 2:
                raise ValueError("ensemble: max_frames must be at least 2 when set")
            sources = sources[:max_frames]
            if reference_frame >= len(sources):
                reference_frame = 0
        ref_symbols = [s for s, _ in sources[reference_frame].data.atoms]
        for idx, source in enumerate(sources):
            if [s for s, _ in source.data.atoms] != ref_symbols:
                raise ValueError(f"ensemble: frame {idx} atom symbols do not match reference frame")
        return _prepare_ensemble(
            sources,
            reference_frame=reference_frame,
            align_atoms=parse_atom_indices(align_atoms) if align_atoms is not None else None,
            ensemble_color=ensemble_color,
            ensemble_opacity=ensemble_opacity,
            auto_align=auto_align,
            nci_detect=nci_detect,
            reference_mol=reference_mol,
        )

    import xyzrender.parsers as fmt
    from xyzrender.readers import _looks_like_rdkit_mol, read_source

    source: SourceInput | None = None
    cube_data = None
    cell_data = None
    data = None
    mol_path = Path(str(molecule))
    if _looks_like_rdkit_mol(molecule):
        get_num_conformers = getattr(molecule, "GetNumConformers", None)
        if not callable(get_num_conformers):
            raise TypeError("rdkit MolObject does not expose GetNumConformers")
        if get_num_conformers() == 0:
            raise ValueError("rdkit MolObject has no conformers; embed it first or use smiles")
        data = fmt.parse_molobject(molecule, kekule=kekule)
    elif smiles:
        logger.info("Loading SMILES: %s", molecule)
        data = fmt.parse_smiles(str(molecule), kekule=kekule)
    elif not mol_path.is_file():
        raise FileNotFoundError(f"[Errno 2] No such file or directory: '{mol_path}'")
    elif ts_detect and mol_path.suffix.lower() not in {".cube", ".cub"}:
        from xyzrender.readers import load_ts_molecule

        graph, _frames = load_ts_molecule(
            mol_path,
            charge=charge,
            multiplicity=multiplicity,
            ts_frame=ts_frame,
            kekule=kekule,
        )
    else:
        source, cube_data = read_source(
            mol_path,
            frame=mol_frame,
            charge=charge,
            multiplicity=multiplicity,
            kekule=kekule,
            rebuild=rebuild,
            quick=quick,
            bohr=bohr,
        )
    if data is not None:
        source = SourceInput(
            data,
            charge=charge if charge != 0 else data.charge,
            multiplicity=multiplicity,
            kekule=kekule,
            rebuild=rebuild,
            quick=quick,
        )
    if source is not None:
        if nci_detect:
            from xyzrender.nci_filter import resolve_nci_types

            source = replace(source, nci_types=resolve_nci_types(nci_detect))
        if cell and source.cell_data is None:
            logger.warning("load(..., cell=True): no Lattice= found in input file")
        return _molecule_from_source(source, cube_data, camera=camera, volume_compatible=True)

    # Legacy analysis graphs can still supply a lattice independently of a
    # parsed input. Ordinary parsed sources carry it in their retained record.
    if cell_data is None and "lattice" in graph.graph:
        from xyzrender.types import CellData

        cell_data = CellData(
            lattice=np.array(graph.graph["lattice"], dtype=float),
            cell_origin=np.array(graph.graph.get("lattice_origin", np.zeros(3)), dtype=float),
        )
    elif cell and cell_data is None:
        logger.warning("load(..., cell=True): no Lattice= found in input file")

    if nci_detect:
        from xyzrender.readers import detect_nci

        graph = detect_nci(graph, nci_detect)

    mol = Molecule(graph=graph, cube_data=cube_data, cell_data=cell_data)
    mol._source()
    camera_rotation = graph.graph.pop("camera_rotation", None)
    if camera_rotation is not None and camera:
        mol._apply_camera(np.asarray(camera_rotation, dtype=float))
    return mol


def orient(mol: Molecule, viewer: str = "vmol", also: list[Molecule] | None = None) -> None:
    """Open molecule in an interactive viewer to set orientation interactively.

    Atom positions are written back to ``mol.graph`` in-place.  Sets
    ``mol.oriented = True`` so subsequent :func:`render` calls skip PCA
    auto-orientation.

    Cube-file molecules retain this known pose so the volume follows the
    viewer rotation even when atom positions cannot identify axial roll.

    Parameters
    ----------
    mol:
        Molecule returned by :func:`load`.
    viewer:
        Viewer backend: ``"vmol"`` (default, requires vmol) or ``"ase"``
        (requires ase).  For vmol, rotate with the mouse/arrows then press
        ``z`` to confirm and ``q`` to quit.  For ASE GUI, rotate then close
        the window to confirm.
    also:
        Optional list of additional Molecules that should receive the same
        rigid rotation about *mol*'s centroid.  Use this for overlay structures
        you want to track *mol*'s orientation (matters when combined with
        ``auto_align=False`` — otherwise Kabsch realigns anyway).
    """
    from xyzrender.viewer import rotate_with_viewer

    # The viewer transports geometry, not a replacement chemical declaration.
    # Its adapter may rebuild bonds after wrapping; keep that work isolated.
    graph = copy.deepcopy(mol.graph)
    rot, c1, c2 = rotate_with_viewer(graph, backend=viewer)
    if rot is None:
        logger.warning("orient(): no orientation received from viewer; mol.oriented not set")
        return

    assert c1 is not None
    assert c2 is not None
    mol._apply_pose(RigidTransform(rot, c1, c2))

    # Viewer output is new geometry: wrapping may accompany the known rotation.
    source = mol._source()
    real_nodes = [node for node, data in mol.graph.nodes(data=True) if data.get("symbol") != "*"]
    by_node = dict(source.nodes)
    rows = [by_node[node] for node in real_nodes]
    positions = np.array([graph.nodes[node]["position"] for node in real_nodes], dtype=float)
    expected = np.array([mol.graph.nodes[node]["position"] for node in real_nodes], dtype=float)
    for node in mol.graph:
        mol.graph.nodes[node]["position"] = graph.nodes[node]["position"]
    if not np.allclose(positions, expected, atol=1e-5, rtol=0):
        physical = source.pose.inverse().points(positions)
        atoms = list(source.atoms)
        for row, point in zip(rows, physical, strict=True):
            atoms[row] = (atoms[row][0], tuple(point))
        mol._source_frame = replace(source, atoms=tuple(atoms), volume_compatible=False)
        if mol._input is not None:
            mol._input = replace(mol._input, data=replace(mol._input.data, atoms=atoms))
        if mol.ensemble is not None:
            ens = mol.ensemble  # _apply_pose already owns the moved collection
            ens.positions[ens.reference_idx] = positions
            if ens._sources:
                sources = list(ens._sources)
                reference = sources[ens.reference_idx]
                sources[ens.reference_idx] = replace(reference, data=replace(reference.data, atoms=atoms))
                ens._sources = tuple(sources)

    mol.oriented = True

    # Propagate the same rigid transform to any "also" molecules so their
    # geometry tracks *mol* (needed when auto_align is off — otherwise Kabsch
    # re-aligns them anyway and this step is a harmless no-op).
    for other in also or ():
        nodes = list(other.graph.nodes())
        if not nodes:
            continue
        other._apply_pose(RigidTransform(rot, c1, c2))
        other.oriented = True


def measure(
    molecule: str | os.PathLike | Molecule,
    modes: list[str] | None = None,
) -> dict:
    """Return geometry measurements as a dict.

    Parameters
    ----------
    molecule:
        A :class:`Molecule` object or a file path (loaded with defaults).
    modes:
        Subset of ``["d", "a", "t"]`` for distances, angles, dihedrals.
        ``None`` (default) returns all three.

    Returns
    -------
    dict with keys ``"distances"``, ``"angles"``, ``"dihedrals"``.
    """
    if isinstance(molecule, Molecule):
        graph = molecule.graph
    else:
        graph = load(molecule).graph

    from xyzrender.measure import all_bond_angles, all_bond_lengths, all_dihedrals

    result: dict = {}
    active = set(modes) if modes is not None else {"d", "a", "t"}
    if "d" in active:
        result["distances"] = all_bond_lengths(graph)
    if "a" in active:
        result["angles"] = all_bond_angles(graph)
    if "t" in active:
        result["dihedrals"] = all_dihedrals(graph)
    return result


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------


def _tile_supercell_indices(
    subsets: list[list[int]],
    supercell: tuple[int, int, int],
    n_base: int,
) -> list[list[int]]:
    """Replicate index subsets across supercell replicas."""
    sc_m, sc_n, sc_l = supercell
    if not subsets or (sc_m, sc_n, sc_l) == (1, 1, 1):
        return subsets

    ii, jj, kk = np.mgrid[0:sc_m, 0:sc_n, 0:sc_l]
    offsets = (ii * sc_n * sc_l + jj * sc_l + kk).ravel() * n_base

    lens = list(map(len, subsets))
    flat_subs = np.concatenate(subsets)
    tiled_flat = (flat_subs[None, :] + offsets[:, None]).ravel()
    split_idx = np.cumsum(np.tile(lens, len(offsets)))[:-1]
    return list(map(np.ndarray.tolist, np.split(tiled_flat, split_idx)))


def _tile_pore_centroids_radii(
    centroids: list[tuple[float, float, float]],
    radii: list[float] | None,
    supercell: tuple[int, int, int],
    lattice: np.ndarray,
) -> tuple[list[tuple[float, float, float]], list[float] | None]:
    """Tile pore centroids and radii across supercell replicas.

    Parameters
    ----------
    centroids : list[tuple[float, float, float]]
        Original pore centroids (unit cell).
    radii : list[float] | None
        Original pore radii (unit cell).
    supercell : tuple[int, int, int]
        Supercell repetition counts (m, n, l).
    lattice : np.ndarray
        Lattice vectors as (3, 3) array with rows = a, b, c.

    Returns
    -------
    tuple
        (tiled_centroids, tiled_radii) where tiled_radii is None if input was None.
    """
    m_sc, n_sc, l_sc = supercell
    if not centroids or (m_sc, n_sc, l_sc) == (1, 1, 1):
        return centroids, radii

    from xyzrender.pore import _tile_positions

    c_arr = np.array(centroids, dtype=float)
    shifts, tiled_arr = _tile_positions(
        c_arr,
        lattice,
        ((0, m_sc), (0, n_sc), (0, l_sc)),
    )

    tiled_c = [tuple(pt) for pt in tiled_arr.reshape(-1, 3)]
    tiled_r = radii * shifts.shape[0] if radii is not None else None

    return tiled_c, tiled_r


def _apply_hull_pore_workflow(
    cfg: "RenderConfig",
    graph: "nx.Graph | None",
    *,
    hull: bool | str | list[int] | list[list[int]] | None,
    hull_color: str | list[str] | None,
    hull_opacity: float | None,
    hull_edge: bool | None,
    hull_edge_width_ratio: float | None,
    hull_color_type: str,
    pore: bool,
    pore_color: str | None,
    pore_opacity: float | None,
    supercell: tuple[int, int, int],
    ring_max_size: int,
    ring_min_size: int,
    face_planarity: float,
    cell_data: "CellData | None",
    skip_hull_if_active: bool = False,
    color_graph: "nx.Graph | None" = None,
) -> None:
    """Detect hull faces/pores and apply hull + pore settings."""
    from xyzrender.hull import apply_hull_to_config, normalize_hull_subsets, resolve_hull_faces, resolve_hull_pores

    if graph is None:
        return

    # 1. Flag Initialization (hull may also be list[list[int]] for subsets)
    is_face = isinstance(hull, str) and hull in {"face", "faces"}
    is_pore = isinstance(hull, str) and hull in {"pore", "pores"}
    is_supercell = supercell != (1, 1, 1)
    has_pores = pore or is_pore or bool(cfg.pore_node_ids)
    unit_cell_hull_indices = None

    # 2. Resolve Faces / Pores
    if is_face:
        unit_cell_hull_indices = resolve_hull_faces(
            graph,
            max_size=ring_max_size,
            min_size=ring_min_size,
            cell_data=cell_data,
            face_planarity=face_planarity,
        )

    if is_pore or pore:
        pore_indices = resolve_hull_pores(
            graph,
            cfg,
            max_size=ring_max_size,
            min_size=ring_min_size,
            cell_data=cell_data,
        )
        if is_pore:
            unit_cell_hull_indices = pore_indices

    # 3. Graph Normalization & Tiling Selection
    subsets = None
    if unit_cell_hull_indices and (is_face or is_pore):
        subsets = normalize_hull_subsets(unit_cell_hull_indices)
        if is_supercell:
            subsets = _tile_supercell_indices(subsets, supercell, graph.number_of_nodes())

    # Calculate fallback for apply_graph flatly
    _apply_graph = color_graph
    if _apply_graph is None:
        hide_graph = is_supercell and unit_cell_hull_indices and (is_face or is_pore)
        _apply_graph = None if hide_graph else graph

    # 4. Apply Hull Configuration
    if hull is not None and not (skip_hull_if_active and cfg.show_convex_hull):
        apply_hull_to_config(
            cfg,
            hull,
            hull_color,
            hull_opacity,
            hull_edge,
            hull_edge_width_ratio,
            _apply_graph,
            face_planarity=face_planarity,
            precomputed_indices=subsets,
            hull_color_type=hull_color_type,
        )

    # 5. Apply Pore Configuration (Flattened)
    if cfg.pore_node_ids and is_supercell:
        cfg.pore_node_ids = _tile_supercell_indices(cfg.pore_node_ids, supercell, graph.number_of_nodes())

        if cfg.pore_centroids and cell_data is not None:
            cfg.pore_centroids, cfg.pore_radii = _tile_pore_centroids_radii(
                cfg.pore_centroids, cfg.pore_radii, supercell, np.array(cell_data.lattice)
            )

    if cfg.pore_node_ids:
        cfg.pore_spheres = True

    if has_pores and pore_color is not None:
        cfg.pore_sphere_color = pore_color

    if has_pores and pore_opacity is not None:
        cfg.pore_sphere_opacity = pore_opacity


def render(
    molecule: str | os.PathLike | Molecule,
    *,
    config: str | RenderConfig = "default",
    # --- Style (only when config is a preset name or file path) ---
    canvas_size: int | None = None,
    atom_scale: float | None = None,
    radius_scale: list[tuple[str | list[int], float]] | None = None,
    bond_width: float | None = None,
    atom_stroke_width: float | None = None,
    bond_color: str | None = None,
    bond_outline_color: str | None = None,
    bond_outline_width: float | None = None,
    ts_color: str | None = None,
    ts_element: bool | None = None,
    ts_dash: tuple[float, float] | str | None = None,
    ts_width: float | None = None,
    nci_color: str | None = None,
    nci_element: bool | None = None,
    nci_dash: tuple[float, float] | str | None = None,
    nci_width: float | None = None,
    background: str | None = None,
    transparent: bool = False,
    gradient: bool | Literal["smooth", "bands"] | None = None,
    gradient_bands: int | None = None,
    hue_shift_factor: float | None = None,
    light_shift_factor: float | None = None,
    saturation_shift_factor: float | None = None,
    fog: bool | None = None,
    fog_strength: float | None = None,
    fog_color: str | None = None,
    label_font_size: float | None = None,
    vdw_opacity: float | None = None,
    vdw_scale: float | None = None,
    atom_gradient_strength: float | None = None,
    bond_gradient_strength: float | None = None,
    vdw_gradient_strength: float | None = None,
    # --- Display ---
    hide_bonds: bool = False,
    unbond: list[str] | None = None,
    bond: list[str] | None = None,
    haptic: bool = False,
    hy: bool | list[int] | None = None,
    no_hy: bool = False,
    bo: bool | None = None,
    orient: bool | None = None,
    ref: str | os.PathLike | None = None,
    # --- Atom filtering ---
    only: _AtomSelector | list[_AtomSelector] | None = None,
    exclude: _AtomSelector | list[_AtomSelector] | None = None,
    hide_metals: bool = False,
    # --- Crystal display (when mol has cell_data) ---
    no_cell: bool = False,
    axes: bool | None = None,
    axis: str | None = None,
    supercell: tuple[int, int, int] = (1, 1, 1),
    ghosts: bool | None = None,
    cell_color: str | None = None,
    cell_width: float | None = None,
    ghost_opacity: float | None = None,
    unwrap: bool = False,
    # --- Rendering overlays (1-indexed atom numbering) ---
    detect_nci: bool | str | list[str] = False,
    ts_bonds: list[tuple[int, int]] | None = None,
    nci_bonds: list[tuple[int, int]] | None = None,
    vdw: bool | list[int] | None = None,
    idx: bool | str = False,
    cmap: str | os.PathLike | dict[int, float] | None = None,
    bond_cmap: str | os.PathLike | dict[tuple[int, int], float] | None = None,
    cmap_range: tuple[float, float] | None = None,
    cmap_palette: str | None = None,
    cmap_symm: bool = False,
    cbar: bool = False,
    # Per-atom fill opacity.  Either a ``{1-indexed atom: value}`` dict or a
    # selector list ``[(sel, value), ...]`` with the same grammar as
    # ``radius_scale`` (strings like "1-5,8", "M", "het"; or bare 1-indexed
    # lists).  Affects the atom circle only; adjacent bonds stay opaque.
    atom_opacity: dict[int, float] | list[tuple[str | list[int], float]] | None = None,
    # --- Annotations ---
    labels: list[str] | None = None,
    label_file: str | None = None,
    stereo: bool | list[str] = False,
    stereo_style: str = "atom",
    # --- Vector arrows ---
    vector: str | Path | dict | list[VectorArrow] | None = None,
    vector_scale: float | None = None,
    vector_color: str | None = None,
    # --- Surface opacity ---
    opacity: float | None = None,
    # --- Surfaces ---
    mo: bool = False,
    dens: bool = False,
    esp: str | os.PathLike | None = None,
    nci: str | os.PathLike | None = None,
    iso: float | None = None,
    mo_pos_color: str | None = None,
    mo_neg_color: str | None = None,
    mo_blur: float | None = None,
    mo_upsample: int | None = None,
    mo_outline_width: float | None = None,
    mo_outline_color: str | None = None,
    flat_mo: bool = False,
    dens_color: str | None = None,
    nci_mode: str | None = None,
    nci_cutoff: float | None = None,
    surface_style: str | None = None,
    # --- Convex hull ---
    hull: bool | str | list[int] | list[list[int]] | None = None,
    hull_color: str | list[str] | None = None,
    hull_opacity: float | None = None,
    hull_edge: bool | None = None,
    hull_edge_width_ratio: float | None = None,
    hull_color_type: str = "type",
    # --- Pore / face detection ---
    pore: bool = False,
    ring_max_size: int = 100,
    ring_min_size: int = 3,
    face_planarity: float = 0.25,
    pore_color: str | None = None,
    pore_opacity: float | None = None,
    # --- Molecule color ---
    mol_color: str | None = None,
    # --- Highlight ---
    highlight: str | list[int] | list[list[int] | str] | list[tuple] | None = None,
    # --- Style regions ---
    regions: list[tuple[str | list[int], str | RenderConfig]] | None = None,
    # --- Bond coloring ---
    bond_color_by_element: bool | None = None,
    bond_gradient: bool | None = None,
    # --- Depth of field ---
    dof: bool = False,
    dof_strength: float | None = None,
    glow: str | list[int] | None = None,
    glow_strength: float | None = None,
    # --- Overlay ---
    overlay: str | os.PathLike | Molecule | None = None,
    overlay_color: str | None = None,
    overlay_config: "OverlayConfig | None" = None,
    # --- Alignment (overlay subset alignment) ---
    align_atoms: str | list[int] | None = None,
    auto_align: bool | None = None,
    # --- Output ---
    output: str | os.PathLike | None = None,
) -> SVGResult:
    """Render a molecule to SVG and return an :class:`SVGResult`.

    In a Jupyter cell the result displays inline automatically via
    ``_repr_svg_()``.  Pass *output* to save to disk at the same time.

    Parameters
    ----------
    molecule:
        A :class:`Molecule` from :func:`load`, or a file path (loaded with
        defaults).
    config:
        Config preset name (``"default"``, ``"flat"``, …), path to a JSON
        config file, or a pre-built :class:`~xyzrender.types.RenderConfig`
        from :func:`build_config`.  Style kwargs below are only applied when
        *config* is a string.
    orient:
        ``True`` / ``False`` to force / suppress PCA auto-orientation.
        ``None`` (default) enables auto-orientation, unless the molecule was
        manually oriented via :func:`orient`.
    ref:
        Path to an orientation reference XYZ file.  If the file exists,
        the molecule is Kabsch-aligned to it and PCA auto-orientation is
        disabled regardless of *orient*.  If the file does not exist,
        current (possibly PCA-oriented) positions are saved to it.
        Not supported for periodic structures (raises ``ValueError``).
    only, exclude:
        Render-time atom filters using the same selector grammar as
        ``highlight`` / ``radius_scale``.  Selectors are resolved against the
        original input atom numbering, then the graph is relabeled contiguously
        before rendering.  ``only`` keeps matching atoms; ``exclude`` removes
        matching atoms from that kept set.  Auto-orientation, canvas fitting,
        bond rules, style regions, annotations, hulls, and overlays see the
        filtered graph.  Cube/surface fields are not cropped.
    hide_metals:
        If ``True``, remove metal atoms *after* hull/pore detection so
        ``hull="metals"`` still builds coordination polyhedra, then the metals
        themselves are omitted from the figure (ligands and polyhedra remain).
    unbond:
        Bond display rules.  A list of spec strings that hide bonds:
        categories (``"M"``, ``"sbm"``, ``"L"``, ``"het"``), element
        pairs (``"M-L"``, ``"Fe-het"``), pi-coordination (``"pi"``,
        ``"M-pi"``), element symbols (``"Li"``), atom indices
        (``"2"``), or index pairs (``"1-3"``).  Specs are 1-indexed.
        NCI / TS overlay edges are never removed by rules.
    bond:
        Force-show or add bonds as 1-indexed index-pair strings
        (``["4-5"]``).  Overrides ``unbond`` — a bond listed here
        will not be removed even if it matches an unbond rule.
    detect_nci:
        Detect geometric non-covalent interactions.  ``True`` selects all
        xyzgraph NCI types; a type/group name or list selects only those
        interactions.  Groups are ``hb``, ``pi``, and ``ion``.
    ts_bonds, nci_bonds:
        Manual TS / NCI bond overlays as 1-indexed atom pairs.
    vdw:
        VdW sphere display.  ``True`` = all atoms; a list of 1-indexed atom
        indices = specific atoms; ``None`` = off (default).
    idx:
        Atom index labels.  ``True`` or ``"sn"`` (e.g. ``C1``); ``"s"``
        (element only); ``"n"`` (number only).
    cmap:
        Atom property colour map: either a ``{1-indexed atom: value}`` dict,
        or a path to a two-column text file (index value, same format as
        ``--cmap`` in the CLI).
    bond_cmap:
        Bond property colour map: either a ``{(1-indexed i, 1-indexed j): value}``
        dict, or a path to a three-column text file (``i j value``, same format as
        ``--bond-cmap`` in the CLI). Explicit pairs create missing bonds on
        the render-owned molecule. Unlisted bonds keep default styling.
        Mutually exclusive with ``cmap`` / ``config.atom_cmap``; one scalar
        map controls the range, palette, unit and optional colorbar.
    atom_opacity:
        Per-atom fill opacity.  Accepts either a ``{1-indexed atom: value}``
        dict (use for per-atom levels) or a selector list
        ``[(selector, value), ...]`` with the same grammar as ``radius_scale``
        — strings (``"1-5,8"``, ``"M"``, ``"het"``) are resolved against the
        molecular graph; bare lists are treated as 1-indexed atom indices.
        Affects the atom circle only; adjacent bonds stay fully opaque.
        Composes with overlay / ensemble opacity via ``min``.
    cmap_palette:
        Shared scalar palette override for atom colormaps and ESP surfaces.
        Defaults to ``viridis`` for ``cmap=...`` and ``rainbow`` for ESP
        when not specified explicitly.
    labels:
        Inline annotation spec strings (e.g. ``["1 2 d", "3 a", "1 NBO"]``).
    label_file:
        Path to an annotation file (same format as ``--label``).
    stereo:
        ``True`` for all stereochemistry labels, or a list of classes to show
        (``"point"``, ``"ez"``, ``"axis"``, ``"plane"``, ``"helix"``).
    stereo_style:
        Placement for R/S labels: ``"atom"`` (centered on atom) or ``"label"`` (offset near atom).
    vectors:
        Vector arrows to overlay.  Pass a path/dict to a JSON file, or a list
        of :class:`xyzrender.types.VectorArrow` objects.  Each arrow is drawn
        as a shaft + filled arrowhead pointing from ``origin`` in the direction
        of ``vector``.  When the 2D projected length is shorter than the
        arrowhead size (i.e. the arrow points nearly along the viewing axis), a
        compact symbol is drawn instead: a filled dot (•) when the tip is closer
        to the viewer, or a cross (x) when it points away.  The label is
        suppressed in these cases and reappears automatically once the arrow is
        long enough to draw a proper arrowhead.
    mo, dens:
        Render MO lobes / density isosurface from a cube file loaded via
        :func:`load`.
    esp:
        Path to an ESP ``.cube`` or ``.cub`` file (density iso + ESP colour map).
    nci:
        Path to an NCI reduced-density-gradient ``.cube`` or ``.cub`` file.
    hull:
        ``True`` = hull over all heavy atoms; ``"rings"`` = one hull per
        aromatic ring (auto-detected from the molecular graph); ``"metals"``
        = one coordination polyhedron per metal (convex hull of bonded
        non-metal ligands with CN ≥ 3); a flat list of 1-indexed atom indices
        (one hull, e.g. ``[1,2,3,4,5,6]``); a list of lists (multiple hulls,
        e.g. ``[[1,2,3,4,5,6], [7,8,9]]``).  ``None`` (default) = off.
    hull_color:
        A single color string for all hulls, or a list of colors for per-subset
        colouring (one per subset).  Hex or named color.
    hull_opacity:
        Fill opacity for all hull surfaces.
    hull_edge, hull_edge_width_ratio:
        Draw hull edges that are not bonds as thin lines.
    overlay:
        Second structure to overlay (path, ``Molecule``, or ``None``).  The
        overlay is Kabsch-aligned onto the primary (MCS fallback for different
        atom counts).  Mutually exclusive with crystal display and surfaces.
    overlay_color:
        Shortcut for ``overlay_config.color``; wins when both are set.
    overlay_config:
        :class:`~xyzrender.types.OverlayConfig` carrying per-overlay style
        overrides (``color``, ``opacity``, ``atom_scale``, ``bond_width``,
        ``atom_stroke_*``, ``bond_outline_*``, ``unbond``, ``bond``, ``show``,
        ``config``).  All fields are absolute (same semantics as on
        :class:`RenderConfig`) and individually optional — unset fields inherit
        the primary config.

        Precedence when multiple entry points are used at once: the flat
        ``overlay_color`` / ``opacity`` kwargs on :func:`render` override
        matching fields on *overlay_config*, which overrides the preset's
        ``overlay`` block, which overrides the ``OverlayConfig`` defaults.
    auto_align:
        ``True`` (default) runs Kabsch/MCS to align the overlay onto the
        primary.  ``False`` keeps each structure's raw coordinates; the
        interactive viewer rotation via :func:`orient` still propagates.
    opacity:
        Transparency 0 to 1.  Applied to the overlay when ``overlay`` is
        given, to the ensemble when the molecule is an ensemble, else to the
        active surface.  The three modes are mutually exclusive.
    unwrap:
        For periodic structures only.  Reassemble molecules that are split
        across the cell boundaries so each is drawn whole (see
        :func:`xyzrender.crystal.unwrap_molecules`), anchoring every molecule at the
        image where most of its atoms already sat.  Ghost (periodic-image) atoms
        default off when this is on, since molecules are already contiguous.
        Fully-connected frameworks are left unchanged. Parsed sources are
        normalized before selection and chemistry-dependent features are bound;
        file connectivity remains authoritative unless loaded with ``rebuild``.
        Chemistry on a loaded molecule is derived from its retained source and
        load settings; apply requested bond edits through ``bond``/``unbond``
        after preparation. A directly supplied ``Molecule(graph=...)`` retains
        its declared chemistry. Attached volume grids cannot follow a non-rigid
        unwrap and are rejected. Collections normalize every canonical frame
        before chemistry and alignment; they are not repaired through the
        reference graph alone. The CLI ``--unwrap`` flag forwards to the API.

    Returns
    -------
    SVGResult
        Wrapper around the SVG string.  Displays inline in Jupyter.
    """
    from xyzrender.renderer import render_svg

    mol = _resolve_render_molecule(molecule, unwrap=unwrap)
    if only is not None or exclude is not None:
        mol = _filter_molecule_atoms(mol, only=only, exclude=exclude)

    # Supercell requires lattice/cell_data
    if supercell != (1, 1, 1) and mol.cell_data is None:
        raise ValueError("supercell requires an input with a unit cell (lattice).")

    _is_ensemble = mol.ensemble is not None

    cfg = _prepare_source_style(
        config,
        mol,
        no_cell=no_cell,
        cell_color=cell_color,
        cell_width=cell_width,
        ghost_opacity=ghost_opacity,
        canvas_size=canvas_size,
        atom_scale=atom_scale,
        bond_width=bond_width,
        atom_stroke_width=atom_stroke_width,
        bond_color=bond_color,
        bond_outline_color=bond_outline_color,
        bond_outline_width=bond_outline_width,
        mo_outline_color=mo_outline_color,
        mo_outline_width=mo_outline_width,
        ts_element=ts_element,
        ts_dash=ts_dash,
        ts_width=ts_width,
        nci_element=nci_element,
        nci_dash=nci_dash,
        nci_width=nci_width,
        background=background,
        transparent=transparent,
        gradient=gradient,
        gradient_bands=gradient_bands,
        hue_shift_factor=hue_shift_factor,
        light_shift_factor=light_shift_factor,
        saturation_shift_factor=saturation_shift_factor,
        fog=fog,
        fog_strength=fog_strength,
        fog_color=fog_color,
        label_font_size=label_font_size,
        vdw_opacity=vdw_opacity,
        vdw_scale=vdw_scale,
        atom_gradient_strength=atom_gradient_strength,
        bond_gradient_strength=bond_gradient_strength,
        vdw_gradient_strength=vdw_gradient_strength,
        hide_bonds=hide_bonds,
        unbond=unbond,
        bond=bond,
        ts_bonds=ts_bonds,
        cmap=cmap,
        bond_cmap=bond_cmap,
        cmap_range=cmap_range,
        cmap_palette=cmap_palette,
        cmap_symm=cmap_symm,
        cbar=cbar,
        mol_color=mol_color,
        highlight=highlight,
        regions=regions,
        ts_color=ts_color,
        nci_color=nci_color,
        bond_color_by_element=bond_color_by_element,
        bond_gradient=bond_gradient,
        dof=dof,
        dof_strength=dof_strength,
        glow=glow,
        glow_strength=glow_strength,
        radius_scale=radius_scale,
        surface_style=surface_style,
        haptic=haptic,
        mo=mo,
        hy=hy,
        no_hy=no_hy,
        bo=bo,
        nci_bonds=nci_bonds,
        vdw=vdw,
        idx=idx,
        atom_opacity=atom_opacity,
        orient=orient,
        overlay_config=overlay_config,
        auto_align=auto_align,
        opacity=None if overlay is not None else opacity,
    )
    rmol = mol.copy()

    if detect_nci:
        if _is_ensemble:
            ens = copy.copy(rmol.ensemble)
            assert ens is not None
            ens.conformer_graphs = _detect_ensemble_ncis(
                rmol.graph, ens.positions, detect_nci, conformer_graphs=ens.conformer_graphs
            )
            rmol.ensemble = ens
            rmol.graph = ens.conformer_graphs[ens.reference_idx]
        else:
            from xyzrender.readers import detect_nci as _detect_nci

            rmol.graph = _detect_nci(rmol.graph, detect_nci)

    # --- Orientation reference ---
    if ref is not None:
        ref_path = Path(ref)
        if ref_path.is_file():
            if mol.oriented:
                logger.warning("ref overrides interactive orientation (ref file %s exists)", ref_path)
            _apply_ref_orientation(rmol, ref_path, cfg)
        else:
            _apply_and_save_ref(rmol, cfg, ref_path)

    if _is_ensemble:
        rmol = _realize_ensemble(
            rmol,
            z_nudge=True,
            overlay=overlay is not None,
            surfaces=bool(mo or dens or esp is not None or nci is not None),
            axis=axis,
            supercell=supercell,
            ghosts=ghosts,
            axes=axes,
        )

    # --- Vectors (user-supplied + crystal axes) ---
    # axes=None (default) → show axes unless no_cell is set.
    _show_axes = (not no_cell) if axes is None else axes
    _combine_vector_sources(
        cfg,
        rmol.graph,
        vector=vector,
        vector_scale=vector_scale,
        vector_color=vector_color,
        cell_data=rmol.cell_data,
        axes=_show_axes,
    )

    # --- Cell / crystal config ---
    if rmol.cell_data is not None:
        _apply_cell_config(
            rmol,
            cfg,
            axis=axis,
            supercell=supercell,
            ghosts=ghosts,
            bo_explicit=bo,
            unwrap=unwrap,
        )
    elif "lattice" in mol.graph.graph:
        logger.info("Lattice found in graph; use load(..., cell=True) to draw the unit cell box")

    # --- Annotations ---
    if labels or label_file:
        from xyzrender.annotations import parse_annotations

        inline = [s.split() for s in labels] if labels else None
        cfg.annotations = parse_annotations(inline_specs=inline, file_path=label_file, graph=rmol.graph)
    if stereo:
        from xyzrender.stereo import build_stereo_annotations

        _cls = set(stereo) if isinstance(stereo, list) else None
        cfg.annotations.extend(build_stereo_annotations(rmol.graph, rs_style=stereo_style, classes=_cls))

    # --- Overlay ---
    if overlay is not None:
        rmol = _apply_overlay(
            mol,
            rmol,
            cfg,
            overlay,
            overlay_color=overlay_color,
            overlay_opacity=opacity,
            align_atoms=align_atoms,
            has_surfaces=mo or dens or esp is not None or nci is not None,
        )

    # --- Warn about ignored surface-specific params ---
    if not mo and (mo_pos_color or mo_neg_color or mo_blur is not None or mo_upsample is not None or flat_mo):
        logger.warning("MO-specific params ignored (mo not active)")
    if not dens and dens_color is not None:
        logger.warning("dens_color ignored (dens not active)")
    if nci is None and nci_mode is not None:
        logger.warning("nci_mode ignored (no NCI surface)")
    if hull is None and (hull_color is not None or hull_opacity is not None or hull_edge is not None):
        logger.warning("hull params ignored (hull not active)")

    # --- Surfaces ---
    _validate_and_compute_surfaces(
        rmol,
        cfg,
        mo=mo,
        dens=dens,
        esp=esp,
        nci=nci,
        vdw=vdw,
        overrides=SurfaceOverrides(
            iso=iso,
            mo_pos_color=mo_pos_color,
            mo_neg_color=mo_neg_color,
            mo_blur=mo_blur,
            mo_upsample=mo_upsample,
            flat_mo=flat_mo,
            dens_color=dens_color,
            nci_mode=nci_mode,
            nci_cutoff=nci_cutoff,
        ),
    )

    # --- Bond rules (unbond / bond / haptic) ---
    if cfg.unbond or cfg.bond or cfg.haptic:
        from xyzrender.bond_rules import apply_bond_rules

        apply_bond_rules(rmol.graph, cfg)

    # --- Convex hull + pore spheres ---
    # Pass color_graph=rmol.graph so ring fingerprinting uses the expanded
    # supercell graph for per-type/per-env hull coloring. The gif path
    # leaves color_graph=None because its graph is still the unit cell at
    # this point — see _apply_hull_pore_workflow for the fallback.
    _apply_hull_pore_workflow(
        cfg,
        rmol.graph,
        hull=hull,
        hull_color=hull_color,
        hull_opacity=hull_opacity,
        hull_edge=hull_edge,
        hull_edge_width_ratio=hull_edge_width_ratio,
        hull_color_type=hull_color_type,
        pore=pore,
        pore_color=pore_color,
        pore_opacity=pore_opacity,
        supercell=supercell,
        face_planarity=face_planarity,
        cell_data=mol.cell_data,
        ring_max_size=ring_max_size,
        ring_min_size=ring_min_size,
        color_graph=rmol.graph,
    )

    if hide_metals:
        rmol = _hide_metals(rmol, cfg)

    # --- Render ---
    svg = render_svg(rmol.graph, cfg)

    # --- Write output ---
    if output is not None:
        _write_output(svg, Path(output), cfg)

    return SVGResult(svg)


# ---------------------------------------------------------------------------
# render_gif
# ---------------------------------------------------------------------------


def render_gif(
    molecule: str | os.PathLike | Molecule,
    *,
    gif_rot: str | bool | None = None,
    gif_bounce: float | tuple[float, str] | None = None,
    gif_trj: bool = False,
    gif_ts: bool = False,
    gif_vib: int | None = None,
    gif_diffuse: bool = False,
    # --- Diffuse params ---
    diffuse_frames: int = 60,
    diffuse_noise: float = 0.3,
    diffuse_bonds: str = "fade",
    diffuse_rot: int | None = None,
    diffuse_reverse: bool = True,
    anchor: str | list[int] | None = None,
    # --- Common ---
    output: str | os.PathLike | None = None,
    gif_fps: int = 10,
    rot_frames: int = 120,
    vib_frames: int | None = None,
    vib_scale: float = 1.0,
    vib_label: bool = False,
    ts_frame: int = 0,
    config: str | RenderConfig = "default",
    # --- Style (same as render(), only used when config is a string) ---
    canvas_size: int | None = None,
    atom_scale: float | None = None,
    radius_scale: list[tuple[str | list[int], float]] | None = None,
    bond_width: float | None = None,
    atom_stroke_width: float | None = None,
    bond_color: str | None = None,
    bond_outline_color: str | None = None,
    bond_outline_width: float | None = None,
    ts_color: str | None = None,
    ts_element: bool | None = None,
    ts_dash: tuple[float, float] | str | None = None,
    ts_width: float | None = None,
    nci_color: str | None = None,
    nci_element: bool | None = None,
    nci_dash: tuple[float, float] | str | None = None,
    nci_width: float | None = None,
    background: str | None = None,
    transparent: bool = False,
    gradient: bool | Literal["smooth", "bands"] | None = None,
    gradient_bands: int | None = None,
    hue_shift_factor: float | None = None,
    light_shift_factor: float | None = None,
    saturation_shift_factor: float | None = None,
    fog: bool | None = None,
    fog_strength: float | None = None,
    fog_color: str | None = None,
    label_font_size: float | None = None,
    vdw_opacity: float | None = None,
    vdw_scale: float | None = None,
    atom_gradient_strength: float | None = None,
    bond_gradient_strength: float | None = None,
    vdw_gradient_strength: float | None = None,
    hide_bonds: bool = False,
    unbond: list[str] | None = None,
    bond: list[str] | None = None,
    haptic: bool = False,
    hy: bool | list[int] | None = None,
    no_hy: bool = False,
    bo: bool | None = None,
    orient: bool | None = None,
    ref: str | os.PathLike | None = None,
    # --- Atom filtering ---
    only: _AtomSelector | list[_AtomSelector] | None = None,
    exclude: _AtomSelector | list[_AtomSelector] | None = None,
    hide_metals: bool = False,
    # --- Molecule color ---
    mol_color: str | None = None,
    # --- Highlight ---
    highlight: str | list[int] | list[list[int] | str] | list[tuple] | None = None,
    # --- Style regions ---
    regions: list[tuple[str | list[int], str | RenderConfig]] | None = None,
    # --- Bond coloring ---
    bond_color_by_element: bool | None = None,
    bond_gradient: bool | None = None,
    # --- Depth of field ---
    dof: bool = False,
    dof_strength: float | None = None,
    glow: str | list[int] | None = None,
    glow_strength: float | None = None,
    # --- Structural overlay (gif_rot only) ---
    overlay: str | os.PathLike | Molecule | None = None,
    overlay_color: str | None = None,
    overlay_config: "OverlayConfig | None" = None,
    auto_align: bool | None = None,
    align_atoms: str | list[int] | None = None,
    # Applies to the overlay molecule (gif_rot only); mutually exclusive with surfaces.
    opacity: float | None = None,
    # --- Orientation reference (gif_ts / gif_vib / gif_trj: graph after orient()) ---
    reference_graph: "nx.Graph | None" = None,
    annotation_graph: "nx.Graph | None" = None,
    # --- Source trajectory frame corresponding to reference_graph ---
    trj_reference_frame: int | None = None,
    # --- Per-frame bond detection (gif_trj only) ---
    trj_bonds: bool = False,
    # --- Allow non-uniform atom counts across frames (gif_trj only) ---
    var_atoms: bool = False,
    # --- NCI detection (gif_ts / gif_trj / gif_rot) ---
    detect_nci: bool | str | list[str] = False,
    # --- Manual TS bonds (1-indexed atom numbering) ---
    ts_bonds: list[tuple[int, int]] | None = None,
    # --- Scalar colormaps (same 1-indexed public inputs as render) ---
    cmap: str | os.PathLike | dict[int, float] | None = None,
    bond_cmap: str | os.PathLike | dict[tuple[int, int], float] | None = None,
    cmap_range: tuple[float, float] | None = None,
    cmap_palette: str | None = None,
    cmap_symm: bool = False,
    cbar: bool = False,
    # --- Vector arrows (gif_rot only) ---
    vector: str | Path | dict | list[VectorArrow] | None = None,
    vector_scale: float | None = None,
    vector_color: str | None = None,
    # --- Surfaces (gif_rot only) ---
    mo: bool = False,
    dens: bool = False,
    iso: float | None = None,
    mo_pos_color: str | None = None,
    mo_neg_color: str | None = None,
    mo_blur: float | None = None,
    mo_upsample: int | None = None,
    mo_outline_width: float | None = None,
    mo_outline_color: str | None = None,
    flat_mo: bool = False,
    dens_color: str | None = None,
    surface_style: str | None = None,
    # --- Convex hull / pore (gif_rot only) ---
    hull: bool | str | list[int] | list[list[int]] | None = None,
    hull_color: str | list[str] | None = None,
    hull_opacity: float | None = None,
    hull_edge: bool | None = None,
    hull_edge_width_ratio: float | None = None,
    hull_color_type: str = "type",
    pore: bool = False,
    ring_max_size: int = 100,
    ring_min_size: int = 3,
    face_planarity: float = 0.25,
    pore_color: str | None = None,
    pore_opacity: float | None = None,
    # --- Crystal / cell (gif_rot only, when molecule has cell_data) ---
    no_cell: bool = False,
    axes: bool | None = None,
    axis: str | None = None,
    supercell: tuple[int, int, int] = (1, 1, 1),
    ghosts: bool | None = None,
    cell_color: str | None = None,
    cell_width: float | None = None,
    ghost_opacity: float | None = None,
    unwrap: bool = False,
) -> GIFResult:
    """Render a molecule to an animated GIF and return a :class:`GIFResult`.

    The result displays the GIF inline in Jupyter via ``_repr_html_``.
    Access the file path via ``result.path``.

    At least one of *gif_rot*, *gif_bounce*, *gif_trj*, *gif_ts*, *gif_vib*, or *gif_diffuse* must be set.

    Parameters
    ----------
    molecule:
        A :class:`Molecule` from :func:`load`, or a file path.  For
        *gif_ts*, *gif_vib*, and *gif_trj* modes, a file path is required (the
        trajectory or vibration data is read directly from disk).
    gif_rot:
        Rotation axis: ``"x"``, ``"y"``, ``"z"``, diagonal (``"xy"``,
        …), or a 3-digit Miller index (``"111"``). Pass ``True`` to use
        the default ``"y"`` axis.
    gif_trj:
        Trajectory animation — *molecule* must be a multi-frame XYZ with a
        fixed atom count, unless *var_atoms* is set.
    trj_bonds:
        Rebuild the molecular graph from every frame instead of once from
        the last frame, so changing connectivity (e.g. NEB-TS MEPs) is shown
        correctly.
    var_atoms:
        Allow *gif_trj* frames with differing atom counts instead of
        raising an error. Multiplicity is inferred independently for each
        frame, since the electron-count parity can change.
    trj_reference_frame:
        Zero-based trajectory frame corresponding to *reference_graph*.
        The same frame is used to derive a rotation that is applied to all
        trajectory frames. By default this matches the frame used by
        :func:`load`: the first frame for XYZ and the last geometry for QM
        outputs.
    gif_bounce:
        Bounce rotation GIF. Either an amplitude in degrees (axis defaults
        to ``"y"``) or a ``(degrees, axis)`` tuple — e.g. ``50`` or
        ``(50, "xy")``. *axis* uses the same vocabulary as *gif_rot*.
        Mutually exclusive with *gif_rot*.
    gif_ts:
        Transition-state vibration animation (requires ``xyzrender[ts]``).
    gif_vib:
        Animate a vibrational transition from a frequency calculation.
    vib_frames:
        Vibration frame count (a positive multiple of four).
    vib_scale:
        Positive multiplier for the vibration displacement amplitude.
    vib_label:
        Display the selected mode's calculated frequency on every frame.
    ts_bonds:
        Manual transition-state bond pairs using 1-indexed atom numbers.
        In *gif_ts* mode, supplying this skips automatic TS identification.
    detect_nci:
        Detect geometric non-covalent interactions.  ``True`` selects all
        xyzgraph NCI types; a type/group name or list selects only those
        interactions.  Groups are ``hb``, ``pi``, and ``ion``.
    cmap, bond_cmap:
        Atom or bond scalars as 1-indexed dictionaries or text-file paths, as in
        :func:`render`. Only one map may be active. Explicit missing bond pairs
        are drawn with the dotted NCI style on each frame. RenderConfig maps
        instead use internal 0-indexed atom numbers.
    cmap_range, cmap_palette, cmap_symm, cbar:
        Shared scalar range, palette, symmetric range and colorbar controls.
    output:
        Output ``.gif`` path.  Defaults to ``<stem>.gif`` beside *molecule*.
    gif_fps:
        Frames per second.
    rot_frames:
        Number of frames for a full rotation.
    ts_frame:
        Reference frame index for TS detection (0-indexed).
    reference_graph:
        Explicit orientation reference for trajectory/vibration GIFs. Trajectory
        references match the first XYZ frame or the last QM geometry and suppress PCA.
    annotation_graph:
        Trajectory TS/NCI edge attributes to copy without changing orientation.
    config:
        Preset name, JSON path, or pre-built :class:`~xyzrender.types.RenderConfig`.

    Returns
    -------
    GIFResult
        Wrapper with path to the written GIF file.
    """
    from xyzrender.gif import (
        ROTATION_AXES,
        render_diffuse_gif,
        render_rotation_gif,
        render_trajectory_gif,
        render_vibration_gif,
    )

    if isinstance(gif_rot, bool):
        gif_rot = "y" if gif_rot else None

    if isinstance(gif_bounce, tuple):
        bounce_deg, bounce_ax = gif_bounce
    else:
        bounce_deg, bounce_ax = gif_bounce, None

    has_vibration = gif_ts or gif_vib is not None

    if not (gif_rot or bounce_deg is not None or gif_trj or has_vibration or gif_diffuse):
        msg = "render_gif: set gif_rot, gif_bounce, gif_trj=True, gif_ts=True, gif_vib=MODE, or gif_diffuse=True"
        raise ValueError(msg)

    if gif_vib is not None and (isinstance(gif_vib, bool) or not isinstance(gif_vib, int) or gif_vib < 0):
        msg = "render_gif: gif_vib must be a zero-based mode index (an integer >= 0)"
        raise ValueError(msg)
    if not np.isfinite(vib_scale) or vib_scale <= 0:
        msg = "render_gif: vib_scale must be finite and > 0"
        raise ValueError(msg)
    if vib_frames is not None and (
        isinstance(vib_frames, bool) or not isinstance(vib_frames, int) or vib_frames <= 0 or vib_frames % 4 != 0
    ):
        msg = "render_gif: vib_frames must be a positive multiple of 4"
        raise ValueError(msg)
    if gif_ts and gif_vib is not None:
        msg = "render_gif: gif_ts and gif_vib are mutually exclusive"
        raise ValueError(msg)
    if has_vibration and gif_trj:
        msg = "render_gif: vibration modes and gif_trj are mutually exclusive"
        raise ValueError(msg)

    if gif_diffuse and (has_vibration or gif_trj):
        msg = "render_gif: gif_diffuse is mutually exclusive with vibration / gif_trj modes"
        raise ValueError(msg)

    if bounce_deg is not None:
        if bounce_deg <= 0:
            msg = "render_gif: gif_bounce must be > 0"
            raise ValueError(msg)
        if gif_trj or gif_diffuse:
            msg = "render_gif: gif_bounce is mutually exclusive with gif_trj / gif_diffuse"
            raise ValueError(msg)
        if gif_rot:
            msg = (
                "render_gif: gif_bounce and gif_rot are mutually exclusive — use gif_bounce=(deg, axis) to set the axis"
            )
            raise ValueError(msg)

    if (mo or dens) and (has_vibration or gif_trj or gif_diffuse):
        active_surf = "mo" if mo else "dens"
        active_gif = (
            "gif_ts" if gif_ts else ("gif_vib" if gif_vib is not None else ("gif_trj" if gif_trj else "gif_diffuse"))
        )
        msg = f"render_gif: {active_surf} surface is only supported with gif_rot, not {active_gif}"
        raise ValueError(msg)

    if overlay is not None and (has_vibration or gif_trj):
        msg = "render_gif: overlay= is only supported with gif_rot"
        raise ValueError(msg)

    if overlay is not None and (mo or dens):
        msg = "render_gif: overlay= is mutually exclusive with surface rendering (mo/dens)"
        raise ValueError(msg)

    # skeletal_style is a 2D line diagram — GIF rotation/animation is not meaningful
    _cd_flag = (isinstance(config, str) and config == "skeletal") or (
        not isinstance(config, str) and config.skeletal_style
    )
    if _cd_flag:
        msg = "render_gif: skeletal_style is not supported with GIF rendering"
        raise ValueError(msg)

    for _name, _ax in (("gif_rot", gif_rot), ("gif_bounce axis", bounce_ax)):
        if not _ax or _ax in ROTATION_AXES:
            continue
        test = _ax.lstrip("-")
        if not (test.isdigit() and len(test) >= 3):
            msg = f"render_gif: invalid {_name} {_ax!r} — use 'x', 'y', 'z', or 3-digit Miller index"
            raise ValueError(msg)

    if rot_frames != 120 and not gif_rot and bounce_deg is None:
        logger.warning("rot_frames has no effect without gif_rot")
    if (only is not None or exclude is not None) and (has_vibration or gif_trj):
        msg = (
            "only/exclude atom filters are only supported for render_gif() rotation/diffuse modes, not trajectory modes"
        )
        raise ValueError(msg)
    if (has_vibration or gif_trj) and (axis is not None or supercell != (1, 1, 1) or ghosts or axes or hide_metals):
        raise ValueError("dynamic GIFs do not support periodic expansion, cell axes or metal filtering")
    if unwrap and has_vibration:
        raise ValueError("vibration unwrap requires prepared equilibrium and displacement sources")
    if unwrap and gif_trj and reference_graph is not None:
        raise ValueError("trajectory unwrap requires a source-owned view rather than an untracked reference graph")
    if vib_frames is not None and not has_vibration:
        logger.warning("vib_frames has no effect without gif_ts or gif_vib")
    if vib_label and not has_vibration:
        logger.warning("vib_label has no effect without gif_ts or gif_vib")

    # Resolve input once; retain the source path for trajectory reading and output naming.
    if isinstance(molecule, Molecule):
        if has_vibration or gif_trj:
            msg = (
                "render_gif: pass a file path (not a Molecule) for gif_ts / gif_vib / gif_trj modes — "
                "the trajectory is read from disk."
            )
            raise ValueError(msg)
        mol_path = None
    else:
        mol_path = Path(str(molecule))
    trajectory_sources = None
    trajectory_reference = None
    if gif_trj:
        from xyzrender.readers import _read_frame_sources

        assert mol_path is not None
        trajectory_sources = _read_frame_sources(mol_path, var_atoms=var_atoms)
        if len(trajectory_sources) < 2:
            raise ValueError("render_gif(gif_trj=True) requires a multi-frame XYZ file")
        trajectory_reference = trj_reference_frame
        if trajectory_reference is None:
            trajectory_reference = 0 if mol_path.suffix.lower() == ".xyz" else len(trajectory_sources) - 1
        if not 0 <= trajectory_reference < len(trajectory_sources):
            raise ValueError(
                f"Trajectory reference frame {trajectory_reference} is out of range "
                f"for {len(trajectory_sources)} frames"
            )
        volume_compatible = True
        if unwrap:
            normalized = [_unwrap_source_input(source) for source in trajectory_sources]
            volume_compatible = normalized[trajectory_reference] is None
            trajectory_sources = [
                new if new is not None else old for old, new in zip(trajectory_sources, normalized, strict=True)
            ]
        if reference_graph is not None:
            varying = len({len(source.data.atoms) for source in trajectory_sources}) > 1
            trajectory_sources = [
                replace(
                    source,
                    charge=reference_graph.graph.get("total_charge", 0),
                    multiplicity=source.multiplicity if varying else reference_graph.graph.get("multiplicity"),
                )
                for source in trajectory_sources
            ]
        mol = _molecule_from_source(
            trajectory_sources[trajectory_reference],
            camera=False,
            volume_compatible=volume_compatible,
        )
    else:
        mol = _resolve_render_molecule(molecule, unwrap=unwrap)
    if only is not None or exclude is not None:
        mol = _filter_molecule_atoms(mol, only=only, exclude=exclude)

    cfg = _prepare_source_style(
        config,
        mol,
        no_cell=no_cell,
        cell_color=cell_color,
        cell_width=cell_width,
        ghost_opacity=ghost_opacity,
        canvas_size=canvas_size,
        atom_scale=atom_scale,
        bond_width=bond_width,
        atom_stroke_width=atom_stroke_width,
        bond_color=bond_color,
        bond_outline_color=bond_outline_color,
        bond_outline_width=bond_outline_width,
        mo_outline_color=mo_outline_color,
        mo_outline_width=mo_outline_width,
        ts_element=ts_element,
        ts_dash=ts_dash,
        ts_width=ts_width,
        nci_element=nci_element,
        nci_dash=nci_dash,
        nci_width=nci_width,
        background=background,
        transparent=transparent,
        gradient=gradient,
        gradient_bands=gradient_bands,
        hue_shift_factor=hue_shift_factor,
        light_shift_factor=light_shift_factor,
        saturation_shift_factor=saturation_shift_factor,
        fog=fog,
        fog_strength=fog_strength,
        fog_color=fog_color,
        label_font_size=label_font_size,
        vdw_opacity=vdw_opacity,
        vdw_scale=vdw_scale,
        atom_gradient_strength=atom_gradient_strength,
        bond_gradient_strength=bond_gradient_strength,
        vdw_gradient_strength=vdw_gradient_strength,
        hide_bonds=hide_bonds,
        unbond=unbond,
        bond=bond,
        ts_bonds=ts_bonds,
        cmap=cmap,
        bond_cmap=bond_cmap,
        cmap_range=cmap_range,
        cmap_palette=cmap_palette,
        cmap_symm=cmap_symm,
        cbar=cbar,
        mol_color=mol_color,
        highlight=highlight,
        regions=regions,
        ts_color=ts_color,
        nci_color=nci_color,
        bond_color_by_element=bond_color_by_element,
        bond_gradient=bond_gradient,
        dof=dof,
        dof_strength=dof_strength,
        glow=glow,
        glow_strength=glow_strength,
        radius_scale=radius_scale,
        surface_style=surface_style,
        haptic=haptic,
        mo=mo,
        hy=hy,
        no_hy=no_hy,
        bo=bo,
        orient=orient,
        opacity=None if overlay is not None else opacity,
        normal_mode=gif_vib is not None,
        overlay_config=overlay_config,
        auto_align=auto_align,
    )

    _dynamic_nci = gif_ts or gif_trj
    if detect_nci and not _dynamic_nci:
        mol = mol.copy()
        if mol.ensemble is not None:
            ens = copy.copy(mol.ensemble)
            ens.conformer_graphs = _detect_ensemble_ncis(
                mol.graph, ens.positions, detect_nci, conformer_graphs=ens.conformer_graphs
            )
            mol.ensemble = ens
            mol.graph = ens.conformer_graphs[ens.reference_idx]
        else:
            from xyzrender.readers import detect_nci as _detect_nci

            mol.graph = _detect_nci(mol.graph, detect_nci)

    # --- Convex hull / pore (detection + config) ---
    _apply_hull_pore_workflow(
        cfg,
        mol.graph,
        hull=hull,
        hull_color=hull_color,
        hull_opacity=hull_opacity,
        hull_edge=hull_edge,
        hull_edge_width_ratio=hull_edge_width_ratio,
        hull_color_type=hull_color_type,
        pore=pore,
        pore_color=pore_color,
        pore_opacity=pore_opacity,
        supercell=supercell,
        face_planarity=face_planarity,
        cell_data=mol.cell_data,
        ring_max_size=ring_max_size,
        ring_min_size=ring_min_size,
        skip_hull_if_active=True,
    )

    if hide_metals:
        mol = _hide_metals(mol, cfg)

    # Surface / hull mutual exclusivity (also catches hull set on pre-built config)
    if cfg.show_convex_hull and (mo or dens):
        msg = "render_gif: convex hull and surface rendering (mo/dens) are mutually exclusive"
        raise ValueError(msg)

    # Resolve output path
    if output is not None:
        gif_path = Path(output)
    elif mol_path is not None:
        gif_path = mol_path.with_suffix(".gif")
    else:
        import tempfile

        _, tmp = tempfile.mkstemp(suffix=".gif")
        gif_path = Path(tmp)

    if gif_path.suffix.lower() != ".gif":
        msg = f"render_gif: output must have .gif extension, got {gif_path.suffix!r}"
        raise ValueError(msg)

    # Resolve the caller's reference once, before dispatching any GIF mode.
    rmol = mol.copy()

    if ref is not None and not gif_diffuse:
        _ref_mol = rmol
        if (gif_trj or has_vibration) and reference_graph is not None:
            _ref_mol = Molecule(graph=copy.deepcopy(reference_graph), cell_data=copy.deepcopy(mol.cell_data))
        _ref_path = Path(ref)
        if _ref_path.is_file():
            _apply_ref_orientation(_ref_mol, _ref_path, cfg)
        else:
            _apply_and_save_ref(_ref_mol, cfg, _ref_path)
        rmol = _ref_mol
        if gif_trj or has_vibration:
            reference_graph = rmol.graph

    # --- Dispatch ---

    if has_vibration:
        # render_vibration_gif reads mol_path directly — no ref_graph load needed.
        _vib_axis = bounce_ax or gif_rot or ("y" if bounce_deg is not None else None)
        vib_cfg = cfg
        if gif_vib is not None and cfg.ts_bonds:
            vib_cfg = copy.copy(cfg)
            vib_cfg.ts_bonds = []
        render_vibration_gif(
            path=str(mol_path),
            config=vib_cfg,
            output=str(gif_path),
            charge=mol.graph.graph.get("total_charge", 0),
            multiplicity=mol.graph.graph.get("multiplicity"),
            gif_vib=gif_vib,
            vib_frames=vib_frames,
            vib_scale=vib_scale,
            vib_label=vib_label,
            fps=gif_fps,
            ts_frame=ts_frame,
            reference_graph=reference_graph,
            detect_nci=detect_nci,
            # Ordinary normal modes must never enter graphRC's TS-analysis
            # path.  TS auto-detection is only meaningful for gif_ts.
            auto_detect_ts=gif_ts and ts_bonds is None and not cfg.ts_bonds,
            axis=_vib_axis,
            n_frames=rot_frames if _vib_axis else None,
            bounce_degrees=float(bounce_deg) if bounce_deg is not None else None,
        )
        logger.info("GIF written to %s", gif_path)
        return GIFResult(gif_path)

    if gif_trj:
        assert trajectory_sources is not None
        assert trajectory_reference is not None
        frames = [
            {
                "symbols": [symbol for symbol, _ in source.data.atoms],
                "positions": [position for _, position in source.data.atoms],
                "_source": source,
            }
            for source in trajectory_sources
        ]
        render_trajectory_gif(
            frames=frames,
            config=cfg,
            output=str(gif_path),
            fps=gif_fps,
            reference_graph=reference_graph,
            reference_frame=trajectory_reference,
            annotation_graph=annotation_graph,
            axis=gif_rot,
            trj_bonds=trj_bonds,
            detect_nci=detect_nci,
        )
        logger.info("GIF written to %s", gif_path)
        return GIFResult(gif_path)

    elif gif_diffuse:
        from xyzrender.diffuse import parse_anchor

        if cfg.unbond or cfg.bond or cfg.haptic:
            from xyzrender.bond_rules import apply_bond_rules

            apply_bond_rules(rmol.graph, cfg)

        render_diffuse_gif(
            graph=rmol.graph,
            config=cfg,
            output=str(gif_path),
            fps=gif_fps,
            n_frames=diffuse_frames,
            noise=diffuse_noise,
            bonds=diffuse_bonds,
            reverse=diffuse_reverse,
            rotation_axis=gif_rot,
            rotation_degrees=float(diffuse_rot) if diffuse_rot else 360.0,
            anchor=parse_anchor(anchor),
        )
        logger.info("GIF written to %s", gif_path)
        return GIFResult(gif_path)

    else:
        if rmol.ensemble is not None:
            rmol = _realize_ensemble(
                rmol,
                z_nudge=False,
                overlay=overlay is not None,
                surfaces=bool(mo or dens),
                axis=axis,
                supercell=supercell,
                ghosts=ghosts,
                axes=axes,
            )

        # Overlay & Bond Rules
        if overlay is not None:
            # _setup_overlay PCA-orients and clears cfg.auto_orient — let it through.
            rmol = _apply_overlay(
                mol,
                rmol,
                cfg,
                overlay,
                overlay_color=overlay_color,
                overlay_opacity=opacity,
                align_atoms=align_atoms,
                has_surfaces=bool(mo or dens),
            )

        if cfg.unbond or cfg.bond or cfg.haptic:
            from xyzrender.bond_rules import apply_bond_rules

            apply_bond_rules(rmol.graph, cfg)

        # Vectors & Cell Config
        _combine_vector_sources(
            cfg,
            rmol.graph,
            vector=vector,
            vector_scale=vector_scale,
            vector_color=vector_color,
            cell_data=rmol.cell_data,
            axes=(not no_cell) if axes is None else axes,
        )

        if rmol.cell_data is not None:
            _apply_cell_config(
                rmol,
                cfg,
                axis=axis,
                supercell=supercell,
                ghosts=ghosts,
                bo_explicit=bo,
                unwrap=unwrap,
            )

        # Surfaces
        cube_data = rmol.cube_data
        mo_p = dens_p = None
        if cube_data is not None and (mo or dens):
            from xyzrender.config import build_surface_params

            mo_p, dens_p, _, _ = build_surface_params(
                cfg,
                SurfaceOverrides(
                    iso=iso,
                    mo_pos_color=mo_pos_color,
                    mo_neg_color=mo_neg_color,
                    mo_blur=mo_blur,
                    mo_upsample=mo_upsample,
                    flat_mo=flat_mo,
                    dens_color=dens_color,
                ),
                has_mo=mo,
                has_dens=dens,
            )

        render_rotation_gif(
            graph=rmol.graph,
            config=cfg,
            output=str(gif_path),
            fps=gif_fps,
            n_frames=rot_frames,
            axis=bounce_ax or gif_rot or "y",
            bounce_degrees=float(bounce_deg) if bounce_deg is not None else None,
            mo_params=mo_p,
            mo_cube=cube_data if mo_p is not None else None,
            dens_params=dens_p,
            dens_cube=cube_data if dens_p is not None else None,
            _surface_pose=rmol._surface_pose(cube_data) if cube_data is not None and (mo_p or dens_p) else None,
        )
        logger.info("GIF written to %s", gif_path)
        return GIFResult(gif_path)


# ---------------------------------------------------------------------------
# Ensemble overlay
# ---------------------------------------------------------------------------


def _resolve_ensemble_colors(
    ensemble_color: str | list[str] | None,
    n_conformers: int,
) -> list[str] | None:
    """Resolve ensemble colour spec to one hex string per conformer.

    ``"cpk"`` renders each conformer with standard per-element CPK atom
    colours (returns ``None``).  Otherwise the spec may be a palette name
    (sampled across *n_conformers*), a single hex / named colour (broadcast),
    a comma-separated list, or an explicit list of colours.  When the spec is
    unspecified (``None``) or otherwise unrecognised, the default palette
    (:data:`xyzrender.colors.DEFAULT_ENSEMBLE_PALETTE`) is used.
    """
    from xyzrender.colors import DEFAULT_ENSEMBLE_PALETTE, PALETTES, sample_palette

    if ensemble_color is None:  # unspecified -> default palette
        ensemble_color = DEFAULT_ENSEMBLE_PALETTE
    if isinstance(ensemble_color, list):  # explicit per-conformer colours
        return [resolve_color(c) for c in ensemble_color]
    if ensemble_color.strip().lower() == "cpk":  # per-element CPK atom colours
        return None
    if ensemble_color in PALETTES:  # palette name, sampled across conformers
        return sample_palette(ensemble_color, n_conformers)
    parts = [c.strip() for c in ensemble_color.split(",")]
    if len(parts) > 1:  # comma-separated colours
        return [resolve_color(c) for c in parts]
    try:  # single hex / named colour, broadcast to every conformer
        return [resolve_color(ensemble_color)] * n_conformers
    except ValueError:  # unrecognised -> default palette
        return sample_palette(DEFAULT_ENSEMBLE_PALETTE, n_conformers)


def _detect_ensemble_ncis(
    reference_graph: nx.Graph,
    aligned_positions: list[np.ndarray] | np.ndarray,
    selection: bool | str | list[str] = True,
    *,
    conformer_graphs: list[nx.Graph] | None = None,
) -> list[nx.Graph]:
    """Detect selected NCIs, preserving independently rebuilt topology."""
    from xyzgraph.nci import NCIAnalyzer, build_nci_graph

    from xyzrender.nci_filter import resolve_nci_types

    selected_types = resolve_nci_types(selection)
    if conformer_graphs is not None:
        from xyzrender.readers import detect_nci

        result = []
        for source, positions in zip(conformer_graphs, aligned_positions, strict=True):
            graph = copy.deepcopy(source)
            real_nodes = [n for n, data in graph.nodes(data=True) if data.get("symbol") != "*"]
            for node, position in zip(real_nodes, positions, strict=True):
                graph.nodes[node]["position"] = tuple(float(value) for value in position)
            result.append(detect_nci(graph, selection))
        return result

    topology_graph = copy.deepcopy(reference_graph)
    topology_graph.remove_edges_from([(i, j) for i, j, data in topology_graph.edges(data=True) if data.get("NCI")])
    topology_graph.remove_nodes_from(topology_graph.graph.get("nci_centroid", []))
    for key in ("ncis", "nci_centroid", "nci_centroid_sites"):
        topology_graph.graph.pop(key, None)

    analyzer = NCIAnalyzer(topology_graph)
    atom_nodes = list(topology_graph.nodes())
    conformer_graphs = []
    for frame_positions in aligned_positions:
        for node, position in zip(atom_nodes, frame_positions, strict=True):
            topology_graph.nodes[node]["position"] = tuple(float(value) for value in position)
        ncis = analyzer.detect(np.asarray(frame_positions))
        if selected_types is not None:
            ncis = [nci for nci in ncis if nci.type in selected_types]
        topology_graph.graph["ncis"] = ncis
        conformer_graphs.append(build_nci_graph(topology_graph, ncis))

    return conformer_graphs


def _realize_ensemble(
    mol: Molecule,
    *,
    z_nudge: bool,
    overlay: bool,
    surfaces: bool,
    axis: str | None,
    supercell: tuple[int, int, int],
    ghosts: bool | None,
    axes: bool | None,
) -> Molecule:
    """Realize molecular comparison geometry without inventing a shared cell."""
    from xyzrender.ensemble import merge_graphs

    if overlay:
        raise ValueError("ensemble cannot be combined with overlay=")
    if surfaces:
        raise ValueError("ensemble: surface rendering (mo/dens/esp/nci) is not supported")
    if axis is not None or supercell != (1, 1, 1) or ghosts or axes:
        raise ValueError("ensemble molecular display does not support periodic expansion or cell axes")
    ens = mol.ensemble
    assert ens is not None
    graph = merge_graphs(
        mol.graph,
        ens.positions,
        conformer_colors=ens.colors,
        conformer_opacities=ens.opacities,
        conformer_graphs=ens.conformer_graphs,
        z_nudge=z_nudge,
        _reference_idx=ens.reference_idx,
    )
    graph.graph.pop("lattice", None)
    graph.graph.pop("lattice_origin", None)
    return Molecule(graph=graph, oriented=mol.oriented)


def _prepare_ensemble(
    molecule: list[SourceInput] | Molecule,
    *,
    reference_frame: int = 0,
    align_atoms: list[int] | None = None,
    ensemble_color: str | list[str] | None = None,
    ensemble_opacity: float | None = None,
    auto_align: bool = True,
    nci_detect: bool | str | list[str] = False,
    reference_mol: Molecule | None = None,
    unwrap: bool = False,
) -> Molecule:
    """Admit and prepare a new source collection or an existing ensemble.

    Canonical frames are RMSD-aligned onto *reference_frame* using
    index-based pairing (atom *i* in each frame corresponds to atom *i* in
    the reference frame).

    Canonical builder inputs own geometry, units, cell and resolved chemistry.
    Alignment rows are already zero-based here. Chemistry is shared only when
    source policies agree; a rebuild request binds each frame independently.
    Load has already checked collection size, reference bounds and atom order.
    Full-scaffold chemistry and alignment precede visibility filtering. This
    owner admits the reference and normalizes requested physical geometry
    before compiling frames; re-preparation does not re-admit a built model.
    SourceFrame owns visible source rows; their order is preserved regardless
    of graph node labels or the correspondence tuple's storage order.

    With fixed topology, NCI detection reuses one analyzer but decorates each
    conformer independently so geometry-dependent interactions remain distinct.

    Source inputs construct a new collection, even when a supplied reference
    is itself an ensemble. An existing model retains its preparation recipe
    and appearance, and a no-op physical request returns that model unchanged.
    """
    from xyzrender.ensemble import _alignment_poses

    previous = molecule if isinstance(molecule, Molecule) else None
    retained = previous.ensemble if previous is not None else None
    if previous is not None:
        if retained is None or not retained._sources or not retained._poses:
            raise ValueError("ensemble unwrap requires complete canonical frame sources")
        sources = list(retained._sources)
        reference_mol = previous
        reference_frame = retained.reference_idx
        align_atoms = list(retained._align_atoms) if retained._align_atoms is not None else None
        auto_align = retained._auto_align
        nci_detect = True if retained._nci_types is None else sorted(retained._nci_types)
    else:
        assert isinstance(molecule, list)
        sources = list(molecule)
    ref_symbols = [s for s, _ in sources[reference_frame].data.atoms]

    # Admission reads graph/cell data; own those only when compilation changes
    # them. A no-op unwrap returns the original collection without a graph copy.
    reference = copy.copy(reference_mol) if reference_mol is not None else None
    if reference is not None:
        reference.ensemble = None
    rows = list(range(len(ref_symbols)))
    view = RigidTransform(np.eye(3), np.zeros(3), np.zeros(3))
    if reference is not None:
        real_nodes = [n for n, d in reference.graph.nodes(data=True) if d.get("symbol") != "*"]
        frame = reference._source()
        if previous is not None:
            # Loaded collections already own canonical sources and source rows.
            view = frame.pose
            by_node = dict(frame.nodes)
            rows = [by_node[node] for node in real_nodes]
        else:
            if [s for s, _ in frame.atoms] == ref_symbols and len(frame.nodes) == len(real_nodes):
                view = frame.pose
                by_node = dict(frame.nodes)
                rows = [by_node[node] for node in real_nodes]
                canonical_atoms = list(frame.atoms)
                source = reference._input or sources[reference_frame]
            else:
                if len(frame.nodes) < len(frame.atoms) or len(real_nodes) != len(ref_symbols):
                    raise ValueError("ensemble: filtered reference requires known full-source geometry")
                canonical_atoms = [
                    (reference.graph.nodes[n]["symbol"], tuple(reference.graph.nodes[n]["position"]))
                    for n in real_nodes
                ]
                source = sources[reference_frame]
                reference._input = None
                reference._source_frame = SourceFrame.from_graph(reference.graph, volume_compatible=False)
            if rows != sorted(rows) or [reference.graph.nodes[n]["symbol"] for n in real_nodes] != [
                ref_symbols[i] for i in rows
            ]:
                raise ValueError(
                    "ensemble: reference molecule must use the same atom identities and order as the source"
                )
            cell = copy.deepcopy(reference.cell_data)
            if cell is not None:
                view.inverse().apply_cell(cell)
            if reference._input is None:
                # A supplied graph owns its declared chemistry; the source file
                # cannot supply replacement charges or topology for this reference.
                data = source.data
                if len(real_nodes) == len(ref_symbols):
                    node_rows = dict(reference._source().nodes)
                    bonds = [
                        (node_rows[u], node_rows[v], edge.get("bond_order", 1.0))
                        for u, v, edge in reference.graph.edges(data=True)
                        if u in node_rows and v in node_rows and not edge.get("NCI") and not edge.get("TS")
                    ]
                    charges = [reference.graph.nodes[node].get("formal_charge") for node in real_nodes]
                    data = replace(
                        data, bonds=bonds, formal_charges=charges if all(c is not None for c in charges) else None
                    )
                source = replace(
                    source,
                    data=data,
                    charge=reference.graph.graph.get("total_charge", source.charge),
                    multiplicity=reference.graph.graph.get("multiplicity", source.multiplicity),
                    rebuild=False,
                )
            sources[reference_frame] = replace(
                source,
                data=replace(source.data, atoms=canonical_atoms, pbc_cell=None if cell is None else cell.lattice),
                cell_data=cell,
            )

    normalized = [_unwrap_source_input(source) for source in sources] if unwrap else [None] * len(sources)
    if unwrap and previous is not None and all(source is None for source in normalized):
        return previous
    selected_rows = None
    if any(source is not None for source in normalized):
        if reference is not None:
            assert reference_mol is not None
            frame = reference._source()
            known_nci = nci_detect or sources[reference_frame].nci_types is None or sources[reference_frame].nci_types
            if not known_nci and (
                "ncis" in reference.graph.graph
                or any(d.get("symbol") == "*" for _, d in reference.graph.nodes(data=True))
            ):
                raise ValueError("ensemble unwrap requires the original companion preparation requests")
            selected_rows = rows
            if reference._input is None:
                if len(frame.nodes) != len(frame.atoms):
                    raise ValueError("ensemble unwrap requires complete declared reference chemistry")
                reference = _prepare_model(reference, unwrap=True)
                if reference.graph is reference_mol.graph:
                    reference = reference.copy()
            else:
                reference = _molecule_from_source(
                    normalized[reference_frame] or sources[reference_frame],
                    camera=False,
                    volume_compatible=frame.volume_compatible and normalized[reference_frame] is None,
                )
                reference._apply_pose(view)
                reference.oriented = reference_mol.oriented
            # Changed physical geometry is compiled on the complete scaffold;
            # the original visibility is applied once to the finished collection.
            rows = list(range(len(ref_symbols)))
        sources = [new if new is not None else old for old, new in zip(sources, normalized, strict=True)]
    elif reference is not None:
        reference = reference.copy()
    if reference is None:
        reference = _molecule_from_source(
            sources[reference_frame], camera=False, volume_compatible=normalized[reference_frame] is None
        )
    if reference._input is not None:
        reference._input = sources[reference_frame]
    if reference.cell_data is not None:
        reference.graph.graph.update(
            lattice=reference.cell_data.lattice, lattice_origin=reference.cell_data.cell_origin
        )
    else:
        reference.graph.graph.pop("lattice", None)
        reference.graph.graph.pop("lattice_origin", None)

    source_positions = [np.asarray([point for _, point in source.data.atoms], dtype=float) for source in sources]
    alignments = (
        _alignment_poses(source_positions, reference_frame=reference_frame, align_atoms=align_atoms)
        if auto_align
        else [RigidTransform(np.eye(3), np.zeros(3), np.zeros(3)) for _ in sources]
    )
    poses = [pose.then(view) for pose in alignments]
    positions = [pose.points(points)[rows] for pose, points in zip(poses, source_positions, strict=True)]
    if reference_mol is None:
        reference._apply_pose(poses[reference_frame])

    rebuild = any(source.rebuild for source in sources) or any(
        source.chemistry != sources[reference_frame].chemistry for source in sources
    )
    conformer_graphs = None
    if rebuild:
        conformer_graphs = []
        for i, source in enumerate(sources):
            if i == reference_frame:
                model = reference
            else:
                model = _molecule_from_source(source, camera=False, volume_compatible=True)
                model._apply_pose(poses[i])
                if len(rows) != len(ref_symbols):
                    model = _filter_molecule_atoms(model, only=",".join(str(row + 1) for row in rows))
            conformer_graphs.append(model.graph)
    if nci_detect:
        conformer_graphs = _detect_ensemble_ncis(
            reference.graph,
            positions,
            nci_detect,
            conformer_graphs=conformer_graphs,
        )
        reference.graph = conformer_graphs[reference_frame]
        for source, pose, graph in zip(sources, poses, conformer_graphs, strict=True):
            cell = copy.deepcopy(source.cell_data)
            if cell is not None:
                pose.apply_lattice(graph, cell)
            else:
                graph.graph.pop("lattice", None)
                graph.graph.pop("lattice_origin", None)
    colors = _resolve_ensemble_colors(ensemble_color, len(sources)) if retained is None else retained.colors
    ensemble = EnsembleFrames(
        positions=np.stack(positions),
        colors=list(colors) if colors is not None else [None] * len(sources),
        opacities=(
            [ensemble_opacity if i != reference_frame else None for i in range(len(sources))]
            if retained is None
            else list(retained.opacities)
        ),
        conformer_graphs=conformer_graphs,
        reference_idx=reference_frame,
    )
    ensemble._sources = tuple(sources)
    ensemble._auto_align = auto_align
    ensemble._align_atoms = tuple(align_atoms) if align_atoms is not None else None
    if nci_detect:
        from xyzrender.nci_filter import resolve_nci_types

        ensemble._nci_types = resolve_nci_types(nci_detect)
    ensemble._poses = tuple(poses)
    reference.cube_data = None
    reference.ensemble = ensemble
    if selected_rows is not None and len(selected_rows) != len(ref_symbols):
        reference = _filter_molecule_atoms(reference, only=",".join(str(row + 1) for row in selected_rows))
    return reference


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _iter_atom_filter_specs(spec: _AtomSelector | list[_AtomSelector]) -> list[_AtomSelector]:
    """Normalize a single selector or selector list for only/exclude filters."""
    if isinstance(spec, str):
        return [spec]
    if isinstance(spec, list):
        if not spec:
            return []
        if all(isinstance(v, int) for v in spec):
            return [cast("list[int]", spec)]
        specs: list[_AtomSelector] = []
        for item in spec:
            if isinstance(item, str):
                specs.append(item)
            elif isinstance(item, list) and all(isinstance(v, int) for v in item):
                specs.append(item)
            else:
                msg = f"atom filter spec must be a string or 1-indexed list[int], got {type(item)}"
                raise TypeError(msg)
        return specs
    msg = f"atom filter spec must be a string or 1-indexed list[int], got {type(spec)}"
    raise TypeError(msg)


def _resolve_filter_indices(spec: _AtomSelector | list[_AtomSelector] | None, graph: "nx.Graph") -> set[int]:
    if spec is None:
        return set()

    from xyzrender.selectors import resolve_atom_indices

    resolved: set[int] = set()
    for item in _iter_atom_filter_specs(spec):
        if isinstance(item, str):
            resolved.update(resolve_atom_indices(item, graph))
        else:
            resolved.update(resolve_atom_indices(",".join(str(i) for i in item), graph))
    return resolved


def _hide_metals(mol: Molecule, cfg: "RenderConfig") -> Molecule:
    """Remove metal atoms after hull/pore detection, remapping hull indices.

    Unlike ``exclude="M"`` (applied before hull resolution), this keeps metals
    available for ``hull="metals"`` coordination-shell detection, then drops
    them from the rendered molecule so only ligands and polyhedra remain.
    """
    from xyzgraph import DATA

    from xyzrender.hull import normalize_hull_subsets

    metal_ids = {n for n, d in mol.graph.nodes(data=True) if d.get("symbol") in DATA.metals}
    if not metal_ids:
        logger.warning("hide_metals=True but no metal atoms found in the molecular graph")
        return mol

    keep = [n for n in mol.graph.nodes() if n not in metal_ids]
    old_to_new = {old: idx for idx, old in enumerate(keep)}

    def _remap_subsets(raw: list[int] | list[list[int]] | None) -> list[list[int]] | None:
        if raw is None:
            return None
        out: list[list[int]] = []
        for subset in normalize_hull_subsets(raw):
            remapped = [old_to_new[i] for i in subset if i in old_to_new]
            if len(remapped) >= 3:
                out.append(remapped)
        return out or None

    if cfg.hull_atom_indices is not None:
        remapped = _remap_subsets(cfg.hull_atom_indices)
        cfg.hull_atom_indices = remapped
        if remapped is None:
            cfg.show_convex_hull = False

    if cfg.pore_node_ids is not None:
        remapped_pores: list[list[int]] = []
        for subset in cfg.pore_node_ids:
            news = [old_to_new[i] for i in subset if i in old_to_new]
            if news:
                remapped_pores.append(news)
        cfg.pore_node_ids = remapped_pores or None

    return _filter_molecule_atoms(mol, exclude="M")


def _unwrap_source_input(source: SourceInput) -> SourceInput | None:
    """Normalize canonical atoms/cell together, returning None for no change."""
    if source.cell_data is None:
        return None
    from xyzrender.crystal import unwrap_source_atoms

    data = source.data
    atoms = unwrap_source_atoms(data.atoms, source.cell_data, bonds=None if source.rebuild else data.bonds)
    if np.allclose([p for _, p in atoms], [p for _, p in data.atoms], atol=1e-8, rtol=0):
        return None
    return replace(source, data=replace(data, atoms=atoms, pbc_cell=source.cell_data.lattice))


def _molecule_from_source(
    source: SourceInput,
    cube_data: CubeData | None = None,
    *,
    volume_compatible: bool,
    camera: bool = True,
    unwrap: bool = False,
) -> Molecule:
    """Bind canonical input once with explicit original-volume eligibility."""
    from xyzrender.readers import build_source, detect_nci

    normalized = _unwrap_source_input(source) if unwrap else None
    camera_center = None
    if normalized is not None:
        camera_center = np.array([p for sym, p in source.data.atoms if sym != "*"], dtype=float).mean(axis=0)
        source = normalized
    graph = build_source(source)
    if source.nci_types is None or source.nci_types:
        graph = detect_nci(graph, True if source.nci_types is None else sorted(source.nci_types))
    mol = Molecule(graph=graph, cube_data=cube_data, cell_data=copy.deepcopy(source.cell_data))
    mol._input = source
    mol._source_frame = SourceFrame.from_graph(
        graph,
        atoms=source.data.atoms,
        volume_compatible=volume_compatible and normalized is None,
    )
    rotation = graph.graph.pop("camera_rotation", None)
    if rotation is not None and camera:
        mol._apply_camera(np.asarray(rotation, dtype=float), source_center=camera_center)
    return mol


def _resolve_render_molecule(molecule: str | PathLike | Molecule, *, unwrap: bool) -> Molecule:
    """Share entry preparation while public load still returns a usable graph."""
    if isinstance(molecule, Molecule):
        return _prepare_model(molecule, unwrap=unwrap)
    if not unwrap or not isinstance(molecule, (str, PathLike)):
        return _prepare_model(load(molecule), unwrap=unwrap)
    from xyzrender.readers import read_source

    path = Path(molecule)
    if not path.is_file():
        raise FileNotFoundError(f"[Errno 2] No such file or directory: '{path}'")
    source, cube = read_source(path)
    return _molecule_from_source(source, cube, unwrap=True, volume_compatible=True)


def _prepare_model(mol: Molecule, *, unwrap: bool) -> Molecule:
    """Normalize full physical geometry before selection and feature binding.

    Parsed inputs own resolved chemistry policy and file topology; their graph
    chemistry is derived. Supplied graphs own their chemistry and declared
    bonds guide geometry directly.
    Only a changed geometry needs a new graph. Its retained input and physical
    source share canonical atoms; the known view stays separate from volume
    eligibility. The caller remains untouched.
    """
    if not unwrap:
        return mol
    if mol.ensemble is not None:
        return _prepare_ensemble(mol, unwrap=True)
    if mol.cell_data is None:
        return mol

    from xyzrender.crystal import unwrap_source_atoms

    source = mol._source_frame or SourceFrame.from_graph(mol.graph)
    parsed = mol._input
    if parsed is not None:
        cell = copy.deepcopy(mol.cell_data)
        source.pose.inverse().apply_cell(cell)
        normalized = _unwrap_source_input(replace(parsed, cell_data=cell))
        if normalized is None:
            return mol
        result = _molecule_from_source(normalized, mol.cube_data, camera=False, volume_compatible=False)
        result._apply_pose(source.pose)
        result.oriented = mol.oriented
        rows = [row for _, row in source.nodes]
        if len(rows) != len(normalized.data.atoms):
            if any(d.get("symbol") == "*" for _, d in mol.graph.nodes(data=True)):
                rows.extend(n for n, d in result.graph.nodes(data=True) if d.get("symbol") == "*")
            result = _filter_molecule_atoms(result, only=",".join(str(row + 1) for row in rows))
        return result

    real = [(node, d) for node, d in mol.graph.nodes(data=True) if d.get("symbol") != "*"]
    row = {node: i for i, (node, _) in enumerate(real)}
    atoms = [(d["symbol"], tuple(d["position"])) for _, d in real]
    bonds = [
        (row[u], row[v], edge.get("bond_order", 1.0))
        for u, v, edge in mol.graph.edges(data=True)
        if u in row and v in row and not edge.get("NCI") and not edge.get("TS")
    ]
    normalized = unwrap_source_atoms(atoms, mol.cell_data, bonds=bonds)
    if np.allclose([p for _, p in normalized], [p for _, p in atoms], atol=1e-8, rtol=0):
        return mol
    if len(real) != mol.graph.number_of_nodes() or "ncis" in mol.graph.graph:
        raise ValueError(
            "Cannot unwrap a supplied decorated graph without its source and companion preparation requests"
        )
    result = mol.copy()
    result._input = None  # the supplied graph now owns geometry and chemistry
    for (node, _), (_, position) in zip(real, normalized, strict=True):
        result.graph.nodes[node]["position"] = position
    positions = source.pose.inverse().points(np.array([p for _, p in normalized], dtype=float))
    physical = list(source.atoms)
    for node, source_row in source.nodes:
        physical[source_row] = (physical[source_row][0], tuple(positions[row[node]]))
    result._source_frame = replace(source, atoms=tuple(physical), volume_compatible=False)
    return result


def _filter_molecule_atoms(
    mol: Molecule,
    *,
    only: _AtomSelector | list[_AtomSelector] | None = None,
    exclude: _AtomSelector | list[_AtomSelector] | None = None,
) -> Molecule:
    """Return a molecule with selected atoms removed and nodes relabeled.

    User selectors are resolved on the original graph.  The filtered graph is
    then relabeled to contiguous 0-based node IDs because the renderer indexes
    arrays by node ID in a few hot paths.
    """
    from xyzrender.merge import select_graph

    graph = mol.graph
    node_ids = list(graph.nodes())
    original_row = {node: row for row, node in enumerate(node_ids)}

    all_nodes = set(node_ids)
    only_indices = _resolve_filter_indices(only, graph) if only is not None else None
    exclude_indices = _resolve_filter_indices(exclude, graph) if exclude is not None else set()
    unknown = ((only_indices or set()) | exclude_indices) - all_nodes
    if unknown:
        examples = ", ".join(str(i + 1) for i in sorted(unknown)[:5])
        msg = f"only/exclude atom filter selected atom(s) outside the molecule: {examples}"
        raise ValueError(msg)

    if only_indices is None:
        keep = set(node_ids)
    else:
        keep = set(only_indices)

    keep -= exclude_indices

    ordered_keep = [nid for nid in node_ids if nid in keep]
    real_position_order = [nid for nid in node_ids if graph.nodes[nid].get("symbol") != "*"]
    position_index = {nid: idx for idx, nid in enumerate(real_position_order)}
    kept_position_indices = [position_index[nid] for nid in ordered_keep if nid in position_index]
    if not kept_position_indices:
        raise ValueError("only/exclude atom filters removed every atom")
    filtered, node_map = select_graph(graph, ordered_keep)
    for old, new in node_map.items():
        filtered.nodes[new].setdefault(_ORIGINAL_INDEX_ATTR, original_row[old])
    ensemble = None
    if mol.ensemble is not None:
        original_ensemble = mol.ensemble
        filtered_positions = original_ensemble.positions[:, kept_position_indices, :].copy()
        conformer_graphs = None
        if original_ensemble.conformer_graphs is not None:
            conformer_graphs = []
            for cg in original_ensemble.conformer_graphs:
                cg_keep = [nid for nid in ordered_keep if nid in cg and cg.nodes[nid].get("symbol") != "*"]
                if only is None:
                    cg_keep.extend(nid for nid, data in cg.nodes(data=True) if data.get("symbol") == "*")
                fg, frame_map = select_graph(cg, cg_keep)
                for row, nid in enumerate(cg.nodes()):
                    if nid in frame_map:
                        fg.nodes[frame_map[nid]].setdefault(_ORIGINAL_INDEX_ATTR, row)
                conformer_graphs.append(fg)
        ensemble = copy.copy(original_ensemble)
        ensemble.positions = filtered_positions
        ensemble.colors = list(original_ensemble.colors)
        ensemble.opacities = list(original_ensemble.opacities)
        ensemble.conformer_graphs = conformer_graphs

    result = Molecule(
        graph=filtered,
        cube_data=mol.cube_data,
        cell_data=copy.deepcopy(mol.cell_data) if mol.cell_data is not None else None,
        oriented=mol.oriented,
        ensemble=ensemble,
    )
    source = mol._source_frame or SourceFrame.from_graph(mol.graph)
    result._source_frame = source.remapped(node_map)
    result._input = mol._input
    return result


def _original_to_render_index(graph: "nx.Graph") -> dict[int, int] | None:
    if not any(_ORIGINAL_INDEX_ATTR in data for _, data in graph.nodes(data=True)):
        return None
    return {
        int(data.get(_ORIGINAL_INDEX_ATTR, nid)): idx
        for idx, (nid, data) in enumerate(graph.nodes(data=True))
        if data.get("symbol", "") != "*"
    }


def _remap_original_atom_index(idx_1based: int, mapping: dict[int, int] | None, *, what: str) -> int:
    if mapping is None:
        return idx_1based - 1
    original = idx_1based - 1
    if original not in mapping:
        msg = f"{what}: atom {idx_1based} was excluded from the render"
        raise ValueError(msg)
    return mapping[original]


def _apply_highlight(
    cfg: "RenderConfig",
    *,
    highlight: "str | list[int] | list[list[int] | str] | list[tuple] | None" = None,
    graph: "nx.Graph | None" = None,
) -> None:
    """Apply highlight atom coloring to *cfg* (mutates in place).

    Accepts multiple forms (all atom indices are 1-indexed):

    - ``str``: single group, auto-color — ``"1-5,8"``
    - ``list[int]``: single group, auto-color — ``[1, 2, 3, 4, 5]``
    - ``list[str | list[int]]``: multi-group, auto-color — ``["1-5", "10-15"]``
    - ``list[tuple]``: multi-group with colors — ``[("1-5", "blue"), ...]``
    """
    if highlight is None:
        return

    from xyzrender.colors import resolve_color
    from xyzrender.types import HighlightGroup

    palette = cfg.highlight_colors
    groups: list[HighlightGroup] = []

    from typing import cast

    # Normalise into list of (indices_spec, color_or_None)
    raw_groups: list[tuple[str | list[int], str | None]]

    if isinstance(highlight, str):
        # Single group from string: "1-5,8"
        raw_groups = [(highlight, None)]
    elif isinstance(highlight, list) and highlight:
        first = highlight[0]
        if isinstance(first, int):
            # Single group from list[int]: [1, 2, 3, 4, 5]
            raw_groups = [(cast("list[int]", highlight), None)]
        elif isinstance(first, str):
            # Multi-group from list[str]: ["1-5", "10-15"]
            raw_groups = [(cast("str", s), None) for s in highlight]
        elif isinstance(first, list):
            # Multi-group from list[list[int]]: [[1,2,3], [5,6,7,8]] — auto-color
            raw_groups = [(cast("list[int]", sub), None) for sub in highlight]
        elif isinstance(first, tuple):
            # Multi-group from list[tuple]: [("1-5", "blue"), ([1,2,3], "red"), ...]
            raw_groups = []
            for entry in highlight:
                if isinstance(entry, tuple):
                    atoms_spec = entry[0]
                    color_spec = entry[1] if len(entry) > 1 else None
                    raw_groups.append((atoms_spec, color_spec))
                else:
                    msg = f"highlight entry must be a tuple, got {type(entry)}"
                    raise TypeError(msg)
        else:
            msg = f"unexpected highlight element type: {type(first)}"
            raise TypeError(msg)
    else:
        return

    mapping = _original_to_render_index(graph) if graph is not None else None
    from xyzrender.selectors import resolve_atom_indices

    seen: set[int] = set()
    auto_idx = 0
    for atoms_spec, color_spec in raw_groups:
        if isinstance(atoms_spec, str) and graph is not None:
            indices = sorted(resolve_atom_indices(atoms_spec, graph))
        elif isinstance(atoms_spec, list) and mapping is not None:
            indices = [_remap_original_atom_index(i, mapping, what="highlight") for i in atoms_spec]
        else:
            indices = parse_atom_indices(atoms_spec)

        overlap = seen & set(indices)
        if overlap:
            examples = sorted(overlap)[:5]
            msg = f"atom(s) {', '.join(str(i + 1) for i in examples)} appear in multiple highlight groups (1-indexed)"
            raise ValueError(msg)
        seen.update(indices)

        if color_spec is not None:
            color = resolve_color(color_spec)
        else:
            color = resolve_color(palette[auto_idx % len(palette)])
            auto_idx += 1

        groups.append(HighlightGroup(indices=indices, color=color))

    cfg.highlight_groups = groups


def _apply_style_regions(
    cfg: "RenderConfig",
    graph: "nx.Graph",
    *,
    regions: "list[tuple[str | list[int], str | RenderConfig]] | None" = None,
) -> None:
    """Resolve atom specs and apply style-region overrides to *cfg*.

    Handles both user-defined regions (from ``regions=`` parameter) and
    preset-defined regions (from the JSON ``"regions"`` key on *cfg*).

    *atoms_spec* is a string (``"1-5"``, ``"M"``, ``"Pt"``) resolved via
    selectors, or a 1-indexed ``list[int]``.  *config_spec* is a preset
    name, a :class:`RenderConfig`, or (for preset regions) a dict of
    overrides merged on top of the parent config.

    User-defined regions are applied first; preset regions skip atoms
    already claimed.
    """
    import copy

    from xyzrender.config import build_region_config, load_config
    from xyzrender.selectors import resolve_atom_indices
    from xyzrender.types import StyleRegion

    mapping = _original_to_render_index(graph)
    seen: set[int] = set()

    # Preset regions first — so user regions can override with a warning
    preset_claimed: set[int] = set()
    for spec in cfg.region_specs or {}:
        preset_claimed.update(resolve_atom_indices(spec, graph))

    # --- User-defined regions ---
    for atoms_spec, config_spec in regions or []:
        if isinstance(atoms_spec, str):
            indices = sorted(resolve_atom_indices(atoms_spec, graph))
        elif mapping is not None:
            indices = [_remap_original_atom_index(i, mapping, what="regions") for i in atoms_spec]
        else:
            indices = parse_atom_indices(atoms_spec)

        # Error on user-vs-user overlap
        overlap = seen & set(indices)
        if overlap:
            examples = sorted(overlap)[:5]
            msg = f"atom(s) {', '.join(str(i + 1) for i in examples)} appear in multiple style regions (1-indexed)"
            raise ValueError(msg)
        # Warn on user-vs-preset overlap (user wins)
        preset_overlap = preset_claimed & set(indices)
        if preset_overlap:
            logger.warning(
                "style region overrides preset region for atom(s) %s",
                ", ".join(str(i + 1) for i in sorted(preset_overlap)[:5]),
            )
            preset_claimed -= preset_overlap
        seen.update(indices)

        if isinstance(config_spec, str):
            rcfg = build_region_config(config_spec)
        elif isinstance(config_spec, RenderConfig):
            rcfg = copy.copy(config_spec)
        else:
            msg = f"region config must be a preset name (str) or RenderConfig, got {type(config_spec)}"
            raise TypeError(msg)

        rcfg.style_regions = []
        cfg.style_regions.append(StyleRegion(indices=indices, config=rcfg))

    # --- Preset-defined regions (from JSON "regions" key) ---
    _pending_specs = cfg.region_specs or {}
    cfg.region_specs = None  # clear so they aren't resolved again if called twice
    for spec, region_def in _pending_specs.items():
        indices = sorted(resolve_atom_indices(spec, graph))
        free = [i for i in indices if i not in seen]
        if not free:
            continue
        rcfg = copy.copy(cfg)
        rcfg.style_regions = []
        rcfg.region_specs = None
        if isinstance(region_def, str):
            overrides = load_config(region_def)
        else:
            overrides = region_def
        for k, v in overrides.items():
            if hasattr(rcfg, k):
                setattr(rcfg, k, v)
            else:
                logger.warning("preset region %r: unknown config key %r (ignored)", spec, k)
        cfg.style_regions.append(StyleRegion(indices=free, config=rcfg))
        seen.update(free)

    for region in cfg.style_regions:
        validate_gradient(region.config)


def _prepare_source_style(
    config: str | RenderConfig,
    mol: Molecule,
    *,
    ts_bonds: list[tuple[int, int]] | None = None,
    nci_bonds: list[tuple[int, int]] | None = None,
    vdw: bool | list[int] | None = None,
    idx: bool | str = False,
    cmap: str | os.PathLike | dict[int, float] | None = None,
    bond_cmap: str | os.PathLike | dict[tuple[int, int], float] | None = None,
    cmap_range: tuple[float, float] | None = None,
    cmap_palette: str | None = None,
    cmap_symm: bool = False,
    cbar: bool = False,
    opacity: float | None = None,
    atom_opacity: dict[int, float] | list[tuple[str | list[int], float]] | None = None,
    orient: bool | None = None,
    hy: bool | list[int] | None = None,
    no_hy: bool = False,
    bo: bool | None = None,
    normal_mode: bool = False,
    overlay_config: OverlayConfig | None = None,
    auto_align: bool | None = None,
    haptic: bool = False,
    mo: bool = False,
    mol_color: str | None = None,
    highlight: str | list[int] | list[list[int] | str] | list[tuple] | None = None,
    regions: list[tuple[str | list[int], str | RenderConfig]] | None = None,
    ts_color: str | None = None,
    nci_color: str | None = None,
    bond_color_by_element: bool | None = None,
    bond_gradient: bool | None = None,
    dof: bool = False,
    dof_strength: float | None = None,
    glow: str | list[int] | None = None,
    glow_strength: float | None = None,
    radius_scale: list[tuple[str | list[int], float]] | None = None,
    surface_style: str | None = None,
    no_cell: bool = False,
    cell_color: str | None = None,
    cell_width: float | None = None,
    ghost_opacity: float | None = None,
    **preset_style,
) -> RenderConfig:
    """Own config and bind source-domain style before display decoration.

    Preset keyword transport is explicit at the public API calls and goes
    directly to build_config. Pre-built configs retain their preset-style
    values. This stage owns mutable preparation data; parsed contour grids
    and other read-only render assets remain shared.

    Selectors read covalent source topology independently of NCI decoration.
    Keep every node row so existing original-to-render numbering stays valid;
    real-atom selector grammar excludes centroid nodes. Numeric admission,
    mode motion, camera execution and late radius_scale resolution retain
    their existing contracts; normal-mode hydrogen visibility is explicit.
    """
    from xyzrender.config import apply_hydrogen_flags, build_config

    graph = mol.graph
    if any(data.get("NCI") for _, _, data in graph.edges(data=True)):
        graph = nx.subgraph_view(graph, filter_edge=lambda a, b: not mol.graph.edges[a, b].get("NCI", False))
    if orient is None and mol.oriented:
        orient = False
    if isinstance(config, str):
        if mol.ensemble is not None:
            if hy is None and not no_hy:
                hy = True
        cfg = build_config(
            config, orient=orient, hy=hy, no_hy=no_hy, bo=bo, ts_color=ts_color, nci_color=nci_color, **preset_style
        )
    else:
        cfg = copy.copy(config)
        for name in ("gradient", "gradient_bands"):
            value = preset_style.get(name)
            if value is not None:
                setattr(cfg, name, value)
        validate_gradient(cfg)
        cfg.vectors = copy.deepcopy(config.vectors)
        cfg.annotations = list(config.annotations)
        cfg.style_regions = list(config.style_regions)
        cfg.cell_data = copy.deepcopy(config.cell_data)
        if orient is not None:
            cfg.auto_orient = orient
    cfg.show_cell = cfg.show_cell and not no_cell
    if cell_color is not None:
        cfg.cell_color = resolve_color(cell_color)
    if cell_width is not None:
        cfg.cell_line_width = cell_width
    if ghost_opacity is not None:
        cfg.periodic_image_opacity = ghost_opacity
    cfg.overlay = copy.copy(overlay_config if overlay_config is not None else cfg.overlay)
    if auto_align is not None:
        cfg.auto_align = auto_align
    if normal_mode:
        apply_hydrogen_flags(cfg, hy=True if hy is None and not no_hy else hy, no_hy=no_hy)
    if haptic:
        cfg.haptic = True
    if preset_style.get("transparent") and preset_style.get("background") is not None:
        logger.warning("transparent and background are mutually exclusive; transparent takes precedence")
    if isinstance(idx, str) and idx not in {"sn", "s", "n"}:
        raise ValueError(f"idx: unknown format {idx!r} (valid: 'sn', 's', 'n')")
    validate_cmap_selection(
        atom=cmap is not None or cfg.atom_cmap is not None,
        bond=bond_cmap is not None or cfg.bond_cmap is not None,
    )
    mapping = _original_to_render_index(graph)
    if ts_bonds is not None:
        cfg.ts_bonds = [
            (
                _remap_original_atom_index(a, mapping, what="ts_bonds"),
                _remap_original_atom_index(b, mapping, what="ts_bonds"),
            )
            for a, b in ts_bonds
        ]
    if nci_bonds is not None:
        cfg.nci_bonds = [
            (
                _remap_original_atom_index(a, mapping, what="nci_bonds"),
                _remap_original_atom_index(b, mapping, what="nci_bonds"),
            )
            for a, b in nci_bonds
        ]
    if vdw is not None:
        cfg.vdw_indices = (
            [_remap_original_atom_index(i, mapping, what="vdw") for i in vdw] if isinstance(vdw, list) else []
        )
    if idx:
        cfg.show_indices = True
        cfg.idx_format = idx if isinstance(idx, str) else "sn"
    if cmap is not None:
        cfg.atom_cmap = _resolve_cmap(cmap, graph)
    if bond_cmap is not None:
        cfg.bond_cmap = _resolve_bond_cmap(bond_cmap, graph)
    if cmap_range is not None:
        cfg.cmap_range = cmap_range
    if cmap_palette is not None:
        cfg.cmap_palette = cmap_palette
    if cmap_symm:
        cfg.cmap_symm = True
    if cbar:
        cfg.cbar = True
    if opacity is not None:
        cfg.surface_opacity = opacity
    if atom_opacity is not None:
        cfg.atom_opacity = _resolve_atom_opacity(atom_opacity, graph)

    if mo and opacity is None:
        from xyzrender.mo import MO_DEFAULT_OPACITY

        cfg.surface_opacity = MO_DEFAULT_OPACITY
    if mol_color is not None:
        cfg.mol_color = resolve_color(mol_color)
    _apply_highlight(cfg, highlight=highlight, graph=graph)
    _apply_style_regions(cfg, graph, regions=regions)
    if mol.ensemble is not None:
        cfg.bond_orders = False
        cfg.style_regions = [
            replace(region, config=replace(region.config, bond_orders=False)) for region in cfg.style_regions
        ]
    if ts_color is not None:
        cfg.ts_color = resolve_color(ts_color)
    if nci_color is not None:
        cfg.nci_color = resolve_color(nci_color)
    if bond_color_by_element is not None:
        cfg.bond_color_by_element = bond_color_by_element
    if bond_gradient is not None:
        cfg.bond_gradient = bond_gradient
    if dof:
        cfg.dof = True
    if dof_strength is not None:
        cfg.dof_strength = dof_strength
    if glow_strength is not None:
        if glow_strength < 0:
            raise ValueError("glow_strength must be >= 0")
        cfg.glow_strength = glow_strength
    if glow is not None:
        cfg.glow_indices = sorted(_resolve_glow_indices(glow, graph))
    if radius_scale is not None:
        cfg.radius_scale = radius_scale
    if surface_style is not None:
        cfg.surface_style = surface_style
    return cfg


def _resolve_atom_opacity(
    spec: dict[int, float] | list[tuple[str | list[int], float]],
    graph: "nx.Graph",
) -> dict[int, float]:
    """Resolve *spec* to a 0-indexed ``{atom_idx: opacity}`` dict.

    Accepts either:
    - a ``{1-indexed atom: value}`` dict — converted to 0-indexed, OR
    - a selector list ``[(selector, value), ...]`` with the same grammar as
      ``radius_scale`` — strings (``"1-5,8"``, ``"M"``, ``"het"``) are resolved
      against *graph*, bare lists are treated as 1-indexed atom indices.
      Later specs overwrite earlier ones for overlapping atoms.
    """
    if isinstance(spec, dict):
        mapping = _original_to_render_index(graph)
        return {_remap_original_atom_index(int(k), mapping, what="atom_opacity"): float(v) for k, v in spec.items()}

    from xyzrender.selectors import resolve_atom_indices
    from xyzrender.utils import parse_atom_indices

    out: dict[int, float] = {}
    for sel, val in spec:
        if isinstance(sel, str):
            indices = resolve_atom_indices(sel, graph)
        else:
            mapping = _original_to_render_index(graph)
            if mapping is not None:
                indices = {_remap_original_atom_index(i, mapping, what="atom_opacity") for i in sel}
            else:
                indices = set(parse_atom_indices(sel))  # 1-indexed list → 0-indexed
        fval = float(val)
        for idx in indices:
            out[idx] = fval
    return out


def _resolve_glow_indices(
    spec: str | list[int],
    graph: "nx.Graph",
) -> set[int]:
    """Resolve glow atom selection to 0-indexed atom indices."""
    if isinstance(spec, str):
        from xyzrender.selectors import resolve_atom_indices

        return set(resolve_atom_indices(spec, graph))
    from xyzrender.utils import parse_atom_indices

    mapping = _original_to_render_index(graph)
    if mapping is not None:
        return {_remap_original_atom_index(i, mapping, what="glow") for i in spec}
    return set(parse_atom_indices(spec))


def _resolve_cmap(
    cmap: str | os.PathLike | dict[int, float],
    graph: nx.Graph | None,
) -> dict[int, float]:
    """Resolve *cmap* to a 0-indexed ``{atom_idx: value}`` dict.

    Accepts either a ``{1-indexed atom: value}`` dict or a path to a
    two-column text file (same format as ``--cmap`` in the CLI).
    """
    if isinstance(cmap, dict):
        from typing import cast

        d = cast("dict[int, float]", cmap)
        mapping = _original_to_render_index(graph) if graph is not None else None
        return {_remap_original_atom_index(k, mapping, what="cmap"): v for k, v in d.items()}
    # File path
    from xyzrender.annotations import load_cmap

    return load_cmap(str(cmap), graph)


def _resolve_bond_cmap(
    bond_cmap: str | os.PathLike | dict[tuple[int, int], float],
    graph: nx.Graph | None,
) -> dict[tuple[int, int], float]:
    """Resolve canonical 0-based pairs without changing topology before merging."""
    if isinstance(bond_cmap, dict):
        from typing import cast

        d = cast("dict[tuple[int, int], float]", bond_cmap)
        mapping = _original_to_render_index(graph) if graph is not None else None
        result: dict[tuple[int, int], float] = {}
        for (a, b), v in d.items():
            i = _remap_original_atom_index(int(a), mapping, what="bond cmap")
            j = _remap_original_atom_index(int(b), mapping, what="bond cmap")
            key = (min(i, j), max(i, j))
            result[key] = float(v)
        if graph is not None:
            for i, j in result:
                if i not in graph or j not in graph:
                    raise ValueError(f"bond cmap: atom pair ({i + 1}, {j + 1}) not in molecule")
                if i == j:
                    raise ValueError(f"bond cmap: atom indices must differ (got {i + 1} {j + 1})")
        return result
    from xyzrender.annotations import read_bond_cmap

    return read_bond_cmap(str(bond_cmap), graph)


def _combine_vector_sources(
    cfg: "RenderConfig",
    graph: "nx.Graph",
    *,
    vector=None,
    vector_scale: "float | None" = None,
    vector_color: "str | None" = None,
    cell_data: "CellData | None" = None,
    axes: bool | None = None,
) -> None:
    """Populate ``cfg.vectors`` from user-supplied vectors and crystal axis arrows.

    Must be called *before* :func:`_apply_cell_config` so that all vectors are
    already in ``cfg.vectors`` when :func:`orient_hkl_to_view` applies the HKL
    rotation to the whole list in one pass.
    """
    if vector_scale is not None:
        cfg.vector_scale = vector_scale
    if vector_color is not None:
        cfg.vector_color = resolve_color(vector_color)
    if vector is not None:
        if not isinstance(vector, list):
            from xyzrender.annotations import load_vectors

            _vec_src = vector if isinstance(vector, dict) else Path(vector)
            vector = load_vectors(_vec_src, graph, default_color=cfg.vector_color)
        cfg.vectors.extend(copy.deepcopy(vector))
    if cell_data is not None and axes:
        from xyzrender.types import VectorArrow

        lat = cell_data.lattice
        orig3d = cell_data.cell_origin
        for vec, color, label in zip(lat, cfg.axis_colors, ("a", "b", "c"), strict=True):
            length = float(np.linalg.norm(vec))
            if length < 1e-6:
                continue
            frac = min(0.25, 2.0 / length)
            cfg.vectors.append(
                VectorArrow(
                    vector=vec * frac,
                    origin=orig3d,
                    color=color,
                    label=label,
                    scale=1.0,
                    draw_on_top=True,
                    is_axis=True,
                    font_size=cfg.label_font_size * 1.8,
                    width=cfg.bond_width * 1.1,
                )
            )


def _apply_ref_orientation(rmol: Molecule, ref_path: Path, cfg: "RenderConfig") -> None:
    """Kabsch-align *rmol* onto a saved reference XYZ.  Force-disables auto_orient.

    Centroid-dummy nodes (``symbol == "*"``, e.g. π-centroids added by
    ``--nci-detect``) are co-rotated by the same rigid transform so they
    track the real atoms.
    """
    if rmol.cell_data is not None and rmol.ensemble is None:
        msg = "--ref is not supported for periodic structures"
        raise ValueError(msg)

    ref_mol = load(ref_path, quick=True)

    # Reference XYZ is real-only (to_xyz strips *).  Mobile graph may contain
    # * dummies — load all nodes and fit on real atoms only, but apply the
    # transform to every node so dummies stay locked to the structure.
    ref_nodes = [n for n in ref_mol.graph.nodes() if ref_mol.graph.nodes[n]["symbol"] != "*"]
    all_nodes = list(rmol.graph.nodes())
    real_local = [k for k, n in enumerate(all_nodes) if rmol.graph.nodes[n]["symbol"] != "*"]
    mol_nodes = [all_nodes[k] for k in real_local]

    ref_pos = np.array([ref_mol.graph.nodes[n]["position"] for n in ref_nodes], dtype=float)
    all_pos = np.array([rmol.graph.nodes[n]["position"] for n in all_nodes], dtype=float)

    # Fast path: same atom count and element sequence between real-atom subsets.
    # Retain the fitted pose itself, then apply it to real atoms and dummies.
    if len(ref_nodes) == len(mol_nodes) and all(
        ref_mol.graph.nodes[r]["symbol"] == rmol.graph.nodes[m]["symbol"]
        for r, m in zip(ref_nodes, mol_nodes, strict=True)
    ):
        pose = RigidTransform.fit(all_pos[real_local], ref_pos)
    else:
        # Different molecules — MCS alignment
        from xyzrender.mcs import find_mcs_mapping

        mapping = find_mcs_mapping(ref_mol.graph, rmol.graph)
        if mapping is None:
            msg = (
                f"--ref: no common substructure (>= 3 atoms) between "
                f"reference ({len(ref_nodes)} atoms) and molecule ({len(mol_nodes)} atoms)"
            )
            raise ValueError(msg)
        g1_ids, g2_ids = mapping
        matched_frac = len(g1_ids) / min(len(ref_nodes), len(mol_nodes))
        if matched_frac < 0.25:
            logger.warning(
                "--ref: only %d/%d atoms matched (%.0f%%) — alignment may be poor",
                len(g1_ids),
                min(len(ref_nodes), len(mol_nodes)),
                matched_frac * 100,
            )
        g1_idx = [ref_nodes.index(n) for n in g1_ids]
        g2_idx = [all_nodes.index(n) for n in g2_ids]
        pose = RigidTransform.fit(all_pos[g2_idx], ref_pos[g1_idx])

    rmol._apply_pose(pose, positions=all_pos)

    # Reference IS the orientation — --orient ignored
    cfg.auto_orient = False


def _apply_and_save_ref(rmol: Molecule, cfg: "RenderConfig", ref_path: Path) -> None:
    """Orient graph positions (PCA or already done by -I), then dump to XYZ.

    Here we PCA graph nodes for the saved file to match the rendered view.
    With -I, auto_orient is already False — this is just a dump.
    """
    if rmol.cell_data is not None and rmol.ensemble is None:
        msg = "--ref is not supported for periodic structures"
        raise ValueError(msg)

    if cfg.auto_orient and rmol.graph.number_of_nodes() > 1:
        rmol.orient()

    cfg.auto_orient = False
    rmol.to_xyz(ref_path, title="xyzrender orientation reference")


def _apply_overlay(
    mol: Molecule,
    rmol: Molecule,
    cfg: "RenderConfig",
    overlay: "str | os.PathLike | Molecule",
    *,
    overlay_color: str | None,
    overlay_opacity: float | None,
    align_atoms: "str | list[int] | None",
    has_surfaces: bool,
) -> Molecule:
    """Load, align, and merge an overlay molecule onto *rmol*.

    Validates mutual exclusivity with crystal and surface modes, PCA-orients
    the main molecule, Kabsch-aligns the overlay, resolves any per-overlay
    style overrides onto ``cfg.overlay``, and returns a new :class:`Molecule`
    with the merged graph.
    """
    from xyzrender.colors import resolve_color
    from xyzrender.overlay import align, merge_graphs

    if mol.cell_data is not None:
        msg = "overlay= is mutually exclusive with crystal/cell display"
        raise ValueError(msg)
    if has_surfaces:
        msg = "overlay= is mutually exclusive with surface rendering (mo/dens/esp/nci)"
        raise ValueError(msg)

    if isinstance(overlay, Molecule):
        overlay_mol = overlay
    else:
        _ov_charge = mol.graph.graph.get("total_charge", 0)
        _ov_mult = mol.graph.graph.get("multiplicity")
        overlay_mol = load(overlay, charge=_ov_charge, multiplicity=_ov_mult)
    g1 = rmol.graph
    g2 = copy.deepcopy(overlay_mol.graph)

    # PCA-orient g1 via Molecule.orient(); capture (rot, centroid) so we can
    # mirror the same rigid transform onto g2 when auto_align is off.
    _pca_rot: np.ndarray | None = None
    _pca_centroid: np.ndarray | None = None
    if cfg.auto_orient and g1.number_of_nodes() > 1:
        transform = rmol.orient(return_transform=True, force=True)
        if transform is not None:
            _pca_rot, _pca_centroid = transform
    cfg.auto_orient = False

    if overlay_color is not None:
        cfg.overlay.color = resolve_color(overlay_color)
    if overlay_opacity is not None:
        cfg.overlay.opacity = overlay_opacity

    # Overlay-only bond rules applied pre-merge so index specs refer to mol2's
    # own 1-indexed atoms (not the renumbered merged-graph IDs).
    if cfg.overlay.unbond or cfg.overlay.bond:
        from xyzrender.bond_rules import apply_bond_rules

        _ov_cfg = copy.copy(cfg)
        _ov_cfg.unbond = list(cfg.overlay.unbond)
        _ov_cfg.bond = list(cfg.overlay.bond)
        _ov_cfg.haptic = False  # haptic is global; runs post-merge on the full graph
        apply_bond_rules(g2, _ov_cfg)

    if cfg.auto_align:
        # Strings (any selector grammar) and 0-indexed lists pass straight
        # through to overlay.align(); selectors handles both uniformly.
        aligned2 = align(g1, g2, align_atoms=align_atoms)
    else:
        # Keep mol2's raw coordinates — but mirror whatever rigid transform mol1
        # received during PCA-orientation so the two stay co-registered when the
        # files were already aligned.
        aligned2 = np.array([g2.nodes[n]["position"] for n in g2.nodes()], dtype=float)
        if _pca_rot is not None:
            assert _pca_centroid is not None
            aligned2 = RigidTransform(_pca_rot, _pca_centroid, np.zeros(3)).points(aligned2)

    # Visibility filter applied AFTER alignment (so Kabsch uses the full
    # scaffold) and AFTER the overlay unbond/bond rules (so index specs refer
    # to the original 1-indexed overlay atoms).  Dropping nodes also drops
    # their incident edges — bonds to hidden atoms are removed cleanly.
    if cfg.overlay.show:
        from xyzrender.selectors import resolve_atom_indices

        nodes_before = list(g2.nodes())
        keep_0idx = resolve_atom_indices(",".join(cfg.overlay.show), g2)
        keep_mask = [idx in keep_0idx for idx in range(len(nodes_before))]
        aligned2 = aligned2[keep_mask]
        drop = [nid for idx, nid in enumerate(nodes_before) if not keep_mask[idx]]
        g2.remove_nodes_from(drop)

    merged = merge_graphs(g1, g2, aligned2, cfg)

    # Full-config escape hatch: when cfg.overlay.config is set, attach it as a
    # StyleRegion over the mol2 node IDs so every per-atom/bond field the
    # renderer reads via _acfg takes effect on the overlay.  Scalar shortcuts
    # from OverlayConfig still win via their per-node / per-edge overrides.
    if cfg.overlay.config is not None:
        from xyzrender.types import StyleRegion

        validate_gradient(cfg.overlay.config)
        mol2_nodes = [nid for nid, d in merged.nodes(data=True) if d.get("molecule_index", 0) == 1]
        cfg.style_regions = [*cfg.style_regions, StyleRegion(indices=mol2_nodes, config=cfg.overlay.config)]

    return Molecule(
        graph=merged,
        cube_data=None,
        cell_data=None,
        oriented=True,
    )


def _validate_and_compute_surfaces(
    rmol: Molecule,
    cfg: "RenderConfig",
    *,
    mo: bool,
    dens: bool,
    esp: "str | os.PathLike | None",
    nci: "str | os.PathLike | None",
    vdw: "bool | list[int] | None",
    overrides: SurfaceOverrides,
) -> None:
    """Validate surface flag combinations and compute active surfaces.

    Checks mutual exclusivity (surfaces vs hull vs vdw vs skeletal), verifies
    cube data availability, builds surface params, and runs the compute
    functions that populate *cfg* with contour data.
    """
    from xyzrender.config import build_surface_params

    iso_was_explicit = overrides.iso is not None

    # --- Skeletal-style validation ---
    if cfg.skeletal_style:
        if mo or dens or esp is not None or nci is not None:
            msg = "skeletal_style is mutually exclusive with surface rendering (mo/dens/esp/nci)"
            raise ValueError(msg)
        if vdw is not None:
            msg = "skeletal_style is mutually exclusive with vdw spheres"
            raise ValueError(msg)

    # --- Surface validation ---
    cube_data = rmol.cube_data
    _hull_active = cfg.show_convex_hull
    if _hull_active and (mo or dens or esp is not None or nci is not None):
        msg = "convex hull and surface rendering (mo/dens/esp/nci) are mutually exclusive"
        raise ValueError(msg)
    if vdw is not None and (mo or dens or esp is not None or nci is not None):
        msg = "vdw spheres and surface rendering (mo/dens/esp/nci) are mutually exclusive"
        raise ValueError(msg)
    n_surf = sum([mo, dens, esp is not None, nci is not None])
    if n_surf > 1:
        active = [n for n, v in [("mo", mo), ("dens", dens), ("esp", esp), ("nci", nci)] if v]
        msg = f"Surface flags are mutually exclusive: {', '.join(active)}"
        raise ValueError(msg)
    if mo and cube_data is None:
        msg = "mo=True requires a .cube or .cub file loaded via load()"
        raise ValueError(msg)
    if dens and cube_data is None:
        msg = "dens=True requires a .cube or .cub file loaded via load()"
        raise ValueError(msg)
    if esp is not None and cube_data is None:
        msg = "esp= requires a density .cube or .cub file loaded via load()"
        raise ValueError(msg)
    if nci is not None and cube_data is None:
        msg = "nci= requires a density .cube or .cub file loaded via load()"
        raise ValueError(msg)
    has_mo = bool(mo)
    has_dens = bool(dens)
    has_esp = esp is not None
    has_nci = nci is not None

    if not (has_mo or has_dens or has_esp or has_nci):
        return

    mo_params, dens_params, esp_params, nci_params = build_surface_params(
        cfg,
        overrides,
        has_mo=has_mo,
        has_dens=has_dens,
        has_esp=has_esp,
        has_nci=has_nci,
    )

    from xyzrender.cube import parse_cube
    from xyzrender.surfaces import compute_dens_surface, compute_esp_surface, compute_mo_surface, compute_nci_surface

    if mo_params is not None and cube_data is not None:
        compute_mo_surface(rmol, cube_data, cfg, mo_params)

    if dens_params is not None and cube_data is not None:
        compute_dens_surface(rmol, cube_data, cfg, dens_params)

    if esp_params is not None and esp is not None and cube_data is not None:
        if cfg.cmap_range is not None and cfg.cmap_symm:
            msg = "--cmap-range and --cmap-symm are mutually exclusive"
            raise ValueError(msg)
        if cfg.surface_style != "solid":
            logger.info("ESP uses raster rendering; --surface-style %s is ignored", cfg.surface_style)
        esp_cube = parse_cube(str(esp))
        compute_esp_surface(rmol, cube_data, esp_cube, cfg, esp_params)

    if nci_params is not None and nci is not None and cube_data is not None:
        nci_cube = parse_cube(str(nci))
        compute_nci_surface(rmol, cube_data, nci_cube, cfg, nci_params, iso_was_explicit=iso_was_explicit)


def _apply_cell_config(
    mol: Molecule,
    cfg: RenderConfig,
    *,
    axis: str | None,
    supercell: tuple[int, int, int] = (1, 1, 1),
    ghosts: bool | None,
    bo_explicit: bool | None,
    unwrap: bool = False,
) -> None:
    """Configure crystal/cell display options on *cfg* from *mol.cell_data*."""
    mol._source()
    cell_data = mol.cell_data
    assert cell_data is not None  # caller guarantees this
    cfg.cell_data = cell_data
    # PCA auto-orient makes no sense for full periodic crystals (unless user overrides)
    if cfg.auto_orient:
        cfg.auto_orient = False

    # axis HKL: orient so [hkl] points along the viewing (+z) axis
    if axis is not None:
        from xyzrender.viewer import _hkl_view_pose

        pose = _hkl_view_pose(mol.graph, cell_data, axis)
        mol._apply_pose(pose)
        for vec in cfg.vectors:
            vec.vector, vec.origin = pose.directions(vec.vector), pose.points(vec.origin)
        cfg.auto_orient = False

    # Supercell replication (must occur before adding ghost atoms)
    _supercell_lattice = None
    _n_base = None
    if supercell != (1, 1, 1):
        lat = getattr(cell_data, "lattice", None)
        if lat is None:
            raise ValueError("supercell requires an input with a unit cell (lattice).")
        lat = np.array(lat, dtype=float)
        if lat.shape != (3, 3) or np.allclose(lat, 0.0):
            raise ValueError("supercell requires a non-zero 3x3 lattice matrix.")
        from xyzrender.crystal import build_supercell

        _n_base = mol.graph.number_of_nodes()
        mol.graph = build_supercell(mol.graph, cell_data, supercell)
        # Scaled lattice for ghost generation (ghosts = periodic images of the
        # supercell, not the unit cell).  cell_data stays as unit cell for the
        # cell-box overlay.
        _supercell_lattice = np.vstack(
            [
                supercell[0] * lat[0],
                supercell[1] * lat[1],
                supercell[2] * lat[2],
            ]
        )

    # Ghost (periodic image) atoms — default: on when cell_data is present,
    # but disabled when unwrap is active (molecules are already reassembled).
    _show_ghosts = ghosts if ghosts is not None else (not unwrap)
    if _show_ghosts:
        from xyzrender.crystal import add_crystal_images
        from xyzrender.types import CellData as _CellData

        ghost_cd = (
            _CellData(lattice=_supercell_lattice, cell_origin=cell_data.cell_origin)
            if _supercell_lattice is not None
            else cell_data
        )
        add_crystal_images(
            mol.graph,
            ghost_cd,
            supercell_repeats=supercell if _n_base is not None else None,
            unit_cell_data=cell_data if _n_base is not None else None,
            n_base=_n_base,
        )

    # Bond orders are not meaningful for periodic structures (xyzgraph bond
    # order assignment assumes isolated molecules).
    if bo_explicit:
        logger.warning("Bond orders are not supported for periodic structures (--bo ignored)")
    cfg.bond_orders = False


def _write_output(svg: str, output: Path, cfg: RenderConfig) -> None:
    """Write SVG to file, converting format based on extension."""
    ext = output.suffix.lower()
    if ext == ".svg":
        output.write_text(svg)
    elif ext == ".png":
        from xyzrender.export import svg_to_png

        svg_to_png(svg, str(output), size=cfg.canvas_size, dpi=getattr(cfg, "dpi", 300))
    elif ext == ".pdf":
        if cfg.dof:
            logger.warning("PDF output uses cairosvg which does not support SVG filters — --dof blur will not appear")
        from xyzrender.export import svg_to_pdf

        svg_to_pdf(svg, str(output))
    elif ext in (".tiff", ".tif"):
        from xyzrender.export import svg_to_tiff

        svg_to_tiff(svg, str(output), size=cfg.canvas_size, dpi=getattr(cfg, "dpi", 300))
    else:
        msg = f"Unsupported output format: {ext!r} (use .svg, .png, .pdf, or .tiff)"
        raise ValueError(msg)

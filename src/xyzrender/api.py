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
from io import TextIOBase
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import networkx as nx
import numpy as np

if TYPE_CHECKING:
    import os
    from collections.abc import Mapping, Sequence
    from os import PathLike

    from xyzrender.types import CellData, VectorArrow

from xyzrender.align import (
    OVERLAY_VIEW,
    REFERENCE_VIEW,
    ROTATION_VIEW,
    STATIC_VIEW,
    SURFACE_VIEW,
    apply_view,
    prepare_view,
)
from xyzrender.cmap import validate_cmap_selection
from xyzrender.colors import resolve_color
from xyzrender.config import (
    SurfaceOverrides,
    bind_appearance,
    capture_hydrogen_visibility,
    load_config,
    validate_gradient,
)
from xyzrender.readers import (
    _molecule_from_analysis,
    _molecule_from_source,
    _unwrap_source_input,
    load_vibration_source,
    vibration_reference,
)
from xyzrender.selectors import _ORIGINAL_INDEX_ATTR, original_index_map
from xyzrender.types import (
    ATOM_APPEARANCE,
    EnsembleFrames,
    GIFResult,
    Molecule,
    OverlayConfig,
    PreparedScene,
    RenderConfig,
    SourceFrame,
    SourceInput,
    SVGResult,
)
from xyzrender.utils import RigidTransform, parse_atom_indices

logger = logging.getLogger(__name__)

_AtomSelector = str | list[int]


# ---------------------------------------------------------------------------
# Public API functions
# ---------------------------------------------------------------------------


def _needs_ts_detection(
    requested: bool,
    manual_pairs: Sequence[tuple[int, int]] | None,
    configured_pairs: Sequence[tuple[int, int]] | None,
) -> bool:
    """Explicit manual input, including an empty list, suppresses auto TS analysis."""
    return requested and manual_pairs is None and not configured_pairs


def _resolve_gif_motion(
    *,
    gif_rot: str | bool | None,
    gif_bounce: float | tuple[float, str] | None,
    gif_trj: bool,
    gif_ts: bool,
    gif_vib: int | None,
    gif_diffuse: bool,
    vib_frames: int | None,
    vib_scale: float,
    diffuse_rot: int | None,
) -> tuple[str | None, float | None, str | None, bool]:
    """Admit raw motion requests consistently for Python and CLI entry points."""
    from xyzrender.gif import ROTATION_AXES

    if isinstance(gif_rot, bool):
        gif_rot = "y" if gif_rot else None

    if isinstance(gif_bounce, tuple):
        bounce_deg, bounce_ax = gif_bounce
    else:
        bounce_deg, bounce_ax = gif_bounce, None

    has_vibration = gif_ts or gif_vib is not None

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

    if gif_diffuse and diffuse_rot is not None and not gif_rot:
        gif_rot = "y"

    for _name, _ax in (("gif_rot", gif_rot), ("gif_bounce axis", bounce_ax)):
        if not _ax or _ax in ROTATION_AXES:
            continue
        test = _ax.lstrip("-")
        if not (test.isdigit() and len(test) >= 3):
            msg = f"render_gif: invalid {_name} {_ax!r} — use 'x', 'y', 'z', or 3-digit Miller index"
            raise ValueError(msg)

    return gif_rot, bounce_deg, bounce_ax, has_vibration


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
    unwrap: bool = False,
    # --- Ensemble (multi-frame trajectory) ---
    ensemble: bool = False,
    trajectory: bool = False,
    vibration_mode: int | None = None,
    vibration_frames: int | None = None,
    var_atoms: bool = False,
    reference_frame: int | None = None,
    max_frames: int | None = None,
    align_atoms: str | list[int] | None = None,
    ensemble_color: str | list[str] | None = None,
    ensemble_opacity: float | None = None,
    auto_align: bool = True,
    reference_mol: Molecule | None = None,
) -> Molecule:
    """Load a file, text stream, SMILES string or RDKit Mol as a :class:`Molecule`.

    Parameters
    ----------
    molecule:
        Path to the input file, a SMILES string when *smiles* is ``True``, or
        an RDKit ``Mol`` with embedded conformers. An open text stream or
        ``io.StringIO`` accepts one XYZ frame or bare atom lines, in Angstrom.
        The caller owns the stream; loading does not close or rewind it.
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
    unwrap:
        Reassemble periodic molecules before chemistry is constructed. For a
        trajectory or ensemble, normalize every retained canonical source.
    ensemble:
        Load as a multi-frame trajectory (or RDKit Mol conformer) ensemble.
        All frames are RMSD-aligned onto *reference_frame* and merged into a
        single graph.
    trajectory:
        Retain canonical source frames for :func:`render_gif` with
        ``gif_trj=True``. The returned graph is one reference geometry, usable
        for static rendering, measurements and interactive orientation.
        Mutually exclusive with *ensemble*.
    vibration_mode:
        Admit a generated vibrational mode and its actual reference for reuse
        by static rendering and :func:`render_gif`. Mode zero also supplies
        manual or automatic TS animations; ``ts_detect`` requests analysis.
        Separate from trajectory/ensemble loading. Geometry and source policy
        are retained before style or view binding.
    vibration_frames:
        Requested samples for generated QM modes. XYZ inputs already supply
        their frames. Rendering an admitted mode does not generate it again.
    var_atoms:
        Allow differing atom counts when loading a trajectory. Each frame
        retains its own electronic state and chemistry policy.
    reference_frame:
        Reference frame index. Defaults to 0 for ensembles, XYZ trajectories
        and RDKit conformers, or the last geometry for QM trajectories.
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
    if ensemble and trajectory:
        raise ValueError("load: ensemble and trajectory are mutually exclusive")
    if trajectory and smiles:
        raise ValueError("load: trajectory requires a trajectory source, not a SMILES string")
    if quick and nci_detect:
        # Charge-based NCIs require full bond-order/charge perception.
        logger.info("quick ignored: nci_detect needs full bond-order/charge perception")
        quick = False
    is_stream = isinstance(molecule, TextIOBase)
    if vibration_mode is not None:
        if smiles or is_stream or ensemble or trajectory:
            raise ValueError("load: vibration_mode requires one file source, separate from trajectory/ensemble")
        if isinstance(vibration_mode, bool) or not isinstance(vibration_mode, int) or vibration_mode < 0:
            raise ValueError("vibration_mode must be a non-negative integer")
        if vibration_frames is not None and (
            isinstance(vibration_frames, bool)
            or not isinstance(vibration_frames, int)
            or vibration_frames <= 0
            or vibration_frames % 4
        ):
            raise ValueError("vibration_frames must be a positive multiple of 4")
        if ts_detect and vibration_mode != 0:
            raise ValueError("automatic TS analysis uses mode zero; load a normal mode separately from a TS preview")
        if unwrap:
            raise ValueError("vibration unwrap requires prepared equilibrium and displacement sources")
        from xyzrender.readers import _read_frame_sources, read_source

        path = Path(str(molecule))
        context: SourceInput | tuple[SourceInput, ...]
        if path.suffix.lower() == ".xyz":
            context = tuple(
                _read_frame_sources(
                    path, charge=charge, multiplicity=multiplicity, kekule=kekule, rebuild=rebuild, quick=quick
                )
            )
        else:
            context, _ = read_source(
                path, charge=charge, multiplicity=multiplicity, kekule=kekule, rebuild=rebuild, quick=quick, bohr=bohr
            )
        if nci_detect:
            from xyzrender.nci_filter import resolve_nci_types

            selected_types = resolve_nci_types(nci_detect)
            context = (
                replace(context, nci_types=selected_types)
                if isinstance(context, SourceInput)
                else tuple(replace(source, nci_types=selected_types) for source in context)
            )
        model = load_vibration_source(
            path,
            source=context,
            mode=vibration_mode,
            ts_frame=ts_frame,
            n_frames=vibration_frames,
            analyse=ts_detect,
            camera=camera,
        )
        if cell and model.cell_data is None:
            logger.warning("load(..., cell=True): no Lattice= found in input file")
        return model
    if is_stream and (smiles or ensemble or trajectory or ts_detect):
        raise ValueError(
            "load: text streams support a single XYZ or atom-list geometry; use a file for analysis/collections"
        )
    supports_mol_frame = not (is_stream or smiles or ensemble or trajectory or ts_detect) and Path(
        str(molecule)
    ).suffix.lower() in {".sdf", ".cjson"}
    if mol_frame != 0 and not supports_mol_frame:
        logger.warning("mol_frame has no effect unless loading an SDF or CJSON file")
    # A complete canonical source collection owns frame selection and chemistry.
    trajectory_sources: tuple[SourceInput, ...] = ()
    trajectory_reference_idx = 0
    if ensemble or trajectory:
        from xyzrender.readers import _looks_like_rdkit_mol, _read_frame_sources

        sources = _read_frame_sources(
            molecule,
            charge=charge,
            multiplicity=multiplicity,
            kekule=kekule,
            rebuild=rebuild,
            quick=quick,
            var_atoms=var_atoms if trajectory else False,
        )
        if len(sources) < 2:
            raise ValueError("trajectory must contain at least two frames")
        if reference_frame is None:
            reference_frame = (
                0
                if ensemble or _looks_like_rdkit_mol(molecule) or Path(str(molecule)).suffix.lower() == ".xyz"
                else len(sources) - 1
            )
        if not 0 <= reference_frame < len(sources):
            raise ValueError(f"reference_frame {reference_frame} out of range for {len(sources)} frames")
        if trajectory:
            if nci_detect:
                from xyzrender.nci_filter import resolve_nci_types

                selected_types = resolve_nci_types(nci_detect)
                sources = [replace(source, nci_types=selected_types) for source in sources]
            if not ts_detect:
                reference_source = sources[reference_frame]
                if unwrap:
                    sources = [_unwrap_source_input(source) for source in sources]
                mol = _molecule_from_source(
                    sources[reference_frame],
                    camera=camera,
                    volume_compatible=sources[reference_frame] is reference_source,
                )
                mol._trajectory_sources = tuple(sources)
                mol._trajectory_reference_idx = reference_frame
                return mol
            # graphRC's analysis reference is a separate declared graph; its
            # geometry need not equal the selected file trajectory geometry.
            trajectory_sources = tuple(sources)
            trajectory_reference_idx = reference_frame
        if ensemble:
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
            if ts_detect and reference_mol is None:
                reference_mol = _load_ts_reference(
                    Path(str(molecule)),
                    charge=charge,
                    multiplicity=multiplicity,
                    ts_frame=ts_frame,
                    kekule=kekule,
                    cell=cell,
                    camera=camera,
                )
            if reference_mol is not None:
                reference_mol = copy.copy(reference_mol)
                real_nodes = [n for n, data in reference_mol.graph.nodes(data=True) if data.get("symbol") != "*"]
                frame = reference_mol._source()
                if [symbol for symbol, _ in frame.atoms] != ref_symbols:
                    if len(frame.nodes) < len(frame.atoms) or len(real_nodes) != len(ref_symbols):
                        raise ValueError("ensemble: filtered reference requires known full-source geometry")
                    reference_mol._input = None
                    frame = SourceFrame.from_graph(reference_mol.graph, volume_compatible=False)
                    reference_mol._source_frame = frame
                by_node = dict(frame.nodes)
                rows = [by_node[node] for node in real_nodes]
                if rows != sorted(rows) or [reference_mol.graph.nodes[n]["symbol"] for n in real_nodes] != [
                    ref_symbols[row] for row in rows
                ]:
                    raise ValueError(
                        "ensemble: reference molecule must use the same atom identities and order as the source"
                    )
                source = reference_mol._input or sources[reference_frame]
                cell_data = copy.deepcopy(reference_mol.cell_data)
                if cell_data is not None:
                    frame.pose.inverse().apply_cell(cell_data)
                if reference_mol._input is None:
                    data = source.data
                    if len(real_nodes) == len(ref_symbols):
                        bonds = [
                            (by_node[u], by_node[v], edge.get("bond_order", 1.0))
                            for u, v, edge in reference_mol.graph.edges(data=True)
                            if u in by_node and v in by_node and not edge.get("NCI") and not edge.get("TS")
                        ]
                        charges = [reference_mol.graph.nodes[node].get("formal_charge") for node in real_nodes]
                        data = replace(
                            data, bonds=bonds, formal_charges=charges if all(c is not None for c in charges) else None
                        )
                    source = replace(
                        source,
                        data=data,
                        charge=reference_mol.graph.graph.get("total_charge", source.charge),
                        multiplicity=reference_mol.graph.graph.get("multiplicity", source.multiplicity),
                        rebuild=False,
                    )
                sources[reference_frame] = replace(
                    source,
                    data=replace(
                        source.data, atoms=list(frame.atoms), pbc_cell=None if cell_data is None else cell_data.lattice
                    ),
                    cell_data=cell_data,
                )
            from xyzrender.nci_filter import resolve_nci_types

            original = tuple(sources)
            normalized = tuple(_unwrap_source_input(source) for source in original) if unwrap else original
            colors = _resolve_ensemble_colors(ensemble_color, len(sources))
            return _prepare_ensemble(
                original,
                normalized,
                reference_mol,
                reference_frame=reference_frame,
                align_atoms=parse_atom_indices(align_atoms) if align_atoms is not None else None,
                auto_align=auto_align,
                nci_types=resolve_nci_types(nci_detect) if nci_detect else frozenset(),
                colors=colors if colors is not None else [None] * len(sources),
                opacities=[ensemble_opacity if i != reference_frame else None for i in range(len(sources))],
            )

    import xyzrender.parsers as fmt
    from xyzrender.readers import _looks_like_rdkit_mol, read_source

    source: SourceInput
    cube_data = None
    mol_path = Path(str(molecule))
    is_rdkit = _looks_like_rdkit_mol(molecule)
    if is_rdkit or smiles:
        if is_rdkit:
            get_num_conformers = getattr(molecule, "GetNumConformers", None)
            if not callable(get_num_conformers):
                raise TypeError("rdkit MolObject does not expose GetNumConformers")
            if get_num_conformers() == 0:
                raise ValueError("rdkit MolObject has no conformers; embed it first or use smiles")
            data = fmt.parse_molobject(molecule, kekule=kekule)
        else:
            logger.info("Loading SMILES: %s", molecule)
            data = fmt.parse_smiles(str(molecule), kekule=kekule)
        source = SourceInput(
            data,
            charge=charge if charge != 0 else data.charge,
            multiplicity=multiplicity,
            kekule=kekule,
            rebuild=rebuild,
            quick=quick,
        )
    elif not is_stream and not mol_path.is_file():
        raise FileNotFoundError(f"[Errno 2] No such file or directory: '{mol_path}'")
    elif ts_detect and mol_path.suffix.lower() not in {".cube", ".cub"}:
        mol = _load_ts_reference(
            mol_path,
            charge=charge,
            multiplicity=multiplicity,
            ts_frame=ts_frame,
            kekule=kekule,
            nci_detect=nci_detect,
            cell=cell,
            camera=camera,
        )
        if trajectory_sources:
            symbols = [data["symbol"] for _, data in mol.graph.nodes(data=True) if data["symbol"] != "*"]
            if symbols != [symbol for symbol, _ in trajectory_sources[trajectory_reference_idx].data.atoms]:
                raise ValueError("trajectory TS reference must use the selected source atom identities and order")
            mol._trajectory_sources = trajectory_sources
            mol._trajectory_reference_idx = trajectory_reference_idx
        return _prepare_model(mol, unwrap=unwrap)
    else:
        source, cube_data = read_source(
            cast("TextIOBase", molecule) if is_stream else mol_path,
            frame=mol_frame,
            charge=charge,
            multiplicity=multiplicity,
            kekule=kekule,
            rebuild=rebuild,
            quick=quick,
            bohr=bohr,
        )
    if nci_detect:
        from xyzrender.nci_filter import resolve_nci_types

        source = replace(source, nci_types=resolve_nci_types(nci_detect))
    if cell and source.cell_data is None:
        logger.warning("load(..., cell=True): no Lattice= found in input file")
    return _molecule_from_source(source, cube_data, camera=camera, unwrap=unwrap, volume_compatible=True)


def _load_ts_reference(
    path: Path,
    *,
    charge: int,
    multiplicity: int | None,
    ts_frame: int,
    kekule: bool,
    cell: bool,
    camera: bool,
    nci_detect: bool | str | list[str] = False,
) -> Molecule:
    """Admit the declared analysis reference independently of collection slots.

    The analysis graph owns chemistry, physical reference geometry and any
    cell metadata. Collections detect their NCIs through their frame owner.
    Physical preparation follows at the caller, after trajectory attachment
    or through the existing ensemble preparation recipe.
    """
    from xyzrender.readers import load_ts_molecule

    graph, _frames = load_ts_molecule(path, charge=charge, multiplicity=multiplicity, ts_frame=ts_frame, kekule=kekule)
    mol = _molecule_from_analysis(graph, nci_detect=nci_detect, camera=camera)
    if cell and mol.cell_data is None:
        logger.warning("load(..., cell=True): no Lattice= found in input file")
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
            if mol._trajectory_sources:
                sources = list(mol._trajectory_sources)
                sources[mol._trajectory_reference_idx] = mol._input
                mol._trajectory_sources = tuple(sources)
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
    graph: "nx.Graph",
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
    color_graph: "nx.Graph | None" = None,
) -> None:
    """Detect hull faces/pores and apply hull + pore settings."""
    from xyzrender.hull import apply_hull_to_config, normalize_hull_subsets, resolve_hull_faces, resolve_hull_pores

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
    if hull is not None:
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


def _redetect_nci(mol: Molecule, selection: bool | str | list[str]) -> None:
    """Decorate an owned model while retaining per-conformer chemistry."""
    if mol.ensemble is not None:
        ens = copy.copy(mol.ensemble)
        from xyzrender.nci_filter import resolve_nci_types

        graphs = copy.deepcopy(ens.conformer_graphs) if ens.conformer_graphs is not None else None
        ens.conformer_graphs = _detect_ensemble_ncis(
            mol.graph, ens.positions, resolve_nci_types(selection), conformer_graphs=graphs
        )
        mol.ensemble = ens
        mol.graph = ens.conformer_graphs[ens.reference_idx]
    else:
        from xyzrender.readers import detect_nci

        mol.graph = detect_nci(mol.graph, selection)


def _finish_scene(
    mol: Molecule,
    cfg: RenderConfig,
    *,
    rotation: bool = False,
    detect_nci: bool | str | list[str] = False,
    ref: str | os.PathLike | None = None,
    no_cell: bool = False,
    axes: bool | None = None,
    axis: str | None = None,
    supercell: tuple[int, int, int] = (1, 1, 1),
    ghosts: bool | None = None,
    unwrap: bool = False,
    labels: Sequence[str | Sequence[str]] | None = None,
    label_file: str | None = None,
    stereo: bool | list[str] = False,
    stereo_style: str = "atom",
    overlay: str | os.PathLike | Molecule | None = None,
    overlay_color: str | None = None,
    opacity: float | None = None,
    align_atoms: str | list[int] | None = None,
    surface_active: bool = False,
    mo: bool = False,
    hull: bool | str | list[int] | list[list[int]] | None = None,
    hull_color: str | list[str] | None = None,
    hull_opacity: float | None = None,
    hull_edge: bool | None = None,
    hull_edge_width_ratio: float | None = None,
    hull_color_type: str = "type",
    pore: bool = False,
    pore_color: str | None = None,
    pore_opacity: float | None = None,
    ring_max_size: int = 100,
    ring_min_size: int = 3,
    face_planarity: float = 0.25,
    hide_metals: bool = False,
) -> PreparedScene:
    """Own one feature order for static projection and rotation motion.

    Source/style inputs are already admitted. Work on owned geometry, bind
    source-dependent features before global bond/visibility edits, then resolve
    the view. Unit-cell analysis retains its unexpanded graph; hull colouring
    and display indices use realized geometry. The returned value is the only
    input passed to private painting or rotation consumers.

    Rotation changes depth-tie handling and the declared camera fit policy,
    not feature order. Surface projection/encoding belongs to its consumer.
    """
    if supercell != (1, 1, 1) and mol.cell_data is None:
        raise ValueError("supercell requires an input with a unit cell (lattice).")
    rmol = mol.copy()
    if detect_nci:
        _redetect_nci(rmol, detect_nci)
    if ref is not None:
        path = Path(ref)
        if path.is_file():
            if mol.oriented:
                logger.warning("ref overrides interactive orientation (ref file %s exists)", path)
            _apply_ref_orientation(rmol, path, cfg)
        else:
            _apply_and_save_ref(rmol, cfg, path)
    from xyzrender.annotations import bind_annotations

    bind_annotations(cfg, rmol.graph, labels=labels, label_file=label_file, stereo=stereo, stereo_style=stereo_style)
    if rmol.ensemble is not None:
        rmol = _realize_ensemble(
            rmol,
            z_nudge=not rotation,
            overlay=overlay is not None,
            surfaces=surface_active,
            axis=axis,
            supercell=supercell,
            ghosts=ghosts,
            axes=axes,
        )
    unit_graph = rmol.graph
    if rmol.cell_data is not None:
        unit_graph = _apply_cell_config(
            rmol,
            cfg,
            axis=axis,
            axes=(not no_cell) if axes is None else axes,
            supercell=supercell,
            ghosts=ghosts,
            unwrap=unwrap,
        )
    elif "lattice" in mol.graph.graph:
        logger.info("Lattice found in graph; use load(..., cell=True) to draw the unit cell box")
    capture_hydrogen_visibility(rmol.graph, cfg)
    if overlay is not None:
        view_pose = prepare_view(rmol, cfg, OVERLAY_VIEW)
        rmol = _apply_overlay(
            mol,
            rmol,
            cfg,
            overlay,
            view_pose=view_pose,
            overlay_color=overlay_color,
            overlay_opacity=opacity,
            align_atoms=align_atoms,
            has_surfaces=surface_active,
        )
    _apply_hull_pore_workflow(
        cfg,
        unit_graph,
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
        cell_data=rmol.cell_data,
        ring_max_size=ring_max_size,
        ring_min_size=ring_min_size,
        color_graph=rmol.graph,
    )
    if surface_active and cfg.show_convex_hull:
        raise ValueError("convex hull and surface rendering (mo/dens/esp/nci) are mutually exclusive")
    legend = bind_appearance(rmol.graph, cfg)
    if hide_metals:
        rmol = _hide_metals(rmol, cfg)
    if overlay is None:
        policy = ROTATION_VIEW if rotation else SURFACE_VIEW if surface_active else STATIC_VIEW
        prepare_view(rmol, cfg, policy, tilt_degrees=-30.0 if mo and rmol.cube_data is not None else None)
    return PreparedScene(rmol, cfg, legend)


def render(
    molecule: str | os.PathLike | Molecule,
    *,
    config: str | Mapping[str, Any] | RenderConfig = "default",
    # --- Style (preset name, file or definition; pre-built configs retain values) ---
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
    vdw: bool | str | list[int] | None = None,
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
    labels: Sequence[str | Sequence[str]] | None = None,
    label_file: str | None = None,
    stereo: bool | list[str] = False,
    stereo_style: str = "atom",
    # --- Vector arrows ---
    vector: str | Path | dict | list[VectorArrow] | list[dict] | None = None,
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
        Preset name, JSON path or mapping using the preset schema, or a
        pre-built :class:`~xyzrender.types.RenderConfig` from :func:`build_config`.
        Preset definitions receive source-dependent defaults; pre-built
        configs retain their values. Style kwargs apply to preset definitions.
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
        Inline annotation strings (e.g. ``["1 2 d", "3 a", "1 NBO"]``) or
        token sequences, preserving custom text within a token. Requests bind
        to the filtered physical reference before display expansion.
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
    from xyzrender.renderer import _paint_svg, drawing_scene

    mol = _resolve_render_molecule(molecule, unwrap=unwrap)
    if only is not None or exclude is not None:
        mol = _filter_molecule_atoms(mol, only=only, exclude=exclude)

    active_surfaces = tuple(
        name
        for name, active in (("mo", mo), ("dens", dens), ("esp", esp is not None), ("nci", nci is not None))
        if active
    )
    cfg = _prepare_source_style(
        config,
        mol,
        vector=vector,
        vector_scale=vector_scale,
        vector_color=vector_color,
        surface_modes=active_surfaces,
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
    has_surface = bool(active_surfaces)
    scene = _finish_scene(
        mol,
        cfg,
        detect_nci=detect_nci,
        ref=ref,
        no_cell=no_cell,
        axes=axes,
        axis=axis,
        supercell=supercell,
        ghosts=ghosts,
        unwrap=unwrap,
        labels=labels,
        label_file=label_file,
        stereo=stereo,
        stereo_style=stereo_style,
        overlay=overlay,
        overlay_color=overlay_color,
        opacity=opacity,
        align_atoms=align_atoms,
        surface_active=has_surface,
        mo=mo,
        hull=hull,
        hull_color=hull_color,
        hull_opacity=hull_opacity,
        hull_edge=hull_edge,
        hull_edge_width_ratio=hull_edge_width_ratio,
        hull_color_type=hull_color_type,
        pore=pore,
        pore_color=pore_color,
        pore_opacity=pore_opacity,
        ring_max_size=ring_max_size,
        ring_min_size=ring_min_size,
        face_planarity=face_planarity,
        hide_metals=hide_metals,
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

    _validate_and_compute_surfaces(
        scene,
        mo=mo,
        dens=dens,
        esp=esp,
        nci=nci,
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

    svg = _paint_svg(drawing_scene(scene.model.graph, scene.config, scene.legend))

    # --- Write output ---
    if output is not None:
        _write_output(svg, Path(output), scene.config)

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
    config: str | Mapping[str, Any] | RenderConfig = "default",
    # --- Style (same preset-definition contract as render()) ---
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
    nci_bonds: list[tuple[int, int]] | None = None,
    vdw: bool | str | list[int] | None = None,
    idx: bool | str = False,
    atom_opacity: dict[int, float] | list[tuple[str | list[int], float]] | None = None,
    labels: Sequence[str | Sequence[str]] | None = None,
    label_file: str | None = None,
    stereo: bool | list[str] = False,
    stereo_style: str = "atom",
    # --- Scalar colormaps (same 1-indexed public inputs as render) ---
    cmap: str | os.PathLike | dict[int, float] | None = None,
    bond_cmap: str | os.PathLike | dict[tuple[int, int], float] | None = None,
    cmap_range: tuple[float, float] | None = None,
    cmap_palette: str | None = None,
    cmap_symm: bool = False,
    cbar: bool = False,
    # --- Fixed user vector arrows ---
    vector: str | Path | dict | list[VectorArrow] | list[dict] | None = None,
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
        A :class:`Molecule` from :func:`load`, or a file path. Trajectory
        models must be loaded with ``trajectory=True``. Vibration models
        use ``load(..., vibration_mode=MODE, vibration_frames=N)``;
        automatic TS sources also request ``ts_detect=True``. File inputs
        use this same admission before style and feature binding.
    gif_rot:
        Rotation axis: ``"x"``, ``"y"``, ``"z"``, diagonal (``"xy"``,
        …), or a 3-digit Miller index (``"111"``). Pass ``True`` to use
        the default ``"y"`` axis.
    gif_trj:
        Animate an admitted trajectory model or a trajectory file. File paths
        load with default chemistry; use ``load(..., trajectory=True)`` to
        retain explicit load options or an interactive view.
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
        outputs, or the reference selected when loading a trajectory model.
        An explicit index selects that source while retaining the known view.
    gif_bounce:
        Bounce rotation GIF. Either an amplitude in degrees (axis defaults
        to ``"y"``) or a ``(degrees, axis)`` tuple — e.g. ``50`` or
        ``(50, "xy")``. *axis* uses the same vocabulary as *gif_rot*.
        Mutually exclusive with *gif_rot*.
    gif_ts:
        Transition-state vibration animation. Automatic analysis requires
        ``xyzrender[ts]``; manual XYZ input reuses its canonical file frames.
    gif_vib:
        Animate a vibrational transition from a frequency calculation.
    vib_frames:
        Requested generation samples (a positive multiple of four). For an
        admitted model this must match its load request; generation is not
        repeated. XYZ files already supply their frame count.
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
        Preset name, JSON path, preset-definition mapping, or pre-built
        :class:`~xyzrender.types.RenderConfig`, with the same precedence as :func:`render`.

    Returns
    -------
    GIFResult
        Wrapper with path to the written GIF file.
    """
    from xyzrender.gif import (
        _render_diffuse_gif,
        _render_rotation_gif,
        _render_vibration_gif,
        render_trajectory_gif,
    )

    if not (gif_rot or gif_bounce is not None or gif_trj or gif_ts or gif_vib is not None or gif_diffuse):
        msg = "render_gif: set gif_rot, gif_bounce, gif_trj=True, gif_ts=True, gif_vib=MODE, or gif_diffuse=True"
        raise ValueError(msg)
    gif_rot, bounce_deg, bounce_ax, has_vibration = _resolve_gif_motion(
        gif_rot=gif_rot,
        gif_bounce=gif_bounce,
        gif_trj=gif_trj,
        gif_ts=gif_ts,
        gif_vib=gif_vib,
        gif_diffuse=gif_diffuse,
        vib_frames=vib_frames,
        vib_scale=vib_scale,
        diffuse_rot=diffuse_rot,
    )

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

    # Resolve input once; source-specific binding follows actual admission.
    if isinstance(molecule, Molecule):
        mol_path = None
    else:
        mol_path = Path(str(molecule))
    trajectory_sources = None
    trajectory_reference = None
    if has_vibration:
        # Read preset syntax before admission; contextual defaults/selectors
        # still bind once below, against the actual generated reference.
        config = config if isinstance(config, RenderConfig) else load_config(config)
        configured_pairs = config.ts_bonds if isinstance(config, RenderConfig) else config.get("ts_bonds", ())
        analyse = _needs_ts_detection(gif_ts, ts_bonds, configured_pairs)
        mode = gif_vib if gif_vib is not None else 0
        if isinstance(molecule, Molecule):
            mol = molecule
            data = mol._vibration
            if data is None:
                raise ValueError("render_gif: load the model with vibration_mode= for gif_ts/gif_vib")
            if mode != data.mode or (vib_frames is not None and vib_frames != data.frame_request):
                raise ValueError("render_gif: mode/frame generation differs from the admitted vibration input")
            if ts_frame not in (0, data.reference_idx):
                raise ValueError("render_gif: ts_frame differs from the admitted vibration reference")
            if analyse and mol._input is not None:
                raise ValueError("render_gif: automatic TS animation requires load(..., ts_detect=True)")
            if gif_vib is not None and mol._input is None:
                raise ValueError("render_gif: load a normal mode without ts_detect=True")
            mol = vibration_reference(mol)
        else:
            mol = load(
                molecule,
                vibration_mode=mode,
                vibration_frames=vib_frames,
                ts_frame=ts_frame,
                ts_detect=analyse,
            )
    elif gif_trj:
        if isinstance(molecule, Molecule):
            mol = _prepare_model(molecule, unwrap=unwrap)
            if not mol._trajectory_sources:
                raise ValueError("render_gif(gif_trj=True): load the model with trajectory=True")
            if trj_reference_frame is not None:
                if not 0 <= trj_reference_frame < len(mol._trajectory_sources):
                    raise ValueError(
                        f"Trajectory reference frame {trj_reference_frame} is out of range "
                        f"for {len(mol._trajectory_sources)} frames"
                    )
                if trj_reference_frame != mol._trajectory_reference_idx:
                    previous = mol
                    if previous._input is None:
                        # Re-selection is a new join for an independent analysis graph.
                        symbols = [symbol for symbol, _ in previous._source().atoms]
                        if symbols != [
                            symbol for symbol, _ in previous._trajectory_sources[trj_reference_frame].data.atoms
                        ]:
                            raise ValueError(
                                "trajectory TS reference must use the selected source atom identities and order"
                            )
                        mol = copy.copy(previous)
                    else:
                        mol = _molecule_from_source(
                            previous._trajectory_sources[trj_reference_frame],
                            camera=False,
                            volume_compatible=True,
                        )
                        if previous.oriented:
                            mol._apply_pose(previous._source().pose)
                            mol.oriented = True
                    mol._trajectory_sources = previous._trajectory_sources
                    mol._trajectory_reference_idx = trj_reference_frame
        else:
            mol = load(
                molecule, trajectory=True, var_atoms=var_atoms, reference_frame=trj_reference_frame, unwrap=unwrap
            )
        trajectory_reference = mol._trajectory_reference_idx
        trajectory_sources = mol._trajectory_sources
        selected_nci_types = trajectory_sources[trajectory_reference].nci_types
        if not detect_nci and (selected_nci_types is None or selected_nci_types):
            detect_nci = True if selected_nci_types is None else sorted(selected_nci_types)
        if annotation_graph is None and reference_graph is None:
            annotation_graph = mol.graph
    else:
        mol = _resolve_render_molecule(molecule, unwrap=unwrap)
    if only is not None or exclude is not None:
        mol = _filter_molecule_atoms(mol, only=only, exclude=exclude)

    cfg = _prepare_source_style(
        config,
        mol,
        vector=vector,
        vector_scale=vector_scale,
        vector_color=vector_color,
        surface_modes=tuple(name for name, active in (("mo", mo), ("dens", dens)) if active),
        nci_bonds=nci_bonds,
        vdw=vdw,
        idx=idx,
        atom_opacity=atom_opacity,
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

    if cfg.skeletal_style:
        raise ValueError("render_gif: skeletal_style is not supported with GIF rendering")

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

    # File-driven modes retain their explicit frame preparation. Ordinary
    # rotation uses the same feature producer as static rendering below.
    rmol = mol
    if has_vibration or gif_trj or gif_diffuse:
        rmol = mol if has_vibration else mol.copy()
        if detect_nci and gif_diffuse:
            _redetect_nci(rmol, detect_nci)

        if gif_diffuse:
            capture_hydrogen_visibility(rmol.graph, cfg)

        # --- Convex hull / pore (detection + config) ---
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
            cell_data=rmol.cell_data,
            ring_max_size=ring_max_size,
            ring_min_size=ring_min_size,
        )

        # Resolve the caller's reference once, before dispatching any GIF mode.
        if ref is not None and not gif_diffuse:
            _ref_path = Path(ref)
            if _ref_path.is_file():
                _apply_ref_orientation(rmol, _ref_path, cfg)
            else:
                _apply_and_save_ref(rmol, cfg, _ref_path)
            reference_graph = None  # The explicit file view now owns the pose.

        if gif_trj or gif_diffuse:
            from xyzrender.annotations import bind_annotations

            bind_annotations(
                cfg, rmol.graph, labels=labels, label_file=label_file, stereo=stereo, stereo_style=stereo_style
            )

    # --- Dispatch ---

    if has_vibration:
        _vib_axis = bounce_ax or gif_rot or ("y" if bounce_deg is not None else None)
        vib_cfg = cfg
        if gif_vib is not None and cfg.ts_bonds:
            vib_cfg = copy.copy(cfg)
            vib_cfg.ts_bonds = []
        _render_vibration_gif(
            mol=rmol,
            config=vib_cfg,
            output=str(gif_path),
            gif_vib=gif_vib,
            vib_scale=vib_scale,
            vib_label=vib_label,
            fps=gif_fps,
            reference_graph=reference_graph,
            detect_nci=detect_nci,
            labels=labels,
            label_file=label_file,
            stereo=stereo,
            stereo_style=stereo_style,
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
            _source_pose=rmol._source().pose if rmol.oriented else None,
            axis=gif_rot,
            trj_bonds=trj_bonds,
            detect_nci=detect_nci,
        )
        logger.info("GIF written to %s", gif_path)
        return GIFResult(gif_path)

    elif gif_diffuse:
        from xyzrender.diffuse import parse_anchor

        legend = bind_appearance(rmol.graph, cfg)
        if hide_metals:
            rmol = _hide_metals(rmol, cfg)
        prepare_view(rmol, cfg, ROTATION_VIEW)
        _render_diffuse_gif(
            PreparedScene(rmol, cfg, legend),
            output=str(gif_path),
            fps=gif_fps,
            n_frames=diffuse_frames,
            noise=diffuse_noise,
            bonds=diffuse_bonds,
            reverse=diffuse_reverse,
            rotation_axis=gif_rot,
            rotation_degrees=float(diffuse_rot) if diffuse_rot is not None else 360.0,
            anchor=parse_anchor(anchor),
        )
        logger.info("GIF written to %s", gif_path)
        return GIFResult(gif_path)

    else:
        scene = _finish_scene(
            mol,
            cfg,
            rotation=True,
            detect_nci=detect_nci,
            ref=ref,
            no_cell=no_cell,
            axes=axes,
            axis=axis,
            supercell=supercell,
            ghosts=ghosts,
            unwrap=unwrap,
            labels=labels,
            label_file=label_file,
            stereo=stereo,
            stereo_style=stereo_style,
            overlay=overlay,
            overlay_color=overlay_color,
            opacity=opacity,
            align_atoms=align_atoms,
            surface_active=bool(mo or dens),
            mo=mo,
            hull=hull,
            hull_color=hull_color,
            hull_opacity=hull_opacity,
            hull_edge=hull_edge,
            hull_edge_width_ratio=hull_edge_width_ratio,
            hull_color_type=hull_color_type,
            pore=pore,
            pore_color=pore_color,
            pore_opacity=pore_opacity,
            ring_max_size=ring_max_size,
            ring_min_size=ring_min_size,
            face_planarity=face_planarity,
            hide_metals=hide_metals,
        )
        rmol, cfg = scene.model, scene.config

        # Surfaces
        surfaces = ()
        if mo or dens:
            from xyzrender.config import build_surface_params
            from xyzrender.surfaces import bind_surface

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
            surfaces = tuple(
                bind_surface(rmol, rmol.cube_data, cfg, params) for params in (mo_p, dens_p) if params is not None
            )

        _render_rotation_gif(
            scene,
            output=str(gif_path),
            fps=gif_fps,
            n_frames=rot_frames,
            axis=bounce_ax or gif_rot or "y",
            bounce_degrees=float(bounce_deg) if bounce_deg is not None else None,
            surfaces=surfaces,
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
    selected_types: frozenset[str] | None,
    *,
    conformer_graphs: list[nx.Graph] | None = None,
) -> list[nx.Graph]:
    """Decorate owned topology with canonical collection NCI intent."""
    from xyzgraph.nci import NCIAnalyzer, build_nci_graph

    if conformer_graphs is not None:
        from xyzrender.readers import detect_nci

        selection = True if selected_types is None else sorted(selected_types) or False
        result = []
        for graph, positions in zip(conformer_graphs, aligned_positions, strict=True):
            real_nodes = [n for n, data in graph.nodes(data=True) if data.get("symbol") != "*"]
            for node, position in zip(real_nodes, positions, strict=True):
                graph.nodes[node]["position"] = tuple(float(value) for value in position)
            result.append(detect_nci(graph, selection))
        return result

    topology_graph = reference_graph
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
    original: tuple[SourceInput, ...],
    sources: tuple[SourceInput, ...],
    reference_mol: Molecule | None,
    *,
    reference_frame: int,
    align_atoms: list[int] | None,
    auto_align: bool,
    nci_types: frozenset[str] | None,
    colors: Sequence[str | None],
    opacities: Sequence[float | None],
) -> Molecule:
    """Own the reference transition, compile canonical frames, restore visibility.

    New-reference joins have already happened at load. Existing models retain
    their canonical recipe without re-admission; their edge returns no-op
    requests before this owner copies geometry. Source identity describes the
    physical transition, independently of original-volume eligibility.

    Parsed changed references bind the full scaffold before final visibility.
    Declared graphs preserve their chemistry/metadata and require complete
    source geometry for changed collections. Untracked companions still reject
    physical changes. Current SourceFrame rows remain independent of the
    correspondence tuple's storage order and of public style indices.

    Full-source alignment and chemistry compilation precede restoring the
    requested visible rows. The already-posed reference receives no second pose.
    """
    selected = sources[reference_frame]
    if reference_mol is None:
        reference = _molecule_from_source(
            selected, camera=False, volume_compatible=selected is original[reference_frame]
        )
        visible_rows = tuple(range(len(selected.data.atoms)))
    else:
        frame = reference_mol._source()
        by_node = dict(frame.nodes)
        visible_rows = tuple(
            by_node[node] for node, data in reference_mol.graph.nodes(data=True) if data.get("symbol") != "*"
        )
        if any(new is not old for old, new in zip(original, sources, strict=True)):
            source_nci = original[reference_frame].nci_types
            if not (nci_types is None or nci_types or source_nci is None or source_nci) and (
                "ncis" in reference_mol.graph.graph
                or any(data.get("symbol") == "*" for _, data in reference_mol.graph.nodes(data=True))
            ):
                raise ValueError("ensemble unwrap requires the original companion preparation requests")
            if reference_mol._input is None:
                if len(frame.nodes) != len(frame.atoms):
                    raise ValueError("ensemble unwrap requires complete declared reference chemistry")
                reference = (
                    reference_mol.copy()
                    if selected is original[reference_frame]
                    else _apply_normalized_atoms(
                        reference_mol, [selected.data.atoms[row] for row in visible_rows], visible_rows, source=frame
                    )
                )
            else:
                reference = _molecule_from_source(
                    selected,
                    camera=False,
                    volume_compatible=frame.volume_compatible and selected is original[reference_frame],
                )
                reference._apply_pose(frame.pose)
                reference.oriented = reference_mol.oriented
        else:
            reference = reference_mol.copy()
    if reference._input is not None:
        reference._input = selected
    if reference.cell_data is not None:
        reference.graph.graph.update(
            lattice=reference.cell_data.lattice, lattice_origin=reference.cell_data.cell_origin
        )
    else:
        reference.graph.graph.pop("lattice", None)
        reference.graph.graph.pop("lattice_origin", None)

    # Compile complete canonical frames against the owned reference.
    from xyzrender.ensemble import _alignment_poses

    frame = reference._source()
    by_node = dict(frame.nodes)
    rows = [by_node[node] for node, data in reference.graph.nodes(data=True) if data.get("symbol") != "*"]
    source_positions = [np.asarray([point for _, point in source.data.atoms], dtype=float) for source in sources]
    alignments = (
        _alignment_poses(source_positions, reference_frame=reference_frame, align_atoms=align_atoms)
        if auto_align
        else [RigidTransform(np.eye(3), np.zeros(3), np.zeros(3)) for _ in sources]
    )
    poses = [pose.then(frame.pose) for pose in alignments]
    positions = [pose.points(points)[rows] for pose, points in zip(poses, source_positions, strict=True)]
    rebuild = any(source.rebuild for source in sources) or any(
        source.chemistry != sources[reference_frame].chemistry for source in sources
    )
    conformer_graphs = None
    if rebuild:
        conformer_graphs = []
        for idx, source in enumerate(sources):
            if idx == reference_frame:
                model = reference
            else:
                model = _molecule_from_source(source, camera=False, volume_compatible=True)
                model._apply_pose(poses[idx])
                if len(rows) != len(source.data.atoms):
                    model = _filter_molecule_atoms(model, only=",".join(str(row + 1) for row in rows))
            conformer_graphs.append(model.graph)
    if nci_types is None or nci_types:
        conformer_graphs = _detect_ensemble_ncis(
            reference.graph, positions, nci_types, conformer_graphs=conformer_graphs
        )
        reference.graph = conformer_graphs[reference_frame]
        for source, pose, graph in zip(sources, poses, conformer_graphs, strict=True):
            cell_data = copy.deepcopy(source.cell_data)
            if cell_data is not None:
                pose.apply_lattice(graph, cell_data)
            else:
                graph.graph.pop("lattice", None)
                graph.graph.pop("lattice_origin", None)
    ensemble = EnsembleFrames(
        positions=np.stack(positions),
        colors=list(colors),
        opacities=list(opacities),
        conformer_graphs=conformer_graphs,
        reference_idx=reference_frame,
    )
    ensemble._sources = sources
    ensemble._auto_align = auto_align
    ensemble._align_atoms = tuple(align_atoms) if align_atoms is not None else None
    ensemble._nci_types = nci_types
    reference.cube_data = None
    reference.ensemble = ensemble

    # Restore the requested visibility after full-source alignment/chemistry.
    if len(visible_rows) != len(reference._source().nodes):
        reference = _filter_molecule_atoms(reference, only=",".join(str(row + 1) for row in visible_rows))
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

    from xyzrender.annotations import remap_annotations, remap_vector_hosts
    from xyzrender.hull import normalize_hull_subsets

    metal_ids = {n for n, d in mol.graph.nodes(data=True) if d.get("symbol") in DATA.metals}
    if not metal_ids:
        logger.warning("hide_metals=True but no metal atoms found in the molecular graph")
        return mol

    result = _filter_molecule_atoms(mol, exclude="M")
    old_to_new = {data[ATOM_APPEARANCE].identity: node for node, data in result.graph.nodes(data=True)}
    cfg.annotations = remap_annotations(cfg.annotations, old_to_new)
    cfg.vectors = remap_vector_hosts(cfg.vectors, old_to_new)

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

    return result


def _resolve_render_molecule(molecule: str | PathLike | Molecule, *, unwrap: bool) -> Molecule:
    """Share entry preparation while public load still returns a usable graph."""
    if isinstance(molecule, Molecule):
        return _prepare_model(molecule, unwrap=unwrap)
    return load(molecule, unwrap=unwrap)


def _apply_normalized_atoms(
    mol: Molecule,
    atoms: list[tuple[str, tuple[float, float, float]]],
    rows: Sequence[int],
    *,
    source: SourceFrame,
) -> Molecule:
    """Commit canonical normalized atoms to an owned declared graph.

    Each atom corresponds to the same-position source row in rows. The domain
    may be visible-only for scalar graphs or complete for collection references.
    Declared chemistry and unrelated graph metadata retain their authority.
    """
    if len(source.nodes) != mol.graph.number_of_nodes() or "ncis" in mol.graph.graph:
        raise ValueError(
            "Cannot unwrap a supplied decorated graph without its source and companion preparation requests"
        )
    result = mol.copy()
    physical = list(source.atoms)
    nodes = {row: node for node, row in source.nodes}
    positions = source.pose.points(np.array([point for _, point in atoms], dtype=float))
    for row, atom, position in zip(rows, atoms, positions, strict=True):
        physical[row] = atom
        result.graph.nodes[nodes[row]]["position"] = tuple(position)
    result._source_frame = replace(source, atoms=tuple(physical), volume_compatible=False)
    return result


def _prepare_model(mol: Molecule, *, unwrap: bool) -> Molecule:
    """Normalize the actual physical domain, then apply it through one owner.

    Parsed chemistry derives from the full canonical source; declared graphs
    retain their visible chemistry and normalize only visible geometry. The
    caller stays untouched and no-op requests preserve model identity.
    """
    if not unwrap:
        return mol
    if mol.ensemble is not None:
        ensemble = mol.ensemble
        original = ensemble._sources
        if not original:
            raise ValueError("ensemble unwrap requires complete canonical frame sources")
        normalized = tuple(_unwrap_source_input(source) for source in original)
        if all(new is old for old, new in zip(original, normalized, strict=True)):
            return mol
        return _prepare_ensemble(
            original,
            normalized,
            mol,
            reference_frame=ensemble.reference_idx,
            align_atoms=list(ensemble._align_atoms) if ensemble._align_atoms is not None else None,
            auto_align=ensemble._auto_align,
            nci_types=ensemble._nci_types,
            colors=ensemble.colors,
            opacities=ensemble.opacities,
        )
    trajectory_sources = mol._trajectory_sources
    if trajectory_sources:
        normalized_sources = tuple(_unwrap_source_input(source) for source in trajectory_sources)
        if all(new is old for old, new in zip(trajectory_sources, normalized_sources, strict=True)):
            return mol
        if mol._input is None:
            raise ValueError("trajectory unwrap requires a canonical reference rather than an analysis graph")
    elif mol.cell_data is None:
        return mol

    from xyzrender.crystal import unwrap_source_atoms

    source = mol._source_frame or SourceFrame.from_graph(mol.graph)
    parsed = mol._input
    if parsed is not None:
        if trajectory_sources:
            normalized = normalized_sources[mol._trajectory_reference_idx]
            if normalized is parsed:
                result = copy.copy(mol)
                result._trajectory_sources = normalized_sources
                return result
        else:
            cell = copy.deepcopy(cast("CellData", mol.cell_data))
            source.pose.inverse().apply_cell(cell)
            candidate = replace(parsed, cell_data=cell)
            normalized = _unwrap_source_input(candidate)
            if normalized is candidate:
                return mol
        result = _molecule_from_source(normalized, mol.cube_data, camera=False, volume_compatible=False)
        result._apply_pose(source.pose)
        result.oriented = mol.oriented
        rows = [row for _, row in source.nodes]
        if len(rows) != len(normalized.data.atoms):
            if any(d.get("symbol") == "*" for _, d in mol.graph.nodes(data=True)):
                rows.extend(n for n, d in result.graph.nodes(data=True) if d.get("symbol") == "*")
            result = _filter_molecule_atoms(result, only=",".join(str(row + 1) for row in rows))
        result._trajectory_sources = normalized_sources if trajectory_sources else ()
        result._trajectory_reference_idx = mol._trajectory_reference_idx
        return result

    real = [(node, d) for node, d in mol.graph.nodes(data=True) if d.get("symbol") != "*"]
    row = {node: i for i, (node, _) in enumerate(real)}
    atoms = [(d["symbol"], tuple(d["position"])) for _, d in real]
    bonds = [
        (row[u], row[v], edge.get("bond_order", 1.0))
        for u, v, edge in mol.graph.edges(data=True)
        if u in row and v in row and not edge.get("NCI") and not edge.get("TS")
    ]
    normalized = unwrap_source_atoms(atoms, cast("CellData", mol.cell_data), bonds=bonds)
    if np.allclose([point for _, point in normalized], [point for _, point in atoms], atol=1e-8, rtol=0):
        return mol
    positions = source.pose.inverse().points(np.array([point for _, point in normalized], dtype=float))
    canonical = [(symbol, tuple(point)) for (symbol, _), point in zip(normalized, positions, strict=True)]
    by_node = dict(source.nodes)
    return _apply_normalized_atoms(mol, canonical, [by_node[node] for node, _ in real], source=source)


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

    result = copy.copy(mol)
    result.graph = filtered
    result.cell_data = copy.deepcopy(mol.cell_data) if mol.cell_data is not None else None
    result.ensemble = ensemble
    source = mol._source_frame or SourceFrame.from_graph(mol.graph)
    result._source_frame = source.remapped(node_map)
    return result


def _remap_original_atom_index(idx_1based: int, mapping: Mapping[int, int] | None, *, what: str) -> int:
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
    mapping: Mapping[int, int] | None,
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
    mapping: Mapping[int, int] | None,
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
    config: str | Mapping[str, Any] | RenderConfig,
    mol: Molecule,
    *,
    vector: str | Path | dict | list[VectorArrow] | list[dict] | None = None,
    vector_scale: float | None = None,
    vector_color: str | None = None,
    ts_bonds: list[tuple[int, int]] | None = None,
    nci_bonds: list[tuple[int, int]] | None = None,
    vdw: bool | str | list[int] | None = None,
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
    surface_modes: tuple[str, ...] = (),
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

    User arrow origins are fixed snapshots of the primary source, before
    display copies and further views. Literal points and directions use the
    admitted model axes; every subsequent pose moves all arrows together.
    """
    from xyzrender.annotations import load_vectors, remap_vector_hosts
    from xyzrender.config import apply_hydrogen_flags, build_config

    graph = mol.graph
    if any(data.get("NCI") for _, _, data in graph.edges(data=True)):
        graph = nx.subgraph_view(graph, filter_edge=lambda a, b: not mol.graph.edges[a, b].get("NCI", False))
    if orient is None and mol.oriented:
        orient = False
    if not isinstance(config, RenderConfig):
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
    if vector_scale is not None:
        cfg.vector_scale = vector_scale
    if vector_color is not None:
        cfg.vector_color = resolve_color(vector_color)
    if vector is not None:
        cfg.vectors.extend(load_vectors(vector, graph, default_color=cfg.vector_color))
    if cfg.vectors:
        cfg.vectors = remap_vector_hosts(cfg.vectors, {node: node for node in graph})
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
    mapping = original_index_map(graph, real_atoms=True)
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
    if isinstance(hy, list) and (normal_mode or not isinstance(config, RenderConfig)):
        cfg.show_h_indices = sorted(_resolve_source_indices(hy, graph, what="hy", mapping=mapping))
    if isinstance(vdw, bool):
        cfg.vdw_indices = [] if vdw else None
    elif vdw is not None:
        selected = _resolve_source_indices(vdw, graph, what="vdw", mapping=mapping)
        cfg.vdw_indices = sorted(selected) if selected else ([] if vdw == [] else None)
    if idx:
        cfg.show_indices = True
        cfg.idx_format = idx if isinstance(idx, str) else "sn"
    if cmap is not None:
        cfg.atom_cmap = _resolve_cmap(cmap, graph, mapping=mapping)
    if bond_cmap is not None:
        cfg.bond_cmap = _resolve_bond_cmap(bond_cmap, graph, mapping=mapping)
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
        cfg.atom_opacity = _resolve_atom_opacity(atom_opacity, graph, mapping=mapping)

    if mo and opacity is None:
        from xyzrender.mo import MO_DEFAULT_OPACITY

        cfg.surface_opacity = MO_DEFAULT_OPACITY
    if mol_color is not None:
        cfg.mol_color = resolve_color(mol_color)
    _apply_highlight(cfg, highlight=highlight, graph=graph, mapping=mapping)
    _apply_style_regions(cfg, graph, regions=regions, mapping=mapping)
    if mol.ensemble is not None:
        cfg.bond_orders = False
        cfg.style_regions = [
            replace(region, config=replace(region.config, bond_orders=False)) for region in cfg.style_regions
        ]
    elif mol.cell_data is not None:
        # One source-context display policy for static and every GIF mode.
        if bo:
            logger.warning("Bond orders are not supported for periodic structures (--bo ignored)")
        cfg.bond_orders = False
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
        cfg.glow_indices = sorted(_resolve_source_indices(glow, graph, what="glow", mapping=mapping))
    if radius_scale is not None:
        cfg.radius_scale = radius_scale
    if surface_style is not None:
        cfg.surface_style = surface_style
    if len(surface_modes) > 1:
        raise ValueError(f"Surface flags are mutually exclusive: {', '.join(surface_modes)}")
    has_vdw = cfg.vdw_indices is not None
    if cfg.skeletal_style and surface_modes:
        raise ValueError("skeletal_style is mutually exclusive with surface rendering (mo/dens/esp/nci)")
    if cfg.skeletal_style and has_vdw:
        raise ValueError("skeletal_style is mutually exclusive with vdw spheres")
    if has_vdw and surface_modes:
        raise ValueError("vdw spheres and surface rendering (mo/dens/esp/nci) are mutually exclusive")
    return cfg


def _resolve_atom_opacity(
    spec: dict[int, float] | list[tuple[str | list[int], float]],
    graph: "nx.Graph",
    *,
    mapping: Mapping[int, int] | None,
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
        return {_remap_original_atom_index(int(k), mapping, what="atom_opacity"): float(v) for k, v in spec.items()}

    out: dict[int, float] = {}
    for sel, val in spec:
        indices = _resolve_source_indices(sel, graph, what="atom_opacity", mapping=mapping)
        fval = float(val)
        for idx in indices:
            out[idx] = fval
    return out


def _resolve_source_indices(
    spec: str | list[int],
    graph: "nx.Graph",
    *,
    what: str,
    mapping: Mapping[int, int] | None,
) -> set[int]:
    """Resolve a public source selector to current 0-indexed atom identities."""
    if isinstance(spec, str):
        from xyzrender.selectors import resolve_atom_indices

        return set(resolve_atom_indices(spec, graph))
    from xyzrender.utils import parse_atom_indices

    if mapping is not None:
        return {_remap_original_atom_index(i, mapping, what=what) for i in spec}
    return set(parse_atom_indices(spec))


def _resolve_cmap(
    cmap: str | os.PathLike | dict[int, float],
    graph: nx.Graph | None,
    *,
    mapping: Mapping[int, int] | None,
) -> dict[int, float]:
    """Resolve *cmap* to a 0-indexed ``{atom_idx: value}`` dict.

    Accepts either a ``{1-indexed atom: value}`` dict or a path to a
    two-column text file (same format as ``--cmap`` in the CLI).
    """
    if isinstance(cmap, dict):
        from typing import cast

        d = cast("dict[int, float]", cmap)
        return {_remap_original_atom_index(k, mapping, what="cmap"): v for k, v in d.items()}
    # File path
    from xyzrender.annotations import load_cmap

    return load_cmap(str(cmap), graph)


def _resolve_bond_cmap(
    bond_cmap: str | os.PathLike | dict[tuple[int, int], float],
    graph: nx.Graph | None,
    *,
    mapping: Mapping[int, int] | None,
) -> dict[tuple[int, int], float]:
    """Resolve canonical 0-based pairs without changing topology before merging."""
    if isinstance(bond_cmap, dict):
        from typing import cast

        d = cast("dict[tuple[int, int], float]", bond_cmap)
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

    apply_view(rmol, cfg, pose, positions=all_pos)


def _apply_and_save_ref(rmol: Molecule, cfg: "RenderConfig", ref_path: Path) -> None:
    """Orient graph positions (PCA or already done by -I), then dump to XYZ.

    Here we PCA graph nodes for the saved file to match the rendered view.
    With -I, auto_orient is already False — this is just a dump.
    """
    if rmol.cell_data is not None and rmol.ensemble is None:
        msg = "--ref is not supported for periodic structures"
        raise ValueError(msg)

    prepare_view(rmol, cfg, REFERENCE_VIEW)
    rmol.to_xyz(ref_path, title="xyzrender orientation reference")


def _apply_overlay(
    mol: Molecule,
    rmol: Molecule,
    cfg: "RenderConfig",
    overlay: "str | os.PathLike | Molecule",
    *,
    view_pose: RigidTransform | None,
    overlay_color: str | None,
    overlay_opacity: float | None,
    align_atoms: "str | list[int] | None",
    has_surfaces: bool,
) -> Molecule:
    """Load, align, and merge an overlay molecule onto *rmol*.

    Consumes the resolved primary view, validates crystal/surface exclusivity,
    Kabsch-aligns the overlay, resolves any per-overlay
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
    capture_hydrogen_visibility(g2, cfg)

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
        if view_pose is not None:
            aligned2 = view_pose.points(aligned2)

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
    scene: PreparedScene,
    *,
    mo: bool,
    dens: bool,
    esp: "str | os.PathLike | None",
    nci: "str | os.PathLike | None",
    overrides: SurfaceOverrides,
) -> None:
    """Compute admitted surfaces after checking their physical volume inputs.

    Request compatibility belongs to source-style admission. This consumer
    checks cube availability, builds surface parameters and populates the
    config with contour data.
    """
    from xyzrender.config import build_surface_params

    rmol, cfg = scene.model, scene.config
    iso_was_explicit = overrides.iso is not None

    cube_data = rmol.cube_data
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
    from xyzrender.surfaces import (
        _compute_dens_surface,
        _compute_esp_surface,
        _compute_mo_surface,
        _compute_nci_surface,
    )

    if mo_params is not None:
        _compute_mo_surface(rmol, cube_data, cfg, mo_params)

    if dens_params is not None:
        _compute_dens_surface(rmol, cube_data, cfg, dens_params)

    if esp_params is not None and esp is not None and cube_data is not None:
        if cfg.cmap_range is not None and cfg.cmap_symm:
            msg = "--cmap-range and --cmap-symm are mutually exclusive"
            raise ValueError(msg)
        if cfg.surface_style != "solid":
            logger.info("ESP uses raster rendering; --surface-style %s is ignored", cfg.surface_style)
        esp_cube = parse_cube(str(esp))
        _compute_esp_surface(rmol, cube_data, esp_cube, cfg, esp_params)

    if nci_params is not None and nci is not None and cube_data is not None:
        nci_cube = parse_cube(str(nci))
        _compute_nci_surface(rmol, cube_data, nci_cube, cfg, nci_params, iso_was_explicit=iso_was_explicit)


def _apply_cell_config(
    mol: Molecule,
    cfg: RenderConfig,
    *,
    axis: str | None,
    axes: bool,
    supercell: tuple[int, int, int] = (1, 1, 1),
    ghosts: bool | None,
    unwrap: bool = False,
) -> nx.Graph:
    """Configure cell display and return the unexpanded graph for source analysis."""
    mol._source()
    cell_data = cast("CellData", mol.cell_data)
    cfg.cell_data = cell_data
    # PCA auto-orient makes no sense for full periodic crystals (unless user overrides)
    cfg.auto_orient = False

    if axes:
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

    # axis HKL: orient so [hkl] points along the viewing (+z) axis
    if axis is not None:
        from xyzrender.viewer import _hkl_view_pose

        pose = _hkl_view_pose(mol.graph, cell_data, axis)
        apply_view(mol, cfg, pose)

    unit_graph = mol.graph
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

        # Keep the scientific unit graph separate from generated display nodes.
        if mol.graph is unit_graph:
            mol.graph = copy.deepcopy(unit_graph)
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

    return unit_graph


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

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
import os
from dataclasses import replace
from io import TextIOBase
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import networkx as nx

    from xyzrender.cube import CubeData
    from xyzrender.mol_surface import CavityVolume3D
    from xyzrender.types import VectorArrow, VoidParams

from xyzrender.config import SurfaceOverrides, load_config
from xyzrender.readers import (
    _molecule_from_analysis,
    _molecule_from_source,
    _unwrap_source_input,
    load_vibration_source,
    vibration_reference,
)
from xyzrender.scene import (
    CellOptions,
    HullOptions,
    OverlayOptions,
    _apply_hull_pore_workflow,
    _apply_reference,
    _filter_molecule_atoms,
    _finish_scene,
    _output_converter,
    _prepare_ensemble,
    _prepare_model,
    _prepare_source_style,
    _resolve_ensemble_colors,
    _validate_and_compute_surfaces,
    _write_output,
    resolve_source_indices,
)
from xyzrender.types import (
    STYLE_SOURCE,
    AtomSelector,
    EnsembleFrames,
    GIFResult,
    Molecule,
    OverlayConfig,
    PreparedScene,
    ProteinSourcePolicy,
    RenderConfig,
    SceneState,
    SourceFrame,
    SourceInput,
    SVGResult,
)
from xyzrender.utils import RigidTransform, parse_atom_indices

__all__ = [
    "EnsembleFrames",
    "GIFResult",
    "Molecule",
    "SVGResult",
    "compute_void",
    "load",
    "measure",
    "orient",
    "render",
    "render_gif",
]

logger = logging.getLogger(__name__)


def _resolve_render_molecule(
    molecule: str | os.PathLike | Molecule,
    *,
    unwrap: bool,
    only: AtomSelector | list[AtomSelector] | None = None,
    exclude: AtomSelector | list[AtomSelector] | None = None,
    camera: bool = True,
) -> Molecule:
    """Own selected geometry; file inputs admit a camera only when requested.

    Already loaded models retain their admitted axes. Rendering resolves any
    new automatic-view request after source selection and style binding.
    """
    mol = (
        _prepare_model(molecule, unwrap=unwrap)
        if isinstance(molecule, Molecule)
        else load(molecule, unwrap=unwrap, camera=camera)
    )
    if (only is not None or exclude is not None) and mol.protein is None:
        mol = _filter_molecule_atoms(mol, only=only, exclude=exclude)
    else:
        mol = mol.copy()
    for data in mol.graph.nodes.values():
        data.pop(STYLE_SOURCE, None)
    return mol


def _load_overlay(
    primary: Molecule,
    path: str | os.PathLike,
    *,
    ts_detect: bool = False,
    protein: bool | None = None,
) -> Molecule:
    """Admit a raw overlay using only the primary's charge/spin defaults."""
    return load(
        path,
        charge=primary.graph.graph.get("total_charge", 0),
        multiplicity=primary.graph.graph.get("multiplicity"),
        ts_detect=ts_detect,
        protein=protein,
    )


def _load_overlay_mols(
    primary: Molecule,
    path: str | os.PathLike,
    *,
    ts_detect: bool = False,
    protein: bool | None = None,
) -> list[Molecule]:
    """Load one overlay path (expanding multi-record SDF / multi-frame XYZ poses on proteins)."""
    p = Path(path)
    if primary.protein is not None and not ts_detect and p.is_file():
        from xyzrender.readers import load_multi_pose_sources

        sources = load_multi_pose_sources(
            p,
            charge=primary.graph.graph.get("total_charge", 0),
            multiplicity=primary.graph.graph.get("multiplicity"),
        )
        if sources:
            mols = [
                _molecule_from_source(src, None, camera=False, unwrap=False, volume_compatible=True) for src in sources
            ]
            if len(mols) > 1:
                logger.info("Loaded %d overlay poses from %s", len(mols), p.name)
            return mols
    return [_load_overlay(primary, path, ts_detect=ts_detect, protein=protein)]


def _admit_reference_mol(mol: Molecule, ref: str | os.PathLike | None) -> Molecule | None:
    """Load an existing orientation reference file before pure scene assembly."""
    if ref is None or (mol.cell_data is not None and mol.ensemble is None):
        return None
    ref_path = Path(ref)
    return load(ref_path, quick=True) if ref_path.is_file() else None


def _admit_overlay_mols(
    mol: Molecule,
    overlay: str | os.PathLike | Molecule | Sequence[str | os.PathLike | Molecule] | None,
    *,
    has_surfaces: bool,
) -> list[Molecule] | None:
    """Admit one or more path/Molecule overlays before pure scene assembly."""
    if overlay is None:
        return None
    if mol.ensemble is not None:
        raise ValueError("ensemble cannot be combined with overlay=")
    if mol.cell_data is not None:
        raise ValueError("overlay= is mutually exclusive with crystal/cell display")
    if has_surfaces:
        raise ValueError("overlay= is mutually exclusive with surface rendering (mo/dens/esp/nci)")
    items: list[str | os.PathLike | Molecule] = (
        [overlay] if isinstance(overlay, (str, os.PathLike, Molecule)) else list(overlay)
    )
    if not items:
        return None
    out: list[Molecule] = []
    for item in items:
        if isinstance(item, Molecule):
            out.append(item)
        else:
            out.extend(_load_overlay_mols(mol, item))
    return out


# ---------------------------------------------------------------------------
# Public API functions
# ---------------------------------------------------------------------------


def _admit_and_finish_scene(
    mol: Molecule,
    cfg: RenderConfig,
    *,
    animated: bool,
    detect_nci: bool | str | list[str],
    ref: str | os.PathLike | None,
    labels: list[str] | Sequence[Sequence[str]] | None,
    label_file: str | None,
    stereo: bool | list[str],
    stereo_style: str,
    has_surface: bool,
    mo: bool,
    rot: str | Sequence[str] | None,
    hide_metals: bool,
    cell: CellOptions,
    overlay_mols: list[Molecule] | None,
    overlay_color: str | None,
    opacity: float | None,
    align_atoms: list[int] | str | None,
    explicit_align: bool,
    show_ligands: bool,
    hull: HullOptions,
) -> PreparedScene:
    """Admit reference input and run :func:`_finish_scene` for static and fixed-scene GIF renders."""
    ref_mol = _admit_reference_mol(mol, ref)
    return _finish_scene(
        mol,
        cfg,
        animated=animated,
        detect_nci=detect_nci,
        ref=ref,
        ref_mol=ref_mol,
        labels=labels,
        label_file=label_file,
        stereo=stereo,
        stereo_style=stereo_style,
        surface_active=has_surface,
        mo=mo,
        rot=rot,
        hide_metals=hide_metals,
        cell=cell,
        overlay=OverlayOptions(
            overlay=overlay_mols,
            color=overlay_color,
            opacity=opacity,
            align_atoms=align_atoms,
            explicit_align=explicit_align,
            show_ligands=show_ligands,
        ),
        hull=hull,
    )


def _warn_ignored_surface_params(
    *,
    has_cube_any: bool,
    cube_color: object,
    has_nci: bool,
    nci_mode: str | None,
    nci_cutoff: float | None,
    hull: object,
    hull_color: object,
    hull_opacity: float | None,
    hull_edge: bool | None,
    has_surf: bool,
    surf_color: str | None,
    surf_probe: float | None,
    surf_layer: str | None,
    surf_opacity: float | None,
    has_void: bool,
    void_color: str | None,
    void_probe: float | None,
    void_opacity: float | None,
) -> None:
    """Emit consistent warnings when surface-specific kwargs are passed without their parent surface."""
    if not has_cube_any and cube_color is not None:
        logger.warning("cube_color ignored (no cube surface active)")
    if not has_nci and nci_mode is not None:
        logger.warning("nci_mode ignored (no NCI surface)")
    if not has_nci and nci_cutoff is not None:
        logger.warning("nci_cutoff ignored (no NCI surface)")
    if hull is None and (hull_color is not None or hull_opacity is not None or hull_edge is not None):
        logger.warning("hull params ignored (hull not active)")
    if not has_surf and (
        surf_color is not None or surf_probe is not None or surf_layer is not None or surf_opacity is not None
    ):
        logger.warning("surf params ignored (surf not active)")
    if not has_void and (void_color is not None or void_probe is not None or void_opacity is not None):
        logger.warning("void params ignored (void not active)")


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
    has_filter: bool,
    gif_fps: int = 10,
    rot_frames: int = 120,
    diffuse_frames: int = 60,
) -> tuple[str | None, float | None, str | None, bool]:
    """Admit raw motion requests consistently for Python and CLI entry points."""
    from xyzrender.gif import ROTATION_AXES

    for _pname, _pval in (("gif_fps", gif_fps), ("rot_frames", rot_frames), ("diffuse_frames", diffuse_frames)):
        if isinstance(_pval, bool) or not isinstance(_pval, int) or _pval < 1:
            msg = f"render_gif: {_pname} must be an integer >= 1 (got {_pval!r})"
            raise ValueError(msg)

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
        if not (test.isdigit() and len(test) == 3):
            msg = f"render_gif: invalid {_name} {_ax!r} — use 'x', 'y', 'z', or 3-digit Miller index"
            raise ValueError(msg)

    if has_filter and (has_vibration or gif_trj):
        msg = (
            "only/exclude atom filters are only supported for render_gif() rotation/diffuse modes, not trajectory modes"
        )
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
    protein: bool | None = None,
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
        ``.mol2``, ``.pdb``, ``.ent``, ``.smi``, ``.cif``, ``.mmcif``, ``.cjson``,
        and any QM output supported by cclib.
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
        Run graphRC transition-state detection using the core graphRC dependency.
    ts_frame:
        Reference frame index for TS detection in multi-frame files.
    nci_detect:
        Detect non-covalent interactions with xyzgraph after loading.
        Detection uses the admitted chemistry; it does not replace retained
        file connectivity/formal charges or override periodic format defaults.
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
        ``render(mol, bo=False)``). NCI detection suppresses an explicit
        ``quick=True`` request, but format defaults still apply: CIF/SHELXL,
        VASP, periodic PDB/CJSON and successfully parsed QE/SIESTA/ABINIT inputs use
        quick construction. Retained file bonds bypass optimisation regardless
        of this flag; supplied formal charges are preserved unless rebuilding.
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
    protein:
        ``None`` (default) auto-detects macromolecular PDB/mmCIF files with
        ≥12 amino-acid residues as proteins; ``True`` forces protein parsing
        (requires a PDB/mmCIF file); ``False`` forces atomistic parsing.

    Returns
    -------
    Molecule
    """
    if ensemble and trajectory:
        raise ValueError("load: ensemble and trajectory are mutually exclusive")
    if (ensemble or trajectory) and smiles:
        collection = "ensemble" if ensemble else "trajectory"
        raise ValueError(f"load: {collection} requires a trajectory source, not a SMILES string")
    selected_nci_types: frozenset[str] | None = frozenset()
    if nci_detect:
        from xyzrender.nci_filter import resolve_nci_types

        selected_nci_types = resolve_nci_types(nci_detect)
    if quick and nci_detect:
        # Charge-based NCIs require full bond-order/charge perception.
        logger.info("Explicit quick request ignored for NCI; source-format chemistry defaults still apply")
        quick = False
    is_stream = isinstance(molecule, TextIOBase)
    if vibration_mode is not None:
        if smiles or is_stream or ensemble or trajectory:
            raise ValueError("load: vibration_mode requires one file source, separate from trajectory/ensemble")
        if isinstance(vibration_mode, bool) or not isinstance(vibration_mode, int) or vibration_mode < 0:
            raise ValueError("vibration_mode must be a non-negative integer")
        if ts_detect and vibration_mode != 0:
            raise ValueError("automatic TS analysis uses mode zero; load a normal mode separately from a TS preview")
        if unwrap:
            raise ValueError("vibration unwrap requires prepared equilibrium and displacement sources")
        path = Path(str(molecule))
        model = load_vibration_source(
            path,
            source_metadata=True,
            charge=charge,
            multiplicity=multiplicity,
            kekule=kekule,
            rebuild=rebuild,
            quick=quick,
            bohr=bohr,
            nci_types=selected_nci_types,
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
                sources = [replace(source, nci_types=selected_nci_types) for source in sources]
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
                nci_types=selected_nci_types,
                colors=colors if colors is not None else [None] * len(sources),
                opacities=[ensemble_opacity if i != reference_frame else None for i in range(len(sources))],
            )

    import xyzrender.parsers as fmt
    from xyzrender.protein_io import is_protein_file
    from xyzrender.readers import _looks_like_rdkit_mol, read_source

    source: SourceInput
    cube_data = None
    mol_path = Path(str(molecule))
    is_rdkit = _looks_like_rdkit_mol(molecule)
    if is_rdkit or smiles:
        if protein is True:
            raise ValueError("load(protein=True) requires a PDB or mmCIF file path, not a SMILES string or RDKit Mol")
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
    elif is_stream and protein is True:
        raise ValueError("load(protein=True) requires a PDB or mmCIF file path, not an in-memory stream")
    elif not is_stream and not mol_path.is_file():
        raise FileNotFoundError(f"[Errno 2] No such file or directory: '{mol_path}'")
    elif not is_stream and (protein is True or (protein is None and is_protein_file(mol_path))):
        if protein is True and mol_path.suffix.lower() not in {".pdb", ".ent", ".cif", ".mmcif"}:
            msg = f"load(protein=True) requires a PDB or mmCIF file (.pdb, .ent, .cif, .mmcif), got {mol_path.name!r}"
            raise ValueError(msg)
        import networkx as nx

        from xyzrender.protein_io import load_protein

        policy = ProteinSourcePolicy(
            charge=charge,
            multiplicity=multiplicity,
            kekule=kekule,
            rebuild=rebuild,
            quick=quick or not kekule,
        )
        pdata = load_protein(mol_path, rebuild=policy.rebuild, kekule=policy.kekule)
        if pdata.n_residues == 0 and not pdata.ligands and not pdata.ions:
            msg = f"No protein residues, ligands, or ions found in {mol_path}"
            raise ValueError(msg)
        logger.info(
            "Loaded protein %s: %d chains, %d residues, %d ligands, %d ions, %d waters",
            pdata.name,
            len(pdata.chains),
            pdata.n_residues,
            len(pdata.ligands),
            len(pdata.ions),
            len(pdata.waters),
        )
        mol_prot = Molecule(graph=nx.Graph(), protein=pdata)
        mol_prot.protein_policy = policy
        if nci_detect:
            from xyzrender.protein_scene import validate_protein_nci_types

            validate_protein_nci_types(selected_nci_types, selection=nci_detect)
            mol_prot.protein_nci_types = selected_nci_types
        else:
            mol_prot.protein_nci_types = frozenset()
        return mol_prot
    elif ts_detect and mol_path.suffix.lower() not in {".cube", ".cub"}:
        mol = _load_ts_reference(
            mol_path,
            charge=charge,
            multiplicity=multiplicity,
            ts_frame=ts_frame,
            kekule=kekule,
            nci_types=selected_nci_types,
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
        if ts_detect and cube_data is not None:
            logger.warning(
                "ts_detect has no effect on cube input (single geometry, no frequency data). "
                "Specify manual TS bonds when rendering."
            )
    if nci_detect:
        source = replace(source, nci_types=selected_nci_types)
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
    nci_types: frozenset[str] | None = frozenset(),
) -> Molecule:
    """Admit the declared analysis reference independently of collection slots.

    The analysis graph owns chemistry, physical reference geometry and any
    cell metadata. Collections detect their NCIs through their frame owner.
    Physical preparation follows at the caller, after trajectory attachment
    or through the existing ensemble preparation recipe.
    """
    from xyzrender.readers import load_ts_molecule

    graph, _frames = load_ts_molecule(path, charge=charge, multiplicity=multiplicity, ts_frame=ts_frame, kekule=kekule)
    mol = _molecule_from_analysis(graph, nci_types=nci_types, camera=camera)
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
    Detected contacts remain reference annotations, including after wrapping;
    an explicit ``detect_nci=`` render request reanalyses the returned geometry.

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

    if mol.protein is not None:
        # Build lightweight C-alpha trace graph so interactive vmol/ASE orientation works on proteins
        import networkx as nx

        from xyzrender.protein_io import transform_protein_points

        ca = transform_protein_points(mol.protein.all_ca_positions(), mol.protein_pose)
        if len(ca) == 0:
            raise ValueError("orient(): protein structure has no C-alpha atoms to orient interactively")
        graph = nx.Graph()
        for idx, pt in enumerate(ca):
            graph.add_node(idx, symbol="C", atomic_number=6, position=tuple(float(v) for v in pt))
        rot, c1, c2 = rotate_with_viewer(graph, backend=viewer)
        if rot is None:
            logger.warning("orient(): no orientation received from viewer; mol.oriented not set")
            return
        assert c1 is not None
        assert c2 is not None
        pose = RigidTransform(rot, c1, c2)
        mol._apply_pose(pose)
        mol.oriented = True
        if also:
            for other in also:
                other._apply_pose(pose)
                other.oriented = True
        return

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
        if not nodes and other.protein is None:
            continue
        other._apply_pose(RigidTransform(rot, c1, c2))
        other.oriented = True


def _measurement_graph(molecule: str | os.PathLike | Molecule) -> nx.Graph:
    """Resolve an atomistic graph for geometry measurements, including auto-detected protein models."""
    if isinstance(molecule, Molecule):
        if len(molecule.graph) > 0 or molecule.protein is None:
            return molecule.graph
        import networkx as nx

        pdata = molecule.protein
        atoms, bonds = pdata.all_atoms_and_bonds(molecule.protein_pose)
        if not atoms:
            return molecule.graph

        policy = molecule.protein_policy
        cache_key = (policy.charge, policy.multiplicity, policy.kekule, policy.rebuild, policy.quick)
        cached_edges = pdata._connectivity_cache.get(cache_key)
        if cached_edges is not None:
            graph = nx.Graph()
            for idx, (sym, pos) in enumerate(atoms):
                graph.add_node(idx, symbol=sym, position=pos)
            for u, v, order in cached_edges:
                graph.add_edge(u, v, bond_order=order)
        else:
            from xyzrender.parsers import MolData
            from xyzrender.readers import build_source

            graph = build_source(
                SourceInput(
                    MolData(atoms=atoms, bonds=bonds),
                    charge=policy.charge,
                    multiplicity=policy.multiplicity,
                    kekule=policy.kekule,
                    rebuild=policy.rebuild,
                    quick=policy.quick,
                )
            )
            pdata._connectivity_cache[cache_key] = tuple(
                (int(u), int(v), float(d.get("bond_order", 1.0))) for u, v, d in graph.edges(data=True)
            )
        for lig in pdata.ligands:
            for idx in lig.source_indices:
                if idx in graph:
                    graph.nodes[idx].update(protein_role="ligand", resname=lig.resname, chain=lig.chain)
        for ion in pdata.ions:
            if ion.source_idx in graph:
                graph.nodes[ion.source_idx].update(protein_role="ion", resname=ion.resname, chain=ion.chain)
        return graph
    return load(molecule, protein=False).graph


def measure(
    molecule: str | os.PathLike | Molecule,
    modes: str | list[str] | None = None,
) -> dict:
    """Return geometry measurements as a dict.

    Parameters
    ----------
    molecule:
        A :class:`Molecule` object or a file path (loaded atomistically).
    modes:
        Subset of ``["d", "a", "t"]`` for distances, angles, dihedrals.
        ``None`` (default) returns all three.

    Returns
    -------
    dict with keys ``"distances"``, ``"angles"``, ``"dihedrals"``.
    """
    from xyzrender.measure import _measure_graph

    return _measure_graph(_measurement_graph(molecule), modes)


def compute_void(
    molecule: str | os.PathLike | Molecule,
    *,
    atoms: str | list[int] | None = None,
    probe: float | None = None,
    probe_out: float | None = None,
    trim: float | None = None,
    min_volume: float = 4.0,
    grid_n: int = 48,
    smooth_sigma: float = 0.7,
) -> CavityVolume3D | None:
    """Compute enclosed 3D cavity volume and SDF without rendering.

    Parameters
    ----------
    molecule:
        A :class:`Molecule` or path to a structure file (loaded with ``quick=True``).
    atoms:
        Optional 1-indexed atom selector (e.g. ``"1-60"`` or ``[1, 2, ...]``) for the
        host framework. ``None`` uses all real atoms.
    probe:
        Inner rolling-ball probe radius in Å. ``None`` (default) auto-sizes to
        each cavity.
    probe_out:
        Optional outer window-sealing probe radius in Å (e.g.
        ``probe=1.4, probe_out=4.0``). ``None`` (default) auto-sizes from each
        cavity's exact minimax escape bottleneck.
    trim:
        Optional frontier trim distance at open windows in Å. ``None`` auto-scales.
    min_volume:
        Minimum reported (post-smoothing) cavity volume in Å³ (default ``4.0``).
        Cavities whose final smoothed volume falls below this threshold are discarded.
    grid_n:
        Base voxel resolution along the longest axis (default ``48``).
    smooth_sigma:
        Gaussian SDF smoothing sigma in voxels (default ``0.7``).

    Returns
    -------
    CavityVolume3D | None
        Cavity descriptor carrying ``approx_volume``, ``r_max``, ``n_cavities``,
        ``voxels_3d``, ``spacing``, and ``cube`` — or ``None`` if no enclosed cavity
        is found.
    """
    from xyzrender.mol_surface import compute_cavity_volume
    from xyzrender.surfaces import resolve_surface_nodes, surface_atom_arrays

    mol = molecule if isinstance(molecule, Molecule) else load(molecule, quick=True)
    if mol.protein is not None:
        from xyzrender.protein_scene import protein_void_arrays

        pos, rad = protein_void_arrays(mol, atoms=atoms)
    else:
        indices = resolve_surface_nodes(atoms, mol.graph, what="void") if atoms is not None else None
        _, pos, rad = surface_atom_arrays(mol.graph, indices)
    return compute_cavity_volume(
        pos,
        rad,
        probe_radius=probe,
        probe_out=probe_out,
        trim=trim,
        min_volume=min_volume,
        grid_n=grid_n,
        smooth_sigma=smooth_sigma,
    )


def render(
    molecule: str | os.PathLike | Molecule,
    *,
    config: str | Mapping[str, Any] | RenderConfig = "default",
    # --- Style (explicit values override every config form) ---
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
    transparent: bool | None = None,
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
    hide_bonds: bool | None = None,
    unbond: list[str] | None = None,
    bond: list[str] | None = None,
    haptic: bool | None = None,
    hy: bool | list[int] | None = None,
    no_hy: bool = False,
    bo: bool | None = None,
    orient: bool | None = None,
    rot: str | Sequence[str] | None = None,
    ref: str | os.PathLike | None = None,
    # --- Atom filtering ---
    only: AtomSelector | list[AtomSelector] | None = None,
    exclude: AtomSelector | list[AtomSelector] | None = None,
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
    idx: bool | str | None = None,
    cmap: str | os.PathLike | dict[int, float] | None = None,
    bond_cmap: str | os.PathLike | dict[tuple[int, int], float] | None = None,
    cmap_range: tuple[float, float] | None = None,
    cmap_palette: str | None = None,
    cmap_symm: bool | None = None,
    cbar: bool | None = None,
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
    cube: bool | str | os.PathLike | CubeData | None = None,
    cube_map: str | os.PathLike | CubeData | None = None,
    cube_color: str | Sequence[str] | None = None,
    mo: bool = False,
    dens: bool = False,
    esp: str | os.PathLike | CubeData | None = None,
    nci: str | os.PathLike | CubeData | tuple[str | os.PathLike | CubeData, str | os.PathLike | CubeData] | None = None,
    iso: float | None = None,
    nci_mode: str | None = None,
    nci_cutoff: float | None = None,
    surface_style: str | None = None,
    surface_bands: int | None = None,
    surface_gradient_strength: float | None = None,
    surface_outline_width: float | None = None,
    surface_outline_color: str | None = None,
    surf: bool | str | list[int] | None = None,
    surf_color: str | None = None,
    surf_probe: float | None = None,
    surf_layer: str | None = None,
    surf_opacity: float | None = None,
    void: bool | str | list[int] | VoidParams | None = None,
    void_color: str | None = None,
    void_probe: float | None = None,
    void_opacity: float | None = None,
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
    dof: bool | None = None,
    dof_strength: float | None = None,
    glow: str | list[int] | None = None,
    glow_strength: float | None = None,
    # --- Overlay ---
    overlay: str | os.PathLike | Molecule | Sequence[str | os.PathLike | Molecule] | None = None,
    overlay_color: str | None = None,
    overlay_config: "OverlayConfig | None" = None,
    # --- Alignment (overlay subset alignment) ---
    align_atoms: str | list[int] | None = None,
    auto_align: bool | None = None,
    # --- Protein rendering ---
    protein_style: str | None = None,
    protein_color: str | None = None,
    protein_opacity: float | None = None,
    protein_outline_width: float | None = None,
    protein_outline_color: str | None = None,
    focus: bool | str | None = None,
    pocket: bool | float = False,
    sidechains: str | None = None,
    ligand_color: str | None = None,
    pocket_waters: bool = False,
    show_ligands: bool = True,
    pocket_labels: bool | None = None,
    sidechain_blend: bool | None = None,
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
        Explicit style kwargs override matching fields for every config form;
        omitted kwargs preserve the base. Rendering does not mutate it.
        Fresh preset definitions receive source-dependent defaults below
        their explicit values; typed configs retain their chosen defaults.
    orient:
        ``True`` / ``False`` to force / suppress PCA auto-orientation.
        ``None`` (default) preserves the config's choice; fresh presets enable
        auto-orientation unless they specify otherwise. A known source/viewer
        pose suppresses automatic orientation.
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
        indices = specific atoms; ``False`` disables it. ``None`` preserves
        the base (off for the default preset).
    idx:
        Atom index labels.  ``True`` or ``"sn"`` (e.g. ``C1``); ``"s"``
        (element only); ``"n"`` (number only). ``False`` disables labels;
        ``None`` preserves the base.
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
        One or more structures to overlay (path, ``Molecule``, sequence thereof,
        or ``None``; multi-record ``.sdf`` / multi-frame ``.xyz`` pose files
        auto-expand on proteins).  Kabsch/MCS-aligned for molecules, C-alpha
        aligned for protein+protein, and kept in the receptor frame by default
        for docked ligands on proteins.  Mutually exclusive with crystal display
        and volumetric surfaces.
    protein_style:
        Protein backbone representation: ``"cartoon"`` (default), ``"cylinders"``,
        or ``"tube"``.
    protein_color:
        Protein ribbon color mode: ``"auto"`` (SS for monomers, chain for
        multimers), ``"ss"``, ``"chain"``, ``"rainbow"``, ``"plddt"``, a palette
        name, or one/more comma-separated CSS/hex colors.
    protein_opacity:
        Ribbon opacity 0-1 (``None`` = 1.0 full, auto 0.65 under ``focus``).
    protein_outline_width, protein_outline_color:
        Ribbon outline width in px (default 1.5; 0 disables) and color
        (default ``"darkslategray"``).
    focus:
        Orient and zoom on the active site (``True`` / ``"ligand"`` for all
        ligands, or a ligand resname such as ``"6IC"`` / ``"A:6IC"``; ``False``
        overrides a preset focus).
    pocket:
        Show interacting pocket side chains within cutoff Å (``True`` = 4.0 Å,
        or a float cutoff).
    sidechains:
        Explicit residue selector (e.g. ``"A:12,ASP128,10-15"``).
    sidechain_blend:
        Softly mute pocket side-chain heteroatoms 50% toward ribbon color
        (default ``True``; set ``False`` for full CPK heteroatoms).
    ligand_color:
        Tint ligand carbon atoms while keeping heteroatoms in CPK colors.
    pocket_waters, show_ligands, pocket_labels:
        Show active-site bridging waters, toggle atomistic ligands, and toggle
        haloed residue labels on pocket side chains.
    overlay_color:
        Shortcut for ``overlay_config.color``; wins when both are set.
    overlay_config:
        :class:`~xyzrender.types.OverlayConfig` carrying per-overlay style
        overrides (``color``, ``opacity``, ``atom_scale``, ``bond_width``,
        ``atom_stroke_*``, ``bond_outline_*``, ``unbond``, ``bond``, ``show``,
        ``config``).  All fields are absolute (same semantics as on
        :class:`RenderConfig`) and individually optional — unset fields inherit
        the primary config.

        A supplied object replaces the preset's whole ``overlay`` block.
        Use :func:`dataclasses.replace` to edit an existing block. The flat
        ``overlay_color`` / ``opacity`` kwargs override matching fields.
    auto_align:
        ``None`` preserves the base (alignment on by default). ``True`` runs
        Kabsch/MCS to align the overlay onto the primary. ``False`` keeps
        each structure's raw coordinates; the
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
    from xyzrender.protein_scene import prepare_protein_inputs
    from xyzrender.renderer import _paint_svg, drawing_scene
    from xyzrender.surfaces import cube_supplies_density

    output_path = Path(output) if output is not None else None
    converter = _output_converter(output_path) if output_path is not None else None
    mol = _resolve_render_molecule(molecule, unwrap=unwrap, only=only, exclude=exclude, camera=orient is None)
    cube_supplies_dens = cube_supplies_density(cube, cube_map, esp, nci)
    has_cube = ((cube is not None and cube is not False) or cube_map is not None) and not cube_supplies_dens
    active_surfaces = tuple(
        name
        for name, active in (
            ("cube", has_cube),
            ("mo", mo),
            ("dens", dens),
            ("esp", esp is not None),
            ("nci", nci is not None),
        )
        if active
    )
    has_surface = bool(active_surfaces)
    explicit_align = auto_align is True or align_atoms is not None
    overlay_mols = _admit_overlay_mols(mol, overlay, has_surfaces=has_surface)
    mol, eff_focus = prepare_protein_inputs(
        mol,
        config=config,
        focus=focus,
        protein_style=protein_style,
        pocket=pocket,
        sidechains=sidechains,
        ligand_color=ligand_color,
        pocket_waters=pocket_waters,
        show_ligands=show_ligands,
        detect_nci=detect_nci,
        overlay_mols=overlay_mols,
        explicit_align=explicit_align,
    )
    if mol.protein is not None and (only is not None or exclude is not None):
        mol = _filter_molecule_atoms(mol, only=only, exclude=exclude)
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
        ts_color=ts_color,
        ts_element=ts_element,
        ts_dash=ts_dash,
        ts_width=ts_width,
        nci_color=nci_color,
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
        nci_bonds=nci_bonds,
        vdw=vdw,
        idx=idx,
        atom_opacity=atom_opacity,
        cmap=cmap,
        bond_cmap=bond_cmap,
        cmap_range=cmap_range,
        cmap_palette=cmap_palette,
        cmap_symm=cmap_symm,
        cbar=cbar,
        mol_color=mol_color,
        highlight=highlight,
        regions=regions,
        bond_color_by_element=bond_color_by_element,
        bond_gradient=bond_gradient,
        dof=dof,
        dof_strength=dof_strength,
        glow=glow,
        glow_strength=glow_strength,
        radius_scale=radius_scale,
        surface_style=surface_style,
        surface_bands=surface_bands,
        surface_gradient_strength=surface_gradient_strength,
        surface_outline_width=surface_outline_width,
        surface_outline_color=surface_outline_color,
        surf_color=surf_color,
        surf_probe=surf_probe,
        surf_layer=surf_layer,
        surf_opacity=surf_opacity,
        void_color=void_color,
        void_probe=void_probe,
        void_opacity=void_opacity,
        protein_style=protein_style,
        protein_color=protein_color,
        protein_opacity=protein_opacity,
        protein_outline_width=protein_outline_width,
        protein_outline_color=protein_outline_color,
        protein_pocket_labels=pocket_labels,
        sidechain_blend=sidechain_blend,
        protein_focus=eff_focus,
        haptic=haptic,
        hy=hy,
        no_hy=no_hy,
        bo=bo,
        orient=orient,
        overlay_config=overlay_config,
        auto_align=auto_align,
        opacity=None if (overlay_mols is not None or mol.ensemble is not None) else opacity,
    )
    if focus is False:
        cfg.protein_focus = None
    scene = _admit_and_finish_scene(
        mol,
        cfg,
        animated=False,
        detect_nci=detect_nci,
        ref=ref,
        labels=labels,
        label_file=label_file,
        stereo=stereo,
        stereo_style=stereo_style,
        has_surface=has_surface,
        mo=mo,
        rot=rot,
        hide_metals=hide_metals,
        cell=CellOptions(
            no_cell=no_cell,
            axes=axes,
            axis=axis,
            supercell=supercell,
            ghosts=ghosts,
            unwrap=unwrap,
        ),
        overlay_mols=overlay_mols,
        overlay_color=overlay_color,
        opacity=opacity,
        align_atoms=align_atoms,
        explicit_align=explicit_align,
        show_ligands=show_ligands,
        hull=HullOptions(
            hull=hull,
            color=hull_color,
            opacity=hull_opacity,
            edge=hull_edge,
            edge_width_ratio=hull_edge_width_ratio,
            color_type=hull_color_type,
            pore=pore,
            pore_color=pore_color,
            pore_opacity=pore_opacity,
            ring_max_size=ring_max_size,
            ring_min_size=ring_min_size,
            face_planarity=face_planarity,
        ),
    )

    # --- Warn about ignored surface-specific params ---
    _warn_ignored_surface_params(
        has_cube_any=has_surface,
        cube_color=cube_color,
        has_nci=nci is not None,
        nci_mode=nci_mode,
        nci_cutoff=nci_cutoff,
        hull=hull,
        hull_color=hull_color,
        hull_opacity=hull_opacity,
        hull_edge=hull_edge,
        has_surf=surf is not None and surf is not False,
        surf_color=surf_color,
        surf_probe=surf_probe,
        surf_layer=surf_layer,
        surf_opacity=surf_opacity,
        has_void=void is not None and void is not False,
        void_color=void_color,
        void_probe=void_probe,
        void_opacity=void_opacity,
    )

    _validate_and_compute_surfaces(
        scene,
        cube=cube,
        cube_map=cube_map,
        mo=mo,
        dens=dens,
        esp=esp,
        nci=nci,
        surf=surf,
        void=void,
        overrides=SurfaceOverrides(
            iso=iso,
            cube_color=cube_color,
            nci_mode=nci_mode,
            nci_cutoff=nci_cutoff,
        ),
    )

    svg = _paint_svg(drawing_scene(scene.model.graph, scene.config, scene.legend, scene.state))

    # --- Write output ---
    if output_path is not None:
        _write_output(svg, output_path, scene.config, converter)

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
    transparent: bool | None = None,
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
    hide_bonds: bool | None = None,
    unbond: list[str] | None = None,
    bond: list[str] | None = None,
    haptic: bool | None = None,
    hy: bool | list[int] | None = None,
    no_hy: bool = False,
    bo: bool | None = None,
    orient: bool | None = None,
    rot: str | Sequence[str] | None = None,
    ref: str | os.PathLike | None = None,
    # --- Atom filtering ---
    only: AtomSelector | list[AtomSelector] | None = None,
    exclude: AtomSelector | list[AtomSelector] | None = None,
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
    dof: bool | None = None,
    dof_strength: float | None = None,
    glow: str | list[int] | None = None,
    glow_strength: float | None = None,
    # --- Structural overlay (gif_rot only) ---
    overlay: str | os.PathLike | Molecule | Sequence[str | os.PathLike | Molecule] | None = None,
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
    idx: bool | str | None = None,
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
    cmap_symm: bool | None = None,
    cbar: bool | None = None,
    # --- Fixed user vector arrows ---
    vector: str | Path | dict | list[VectorArrow] | list[dict] | None = None,
    vector_scale: float | None = None,
    vector_color: str | None = None,
    # --- Surfaces (gif_rot only) ---
    cube: bool | str | os.PathLike | CubeData | None = None,
    cube_map: str | os.PathLike | CubeData | None = None,
    cube_color: str | Sequence[str] | None = None,
    mo: bool = False,
    dens: bool = False,
    esp: str | os.PathLike | CubeData | None = None,
    nci: str | os.PathLike | CubeData | tuple[str | os.PathLike | CubeData, str | os.PathLike | CubeData] | None = None,
    nci_mode: str | None = None,
    nci_cutoff: float | None = None,
    iso: float | None = None,
    surface_style: str | None = None,
    surface_bands: int | None = None,
    surface_gradient_strength: float | None = None,
    surface_outline_width: float | None = None,
    surface_outline_color: str | None = None,
    surf: bool | str | list[int] | None = None,
    surf_color: str | None = None,
    surf_probe: float | None = None,
    surf_layer: str | None = None,
    surf_opacity: float | None = None,
    void: bool | str | list[int] | VoidParams | None = None,
    void_color: str | None = None,
    void_probe: float | None = None,
    void_opacity: float | None = None,
    # --- Reference hull / pore features ---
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
    # --- Crystal / cell (fixed-scene rotation/diffusion) ---
    no_cell: bool = False,
    axes: bool | None = None,
    axis: str | None = None,
    supercell: tuple[int, int, int] = (1, 1, 1),
    ghosts: bool | None = None,
    cell_color: str | None = None,
    cell_width: float | None = None,
    ghost_opacity: float | None = None,
    unwrap: bool = False,
    # --- Protein rendering ---
    protein_style: str | None = None,
    protein_color: str | None = None,
    protein_opacity: float | None = None,
    protein_outline_width: float | None = None,
    protein_outline_color: str | None = None,
    focus: bool | str | None = None,
    pocket: bool | float = False,
    sidechains: str | None = None,
    ligand_color: str | None = None,
    pocket_waters: bool = False,
    show_ligands: bool = True,
    pocket_labels: bool | None = None,
    sidechain_blend: bool | None = None,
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
        Rotation axis: ``"x"``, ``"y"``, ``"z"``, or diagonal (``"xy"``,
        …). Pass ``True`` to use the default ``"y"`` axis. Fixed rotation,
        bounce and diffuse motion also accept exactly 3-digit Miller indices
        (``"111"``) when the prepared scene has a unit cell. Vibration and
        trajectory motion support Cartesian axes only.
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
        the core graphRC dependency; manual XYZ input reuses its canonical file frames.
    gif_vib:
        Animate a vibrational transition from a frequency calculation.
    gif_diffuse:
        Scatter or assemble the finished reference scene. Reference views,
        ensemble realization and cell expansion use the same preparation as
        static/rotation rendering, before noise and fading. Overlays and
        surfaces are not supported in this mode.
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
    protein_style, protein_color, protein_opacity, protein_outline_width, protein_outline_color:
        Macromolecular protein ribbon appearance options (same as :func:`render`).
    focus, pocket, sidechains, sidechain_blend, ligand_color, pocket_waters, show_ligands, pocket_labels:
        Active-site focus, pocket side-chain, ligand, and label options (same as :func:`render`).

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
        has_filter=only is not None or exclude is not None,
        gif_fps=gif_fps,
        rot_frames=rot_frames,
        diffuse_frames=diffuse_frames,
    )

    from xyzrender.protein_scene import prepare_protein_inputs
    from xyzrender.surfaces import cube_supplies_density

    has_esp = esp is not None
    has_nci = nci is not None
    cube_supplies_dens = cube_supplies_density(cube, cube_map, esp, nci)
    has_cube = ((cube is not None and cube is not False) or cube_map is not None) and not cube_supplies_dens
    has_surf = surf is not None and surf is not False
    has_void = void is not None and void is not False

    _warn_ignored_surface_params(
        has_cube_any=bool(has_cube or mo or dens or has_esp or has_nci),
        cube_color=cube_color,
        has_nci=has_nci,
        nci_mode=nci_mode,
        nci_cutoff=nci_cutoff,
        hull=hull,
        hull_color=hull_color,
        hull_opacity=hull_opacity,
        hull_edge=hull_edge,
        has_surf=has_surf,
        surf_color=surf_color,
        surf_probe=surf_probe,
        surf_layer=surf_layer,
        surf_opacity=surf_opacity,
        has_void=has_void,
        void_color=void_color,
        void_probe=void_probe,
        void_opacity=void_opacity,
    )

    if (has_cube or mo or dens or has_esp or has_nci or has_surf or has_void) and (
        has_vibration or gif_trj or gif_diffuse
    ):
        active_surf = next(
            name
            for name, on in (
                ("cube", has_cube),
                ("mo", mo),
                ("dens", dens),
                ("esp", has_esp),
                ("nci", has_nci),
                ("surf", has_surf),
                ("void", has_void),
            )
            if on
        )
        active_gif = next(
            name
            for name, on in (
                ("gif_ts", gif_ts),
                ("gif_vib", gif_vib is not None),
                ("gif_trj", gif_trj),
                ("gif_diffuse", gif_diffuse),
            )
            if on
        )
        msg = f"render_gif: {active_surf} surface is only supported with gif_rot/gif_bounce, not {active_gif}"
        raise ValueError(msg)

    if overlay is not None and (has_vibration or gif_trj or gif_diffuse):
        msg = "render_gif: overlay= is only supported with gif_rot"
        raise ValueError(msg)

    if overlay is not None and (has_cube or mo or dens or has_esp or has_nci):
        msg = "render_gif: overlay= is mutually exclusive with surface rendering (mo/dens/esp/nci)"
        raise ValueError(msg)

    if rot_frames != 120 and (gif_trj or (not gif_rot and bounce_deg is None)):
        logger.warning("rot_frames has no effect without gif_rot (or when combined with gif_trj)")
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
        config = config if isinstance(config, RenderConfig) else load_config(config, merge_defaults=False)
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
                camera=orient is None,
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
                molecule,
                trajectory=True,
                var_atoms=var_atoms,
                reference_frame=trj_reference_frame,
                unwrap=unwrap,
                camera=orient is None,
            )
        trajectory_reference = mol._trajectory_reference_idx
        trajectory_sources = mol._trajectory_sources
        if annotation_graph is None and reference_graph is None:
            annotation_graph = mol.graph
    else:
        mol = _resolve_render_molecule(molecule, unwrap=unwrap, only=only, exclude=exclude, camera=orient is None)

    if gif_diffuse and mol.protein is not None:
        raise ValueError("render_gif: gif_diffuse is not supported for protein structures")
    gif_has_surface = bool(has_cube or mo or dens or has_esp or has_nci)
    gif_explicit_align = auto_align is True or align_atoms is not None
    overlay_mols = (
        None if (has_vibration or gif_trj) else _admit_overlay_mols(mol, overlay, has_surfaces=gif_has_surface)
    )
    mol, eff_focus = prepare_protein_inputs(
        mol,
        config=config,
        focus=focus,
        protein_style=protein_style,
        pocket=pocket,
        sidechains=sidechains,
        ligand_color=ligand_color,
        pocket_waters=pocket_waters,
        show_ligands=show_ligands,
        detect_nci=detect_nci,
        overlay_mols=overlay_mols,
        explicit_align=gif_explicit_align,
    )
    if not (has_vibration or gif_trj) and mol.protein is not None and (only is not None or exclude is not None):
        mol = _filter_molecule_atoms(mol, only=only, exclude=exclude)

    active_surfaces = tuple(
        name
        for name, active in (("cube", has_cube), ("mo", mo), ("dens", dens), ("esp", has_esp), ("nci", has_nci))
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
        ts_color=ts_color,
        ts_element=ts_element,
        ts_dash=ts_dash,
        ts_width=ts_width,
        nci_color=nci_color,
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
        nci_bonds=nci_bonds,
        vdw=vdw,
        idx=idx,
        atom_opacity=atom_opacity,
        cmap=cmap,
        bond_cmap=bond_cmap,
        cmap_range=cmap_range,
        cmap_palette=cmap_palette,
        cmap_symm=cmap_symm,
        cbar=cbar,
        mol_color=mol_color,
        highlight=highlight,
        regions=regions,
        bond_color_by_element=bond_color_by_element,
        bond_gradient=bond_gradient,
        dof=dof,
        dof_strength=dof_strength,
        glow=glow,
        glow_strength=glow_strength,
        radius_scale=radius_scale,
        surface_style=surface_style,
        surface_bands=surface_bands,
        surface_gradient_strength=surface_gradient_strength,
        surface_outline_width=surface_outline_width,
        surface_outline_color=surface_outline_color,
        surf_color=surf_color,
        surf_probe=surf_probe,
        surf_layer=surf_layer,
        surf_opacity=surf_opacity,
        void_color=void_color,
        void_probe=void_probe,
        void_opacity=void_opacity,
        protein_style=protein_style,
        protein_color=protein_color,
        protein_opacity=protein_opacity,
        protein_outline_width=protein_outline_width,
        protein_outline_color=protein_outline_color,
        protein_pocket_labels=pocket_labels,
        sidechain_blend=sidechain_blend,
        protein_focus=eff_focus,
        haptic=haptic,
        hy=hy,
        no_hy=no_hy,
        bo=bo,
        orient=orient,
        overlay_config=overlay_config,
        auto_align=auto_align,
        opacity=None if (overlay_mols is not None or mol.ensemble is not None) else opacity,
        normal_mode=gif_vib is not None,
    )
    if focus is False:
        cfg.protein_focus = None

    if cfg.skeletal_style:
        raise ValueError("render_gif: skeletal_style is not supported with GIF rendering")

    # Resolve output path
    if output is not None:
        gif_path = Path(output)
    elif mol_path is not None:
        gif_path = mol_path.with_suffix(".gif")
    else:
        import tempfile

        fd, tmp = tempfile.mkstemp(suffix=".gif")
        os.close(fd)
        gif_path = Path(tmp)

    if gif_path.suffix.lower() != ".gif":
        msg = f"render_gif: output must have .gif extension, got {gif_path.suffix!r}"
        raise ValueError(msg)

    # Generated modes prepare their actual frame topology later. Fixed-scene
    # rotation and diffusion share static feature preparation below.
    if has_vibration or gif_trj:
        rmol = mol if has_vibration else mol.copy()
        dyn_state = SceneState()

        # --- Convex hull / pore (detection + config) ---
        _apply_hull_pore_workflow(
            cfg,
            rmol.graph,
            state=dyn_state,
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
        if ref is not None:
            _apply_reference(rmol, cfg, Path(ref), ref_mol=_admit_reference_mol(rmol, ref), state=dyn_state)
            reference_graph = None  # The explicit file view now owns the pose.
        if rot is not None:
            from xyzrender.align import ROTATION_VIEW, apply_camera_rotation, prepare_view

            if cfg.auto_orient and not rmol.oriented:
                prepare_view(rmol, cfg, ROTATION_VIEW, state=dyn_state)
            apply_camera_rotation(rmol, cfg, rot, state=dyn_state)
            reference_graph = None

        if gif_trj:
            from xyzrender.annotations import bind_annotations

            bind_annotations(
                cfg, rmol.graph, labels=labels, label_file=label_file, stereo=stereo, stereo_style=stereo_style
            )

        # Motion consumes the prepared dynamic reference.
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
                state=dyn_state,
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

        assert trajectory_sources is not None
        assert trajectory_reference is not None
        frames = [source.to_frame() for source in trajectory_sources]
        render_trajectory_gif(
            frames=frames,
            config=cfg,
            output=str(gif_path),
            state=dyn_state,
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

    scene = _admit_and_finish_scene(
        mol,
        cfg,
        animated=True,
        detect_nci=detect_nci,
        ref=ref,
        labels=labels,
        label_file=label_file,
        stereo=stereo,
        stereo_style=stereo_style,
        has_surface=gif_has_surface,
        mo=mo,
        rot=rot,
        hide_metals=hide_metals,
        cell=CellOptions(
            no_cell=no_cell,
            axes=axes,
            axis=axis,
            supercell=supercell,
            ghosts=ghosts,
            unwrap=unwrap,
        ),
        overlay_mols=overlay_mols,
        overlay_color=overlay_color,
        opacity=opacity,
        align_atoms=align_atoms,
        explicit_align=gif_explicit_align,
        show_ligands=show_ligands,
        hull=HullOptions(
            hull=hull,
            color=hull_color,
            opacity=hull_opacity,
            edge=hull_edge,
            edge_width_ratio=hull_edge_width_ratio,
            color_type=hull_color_type,
            pore=pore,
            pore_color=pore_color,
            pore_opacity=pore_opacity,
            ring_max_size=ring_max_size,
            ring_min_size=ring_min_size,
            face_planarity=face_planarity,
        ),
    )

    if gif_diffuse:
        from xyzrender.selectors import original_index_map

        anchor_set = (
            set(
                resolve_source_indices(
                    anchor,
                    scene.model.graph,
                    what="anchor",
                    mapping=original_index_map(scene.model.graph, real_atoms=True),
                )
            )
            if anchor is not None
            else None
        )
        _render_diffuse_gif(
            scene,
            output=str(gif_path),
            fps=gif_fps,
            n_frames=diffuse_frames,
            noise=diffuse_noise,
            bonds=diffuse_bonds,
            reverse=diffuse_reverse,
            rotation_axis=gif_rot,
            rotation_degrees=float(diffuse_rot) if diffuse_rot is not None else 360.0,
            anchor=anchor_set,
        )
        logger.info("GIF written to %s", gif_path)
        return GIFResult(gif_path)

    rmol, cfg = scene.model, scene.config

    # Surfaces
    from xyzrender.surfaces import BoundSurface

    bound: list[BoundSurface] = []
    if has_cube or mo or dens or has_esp or has_nci:
        from xyzrender.surfaces import resolve_cube_surface

        bound_cube = resolve_cube_surface(
            rmol,
            cfg,
            SurfaceOverrides(
                iso=iso,
                cube_color=cube_color,
                nci_mode=nci_mode,
                nci_cutoff=nci_cutoff,
            ),
            cube=cube,
            cube_map=cube_map,
            mo=mo,
            dens=dens,
            esp=esp,
            nci=nci,
        )
        if bound_cube is not None:
            bound.append(bound_cube)
    if has_surf or has_void:
        from xyzrender.surfaces import bind_surface, build_mol_surface_params

        s_params, v_params = build_mol_surface_params(
            cfg, rmol.graph, state=scene.state, surf=surf, void=void, has_cube=bool(bound)
        )
        for m_params in (s_params, v_params):
            if m_params is not None:
                bound.append(bind_surface(rmol, None, m_params))
    surfaces = tuple(bound)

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

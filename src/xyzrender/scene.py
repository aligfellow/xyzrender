"""Internal scene preparation, filtering, and workflow assembly for xyzrender.

Public callers enter through :mod:`xyzrender.api` (:func:`~xyzrender.api.load`,
:func:`~xyzrender.api.render`, :func:`~xyzrender.api.render_gif`). This module
owns model filtering, source-style resolution, ensemble realization, crystal
expansion, overlay/hull/surface attachment, and SVG/image output writing.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import networkx as nx
import numpy as np

if TYPE_CHECKING:
    import os
    from collections.abc import Callable, Mapping, Sequence

    from xyzrender.cube import CubeData
    from xyzrender.protein_io import ProteinData
    from xyzrender.types import VectorArrow, VoidParams

from xyzrender.align import (
    OVERLAY_VIEW,
    REFERENCE_VIEW,
    ROTATION_VIEW,
    STATIC_VIEW,
    SURFACE_VIEW,
    apply_view,
    prepare_view,
)
from xyzrender.annotations import check_atom
from xyzrender.appearance import bind_appearance, capture_hydrogen_visibility
from xyzrender.cmap import validate_cmap_selection
from xyzrender.colors import resolve_color
from xyzrender.config import (
    SurfaceOverrides,
    load_config,
    validate_gradient,
)
from xyzrender.export import svg_to_pdf, svg_to_png, svg_to_tiff
from xyzrender.readers import _molecule_from_source, _unwrap_source_input
from xyzrender.selectors import _ORIGINAL_INDEX_ATTR, original_index_map
from xyzrender.types import (
    STYLE_SOURCE,
    AtomSelector,
    CellData,
    EnsembleFrames,
    Molecule,
    OverlayConfig,
    PreparedScene,
    RenderConfig,
    SceneState,
    SourceFrame,
    SourceInput,
)
from xyzrender.utils import RigidTransform

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CellOptions:
    """Periodic cell and supercell display options forwarded to scene preparation."""

    no_cell: bool = False
    axes: bool | None = None
    axis: str | None = None
    supercell: tuple[int, int, int] = (1, 1, 1)
    ghosts: bool | None = None
    unwrap: bool = False

    @classmethod
    def from_namespace(cls, ns: Mapping[str, Any]) -> CellOptions:
        """Extract cell options from a render/render_gif argument namespace."""
        return cls(**{f.name: ns[f.name] for f in fields(cls)})


@dataclass(frozen=True)
class OverlayOptions:
    """Overlay structure alignment and styling options forwarded to scene preparation."""

    overlay: Molecule | Sequence[Molecule] | None = None
    color: str | None = None
    opacity: float | None = None
    align_atoms: str | list[int] | None = None
    explicit_align: bool = False
    show_ligands: bool = True


@dataclass(frozen=True)
class HullOptions:
    """Convex hull, ring/face, and pore sphere options forwarded to scene preparation."""

    hull: bool | str | list[int] | list[list[int]] | None = None
    color: str | list[str] | None = None
    opacity: float | None = None
    edge: bool | None = None
    edge_width_ratio: float | None = None
    color_type: str = "type"
    pore: bool = False
    pore_color: str | None = None
    pore_opacity: float | None = None
    ring_max_size: int = 100
    ring_min_size: int = 3
    face_planarity: float = 0.25

    @classmethod
    def from_namespace(cls, ns: Mapping[str, Any]) -> HullOptions:
        """Extract hull/pore options from a render/render_gif argument namespace."""
        return cls(
            hull=ns["hull"],
            color=ns["hull_color"],
            opacity=ns["hull_opacity"],
            edge=ns["hull_edge"],
            edge_width_ratio=ns["hull_edge_width_ratio"],
            color_type=ns["hull_color_type"],
            pore=ns["pore"],
            pore_color=ns["pore_color"],
            pore_opacity=ns["pore_opacity"],
            ring_max_size=ns["ring_max_size"],
            ring_min_size=ns["ring_min_size"],
            face_planarity=ns["face_planarity"],
        )


@dataclass(frozen=True)
class ProteinOptions:
    """Active-site focus, pocket, ligand, and label options for macromolecular scenes."""

    focus: bool | str | None = None
    pocket: bool | float = False
    sidechains: str | None = None
    ligand_color: str | None = None
    pocket_waters: bool = False
    show_ligands: bool = True
    pocket_labels: bool | None = None

    @classmethod
    def from_namespace(cls, ns: Mapping[str, Any]) -> ProteinOptions:
        """Extract protein graph/focus options from a render/render_gif argument namespace."""
        return cls(**{f.name: ns[f.name] for f in fields(cls)})


@dataclass(frozen=True)
class SurfaceOptions:
    """Volumetric cube, molecular surface (``surf``), and cavity (``void``) requests."""

    cube: bool | str | os.PathLike | CubeData | None = None
    cube_map: str | os.PathLike | CubeData | None = None
    cube_color: str | Sequence[str] | None = None
    mo: bool = False
    dens: bool = False
    esp: str | os.PathLike | CubeData | None = None
    nci_surf: (
        str | os.PathLike | CubeData | tuple[str | os.PathLike | CubeData, str | os.PathLike | CubeData] | None
    ) = None
    iso: float | None = None
    nci_mode: str | None = None
    nci_cutoff: float | None = None
    surf: bool | str | list[int] | None = None
    void: bool | str | list[int] | VoidParams | None = None

    @classmethod
    def from_namespace(cls, ns: Mapping[str, Any]) -> SurfaceOptions:
        """Extract surface request options from a render/render_gif argument namespace."""
        return cls(**{f.name: ns[f.name] for f in fields(cls)})

    @property
    def has_surf(self) -> bool:
        """Return True when an external molecular surface (``surf``) is requested."""
        return self.surf is not None and self.surf is not False

    @property
    def has_void(self) -> bool:
        """Return True when an enclosed cavity surface (``void``) is requested."""
        return self.void is not None and self.void is not False

    @property
    def has_esp(self) -> bool:
        """Return True when an ESP potential cube is supplied."""
        return self.esp is not None

    @property
    def has_nci(self) -> bool:
        """Return True when an NCI reduced-density-gradient / δg surface cube is supplied."""
        return self.nci_surf is not None

    def has_cube_surface(self) -> bool:
        """Return True when a generic ``cube``/``cube_map`` surface (not ESP/NCI density) is active."""
        from xyzrender.surfaces import cube_supplies_density

        supplies_dens = cube_supplies_density(
            self.cube, self.cube_map, self.esp, self.nci_surf, mo=self.mo, dens=self.dens
        )
        return ((self.cube is not None and self.cube is not False) or self.cube_map is not None) and not supplies_dens

    def active_cube_modes(self) -> tuple[str, ...]:
        """Return active volumetric cube mode names in canonical display order."""
        return tuple(
            name
            for name, active in (
                ("cube", self.has_cube_surface()),
                ("mo", self.mo),
                ("dens", self.dens),
                ("esp", self.has_esp),
                ("nci_surf", self.has_nci),
            )
            if active
        )

    def overrides(self) -> SurfaceOverrides:
        """Return per-call volumetric overrides for :func:`resolve_cube_surface`."""
        return SurfaceOverrides(
            iso=self.iso,
            cube_color=self.cube_color,
            nci_mode=self.nci_mode,
            nci_cutoff=self.nci_cutoff,
        )


@dataclass(frozen=True)
class StyleOptions:
    """Shared style and source-domain overrides forwarded by :func:`render` and :func:`render_gif`."""

    # --- Preset / RenderConfig style overrides (forwarded to build_config) ---
    canvas_size: int | None = None
    atom_scale: float | None = None
    radius_scale: list[tuple[str | list[int], float]] | None = None
    bond_width: float | None = None
    atom_stroke_width: float | None = None
    bond_color: str | None = None
    bond_outline_color: str | None = None
    bond_outline_width: float | None = None
    ts_color: str | None = None
    ts_element: bool | None = None
    ts_dash: tuple[float, float] | str | None = None
    ts_width: float | None = None
    nci_color: str | None = None
    nci_element: bool | None = None
    nci_dash: tuple[float, float] | str | None = None
    nci_width: float | None = None
    background: str | None = None
    transparent: bool | None = None
    gradient: bool | Literal["smooth", "bands"] | None = None
    gradient_bands: int | None = None
    hue_shift_factor: float | None = None
    light_shift_factor: float | None = None
    saturation_shift_factor: float | None = None
    fog: bool | None = None
    fog_strength: float | None = None
    fog_color: str | None = None
    label_font_size: float | None = None
    vdw_opacity: float | None = None
    vdw_scale: float | None = None
    atom_gradient_strength: float | None = None
    bond_gradient_strength: float | None = None
    vdw_gradient_strength: float | None = None
    hide_bonds: bool | None = None
    unbond: str | tuple[int, int] | Sequence[str | tuple[int, int]] | None = None
    bond: str | tuple[int, int] | Sequence[str | tuple[int, int]] | None = None
    haptic: bool | None = None
    hy: bool | list[int] | None = None
    no_hy: bool = False
    bo: bool | None = None
    orient: bool | None = None
    cell_color: str | None = None
    cell_width: float | None = None
    ghost_opacity: float | None = None
    cmap_range: tuple[float, float] | None = None
    cmap_palette: str | None = None
    cmap_symm: bool | None = None
    cbar: bool | None = None
    mol_color: str | None = None
    bond_color_by_element: bool | None = None
    bond_gradient: bool | None = None
    dof: bool | None = None
    dof_strength: float | None = None
    glow_strength: float | None = None
    vector_scale: float | None = None
    vector_color: str | None = None
    surface_style: str | None = None
    surface_bands: int | None = None
    surface_gradient_strength: float | None = None
    surface_outline_width: float | None = None
    surface_outline_color: str | None = None
    surf_color: str | None = None
    surf_probe: float | None = None
    surf_layer: str | None = None
    surf_opacity: float | None = None
    void_color: str | None = None
    void_probe: float | None = None
    void_opacity: float | None = None
    protein_style: str | None = None
    protein_color: str | None = None
    protein_opacity: float | None = None
    protein_outline_width: float | None = None
    protein_outline_color: str | None = None
    sidechain_blend: bool | None = None
    auto_align: bool | None = None
    opacity: float | None = None
    # --- Source-domain bindings resolved against primary graph in _prepare_source_style ---
    vector: str | Path | dict | list[VectorArrow] | list[dict] | None = None
    ts_bonds: list[tuple[int, int]] | None = None
    nci_bonds: list[tuple[int, int]] | None = None
    vdw: bool | str | list[int] | None = None
    idx: bool | str | None = None
    atom_opacity: dict[int, float] | list[tuple[str | list[int], float]] | None = None
    cmap: str | os.PathLike | dict[int, float] | None = None
    bond_cmap: str | os.PathLike | dict[tuple[int, int], float] | None = None
    highlight: str | list[int] | list[list[int] | str] | list[tuple] | None = None
    regions: list[tuple[str | list[int], str | RenderConfig]] | None = None
    glow: str | list[int] | None = None
    overlay_config: OverlayConfig | None = None

    @classmethod
    def from_namespace(cls, ns: Mapping[str, Any]) -> StyleOptions:
        """Extract style options from a render/render_gif argument namespace."""
        return cls(**{f.name: ns[f.name] for f in fields(cls)})

    def build_config_kwargs(self) -> dict[str, Any]:
        """Return the subset of style overrides accepted directly by :func:`build_config`."""
        return {name: getattr(self, name) for name in _STYLE_BUILD_FIELDS}


_STYLE_SOURCE_FIELDS: frozenset[str] = frozenset(
    {
        "vector",
        "ts_bonds",
        "nci_bonds",
        "vdw",
        "idx",
        "atom_opacity",
        "cmap",
        "bond_cmap",
        "highlight",
        "regions",
        "glow",
        "overlay_config",
    }
)
_STYLE_BUILD_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(StyleOptions) if f.name not in _STYLE_SOURCE_FIELDS)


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

    from xyzrender.pore import lattice_shifts

    c_arr = np.array(centroids, dtype=float)
    shifts = lattice_shifts(lattice, ((0, m_sc), (0, n_sc), (0, l_sc)))
    tiled_arr = shifts[:, None, :] + c_arr[None, :, :]

    tiled_c = [tuple(pt) for pt in tiled_arr.reshape(-1, 3)]
    tiled_r = radii * shifts.shape[0] if radii is not None else None

    return tiled_c, tiled_r


def _tile_vertex_sets(
    vertex_sets: list[list[tuple[float, float, float]]],
    supercell: tuple[int, int, int],
    lattice: np.ndarray,
) -> list[list[tuple[float, float, float]]]:
    """Tile unwrapped 3D hull vertex sets across supercell replicas."""
    m_sc, n_sc, l_sc = supercell
    if not vertex_sets or (m_sc, n_sc, l_sc) == (1, 1, 1):
        return vertex_sets
    from xyzrender.pore import lattice_shifts

    shifts = lattice_shifts(lattice, ((0, m_sc), (0, n_sc), (0, l_sc)))
    return [
        [tuple((np.asarray(v, dtype=float) + shift).tolist()) for v in verts]
        for shift in shifts
        for verts in vertex_sets
    ]


def _apply_hull_pore_workflow(
    cfg: "RenderConfig",
    graph: "nx.Graph",
    *,
    state: "SceneState | None" = None,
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

    if state is None:
        state = SceneState()

    # 1. Flag Initialization (hull may also be list[list[int]] for subsets)
    is_face = isinstance(hull, str) and hull in {"face", "faces"}
    is_pore = isinstance(hull, str) and hull in {"pore", "pores"}
    is_supercell = supercell != (1, 1, 1)
    has_pores = pore or is_pore or bool(state.pore_node_ids)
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
            state,
            max_size=ring_max_size,
            min_size=ring_min_size,
            cell_data=cell_data,
            set_hull_vertices=is_pore,
        )
        if is_pore:
            unit_cell_hull_indices = pore_indices

    # 3. Graph Normalization & Tiling Selection
    # Distinguish "not computed" (None) from "computed and found 0" ([]) so
    # apply_hull_to_config does not fall back to re-detecting with default ring bounds.
    subsets: list[list[int]] | None = None
    if is_face or is_pore:
        if unit_cell_hull_indices:
            subsets = normalize_hull_subsets(unit_cell_hull_indices)
            if is_supercell:
                subsets = _tile_supercell_indices(subsets, supercell, graph.number_of_nodes())
        else:
            subsets = []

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
            state=state,
            face_planarity=face_planarity,
            precomputed_indices=subsets,
            hull_color_type=hull_color_type,
        )

    # 5. Apply Pore Configuration (Flattened)
    if state.pore_node_ids and is_supercell:
        state.pore_node_ids = _tile_supercell_indices(state.pore_node_ids, supercell, graph.number_of_nodes())

        if state.pore_centroids and cell_data is not None:
            state.pore_centroids, state.pore_radii = _tile_pore_centroids_radii(
                state.pore_centroids, state.pore_radii, supercell, np.array(cell_data.lattice)
            )

    if state.hull_vertex_sets and is_supercell and cell_data is not None:
        state.hull_vertex_sets = _tile_vertex_sets(state.hull_vertex_sets, supercell, np.array(cell_data.lattice))

    if state.pore_node_ids:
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
    animated: bool = False,
    detect_nci: bool | str | list[str] = False,
    ref: str | os.PathLike | None = None,
    ref_mol: Molecule | None = None,
    labels: Sequence[str | Sequence[str]] | None = None,
    label_file: str | None = None,
    stereo: bool | list[str] = False,
    stereo_style: str = "atom",
    surface_active: bool = False,
    mo: bool = False,
    rot: str | Sequence[str] | None = None,
    hide_metals: bool = False,
    cell: CellOptions | None = None,
    overlay: OverlayOptions | None = None,
    hull: HullOptions | None = None,
) -> PreparedScene:
    """Own one feature order for static projection and fixed-scene animation.

    The caller supplies owned working geometry and config. Bind
    source-dependent features before global bond/visibility edits, then resolve
    the view. Unit-cell analysis retains its unexpanded graph; hull colouring
    and display indices use realized geometry. The returned value is the only
    input passed to private painting, rotation or diffuse consumers.

    Animation changes depth-tie handling and the declared camera fit policy,
    not feature order. Surface projection/encoding belongs to its consumer.
    """
    cell = cell or CellOptions()
    overlay = overlay or OverlayOptions()
    hull = hull or HullOptions()
    if cell.supercell != (1, 1, 1) and mol.cell_data is None:
        raise ValueError("supercell requires an input with a unit cell (lattice).")
    rmol = mol
    state = SceneState()
    if rmol.protein is not None:
        from xyzrender.protein_scene import apply_protein_workflow

        rmol = apply_protein_workflow(rmol, cfg, state, has_overlay=overlay.overlay is not None)
    elif detect_nci:
        _redetect_nci(rmol, detect_nci)
    if ref is not None:
        _apply_reference(rmol, cfg, Path(ref), ref_mol=ref_mol, state=state)
    from xyzrender.annotations import bind_annotations

    bind_annotations(cfg, rmol.graph, labels=labels, label_file=label_file, stereo=stereo, stereo_style=stereo_style)
    if rmol.ensemble is not None:
        rmol = _realize_ensemble(
            rmol,
            z_nudge=not animated,
            overlay=overlay.overlay is not None,
            surfaces=surface_active,
            axis=cell.axis,
            supercell=cell.supercell,
            ghosts=cell.ghosts,
            axes=cell.axes,
            opacity=overlay.opacity,
        )
    unit_graph = rmol.graph
    if rmol.cell_data is not None:
        unit_graph = _apply_cell_config(
            rmol,
            cfg,
            state,
            axis=cell.axis,
            axes=(not cell.no_cell) if cell.axes is None else cell.axes,
            supercell=cell.supercell,
            ghosts=cell.ghosts,
            unwrap=cell.unwrap,
        )
    elif "lattice" in mol.graph.graph:
        logger.info("Lattice found in graph; use load(..., cell=True) to draw the unit cell box")
    capture_hydrogen_visibility(rmol.graph, cfg)
    if overlay.overlay is not None:
        view_pose = prepare_view(rmol, cfg, OVERLAY_VIEW, state=state)
        rmol = _apply_overlay(
            mol,
            rmol,
            cfg,
            state,
            overlay.overlay,
            view_pose=view_pose,
            overlay_color=overlay.color,
            overlay_opacity=overlay.opacity,
            align_atoms=overlay.align_atoms,
            has_surfaces=surface_active,
            show_ligands=overlay.show_ligands,
            explicit_align=overlay.explicit_align,
        )
    _apply_hull_pore_workflow(
        cfg,
        unit_graph,
        state=state,
        hull=hull.hull,
        hull_color=hull.color,
        hull_opacity=hull.opacity,
        hull_edge=hull.edge,
        hull_edge_width_ratio=hull.edge_width_ratio,
        hull_color_type=hull.color_type,
        pore=hull.pore,
        pore_color=hull.pore_color,
        pore_opacity=hull.pore_opacity,
        supercell=cell.supercell,
        face_planarity=hull.face_planarity,
        cell_data=rmol.cell_data,
        ring_max_size=hull.ring_max_size,
        ring_min_size=hull.ring_min_size,
        color_graph=rmol.graph,
    )
    if surface_active and cfg.show_convex_hull:
        raise ValueError("convex hull and surface rendering (mo/dens/esp/nci) are mutually exclusive")
    legend = bind_appearance(rmol.graph, cfg)
    if hide_metals:
        rmol = _hide_metals(rmol, cfg, state=state)
    if overlay.overlay is None:
        policy = ROTATION_VIEW if animated else SURFACE_VIEW if surface_active else STATIC_VIEW
        prepare_view(
            rmol,
            cfg,
            policy,
            state=state,
            tilt_degrees=-30.0 if (mo and rmol.cube_data is not None and rot is None) else None,
        )
    if rot is not None:
        from xyzrender.align import apply_camera_rotation

        pivot = None
        if state.protein_data is not None:
            from xyzrender.protein_scene import protein_rot_pivot

            pivot = protein_rot_pivot(rmol, cfg, state)
        apply_camera_rotation(rmol, cfg, rot, pivot=pivot, state=state)
    return PreparedScene(rmol, cfg, legend, state)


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
    except ValueError:
        valid = ", ".join(sorted(PALETTES))
        raise ValueError(
            f"Unknown ensemble_color {ensemble_color!r}: expected 'cpk', a colour, or a palette ({valid})"
        ) from None


def _detect_ensemble_ncis(
    reference_graph: nx.Graph,
    aligned_positions: list[np.ndarray] | np.ndarray,
    selected_types: frozenset[str] | None,
    *,
    conformer_graphs: list[nx.Graph] | None = None,
) -> list[nx.Graph]:
    """Decorate owned topology with canonical collection NCI intent."""
    from xyzgraph.nci import NCIAnalyzer, build_nci_graph

    from xyzrender.nci_filter import _filter_nci_types
    from xyzrender.readers import _clear_nci_decoration

    if conformer_graphs is not None:
        from xyzrender.readers import _detect_nci

        result = []
        for graph, positions in zip(conformer_graphs, aligned_positions, strict=True):
            real_nodes = [n for n, data in graph.nodes(data=True) if data.get("symbol") != "*"]
            for node, position in zip(real_nodes, positions, strict=True):
                graph.nodes[node]["position"] = tuple(float(value) for value in position)
            result.append(_detect_nci(graph, selected_types))
        return result

    topology_graph = reference_graph
    _clear_nci_decoration(topology_graph)

    analyzer = NCIAnalyzer(topology_graph)
    atom_nodes = list(topology_graph.nodes())
    conformer_graphs = []
    for frame_positions in aligned_positions:
        for node, position in zip(atom_nodes, frame_positions, strict=True):
            topology_graph.nodes[node]["position"] = tuple(float(value) for value in position)
        ncis = _filter_nci_types(analyzer.detect(np.asarray(frame_positions)), selected_types)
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
    opacity: float | None = None,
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
    conformer_opacities = (
        [opacity if i != ens.reference_idx else None for i in range(len(ens.positions))]
        if opacity is not None
        else ens.opacities
    )
    graph = merge_graphs(
        mol.graph,
        ens.positions,
        conformer_colors=ens.colors,
        conformer_opacities=conformer_opacities,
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
    rebuild = any(source.rebuild for source in sources)
    if not rebuild:
        reference_chemistry = sources[reference_frame].chemistry
        rebuild = any(source.chemistry != reference_chemistry for source in sources)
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
                    by_row = {row: node for node, row in model._source().nodes}
                    model, _ = _select_molecule_nodes(model, [by_row[row] for row in rows])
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
        by_row = {row: node for node, row in reference._source().nodes}
        reference, _ = _select_molecule_nodes(reference, [by_row[row] for row in visible_rows])
    return reference


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _iter_atom_filter_specs(spec: AtomSelector | list[AtomSelector]) -> list[AtomSelector]:
    """Normalize a single selector or selector list for only/exclude filters."""
    if isinstance(spec, str):
        return [spec]
    if isinstance(spec, list):
        if not spec:
            return []
        if all(isinstance(v, int) for v in spec):
            return [cast("list[int]", spec)]
        specs: list[AtomSelector] = []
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


def _resolve_filter_indices(spec: AtomSelector | list[AtomSelector] | None, graph: "nx.Graph") -> set[int]:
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


def _hide_metals(mol: Molecule, cfg: "RenderConfig", *, state: "SceneState | None" = None) -> Molecule:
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

    result, old_to_new = _select_molecule_nodes(
        mol, [node for node in mol.graph if node not in metal_ids], retain_conformer_companions=True
    )
    cfg.annotations = remap_annotations(cfg.annotations, old_to_new)
    cfg.vectors = remap_vector_hosts(cfg.vectors, old_to_new)
    if cfg.atom_cmap is not None:
        cfg.atom_cmap = {old_to_new[k]: v for k, v in cfg.atom_cmap.items() if k in old_to_new}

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
        if remapped is None and not (state is not None and state.hull_vertex_sets):
            cfg.show_convex_hull = False

    if state is not None and state.pore_node_ids is not None:
        remapped_pores: list[list[int]] = []
        for subset in state.pore_node_ids:
            news = [old_to_new[i] for i in subset if i in old_to_new]
            if news:
                remapped_pores.append(news)
        state.pore_node_ids = remapped_pores or None

    if state is not None and state.protein_data is not None and result.protein is not None:
        state.protein_data = result.protein

    return result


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
            by_row = {row: node for node, row in result._source().nodes}
            keep = [by_row[row] for row in rows]
            if any(d.get("symbol") == "*" for _, d in mol.graph.nodes(data=True)):
                keep.extend(n for n, d in result.graph.nodes(data=True) if d.get("symbol") == "*")
            result, _ = _select_molecule_nodes(result, keep)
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


def _protein_filter_out_of_range(spec: AtomSelector | list[AtomSelector] | None, n_source: int) -> set[int]:
    """Return 0-based numeric indices in *spec* that fall outside ``0 .. n_source - 1``."""
    if spec is None or n_source <= 0:
        return set()
    import re

    out: set[int] = set()
    for item in _iter_atom_filter_specs(spec):
        if isinstance(item, str):
            for part in item.split(","):
                tok = part.strip()
                if re.fullmatch(r"\d+(-\d+)?", tok):
                    if "-" in tok:
                        a, b = tok.split("-")
                        lo, hi = int(a) - 1, int(b)
                        if lo < 0:
                            out.add(lo)
                        if hi > n_source:
                            out.update(range(max(lo, n_source), min(hi, n_source + 6)))
                    else:
                        idx = int(tok) - 1
                        if idx < 0 or idx >= n_source:
                            out.add(idx)
        else:
            for val in item:
                idx = val - 1
                if idx < 0 or idx >= n_source:
                    out.add(idx)
    return out


def _filter_molecule_atoms(
    mol: Molecule,
    *,
    only: AtomSelector | list[AtomSelector] | None = None,
    exclude: AtomSelector | list[AtomSelector] | None = None,
) -> Molecule:
    """Return a molecule with selected atoms removed and nodes relabeled.

    User selectors are resolved on the original graph.  The filtered graph is
    then relabeled to contiguous 0-based node IDs because the renderer indexes
    arrays by node ID in a few hot paths.
    """
    graph = mol.graph
    n_protein_source = len(mol.protein.source_symbols) if mol.protein is not None else 0
    if n_protein_source > 0:
        unknown = _protein_filter_out_of_range(only, n_protein_source) | _protein_filter_out_of_range(
            exclude, n_protein_source
        )
        if unknown:
            examples = ", ".join(str(i + 1) for i in sorted(unknown)[:5])
            msg = f"only/exclude atom filter selected atom(s) outside the molecule: {examples}"
            raise ValueError(msg)
    only_indices = _resolve_filter_indices(only, graph) if only is not None else None
    exclude_indices = _resolve_filter_indices(exclude, graph) if exclude is not None else set()
    if n_protein_source > 0:
        if only_indices is not None:
            only_indices &= graph.nodes
        exclude_indices &= graph.nodes
    else:
        unknown = ((only_indices or set()) | exclude_indices) - graph.nodes
        if unknown:
            examples = ", ".join(str(i + 1) for i in sorted(unknown)[:5])
            msg = f"only/exclude atom filter selected atom(s) outside the molecule: {examples}"
            raise ValueError(msg)

    keep = (set(graph) if only_indices is None else only_indices) - exclude_indices
    result, _ = _select_molecule_nodes(mol, keep, retain_conformer_companions=only is None)
    return result


def _select_molecule_nodes(
    mol: Molecule,
    keep_nodes: Sequence[int] | set[int],
    *,
    retain_conformer_companions: bool = False,
) -> tuple[Molecule, dict[int, int]]:
    """Own current-node selection and return the map that actually relabels it.

    Public selectors have already been resolved. Internal source-row requests
    map through SourceFrame.nodes before this boundary. Exclusion-only filters
    retain each conformer's independent companions; explicit selections do not.
    """
    from xyzrender.merge import select_graph

    graph = mol.graph
    node_ids = list(graph)
    keep = set(keep_nodes)
    ordered_keep = [nid for nid in node_ids if nid in keep]
    real_position_order = [nid for nid in node_ids if graph.nodes[nid].get("symbol") != "*"]
    position_index = {nid: idx for idx, nid in enumerate(real_position_order)}
    kept_position_indices = [position_index[nid] for nid in ordered_keep if nid in position_index]
    if not kept_position_indices and mol.protein is None:
        raise ValueError("only/exclude atom filters removed every atom")
    filtered, node_map = select_graph(graph, ordered_keep)
    for old, new in node_map.items():
        old_data = graph.nodes[old]
        src = old_data.get(STYLE_SOURCE)
        if src is not None:
            if src in node_map:
                filtered.nodes[new][STYLE_SOURCE] = node_map[src]
            else:
                filtered.nodes[new].pop(STYLE_SOURCE, None)
        orig = old_data.get(_ORIGINAL_INDEX_ATTR)
        if orig is None and src is not None and src in graph:
            orig = graph.nodes[src].get(_ORIGINAL_INDEX_ATTR, src)
        filtered.nodes[new][_ORIGINAL_INDEX_ATTR] = old if orig is None else orig
    ensemble = None
    if mol.ensemble is not None:
        original_ensemble = mol.ensemble
        filtered_positions = original_ensemble.positions[:, kept_position_indices, :].copy()
        conformer_graphs = None
        if original_ensemble.conformer_graphs is not None:
            conformer_graphs = []
            for cg in original_ensemble.conformer_graphs:
                cg_keep = [nid for nid in ordered_keep if nid in cg and cg.nodes[nid].get("symbol") != "*"]
                if retain_conformer_companions:
                    cg_keep.extend(nid for nid, data in cg.nodes(data=True) if data.get("symbol") == "*")
                fg, frame_map = select_graph(cg, cg_keep)
                for nid in cg:
                    if nid in frame_map:
                        fg.nodes[frame_map[nid]].setdefault(_ORIGINAL_INDEX_ATTR, nid)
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
    if mol.protein is not None:
        from xyzrender.protein_scene import prune_protein_metadata

        result.protein = prune_protein_metadata(mol.protein, filtered, node_map)
    source = mol._source_frame or SourceFrame.from_graph(mol.graph)
    result._source_frame = source.remapped(node_map)
    return result, node_map


def _apply_highlight(
    cfg: "RenderConfig",
    *,
    graph: "nx.Graph",
    mapping: Mapping[int, int] | None,
    highlight: "str | list[int] | list[list[int] | str] | list[tuple] | None" = None,
    protein: "ProteinData | None" = None,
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

    from xyzrender.types import HighlightGroup

    palette = cfg.highlight_colors
    groups: list[HighlightGroup] = []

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

    seen: set[int] = set()
    seen_res: set[tuple[str, int, str]] = set()
    auto_idx = 0
    for atoms_spec, color_spec in raw_groups:
        res_keys: frozenset[tuple[str, int, str]] = frozenset()
        prot_hl = None
        if isinstance(atoms_spec, str) and protein is not None:
            from xyzrender.protein_scene import resolve_protein_highlight

            prot_hl = resolve_protein_highlight(atoms_spec, protein, graph)
        if prot_hl is not None:
            res_keys, indices = prot_hl
            res_overlap = seen_res & res_keys
            if res_overlap:
                examples_r = ", ".join(f"{ch}:{num}{ic}" for ch, num, ic in sorted(res_overlap)[:5])
                msg = f"residue(s) {examples_r} appear in multiple highlight groups"
                raise ValueError(msg)
            seen_res.update(res_keys)
        else:
            indices = resolve_source_indices(atoms_spec, graph, what="highlight", mapping=mapping)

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

        groups.append(HighlightGroup(indices=indices, color=color, residue_keys=res_keys))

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
    from xyzrender.config import build_region_config, build_render_config
    from xyzrender.selectors import resolve_atom_indices
    from xyzrender.types import StyleRegion

    seen: set[int] = set()

    # Preset regions first — so user regions can override with a warning
    preset_claimed: set[int] = set()
    for spec in cfg.region_specs or {}:
        preset_claimed.update(resolve_atom_indices(spec, graph))

    # --- User-defined regions ---
    for atoms_spec, config_spec in regions or []:
        indices = resolve_source_indices(atoms_spec, graph, what="regions", mapping=mapping)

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
        rcfg = build_region_config(region_def) if isinstance(region_def, str) else build_render_config(cfg, region_def)
        rcfg.style_regions = []
        rcfg.region_specs = None
        cfg.style_regions.append(StyleRegion(indices=free, config=rcfg))
        seen.update(free)

    for region in cfg.style_regions:
        validate_gradient(region.config)


def _prepare_source_style(
    config: str | Mapping[str, Any] | RenderConfig,
    mol: Molecule,
    style: StyleOptions | None = None,
    *,
    surface_modes: tuple[str, ...] = (),
    no_cell: bool = False,
    normal_mode: bool = False,
    protein_focus: str | None = None,
    protein_pocket_labels: bool | None = None,
    suppress_surface_opacity: bool = False,
    **style_overrides: Any,
) -> RenderConfig:
    """Own config and bind source-domain style before display decoration.

    All config forms use build_config for ownership and explicit style
    overrides. This stage binds source-dependent requests and mode policies;
    parsed contour grids and other read-only render assets remain shared.
    """
    from xyzrender.annotations import load_vectors, remap_vector_hosts
    from xyzrender.config import build_config

    opts = (
        StyleOptions(**style_overrides)
        if style is None
        else (replace(style, **style_overrides) if style_overrides else style)
    )
    graph = mol.graph
    if any(data.get("NCI") for _, _, data in graph.edges(data=True)):
        graph = nx.subgraph_view(graph, filter_edge=lambda a, b: not mol.graph.edges[a, b].get("NCI", False))
    orient = False if (opts.orient is None and (mol.oriented or mol.cell_data is not None)) else opts.orient
    if not isinstance(config, RenderConfig):
        # Context defaults sit below explicit preset values. Typed configs
        # already describe the caller's choices and receive no soft defaults.
        defaults: dict[str, Any] = {"auto_hide_h": False} if normal_mode or mol.ensemble is not None else {}
        raw: Mapping[str, Any] = load_config(config, merge_defaults=False) if isinstance(config, str) else config
        config = {**defaults, **raw}
    idx = "sn" if opts.idx is True else opts.idx
    build_kwargs = opts.build_config_kwargs()
    build_kwargs["orient"] = orient
    if suppress_surface_opacity:
        build_kwargs["opacity"] = None
    cfg = build_config(
        config,
        show_indices=bool(idx) if idx is not None else None,
        idx_format=idx if isinstance(idx, str) else None,
        protein_focus=protein_focus,
        protein_pocket_labels=protein_pocket_labels,
        **build_kwargs,
    )
    if opts.vector is not None:
        cfg.vectors.extend(load_vectors(opts.vector, graph, default_color=cfg.vector_color))
    if cfg.vectors:
        cfg.vectors = remap_vector_hosts(cfg.vectors, {node: node for node in graph})
    cfg.show_cell = cfg.show_cell and not no_cell
    if opts.overlay_config is not None:
        cfg.overlay = copy.copy(opts.overlay_config)
    if opts.transparent and opts.background is not None:
        logger.warning("transparent and background are mutually exclusive; transparent takes precedence")
    if isinstance(idx, str) and idx not in {"sn", "s", "n"}:
        raise ValueError(f"idx: unknown format {idx!r} (valid: 'sn', 's', 'n')")
    validate_cmap_selection(
        atom=opts.cmap is not None or cfg.atom_cmap is not None,
        bond=opts.bond_cmap is not None or cfg.bond_cmap is not None,
    )
    mapping = original_index_map(graph, real_atoms=True)
    if opts.ts_bonds is not None:
        cfg.ts_bonds = [
            (check_atom(a, graph, mapping, what="ts-bond"), check_atom(b, graph, mapping, what="ts-bond"))
            for a, b in opts.ts_bonds
        ]
    if opts.nci_bonds is not None:
        cfg.nci_bonds = [
            (check_atom(a, graph, mapping, what="nci-bond"), check_atom(b, graph, mapping, what="nci-bond"))
            for a, b in opts.nci_bonds
        ]
    if isinstance(opts.hy, list) and not opts.no_hy:
        cfg.show_h_indices = sorted(set(resolve_source_indices(opts.hy, graph, what="hy", mapping=mapping)))
    if isinstance(opts.vdw, bool):
        cfg.show_vdw = opts.vdw
        cfg.vdw_indices = None
    elif opts.vdw is not None:
        selected = sorted(set(resolve_source_indices(opts.vdw, graph, what="vdw", mapping=mapping)))
        cfg.show_vdw = bool(selected)
        cfg.vdw_indices = selected if selected else None
    if opts.cmap is not None:
        cfg.atom_cmap = _resolve_cmap(opts.cmap, graph, mapping=mapping)
    if opts.bond_cmap is not None:
        cfg.bond_cmap = _resolve_bond_cmap(opts.bond_cmap, graph, mapping=mapping)
    if opts.atom_opacity is not None:
        cfg.atom_opacity = _resolve_atom_opacity(opts.atom_opacity, graph, mapping=mapping)

    _apply_highlight(cfg, highlight=opts.highlight, graph=graph, mapping=mapping, protein=mol.protein)
    _apply_style_regions(cfg, graph, regions=opts.regions, mapping=mapping)
    if mol.ensemble is not None or mol.cell_data is not None:
        if mol.cell_data is not None and opts.bo:
            logger.warning("Bond orders are not supported for periodic structures (--bo ignored)")
        cfg.bond_orders = False
        cfg.style_regions = [
            replace(region, config=replace(region.config, bond_orders=False)) for region in cfg.style_regions
        ]
    if opts.glow is not None:
        cfg.glow_indices = sorted(set(resolve_source_indices(opts.glow, graph, what="glow", mapping=mapping)))
    if len(surface_modes) > 1:
        raise ValueError(f"Surface flags are mutually exclusive: {', '.join(surface_modes)}")
    has_vdw = bool(cfg.show_vdw) and (cfg.vdw_indices is None or bool(cfg.vdw_indices))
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
        return {check_atom(int(k), graph, mapping, what="atom_opacity"): float(v) for k, v in spec.items()}

    out: dict[int, float] = {}
    for sel, val in spec:
        indices = resolve_source_indices(sel, graph, what="atom_opacity", mapping=mapping)
        fval = float(val)
        for idx in set(indices):
            out[idx] = fval
    return out


def resolve_source_indices(
    spec: AtomSelector,
    graph: "nx.Graph",
    *,
    what: str,
    mapping: Mapping[int, int] | None,
) -> list[int]:
    """Resolve source identities, retaining numeric-list order and duplicates."""
    if isinstance(spec, str):
        from xyzrender.selectors import resolve_atom_indices

        indices = sorted(resolve_atom_indices(spec, graph))
        for nid in indices:
            if nid not in graph:
                check_atom(nid + 1, graph, mapping, what=what)
        return indices
    return [check_atom(i, graph, mapping, what=what) for i in spec]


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
        d = cast("dict[int, float]", cmap)
        return {check_atom(k, graph, mapping, what="cmap"): v for k, v in d.items()}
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
        d = cast("dict[tuple[int, int], float]", bond_cmap)
        result: dict[tuple[int, int], float] = {}
        for (a, b), v in d.items():
            i = check_atom(int(a), graph, mapping, what="bond cmap")
            j = check_atom(int(b), graph, mapping, what="bond cmap")
            if i == j:
                raise ValueError(f"bond cmap: atom indices must differ (got {i + 1} {j + 1})")
            key = (min(i, j), max(i, j))
            result[key] = float(v)
        return result
    from xyzrender.annotations import read_bond_cmap

    return read_bond_cmap(str(bond_cmap), graph)


def _apply_reference(
    rmol: Molecule,
    cfg: RenderConfig,
    ref_path: Path,
    *,
    ref_mol: Molecule | None = None,
    state: SceneState | None = None,
) -> None:
    """Align *rmol* to an admitted *ref_mol*, or save the current/automatic view once.

    The caller owns the model/config and admits any existing reference file via
    :func:`xyzrender.api.load` before calling this function.
    """
    if rmol.cell_data is not None and rmol.ensemble is None:
        msg = "--ref is not supported for periodic structures"
        raise ValueError(msg)

    if rmol.protein is not None:
        from xyzrender.protein_scene import align_protein_reference

        if align_protein_reference(rmol, cfg, state if state is not None else SceneState(), ref_path, ref_mol):
            return

    if not ref_path.is_file():
        prepare_view(rmol, cfg, REFERENCE_VIEW, state=state)
        rmol.to_xyz(ref_path, title="xyzrender orientation reference")
        return

    if ref_mol is None:
        msg = f"Existing reference file {ref_path} must be loaded before _apply_reference()"
        raise ValueError(msg)

    if rmol.oriented:
        logger.warning("ref overrides existing orientation (ref file %s exists)", ref_path)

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

    apply_view(rmol, cfg, pose, positions=all_pos, state=state)


_MULTI_OVERLAY_COLORS: tuple[str, ...] = (
    "mediumorchid",
    "coral",
    "goldenrod",
    "mediumseagreen",
    "royalblue",
    "hotpink",
)


def _resolve_overlay_color_specs(
    overlay_color: str | None,
    n_overlays: int,
    default_color: str | None,
) -> list[str | None]:
    """Map *overlay_color* across *n_overlays* (preserving chain-list syntax for a single overlay)."""
    if n_overlays <= 1:
        return [overlay_color]
    if overlay_color is None:
        if default_color is not None and "," in default_color:
            parts = [c.strip() for c in default_color.split(",") if c.strip()]
            if parts:
                return [parts[i % len(parts)] for i in range(n_overlays)]
        palette: list[str] = []
        seen: set[str] = set()
        if default_color is not None and default_color.strip():
            # Keep already-normalized protein modes/palettes (e.g. "plddt", "batlow") verbatim;
            # resolve CSS names to hex so deduplication against _MULTI_OVERLAY_COLORS stays exact.
            try:
                first_col = resolve_color(default_color)
            except ValueError:
                first_col = default_color.strip()
            seen.add(first_col)
            palette.append(first_col)
        for col in _MULTI_OVERLAY_COLORS:
            hx = resolve_color(col)
            if hx not in seen:
                seen.add(hx)
                palette.append(hx)
        return [palette[i % len(palette)] for i in range(n_overlays)]
    raw = overlay_color.strip()
    if "," in raw:
        parts = [c.strip() for c in raw.split(",") if c.strip()]
        if not parts:
            raise ValueError(f"Invalid overlay_color: {overlay_color!r}")
        return [parts[i % len(parts)] for i in range(n_overlays)]
    return [raw] * n_overlays


def _apply_overlay(
    mol: Molecule,
    rmol: Molecule,
    cfg: "RenderConfig",
    state: "SceneState",
    overlay: "Molecule | Sequence[Molecule]",
    *,
    view_pose: RigidTransform | None,
    overlay_color: str | None,
    overlay_opacity: float | None,
    align_atoms: "str | list[int] | None",
    has_surfaces: bool,
    show_ligands: bool = True,
    explicit_align: bool = False,
) -> Molecule:
    """Align and merge one or more admitted overlay molecules onto *rmol*.

    Consumes the resolved primary view, validates crystal/surface exclusivity,
    aligns each overlay (C-alpha backbone alignment for protein+protein,
    receptor-frame coordinates by default for protein+ligand unless
    *explicit_align* is set, Kabsch/MCS for molecule+molecule), resolves
    per-overlay colours/opacity, and returns a new :class:`Molecule` with the
    merged graph.
    """
    from xyzrender.overlay import align, merge_graphs

    if mol.cell_data is not None:
        msg = "overlay= is mutually exclusive with crystal/cell display"
        raise ValueError(msg)
    if has_surfaces:
        msg = "overlay= is mutually exclusive with surface rendering (mo/dens/esp/nci)"
        raise ValueError(msg)

    overlay_list = [overlay] if isinstance(overlay, Molecule) else list(overlay)
    if not overlay_list:
        return rmol

    g1_primary = rmol.graph
    merged = g1_primary
    base_ov = copy.copy(cfg.overlay)
    color_specs = _resolve_overlay_color_specs(overlay_color, len(overlay_list), base_ov.color)

    for ov_idx, (overlay_mol, raw_col) in enumerate(zip(overlay_list, color_specs, strict=True), start=1):
        if rmol.protein is None and overlay_mol.protein is not None:
            msg = (
                "Overlaying a protein onto a non-protein structure is not supported; "
                "pass the protein as the primary input or load the overlay with protein=False / --no-protein"
            )
            raise ValueError(msg)

        ov_slot = copy.copy(base_ov)
        if overlay_opacity is not None:
            ov_slot.opacity = overlay_opacity

        # --- Protein + Protein overlay (C-alpha alignment + shared 3D depth queue) ---
        if rmol.protein is not None and overlay_mol.protein is not None:
            from xyzrender.protein_scene import apply_protein_overlay

            merged = apply_protein_overlay(
                rmol,
                cfg,
                state,
                overlay_mol,
                ov_slot,
                ov_idx,
                raw_col,
                view_pose=view_pose,
                merged=merged,
                show_ligands=show_ligands,
                single_overlay=len(overlay_list) == 1,
            )
            continue

        # --- Small-molecule / docked ligand overlay ---
        g2 = copy.deepcopy(overlay_mol.graph)
        capture_hydrogen_visibility(g2, cfg)

        cand_col = raw_col if raw_col is not None else ov_slot.color
        if cand_col is not None:
            try:
                ov_slot.color = resolve_color(cand_col)
            except ValueError as err:
                msg = (
                    f"Invalid overlay color {cand_col!r} for small-molecule/ligand overlay "
                    "(expected a CSS color or hex)"
                )
                raise ValueError(msg) from err

        # Overlay-only bond rules applied pre-merge so index specs refer to mol2's
        # own 1-indexed atoms (not the renumbered merged-graph IDs).
        if ov_slot.unbond or ov_slot.bond:
            from xyzrender.bond_rules import apply_bond_rules

            _ov_cfg = copy.copy(cfg)
            _ov_cfg.unbond = list(ov_slot.unbond)
            _ov_cfg.bond = list(ov_slot.bond)
            _ov_cfg.haptic = False  # haptic is global; runs post-merge on the full graph
            apply_bond_rules(g2, _ov_cfg)

        # On protein inputs, docked ligands / different inhibitors already live in the
        # receptor coordinate frame — preserve their true pocket positions unless the
        # caller explicitly requested ligand-to-ligand alignment (--align / --align-atoms).
        do_align = explicit_align if rmol.protein is not None else cfg.auto_align
        if do_align:
            if rmol.protein is not None and len(g1_primary) == 0:
                msg = (
                    "Cannot auto-align a ligand overlay onto an apo protein without ligands; "
                    "omit --align / auto_align=True for pre-docked coordinates"
                )
                raise ValueError(msg)
            resolved_align_atoms: str | list[int] | None = align_atoms
            if isinstance(align_atoms, list):
                if any(idx < 1 for idx in align_atoms):
                    msg = f"align_atoms indices are 1-indexed (got {align_atoms!r})"
                    raise ValueError(msg)
                resolved_align_atoms = [idx - 1 for idx in align_atoms]
            align_target = g1_primary
            if rmol.protein is not None and resolved_align_atoms is None:
                lig_ids = list(rmol.protein.focus_ligand_nodes or rmol.protein.ligand_nodes)
                if len(lig_ids) >= 3:
                    align_target = g1_primary.subgraph(lig_ids).copy()
            aligned2 = align(align_target, g2, align_atoms=resolved_align_atoms)
        else:
            aligned2 = (
                np.array([g2.nodes[n]["position"] for n in g2.nodes()], dtype=float)
                if len(g2) > 0
                else np.zeros((0, 3), dtype=float)
            )
            if len(aligned2) > 0:
                if rmol.protein is not None and not overlay_mol.oriented:
                    if state.protein_pose is not None:
                        aligned2 = state.protein_pose.points(aligned2)
                elif view_pose is not None:
                    aligned2 = view_pose.points(aligned2)

        if ov_slot.show:
            from xyzrender.selectors import resolve_atom_indices

            nodes_before = list(g2.nodes())
            keep_0idx = resolve_atom_indices(",".join(ov_slot.show), g2)
            keep_mask = [node in keep_0idx for node in nodes_before]
            aligned2 = aligned2[keep_mask]
            drop = [nid for idx, nid in enumerate(nodes_before) if not keep_mask[idx]]
            g2.remove_nodes_from(drop)
            if ov_slot.ts_bonds:
                n2_before = len(nodes_before)
                old_to_new = {
                    old_idx: new_idx for new_idx, old_idx in enumerate(i for i, keep in enumerate(keep_mask) if keep)
                }
                remapped_ts: list[tuple[int, int]] = []
                for i, j in ov_slot.ts_bonds:
                    if not (0 <= i < n2_before and 0 <= j < n2_before):
                        msg = (
                            f"--overlay-ts-bond pair ({i + 1}, {j + 1}) out of range for overlay with {n2_before} atoms"
                        )
                        raise ValueError(msg)
                    if i in old_to_new and j in old_to_new:
                        remapped_ts.append((old_to_new[i], old_to_new[j]))
                ov_slot.ts_bonds = remapped_ts

        # On protein pockets, tint overlay carbons (keeping N/O/F/Cl/S/P CPK) + darkened bonds
        # so multiple docked poses or different inhibitors stay both distinct and chemically legible.
        has_c = rmol.protein is not None and any(d.get("symbol") == "C" for _, d in g2.nodes(data=True))
        merged = merge_graphs(
            merged,
            g2,
            aligned2,
            replace(cfg, overlay=ov_slot),
            molecule_index=ov_idx,
            carbon_only_color=has_c,
        )
        mol2_nodes = [nid for nid, d in merged.nodes(data=True) if d.get("molecule_index", 0) == ov_idx]
        if ov_slot.config is not None and mol2_nodes:
            from xyzrender.types import StyleRegion

            validate_gradient(ov_slot.config)
            cfg.style_regions = [*cfg.style_regions, StyleRegion(indices=mol2_nodes, config=ov_slot.config)]
        if state.protein_data is not None:
            from xyzrender.protein_scene import append_overlay_focus_nodes

            append_overlay_focus_nodes(cfg, state, merged, mol2_nodes)
        if len(overlay_list) == 1:
            cfg.overlay = ov_slot

    out = Molecule(
        graph=merged,
        cube_data=None,
        cell_data=None,
        oriented=True,
        protein=(state.protein_data or rmol.protein) if rmol.protein is not None else None,
    )
    if rmol.protein is not None:
        out.protein_pose = state.protein_pose
    return out


def _validate_and_compute_surfaces(
    scene: PreparedScene,
    *,
    mo: bool,
    dens: bool,
    esp: "str | os.PathLike | CubeData | None",
    nci_surf: "str | os.PathLike | CubeData | tuple[str | os.PathLike | CubeData, str | os.PathLike | CubeData] | None",
    overrides: SurfaceOverrides,
    cube: "bool | str | os.PathLike | CubeData | None" = None,
    cube_map: "str | os.PathLike | CubeData | None" = None,
    surf: "bool | str | list[int] | None" = None,
    void: "bool | str | list[int] | VoidParams | None" = None,
) -> None:
    """Compute admitted surfaces after checking their physical volume inputs.

    Request compatibility belongs to source-style admission. This consumer
    resolves generic ``cube``/``cube_map`` and chemistry wrappers through
    :func:`~xyzrender.surfaces.resolve_cube_surface` and populates the config
    with contour data.
    """
    from xyzrender.cube_surfaces import project_cube_surface
    from xyzrender.surfaces import resolve_cube_surface

    rmol, cfg, state = scene.model, scene.config, scene.state
    bound_cube = resolve_cube_surface(
        rmol,
        cfg,
        overrides,
        cube=cube,
        cube_map=cube_map,
        mo=mo,
        dens=dens,
        esp=esp,
        nci_surf=nci_surf,
    )
    if bound_cube is not None:
        project_cube_surface(rmol.graph, cfg, bound_cube, state=state)

    has_surf = surf is not None and surf is not False
    has_void = void is not None and void is not False
    if has_surf or has_void:
        from xyzrender.surfaces import build_mol_surface_params, compute_surf_surface, compute_void_surface

        s_params, v_params = build_mol_surface_params(
            cfg, rmol.graph, state=state, surf=surf, void=void, has_cube=bound_cube is not None
        )
        if s_params is not None:
            compute_surf_surface(rmol.graph, cfg, s_params, state=state, legend=scene.legend)
        if v_params is not None:
            compute_void_surface(rmol.graph, cfg, v_params, state=state)


def _apply_cell_config(
    mol: Molecule,
    cfg: RenderConfig,
    state: SceneState,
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
    state.cell_data = cell_data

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
                    width=cfg.cell_line_width * cfg.axis_width_scale,
                )
            )

    # axis HKL: orient so [hkl] points along the viewing (+z) axis
    if axis is not None:
        from xyzrender.align import hkl_view_pose

        pose = hkl_view_pose(mol.graph, cell_data, axis)
        apply_view(mol, cfg, pose, state=state)

    unit_graph = mol.graph
    # Supercell replication (must occur before adding ghost atoms)
    _supercell_lattice = None
    _n_base = None
    if supercell != (1, 1, 1):
        lat = np.array(cell_data.lattice, dtype=float)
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

        # Keep the scientific unit graph separate from generated display nodes.
        if mol.graph is unit_graph:
            mol.graph = copy.deepcopy(unit_graph)
        ghost_cd = (
            CellData(lattice=_supercell_lattice, cell_origin=cell_data.cell_origin)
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


def _output_converter(output: Path) -> Callable[..., None] | None:
    """Resolve a supported file format once; SVG needs no conversion."""
    converters = {".svg": None, ".png": svg_to_png, ".pdf": svg_to_pdf, ".tif": svg_to_tiff, ".tiff": svg_to_tiff}
    ext = output.suffix.lower()
    try:
        return converters[ext]
    except KeyError:
        msg = f"Unsupported output format: {ext!r} (use {', '.join(converters)})"
        raise ValueError(msg) from None


def _write_output(svg: str, output: Path, cfg: RenderConfig, converter: Callable[..., None] | None) -> None:
    """Write with an already resolved converter, preserving raster settings."""
    if converter is None:
        output.write_text(svg)
    elif converter is svg_to_pdf:
        if cfg.dof:
            logger.warning("PDF output uses cairosvg which does not support SVG filters — --dof blur will not appear")
        converter(svg, str(output))
    else:
        converter(svg, str(output), size=cfg.canvas_size, dpi=cfg.dpi)

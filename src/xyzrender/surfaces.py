"""Library-callable surface builders.

Each ``compute_*_surface()`` function handles the full surface pipeline:

1. Apply PCA auto-orientation (if ``cfg.auto_orient`` is set) and resolve
   the volume pose through the molecule-owned source binding.
2. Build the 2-D surface contours / raster.
3. Store the result on *cfg* (mutates in-place).

These are the entry points for programmatic use (notebooks, scripts).
The high-level API prepares the view before calling the internal contour
consumers; these public entry points retain standalone view preparation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from xyzrender.types import ESPParams, MOParams, SurfParams, VoidParams

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import networkx as nx

    from xyzrender.cube import CubeData
    from xyzrender.types import DensParams, Molecule, NCIParams, RenderConfig
    from xyzrender.utils import RigidTransform


@dataclass(frozen=True)
class BoundSurface:
    """Admitted scalar field or geometry surface with resolved parameters and pose."""

    cube: CubeData | None
    params: MOParams | DensParams | ESPParams | SurfParams | VoidParams
    pose: RigidTransform
    aux_cube: CubeData | None = None  # secondary cube (e.g. ESP potential cube)


def resolve_surface_nodes(
    spec: bool | str | list[int] | None,
    graph: nx.Graph,
    *,
    what: str = "surf",
) -> tuple[int, ...] | None:
    """Resolve ``surf`` / ``void`` atom selector into 0-indexed node IDs (or ``None`` for all real atoms)."""
    if spec is None or spec is False or spec is True or spec == "":
        return None
    if not spec:
        return ()
    if isinstance(spec, str):
        from xyzrender.selectors import resolve_atom_indices

        return tuple(sorted(resolve_atom_indices(spec, graph)))
    from xyzrender.selectors import _ORIGINAL_INDEX_ATTR

    # Set-valued _xyzrender_original_index map matches resolve_atom_indices across supercell replicas
    orig_to_nodes: dict[int, list[int]] | None = None
    if any(_ORIGINAL_INDEX_ATTR in data for _, data in graph.nodes(data=True)):
        orig_to_nodes = {}
        for n, data in graph.nodes(data=True):
            if data.get("symbol") == "*":
                continue
            orig = int(data.get(_ORIGINAL_INDEX_ATTR, n))
            orig_to_nodes.setdefault(orig, []).append(n)
    resolved: list[int] = []
    for idx in spec:
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 1:
            msg = f"{what}: atom index must be an integer >= 1, got {idx!r}"
            raise ValueError(msg)
        raw = idx - 1
        if orig_to_nodes is not None:
            nodes = orig_to_nodes.get(raw)
            if not nodes:
                msg = f"{what}: atom {idx} is out of range or was excluded from the render"
                raise ValueError(msg)
            resolved.extend(nodes)
        else:
            if raw not in graph or graph.nodes[raw].get("symbol") == "*":
                msg = f"{what}: atom {idx} is out of range or was excluded from the render"
                raise ValueError(msg)
            resolved.append(raw)
    return tuple(sorted(set(resolved)))


def build_mol_surface_params(
    cfg: RenderConfig,
    graph: nx.Graph,
    *,
    surf: bool | str | list[int] | None = None,
    void: bool | str | list[int] | None = None,
) -> tuple[SurfParams | None, VoidParams | None]:
    """Construct validated :class:`SurfParams` and :class:`VoidParams` from config + selectors."""
    s_params: SurfParams | None = None
    v_params: VoidParams | None = None
    if surf is not None and surf is not False:
        s_params = SurfParams(
            indices=resolve_surface_nodes(surf, graph, what="surf"),
            color=cfg.surf_color,
            probe=cfg.surf_probe,
            layer=cfg.surf_layer,
        )
    if void is not None and void is not False:
        v_params = VoidParams(
            indices=resolve_surface_nodes(void, graph, what="void"),
            color=cfg.void_color,
            probe=cfg.void_probe,
        )
    return s_params, v_params


def _surface_atom_arrays(
    graph: nx.Graph,
    indices: tuple[int, ...] | None,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Return ``(node_ids, positions, vdw_radii)`` for selected real atoms."""
    from xyzgraph import DATA

    if indices is None:
        nodes = [n for n, d in graph.nodes(data=True) if d.get("symbol") != "*"]
    else:
        idx_set = set(indices)
        nodes = [n for n, d in graph.nodes(data=True) if n in idx_set and d.get("symbol") != "*"]
    if not nodes:
        return [], np.zeros((0, 3), dtype=float), np.zeros(0, dtype=float)
    pos = np.array([graph.nodes[n]["position"] for n in nodes], dtype=float)
    rad = np.array([DATA.vdw.get(graph.nodes[n].get("symbol", "C"), 1.7) for n in nodes], dtype=float)
    return nodes, pos, rad


def _resolve_surf_scalars(
    graph: nx.Graph,
    nodes: list[int],
    cfg: RenderConfig,
) -> tuple[np.ndarray | None, tuple[float, float] | None]:
    """Resolve per-atom scalar values (preserving ``_STYLE_SOURCE`` for replicas)."""
    from xyzrender.cmap import cmap_value_range
    from xyzrender.types import _STYLE_SOURCE

    if not cfg.atom_cmap or not nodes:
        return None, cfg.cmap_range
    vals = [cfg.atom_cmap.get(graph.nodes[n].get(_STYLE_SOURCE, n)) for n in nodes]
    if not any(v is not None for v in vals):
        return None, cfg.cmap_range
    present = [float(v) for v in vals if v is not None]
    fill = float(np.median(present))
    scalars = np.array([fill if v is None else float(v) for v in vals], dtype=float)
    scalar_range = cmap_value_range(
        cfg.atom_cmap.values(),
        cmap_range=cfg.cmap_range,
        cmap_symm=cfg.cmap_symm,
    )
    return scalars, scalar_range


def _compute_surf_surface(
    graph: nx.Graph,
    cfg: RenderConfig,
    params: SurfParams,
    *,
    cache: dict | None = None,
    fixed_bounds: tuple[float, float, float, float] | None = None,
) -> None:
    """Build a smooth external molecular surface (``--surf``) and append to ``cfg.mol_surfaces``."""
    from xyzrender.colors import DEFAULT_CMAP_PALETTE
    from xyzrender.mol_surface import build_molecular_surface

    nodes, pos, rad = _surface_atom_arrays(graph, params.indices)
    if len(nodes) == 0:
        return
    if cache is not None and "surf_scalars" in cache:
        scalars, scalar_range = cache["surf_scalars"]
    else:
        scalars, scalar_range = _resolve_surf_scalars(graph, nodes, cfg)
    ms = build_molecular_surface(
        pos,
        rad,
        color=params.color,
        probe_radius=params.probe,
        surface_style=cfg.surface_style,
        surface_bands=cfg.surface_bands,
        surface_gradient_strength=cfg.surface_gradient_strength,
        opacity=min(1.0, 0.65 * cfg.surface_opacity),
        grid_res=150 if fixed_bounds is None else 120,
        fixed_bounds=fixed_bounds,
        atom_scalars=scalars,
        palette=cfg.cmap_palette or DEFAULT_CMAP_PALETTE,
        scalar_range=scalar_range,
        layer=params.layer,
    )
    cfg.mol_surfaces.append(ms)


def _compute_void_surface(
    graph: nx.Graph,
    cfg: RenderConfig,
    params: VoidParams,
    *,
    cache: dict | None = None,
    pose: RigidTransform | None = None,
    fixed_bounds: tuple[float, float, float, float] | None = None,
    prime_only: bool = False,
) -> None:
    """Build or project a 3D rolling-ball enclosed void surface (``--void``) onto ``cfg.mol_surfaces``."""
    from xyzrender.mol_surface import compute_cavity_volume, project_cavity_surface

    if cache is not None and "cavity_vol" in cache:
        vol = cache["cavity_vol"]
    else:
        _, pos, rad = _surface_atom_arrays(graph, params.indices)
        vol = compute_cavity_volume(pos, rad, probe_radius=params.probe, grid_n=48)
        if cache is not None:
            cache["cavity_vol"] = vol
        if vol is None:
            logger.warning("No enclosed internal cavity found for --void")
    if prime_only or vol is None:
        return
    ms = project_cavity_surface(
        vol,
        rot=pose.rotation if pose is not None else None,
        source_center=pose.source_center if pose is not None else None,
        target_center=pose.target_center if pose is not None else None,
        color=params.color,
        surface_style=cfg.surface_style,
        surface_bands=cfg.surface_bands,
        opacity=min(1.0, 0.78 * cfg.surface_opacity),
        grid_res=145 if fixed_bounds is None else 115,
        fixed_bounds=fixed_bounds,
    )
    cfg.mol_surfaces.append(ms)


def bind_surface(
    mol: Molecule,
    cube: CubeData | None,
    cfg: RenderConfig,
    params: MOParams | DensParams | ESPParams | SurfParams | VoidParams,
    *,
    pose: RigidTransform | None = None,
    aux_cube: CubeData | None = None,
) -> BoundSurface:
    """Bind once before static projection or rigid motion.

    Only the graph-only compatibility adapter supplies an external registration;
    API models resolve attachment through their retained physical source.
    """
    if isinstance(params, (SurfParams, VoidParams)):
        from xyzrender.utils import RigidTransform

        resolved_pose = pose if pose is not None else RigidTransform(np.eye(3), np.zeros(3), np.zeros(3))
        return BoundSurface(None, params, resolved_pose)
    if cube is None:
        if isinstance(params, ESPParams):
            raise ValueError("esp= requires a density .cube or .cub file loaded via load()")
        mode = "mo" if isinstance(params, MOParams) else "dens"
        raise ValueError(f"{mode}=True requires a .cube or .cub file loaded via load()")
    resolved_pose = pose if pose is not None else mol._surface_pose(cube)
    if isinstance(params, MOParams):
        cfg.flat_mo = params.flat
    return BoundSurface(cube, params, resolved_pose, aux_cube=aux_cube)


def recompute_surface(
    surface: BoundSurface,
    graph: nx.Graph,
    cfg: RenderConfig,
    cache: dict,
    *,
    prime_only: bool = False,
) -> None:
    """Project a bound frame using its run-owned cache and mandatory known pose."""
    if isinstance(surface.params, SurfParams):
        if "surf_atoms" not in cache:
            nodes, pos, rad = _surface_atom_arrays(graph, surface.params.indices)
            cache["surf_atoms"] = (pos, rad)
            cache["surf_scalars"] = _resolve_surf_scalars(graph, nodes, cfg)
        if not prime_only:
            _compute_surf_surface(graph, cfg, surface.params, cache=cache, fixed_bounds=cache.get("fixed_bounds"))
        return
    if isinstance(surface.params, VoidParams):
        _compute_void_surface(
            graph,
            cfg,
            surface.params,
            cache=cache,
            pose=surface.pose,
            fixed_bounds=cache.get("fixed_bounds"),
            prime_only=prime_only,
        )
        return
    if surface.cube is None:
        raise ValueError("Volume surface recomputation requires a loaded cube")
    if isinstance(surface.params, MOParams):
        from xyzrender.mo import recompute_mo

        recompute_mo(graph, cfg, surface.params, surface.cube, cfg.surface_opacity, cache, _pose=surface.pose)
    elif isinstance(surface.params, ESPParams):
        from xyzrender.esp import recompute_esp

        if surface.aux_cube is None:
            raise ValueError("ESP surface requires an auxiliary potential cube")
        recompute_esp(
            graph,
            cfg,
            surface.params,
            surface.cube,
            surface.aux_cube,
            cfg.surface_opacity,
            cache,
            _pose=surface.pose,
        )
    else:
        from xyzrender.dens import recompute_dens

        recompute_dens(graph, cfg, surface.params, surface.cube, cfg.surface_opacity, cache, _pose=surface.pose)


def _square_bounds(pivot: np.ndarray, r: float) -> tuple[float, float, float, float]:
    return (float(pivot[0] - r), float(pivot[0] + r), float(pivot[1] - r), float(pivot[1] + r))


def surface_rotation_bounds(
    surfaces: Sequence[BoundSurface], pivot: np.ndarray, caches: Sequence[dict]
) -> tuple[np.ndarray, np.ndarray] | None:
    """Retain the full-rotation source-volume margin using primed source grids."""
    radius = 0.0
    for surface, cache in zip(surfaces, caches, strict=True):
        if isinstance(surface.params, (VoidParams, SurfParams)):
            r_geom = 0.0
            if isinstance(surface.params, VoidParams):
                vol = cache.get("cavity_vol")
                if vol is not None and len(vol.voxels_3d) > 0:
                    r_geom = float(np.linalg.norm(vol.voxels_3d - pivot, axis=1).max()) + 1.0
            else:
                surf_atoms = cache.get("surf_atoms")
                if surf_atoms is not None and len(surf_atoms[0]) > 0:
                    s_pos, s_rad = surf_atoms
                    r_geom = (
                        float((np.linalg.norm(s_pos - pivot, axis=1) + s_rad + surface.params.probe * 0.55).max()) + 1.2
                    )
            if r_geom > 0.0:
                radius = max(radius, r_geom)
                cache["fixed_bounds"] = _square_bounds(pivot, r_geom)
            continue
        if surface.cube is None:
            continue
        cube, params = surface.cube, surface.params
        values = np.abs(cube.grid_data) if isinstance(params, MOParams) else cube.grid_data
        if "pos_flat_ang" in cache:
            active = cache["pos_flat_ang"][np.flatnonzero(values >= params.isovalue)]
        else:
            from xyzrender.cube import BOHR_TO_ANG

            active_ijk = np.argwhere(values >= params.isovalue)
            active = (cube.origin + active_ijk @ cube.steps) * BOHR_TO_ANG if active_ijk.size else np.empty((0, 3))
        if not active.size:
            continue
        source_pivot = surface.pose.inverse().points(pivot)
        radius = max(radius, float(np.linalg.norm(active - source_pivot, axis=1).max()) * 1.05)
    return (pivot[:2] - radius, pivot[:2] + radius) if radius else None


def _prepare_surface_view(mol: Molecule, cfg: RenderConfig, *, tilt_degrees: float | None = None) -> None:
    """Resolve standalone surface defaults before shared view preparation."""
    from xyzrender.align import SURFACE_VIEW, prepare_view

    if mol.oriented:
        cfg.auto_orient = False
    prepare_view(mol, cfg, SURFACE_VIEW, tilt_degrees=tilt_degrees)


def compute_mo_surface(
    mol: Molecule,
    cube: CubeData,
    cfg: RenderConfig,
    params: MOParams,
) -> None:
    """Build MO contours and store on ``cfg.mo_contours``.

    PCA-orients *mol* (if not already) with a ``-30`` degree x-axis tilt to
    separate above/below-plane orbital lobes. The volume consumes the retained
    source pose, including rotations that atom coordinates cannot reconstruct.

    Parameters
    ----------
    mol:
        Molecule.  Orientation is applied via :meth:`Molecule.orient` if
        ``cfg.auto_orient`` is set and the molecule is not already oriented.
    cube:
        Gaussian cube file containing the molecular orbital data.
    cfg:
        Render configuration.  ``mo_contours`` and ``flat_mo`` are updated
        in-place.
    params:
        MO surface parameters (isovalue, colors, blur, upsampling, flat).
    """
    _prepare_surface_view(mol, cfg, tilt_degrees=-30.0)
    _compute_mo_surface(mol, cube, cfg, params)


def _compute_mo_surface(
    mol: Molecule,
    cube: CubeData | None,
    cfg: RenderConfig,
    params: MOParams,
) -> None:
    """Build surface data from an already-resolved model view."""
    from xyzrender.mo import build_mo_contours

    surface = bind_surface(mol, cube, cfg, params)
    assert surface.cube is not None
    pose = surface.pose
    cfg.mo_contours = build_mo_contours(
        surface.cube,
        params,
        rot=pose.rotation,
        atom_centroid=pose.source_center,
        target_centroid=pose.target_center,
        surface_style=cfg.surface_style,
        surface_bands=cfg.surface_bands,
    )


def compute_dens_surface(
    mol: Molecule,
    cube: CubeData,
    cfg: RenderConfig,
    params: DensParams,
) -> None:
    """Build density contours and store on ``cfg.dens_contours``.

    Parameters
    ----------
    mol:
        Molecule.  Orientation is applied via :meth:`Molecule.orient` if
        ``cfg.auto_orient`` is set.
    cube:
        Gaussian cube file containing the electron density data.
    cfg:
        Render configuration.  ``dens_contours`` is updated in-place.
    params:
        Density surface parameters (isovalue, color).
    """
    _prepare_surface_view(mol, cfg)
    _compute_dens_surface(mol, cube, cfg, params)


def _compute_dens_surface(
    mol: Molecule,
    cube: CubeData | None,
    cfg: RenderConfig,
    params: DensParams,
) -> None:
    """Build surface data from an already-resolved model view."""
    from xyzrender.colors import resolve_color
    from xyzrender.dens import build_density_contours

    surface = bind_surface(mol, cube, cfg, params)
    assert surface.cube is not None
    pose = surface.pose
    cfg.dens_contours = build_density_contours(
        surface.cube,
        isovalue=params.isovalue,
        color=resolve_color(params.color),
        rot=pose.rotation,
        atom_centroid=pose.source_center,
        target_centroid=pose.target_center,
        surface_style=cfg.surface_style,
        surface_bands=cfg.surface_bands,
    )


def compute_esp_surface(
    mol: Molecule,
    dens_cube: CubeData,
    esp_cube: CubeData,
    cfg: RenderConfig,
    params: ESPParams,
) -> None:
    """Build an ESP surface and store on ``cfg.esp_surface``.

    Parameters
    ----------
    mol:
        Molecule.  Orientation is applied via :meth:`Molecule.orient` if
        ``cfg.auto_orient`` is set.
    dens_cube:
        Gaussian cube file containing the electron density (used for the
        isosurface and atom geometry).
    esp_cube:
        Gaussian cube file containing the electrostatic potential values
        mapped onto the density isosurface.
    cfg:
        Render configuration.  ``esp_surface`` is updated in-place.
    params:
        ESP surface parameters (isovalue of the density isosurface).
    """
    _prepare_surface_view(mol, cfg)
    _compute_esp_surface(mol, dens_cube, esp_cube, cfg, params)


def _compute_esp_surface(
    mol: Molecule,
    dens_cube: CubeData,
    esp_cube: CubeData,
    cfg: RenderConfig,
    params: ESPParams,
) -> None:
    """Build surface data from an already-resolved model view."""
    from xyzrender.colors import DEFAULT_ESP_PALETTE, fog_target
    from xyzrender.esp import build_esp_surface

    pose = mol._surface_pose(dens_cube)
    cfg.esp_surface = build_esp_surface(
        dens_cube,
        esp_cube,
        params,
        palette=cfg.cmap_palette or DEFAULT_ESP_PALETTE,
        rot=pose.rotation,
        atom_centroid=pose.source_center,
        target_centroid=pose.target_center,
        esp_range=cfg.cmap_range,
        esp_symm=cfg.cmap_symm,
        fog_strength=cfg.fog_strength if cfg.fog else 0.0,
        fog_col=fog_target(cfg.background, cfg.fog_color),
        surface_opacity=cfg.surface_opacity,
        surface_style=cfg.surface_style,
        surface_bands=cfg.surface_bands,
        surface_gradient_strength=cfg.surface_gradient_strength,
    )


def compute_nci_surface(
    mol: Molecule,
    dens_cube: CubeData,
    grad_cube: CubeData,
    cfg: RenderConfig,
    params: NCIParams,
    *,
    surface_mode: str = "auto",
    iso_was_explicit: bool = False,
) -> None:
    """Build NCI contours and store on ``cfg.nci_contours``.

    Parameters
    ----------
    mol:
        Molecule.  Orientation is applied via :meth:`Molecule.orient` if
        ``cfg.auto_orient`` is set.
    dens_cube:
        Gaussian cube file containing the electron density (sign(lambda2)*rho
        values for NCI coloring, and atom geometry).
    grad_cube:
        Gaussian cube file containing the reduced density gradient (RDG)
        values used to locate NCI interaction regions.
    cfg:
        Render configuration.  ``nci_contours`` is updated in-place.
    params:
        NCI surface parameters (isovalue, color, color_mode, dens_cutoff).
    surface_mode:
        Surface interpretation mode: ``auto``, ``low_field``, or ``high_field``.
    iso_was_explicit:
        Whether the isovalue came from an explicit user override.
    """
    _prepare_surface_view(mol, cfg)
    _compute_nci_surface(
        mol, dens_cube, grad_cube, cfg, params, surface_mode=surface_mode, iso_was_explicit=iso_was_explicit
    )


def _compute_nci_surface(
    mol: Molecule,
    dens_cube: CubeData,
    grad_cube: CubeData,
    cfg: RenderConfig,
    params: NCIParams,
    *,
    surface_mode: str = "auto",
    iso_was_explicit: bool = False,
) -> None:
    """Build surface data from an already-resolved model view."""
    from xyzrender.nci import build_nci_contours

    pose = mol._surface_pose(dens_cube)
    cfg.nci_contours = build_nci_contours(
        grad_cube,
        dens_cube,
        params,
        rot=pose.rotation,
        atom_centroid=pose.source_center,
        target_centroid=pose.target_center,
        surface_style=cfg.surface_style,
        surface_mode=surface_mode,
        iso_was_explicit=iso_was_explicit,
    )

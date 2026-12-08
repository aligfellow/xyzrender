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

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from xyzrender.types import MOParams

if TYPE_CHECKING:
    from collections.abc import Sequence

    import networkx as nx

    from xyzrender.cube import CubeData
    from xyzrender.types import DensParams, ESPParams, Molecule, NCIParams, RenderConfig
    from xyzrender.utils import RigidTransform


@dataclass(frozen=True)
class BoundSurface:
    """Admitted scalar field with resolved parameters and a known volume pose."""

    cube: CubeData
    params: MOParams | DensParams
    pose: RigidTransform


def bind_surface(
    mol: Molecule,
    cube: CubeData | None,
    cfg: RenderConfig,
    params: MOParams | DensParams,
    *,
    pose: RigidTransform | None = None,
) -> BoundSurface:
    """Bind once before static projection or rigid motion.

    Only the graph-only compatibility adapter supplies an external registration;
    API models resolve attachment through their retained physical source.
    """
    if cube is None:
        mode = "mo" if isinstance(params, MOParams) else "dens"
        raise ValueError(f"{mode}=True requires a .cube or .cub file loaded via load()")
    resolved_pose = pose if pose is not None else mol._surface_pose(cube)
    if isinstance(params, MOParams):
        cfg.flat_mo = params.flat
    return BoundSurface(cube, params, resolved_pose)


def recompute_surface(surface: BoundSurface, graph: nx.Graph, cfg: RenderConfig, cache: dict) -> None:
    """Project a bound frame using its run-owned cache and mandatory known pose."""
    if isinstance(surface.params, MOParams):
        from xyzrender.mo import recompute_mo

        recompute_mo(graph, cfg, surface.params, surface.cube, cfg.surface_opacity, cache, _pose=surface.pose)
    else:
        from xyzrender.dens import recompute_dens

        recompute_dens(graph, cfg, surface.params, surface.cube, cfg.surface_opacity, cache, _pose=surface.pose)


def surface_rotation_bounds(
    surfaces: Sequence[BoundSurface], pivot: np.ndarray, caches: Sequence[dict]
) -> tuple[np.ndarray, np.ndarray] | None:
    """Retain the full-rotation source-volume margin using primed source grids."""
    radius = 0.0
    for surface, cache in zip(surfaces, caches, strict=True):
        cube, params = surface.cube, surface.params
        values = np.abs(cube.grid_data) if isinstance(params, MOParams) else cube.grid_data
        active = cache["pos_flat_ang"][np.flatnonzero(values >= params.isovalue)]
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
    pose = surface.pose
    cfg.mo_contours = build_mo_contours(
        surface.cube,
        params,
        rot=pose.rotation,
        atom_centroid=pose.source_center,
        target_centroid=pose.target_center,
        surface_style=cfg.surface_style,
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
    pose = surface.pose
    cfg.dens_contours = build_density_contours(
        surface.cube,
        isovalue=params.isovalue,
        color=resolve_color(params.color),
        rot=pose.rotation,
        atom_centroid=pose.source_center,
        target_centroid=pose.target_center,
        surface_style=cfg.surface_style,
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

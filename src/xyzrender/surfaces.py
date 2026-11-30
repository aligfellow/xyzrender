"""Library-callable surface builders.

Each ``compute_*_surface()`` function handles the full surface pipeline:

1. Apply PCA auto-orientation (if ``cfg.auto_orient`` is set) and resolve
   the volume pose through the molecule-owned source binding.
2. Build the 2-D surface contours / raster.
3. Store the result on *cfg* (mutates in-place).

These are the entry points for programmatic use (notebooks, scripts).
The CLI uses them via :mod:`xyzrender.cli`; the high-level :func:`~xyzrender.api.render`
function wraps them further.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from xyzrender.cube import CubeData
    from xyzrender.types import DensParams, ESPParams, Molecule, MOParams, NCIParams, RenderConfig
    from xyzrender.utils import RigidTransform


def _prepare_surface_pose(
    mol: Molecule,
    cube: CubeData,
    cfg: RenderConfig,
    *,
    tilt_degrees: float | None = None,
) -> RigidTransform:
    """Resolve one source-to-surface pose after the requested orientation."""
    if cfg.auto_orient:
        mol.orient(tilt_degrees=tilt_degrees)
        cfg.auto_orient = False
    return mol._surface_pose(cube)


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
    from xyzrender.mo import build_mo_contours

    pose = _prepare_surface_pose(mol, cube, cfg, tilt_degrees=-30.0)
    cfg.mo_contours = build_mo_contours(
        cube,
        params,
        rot=pose.rotation,
        atom_centroid=pose.source_center,
        target_centroid=pose.target_center,
        surface_style=cfg.surface_style,
    )
    cfg.flat_mo = params.flat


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
    from xyzrender.colors import resolve_color
    from xyzrender.dens import build_density_contours

    pose = _prepare_surface_pose(mol, cube, cfg)
    cfg.dens_contours = build_density_contours(
        cube,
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
    from xyzrender.colors import DEFAULT_ESP_PALETTE, fog_target
    from xyzrender.esp import build_esp_surface

    pose = _prepare_surface_pose(mol, dens_cube, cfg)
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
    from xyzrender.nci import build_nci_contours

    pose = _prepare_surface_pose(mol, dens_cube, cfg)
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

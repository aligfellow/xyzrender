"""Unified pure-vector volumetric cube surface extraction and SVG rendering.

All four volumetric cube surface modes — monochrome density (``--dens`` /
``--cube``), scalar-mapped ESP (``--esp`` / ``--cube-map``), bipolar molecular
orbitals (``--mo``), and NCI/IGMH interaction patches (``--nci-surf``) — share
two underlying 3D DDA pipelines built on :mod:`xyzrender.contours` and
:mod:`xyzrender.cube`:

1. **Single-surface pipeline** (density & ESP / ``--cube-map``): single
   front-to-back trilinear 3D ray-cast with optional scalar-cube sampling,
   elevation/schematic contour extraction, and pure-SVG ``<clipPath>`` bands.
2. **Multi-lobe 3D-component pipeline** (MO & NCI/IGMH): 3D connected-component
   splitting, batched per-lobe DDA ray-casting, optional scalar-mapped bands,
   and occlusion-aware depth-interleaved SVG emission.
"""

from __future__ import annotations

import itertools
import logging
import weakref
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from xyzrender.colors import _FOG_NEAR, WHITE, Color, blend_fog, fog_alpha, palette_color, resolve_color
from xyzrender.contours import (
    MIN_LOBE_VOLUME_BOHR3,
    MIN_LOOP_PERIMETER,
    SCHEMATIC_STYLES,
    SHADED_STYLES,
    WIREFRAME_STYLES,
    CropWindow,
    CubeRaycast2D,
    Lobe3D,
    LobeContour2D,
    MOContours,
    MOLobeBatch,
    SurfaceContours,
    bilinear_sample,
    boundary_mask_3d,
    catmull_rom_controls,
    combined_path_d,
    connected_components_3d_flat,
    crop_nonzero_grid,
    cube_frame_bounds,
    extract_elevation_contours,
    extract_mesh_geometry,
    extract_neutral_shade_bands,
    extract_scalar_bands,
    extract_schematic_rings,
    extrapolate_outside_mask,
    fmt_coord,
    gaussian_blur_2d,
    grid_to_svg_coords,
    half_lambert_field,
    lobe_effective_z,
    mask_far_outside,
    neutral_shade_svg,
    normalize_scalar_field,
    outline_path_svg,
    pad_and_contour,
    prepare_mo_lobe_batch,
    raycast_cube_isosurface,
    raycast_cube_lobes,
    raycast_effective_z,
    raycast_to_shaded_lobe,
    render_clipped_bands_svg,
    render_lobe_svg,
    resolve_surface_bands,
    sample_cube_trilinear,
    scalar_bands_svg,
    schematic_upper_density,
    tight_loop_bounds,
    voxel_positions_ang,
)
from xyzrender.cube import CubeData, prepare_cube, refine_coarse_cube, weak_cube_cache_get, weak_cube_cache_put
from xyzrender.utils import transform_points

if TYPE_CHECKING:
    from collections.abc import Callable

    import networkx as nx

    from xyzrender.types import DensParams, ESPParams, MOParams, NCIParams, RenderConfig
    from xyzrender.utils import RigidTransform

logger = logging.getLogger(__name__)

_N_LAYERS = 6  # default contour ring count for schematic density / ESP modes
_ESP_CLIP_SEQ = itertools.count(1)
_MO_OUTER_BLUR = 0.7
_NCI_MIN_REGION_VOLUME_BOHR3 = 0.1
_NCI_OUTER_BLUR = 0.65
_NCI_MIN_PERIMETER = 3.5

# Shared occlusion-aware effective z helper (re-exported for callers/tests)
_lobe_effective_z = lobe_effective_z


# ---------------------------------------------------------------------------
# Shared volumetric pipeline helpers (single-surface & multi-lobe)
# ---------------------------------------------------------------------------


def _graph_real_positions(graph: nx.Graph) -> np.ndarray | None:
    """Return real non-ghost atom positions from *graph*, or ``None`` if empty."""
    pts = [d["position"] for _, d in graph.nodes(data=True) if d.get("symbol") != "*" and not d.get("image")]
    return np.array(pts, dtype=float) if pts else None


def _resolve_atom_pos(
    cube: CubeData,
    atom_pos: np.ndarray | None,
    rot: np.ndarray | None,
    atom_centroid: np.ndarray | None,
    target_centroid: np.ndarray | None,
) -> np.ndarray | None:
    """Return posed atom positions for single-surface depth resolution."""
    if atom_pos is not None or not cube.atoms:
        return atom_pos
    raw_atoms = np.array([pos for _, pos in cube.atoms], dtype=float)
    return transform_points(raw_atoms, rot, atom_centroid, target_centroid)


def _square_lobe_bounds(
    batch: MOLobeBatch,
    fixed_bounds: tuple[float, float, float, float] | None,
    rot: np.ndarray | None,
    atom_centroid: np.ndarray | None,
    target_centroid: np.ndarray | None,
    *,
    pad_min: float,
) -> tuple[float, float, float, float] | None:
    """Compute square world-space XY bounds enclosing all valid 3D lobes (or return ``None`` if empty)."""
    if fixed_bounds is not None:
        x_min, x_max, y_min, y_max = fixed_bounds
    elif not batch.valid_lobe.any():
        return None
    else:
        corners_rot = transform_points(
            batch.lobe_corners_ang[batch.valid_lobe].reshape(-1, 3).copy(), rot, atom_centroid, target_centroid
        )
        x_min, x_max = float(corners_rot[:, 0].min()), float(corners_rot[:, 0].max())
        y_min, y_max = float(corners_rot[:, 1].min()), float(corners_rot[:, 1].max())
        pad = max(pad_min, 0.08 * max(x_max - x_min, y_max - y_min))
        x_min -= pad
        x_max += pad
        y_min -= pad
        y_max += pad
    cx_b, cy_b = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
    half_b = 0.5 * max(x_max - x_min, y_max - y_min, 1e-6)
    return (cx_b - half_b, cx_b + half_b, cy_b - half_b, cy_b + half_b)


def _attach_lobe_wireframe(
    lc: LobeContour2D,
    rc: CubeRaycast2D,
    isovalue: float,
    surface_style: str,
    surface_bands: int | None,
    *,
    outer_blur: float,
    min_perimeter: float,
    dot_default: int,
    contour_default: int,
    mesh_default: int,
    mesh_min_lines: int,
) -> None:
    """Populate wireframe ``mesh_iso_loops`` / ``mesh_grid_lines`` on one ray-cast lobe."""
    rc_crop = crop_nonzero_grid(rc.hit, pad=6) or CropWindow(0, rc.resolution, 0, rc.resolution, rc.resolution)
    mv_sm = gaussian_blur_2d(rc_crop.slice_of(rc.max_val), outer_blur)
    n_iso = (
        0
        if surface_style == "mesh"
        else (
            max(2, int(surface_bands))
            if surface_bands is not None
            else (dot_default if surface_style == "dot" else contour_default)
        )
    )
    n_lines = (
        max(mesh_min_lines, int(surface_bands))
        if (surface_style == "mesh" and surface_bands is not None)
        else mesh_default
    )
    iso_loops, grid_lines = extract_mesh_geometry(
        mv_sm,
        isovalue,
        np.array([rc_crop.r0, rc_crop.c0], dtype=float),
        n_iso_levels=n_iso,
        n_lines=n_lines if surface_style == "mesh" else 0,
        min_perimeter=min_perimeter,
    )
    lc.mesh_iso_loops = iso_loops
    lc.mesh_grid_lines = grid_lines


def _extract_scalar_and_shade(
    crop: CropWindow,
    hit_c: np.ndarray,
    sc_c: np.ndarray,
    nrm_c: np.ndarray | None,
    vmin: float,
    vmax: float,
    color_fn: Callable[[float], str],
    *,
    n_bands: int,
    surface_style: str,
    want_shade: bool,
    surface_gradient_strength: float,
    scalar_blur: float,
    shade_blur: float,
    band_min_perimeter: float,
    band_spacing: float,
    band_tol: float | None,
    shade_min_perimeter: float,
    shade_spacing: float,
    extract_bands: bool = True,
) -> tuple[
    np.ndarray,
    bool,
    str,
    list[tuple[list[np.ndarray], str]],
    list[tuple[list[np.ndarray], float]],
    list[tuple[list[np.ndarray], float]],
]:
    """Normalize a 2D ray-cast scalar field and extract colour bands + neutral matte shading."""
    sc_sm = gaussian_blur_2d(extrapolate_outside_mask(sc_c, hit_c, 1.5, outside_value=vmin), scalar_blur)
    sc_norm, is_const = normalize_scalar_field(sc_sm, vmin, vmax)
    base_color = color_fn(0.5 if is_const else 0.0)
    prop_bands: list[tuple[list[np.ndarray], str]] = []
    if extract_bands and not is_const:
        prop_bands = extract_scalar_bands(
            mask_far_outside(sc_norm, hit_c, fill=-1.0),
            crop,
            n_bands,
            color_fn,
            min_perimeter=band_min_perimeter,
            spacing=band_spacing,
            adaptive_tol=band_tol,
        )
    rim_bands: list[tuple[list[np.ndarray], float]] = []
    spec_bands: list[tuple[list[np.ndarray], float]] = []
    if want_shade and nrm_c is not None:
        lf = half_lambert_field(nrm_c, hit_c, extrap_sigma=1.4, blur_sigma=shade_blur)
        rim_bands, spec_bands = extract_neutral_shade_bands(
            lf,
            hit_c,
            crop,
            surface_style=surface_style,
            surface_gradient_strength=surface_gradient_strength,
            min_perimeter=shade_min_perimeter,
            spacing=shade_spacing,
        )
    return sc_norm, is_const, base_color, prop_bands, rim_bands, spec_bands


def _extract_lobe_scalar_and_shade(
    lc: LobeContour2D,
    rc: CubeRaycast2D,
    vmin: float,
    vmax: float,
    color_fn: Callable[[float], str],
    *,
    surface_style: str,
    surface_bands: int | None,
    want_shade: bool,
    surface_gradient_strength: float,
    min_perimeter: float,
) -> None:
    """Populate per-lobe quantitative scalar bands and neutral matte shading (used by mapped NCI)."""
    if rc.esp_front is None:
        return
    rc_crop = crop_nonzero_grid(rc.hit, pad=6) or CropWindow(0, rc.resolution, 0, rc.resolution, rc.resolution)
    hit_c = rc_crop.slice_of(rc.hit)
    n_prop = resolve_surface_bands(surface_style, surface_bands, default_banded=16, default_smooth=22)
    _, _, base_col, prop_bands, rim_bands, spec_bands = _extract_scalar_and_shade(
        rc_crop,
        hit_c,
        rc_crop.slice_of(rc.esp_front),
        rc_crop.slice_of(rc.normals) if want_shade else None,
        vmin,
        vmax,
        color_fn,
        n_bands=n_prop,
        surface_style=surface_style,
        want_shade=want_shade,
        surface_gradient_strength=surface_gradient_strength,
        scalar_blur=0.7,
        shade_blur=0.8,
        band_min_perimeter=min_perimeter,
        band_spacing=2.4,
        band_tol=None,
        shade_min_perimeter=min_perimeter,
        shade_spacing=2.6,
    )
    lc.prop_base_color = base_col
    lc.prop_bands = prop_bands
    lc.shadow_bands = rim_bands
    lc.highlight_bands = spec_bands


def _raycast_and_contour_lobes(
    cube: CubeData,
    lobes_3d: list[Lobe3D],
    batch: MOLobeBatch,
    isovalue: float,
    bounds: tuple[float, float, float, float],
    *,
    ray_res: int,
    rot: np.ndarray | None,
    atom_centroid: np.ndarray | None,
    target_centroid: np.ndarray | None,
    lobe_pos_list: list[np.ndarray] | None,
    surface_style: str,
    surface_bands: int | None,
    surface_gradient_strength: float,
    outer_blur: float,
    min_perimeter: float,
    outer_spacing: float,
    band_min_perimeter: float,
    blur_sigma: float,
    wire_defaults: tuple[int, int, int, int],
    esp_cube: CubeData | None = None,
    shaded_lobes: bool = True,
    post_lobe: Callable[[int, Lobe3D, CubeRaycast2D, LobeContour2D], None] | None = None,
) -> tuple[list[LobeContour2D], tuple[float | None, float | None, float | None, float | None]]:
    """Run batched 3D DDA ray-casting and per-lobe 2D contour extraction (shared by MO and NCI)."""
    is_wire = surface_style in WIREFRAME_STYLES
    want_shade = surface_style in SHADED_STYLES and surface_gradient_strength > 0
    raycasts = raycast_cube_lobes(
        cube,
        batch,
        isovalue,
        rot,
        atom_centroid,
        target_centroid,
        res=ray_res,
        fixed_bounds=bounds,
        esp_cube=esp_cube,
        compute_normals=want_shade,
        full_max=is_wire,
    )
    dot_d, cont_d, mesh_d, mesh_min = wire_defaults
    lobe_contours: list[LobeContour2D] = []
    for idx_l, (lobe, rc) in enumerate(zip(lobes_3d, raycasts, strict=True)):
        if rc is None:
            continue
        pos_raw = lobe_pos_list[idx_l] if lobe_pos_list is not None else voxel_positions_ang(cube, lobe.flat_indices)
        lobe_pos = transform_points(pos_raw.copy(), rot, atom_centroid, target_centroid)
        z_depth = float(lobe_pos[:, 2].mean())
        lc = raycast_to_shaded_lobe(
            rc,
            isovalue,
            phase=lobe.phase,
            surface_style=surface_style,
            surface_bands=surface_bands,
            outer_blur=outer_blur,
            min_perimeter=min_perimeter,
            outer_spacing=outer_spacing,
            outer_tol=None if is_wire else 0.20,
            band_min_perimeter=band_min_perimeter,
            extrap_sigma=1.4,
            blur_sigma=blur_sigma,
            fixed_range=(0.24, 0.94),
            z_depth=z_depth,
            voxel_pos=lobe_pos.astype(np.float32, copy=False),
            shaded=want_shade and shaded_lobes,
        )
        if lc is None:
            continue
        if is_wire:
            _attach_lobe_wireframe(
                lc,
                rc,
                isovalue,
                surface_style,
                surface_bands,
                outer_blur=outer_blur,
                min_perimeter=band_min_perimeter,
                dot_default=dot_d,
                contour_default=cont_d,
                mesh_default=mesh_d,
                mesh_min_lines=mesh_min,
            )
        if post_lobe is not None:
            post_lobe(idx_l, lobe, rc, lc)
        lobe_contours.append(lc)

    lobe_contours.sort(key=lambda lc: lc.z_depth)
    all_loops = [lp for lc in lobe_contours for lp in lc.loops]
    x_min, x_max, y_min, y_max = bounds
    tight = tight_loop_bounds(all_loops, ray_res, x_min, x_max, y_min, y_max) if all_loops else (None, None, None, None)
    return lobe_contours, tight


def _render_lobe_svg_items(
    contours: SurfaceContours | NCIContours,
    surface_opacity: float,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
    *,
    color_for_lobe: Callable[[LobeContour2D], str],
    clip_prefix: str,
    mapped_clip_prefix: str | None = None,
    surface_style: str = "banded",
    stroke_width: float = 1.5,
    mesh_inner_width: float = 0.8,
    outline_width: float = 0.0,
    outline_color: str = "#000000",
    atom_pos: np.ndarray | None = None,
    atom_radii: np.ndarray | None = None,
    fog_params: tuple[float, Color, float, float] | None = None,
    config: RenderConfig | None = None,
) -> list[tuple[float, list[str]]]:
    """Emit occlusion-aware z-interleaved ``(queue_z, svg_lines)`` items for multi-lobe surfaces."""
    if not contours.lobes:
        return []
    use_occ = atom_pos is not None and atom_radii is not None
    items: list[tuple[float, list[str]]] = []
    for idx_l, lobe in enumerate(contours.lobes):
        color_hex = color_for_lobe(lobe)
        if fog_params is not None:
            fog_strength, fog_col, fog_z_front, fog_z_range = fog_params
            if fog_strength > 0 and fog_z_range > 0:
                depth = max(fog_z_front - lobe.z_depth, 0.0)
                d = float(np.clip((depth - _FOG_NEAR) / fog_z_range, 0.0, 1.0))
                color_hex = blend_fog(color_hex, fog_col, surface_opacity * float(fog_alpha(d, fog_strength)))
        if (
            mapped_clip_prefix is not None
            and surface_style not in WIREFRAME_STYLES
            and (lobe.prop_base_color or lobe.prop_bands)
        ):
            d_all = combined_path_d(lobe.loops, contours, scale, cx, cy, canvas_w, canvas_h)
            if not d_all:
                continue
            inner = scalar_bands_svg(
                d_all, lobe.prop_base_color or color_hex, lobe.prop_bands, contours, scale, cx, cy, canvas_w, canvas_h
            )
            inner.extend(
                neutral_shade_svg(lobe.shadow_bands, lobe.highlight_bands, contours, scale, cx, cy, canvas_w, canvas_h)
            )
            svg_lines = render_clipped_bands_svg(
                d_all,
                f"{mapped_clip_prefix}{idx_l}",
                surface_opacity,
                inner,
                outline_width=outline_width,
                outline_color=outline_color,
            )
        else:
            svg_lines = render_lobe_svg(
                lobe,
                contours,
                color_hex,
                surface_opacity,
                scale,
                cx,
                cy,
                canvas_w,
                canvas_h,
                surface_style=surface_style,
                stroke_width=stroke_width,
                mesh_inner_width=mesh_inner_width,
                outline_width=outline_width,
                outline_color=outline_color,
                config=config,
                clip_id=f"{clip_prefix}{idx_l}",
            )
        if svg_lines:
            queue_z = (
                lobe_effective_z(lobe, atom_pos, atom_radii)
                if use_occ and atom_pos is not None and atom_radii is not None
                else lobe.z_depth
            )
            items.append((queue_z, svg_lines))
    items.sort(key=lambda x: x[0])
    return items


# ---------------------------------------------------------------------------
# 1. Monochrome Density Surface (--dens / --cube)
# ---------------------------------------------------------------------------


def build_density_contours(
    cube: CubeData,
    isovalue: float,
    color: str,
    *,
    rot: np.ndarray | None = None,
    atom_centroid: np.ndarray | None = None,
    target_centroid: np.ndarray | None = None,
    atom_pos: np.ndarray | None = None,
    fixed_bounds: tuple[float, float, float, float] | None = None,
    n_layers: int = _N_LAYERS,
    surface_style: str = "banded",
    surface_bands: int | None = None,
    surface_gradient_strength: float = 1.25,
    upper_dens: float | None = None,
) -> SurfaceContours:
    """Build monochrome density isosurface contours from a cube via 3D ray-casting."""
    cube = prepare_cube(cube, isovalue)
    want_shade = surface_style in SHADED_STYLES and surface_gradient_strength > 0
    rc = raycast_cube_isosurface(
        cube,
        isovalue,
        rot,
        atom_centroid,
        target_centroid,
        negate_normal=True,
        compute_normals=want_shade,
        full_max=(surface_style in SCHEMATIC_STYLES),
        res=120 if fixed_bounds is not None else 135,
        fixed_bounds=fixed_bounds,
    )
    if rc is None or not rc.hit.any():
        logger.warning("No density contours at isovalue %.4g", isovalue)
        x_min, x_max, y_min, y_max = fixed_bounds if fixed_bounds is not None else (0.0, 0.0, 0.0, 0.0)
        return SurfaceContours(x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, pos_color=color, neg_color=color)

    z_depth = raycast_effective_z(rc, _resolve_atom_pos(cube, atom_pos, rot, atom_centroid, target_centroid))

    if surface_style in (*SHADED_STYLES, "flat"):
        lc = raycast_to_shaded_lobe(
            rc,
            isovalue,
            surface_style=surface_style,
            surface_bands=surface_bands,
            min_perimeter=8.0,
            outer_spacing=2.0,
            fixed_range=(0.24, 0.94),
            z_depth=z_depth,
            shaded=want_shade,
        )
        layers = [lc] if lc is not None else []
    else:
        res = rc.resolution
        crop = crop_nonzero_grid(rc.hit, pad=6) or CropWindow(0, res, 0, res, res)
        hit_c = crop.slice_of(rc.hit)
        dens_max_sm = gaussian_blur_2d(crop.slice_of(rc.max_val), 1.0)
        is_wire = surface_style in WIREFRAME_STYLES
        outer_loops = pad_and_contour(
            dens_max_sm,
            isovalue,
            crop,
            min_perimeter=8.0,
            spacing=2.0,
            adaptive_tol=None if is_wire else 0.20,
        )
        layers = []
        if outer_loops:
            if is_wire:
                lc = LobeContour2D(loops=outer_loops, phase="pos", z_depth=z_depth)
                if surface_style == "mesh":
                    logger.info("Density: mesh style not supported, using contour instead")
                zf_c = crop.slice_of(rc.z_front)
                outer_mask = hit_c & (dens_max_sm >= isovalue)
                n_iso = (
                    max(2, int(surface_bands)) if surface_bands is not None else (12 if surface_style == "dot" else 10)
                )
                for lps in extract_elevation_contours(
                    zf_c, outer_mask, crop, n_levels=n_iso, min_perimeter=6.0, spacing=2.4
                ):
                    lc.mesh_iso_loops.extend(lps)
                layers.append(lc)
            else:
                n_rings = max(2, int(surface_bands)) if surface_bands is not None else n_layers
                layers = extract_schematic_rings(
                    cube, dens_max_sm, outer_loops, isovalue, crop, n_rings, z_depth=z_depth, upper_dens=upper_dens
                )

    total_loops = sum(len(lc.loops) for lc in layers)
    if total_loops == 0:
        logger.warning("No density contours at isovalue %.4g — try a smaller value with --iso", isovalue)
    else:
        logger.debug("Density contours: %d layers (%d loops total, isovalue=%.4g)", len(layers), total_loops, isovalue)

    all_loops = [loop for lc in layers for loop in lc.loops]
    lx0, lx1, ly0, ly1 = tight_loop_bounds(all_loops, rc.resolution, rc.x_min, rc.x_max, rc.y_min, rc.y_max)
    return SurfaceContours(
        lobes=layers,
        resolution=rc.resolution,
        x_min=rc.x_min,
        x_max=rc.x_max,
        y_min=rc.y_min,
        y_max=rc.y_max,
        pos_color=color,
        neg_color=color,
        lobe_x_min=lx0,
        lobe_x_max=lx1,
        lobe_y_min=ly0,
        lobe_y_max=ly1,
    )


def prime_dens_cache(cube: CubeData, isovalue: float, surface_style: str, cache: dict) -> None:
    """Populate rotation-invariant schematic upper density threshold once per cube."""
    cube_r = prepare_cube(cube, isovalue)
    if surface_style in SCHEMATIC_STYLES and "_upper_dens" not in cache:
        cache["_upper_dens"] = schematic_upper_density(cube_r, isovalue)


def recompute_dens(
    graph: nx.Graph,
    config: RenderConfig,
    params: DensParams,
    cube: CubeData,
    surface_opacity: float,
    _cache: dict,
    *,
    _pose: RigidTransform | None = None,
) -> None:
    """Recompute density contours for the current graph orientation (GIF frames)."""
    rot, atom_centroid, target_centroid, fixed_bounds = cube_frame_bounds(cube, graph, _cache, _pose)
    prime_dens_cache(cube, params.isovalue, config.surface_style, _cache)
    config.dens_contours = build_density_contours(
        cube,
        isovalue=params.isovalue,
        color=resolve_color(params.color),
        rot=rot,
        atom_centroid=atom_centroid,
        target_centroid=target_centroid,
        atom_pos=_graph_real_positions(graph),
        fixed_bounds=fixed_bounds,
        surface_style=config.surface_style,
        surface_bands=config.surface_bands,
        surface_gradient_strength=config.surface_gradient_strength,
        upper_dens=_cache.get("_upper_dens"),
    )
    config.surface_opacity = surface_opacity


def dens_layers_svg(
    dens: SurfaceContours,
    surface_opacity: float,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
    *,
    surface_style: str = "banded",
    stroke_width: float = 1.5,
    mesh_inner_width: float = 0.8,
    outline_width: float = 0.0,
    outline_color: str = "#000000",
    config: RenderConfig | None = None,
) -> list[str]:
    """Render density threshold layers as pure-SVG paths."""
    n = len(dens.lobes)
    if n == 0:
        return []
    color = dens.pos_color
    opacity = min(1.0, surface_opacity)
    if surface_style in (*SHADED_STYLES, "flat", *WIREFRAME_STYLES):
        _style = "contour" if surface_style == "mesh" else surface_style
        lines: list[str] = []
        for idx_l, lobe in enumerate(dens.lobes):
            lines.extend(
                render_lobe_svg(
                    lobe,
                    dens,
                    color,
                    opacity,
                    scale,
                    cx,
                    cy,
                    canvas_w,
                    canvas_h,
                    surface_style=_style,
                    stroke_width=stroke_width,
                    mesh_inner_width=mesh_inner_width,
                    outline_width=outline_width,
                    outline_color=outline_color,
                    config=config,
                    clip_id=f"dens_clip_{idx_l}",
                )
            )
        return lines

    per_layer = opacity / n
    lines = []
    outline_drawn = False
    for lobe in dens.lobes:
        d_all = combined_path_d(lobe.loops, dens, scale, cx, cy, canvas_w, canvas_h)
        if d_all:
            lines.append(f'  <g opacity="{per_layer:.3f}">')
            lines.append(f'    <path d="{d_all}" fill="{color}" fill-rule="evenodd" stroke="none"/>')
            lines.append("  </g>")
            if not outline_drawn and outline_width > 0:
                lines.append(outline_path_svg(d_all, outline_width, outline_color, indent="  ", opacity=opacity))
                outline_drawn = True
    return lines


# ---------------------------------------------------------------------------
# 2. Scalar-Mapped Surface (--esp / --cube-map)
# ---------------------------------------------------------------------------


@dataclass
class ESPSurface:
    """Pre-computed pure-vector scalar-mapped surface (ESP / ``--cube-map``) ready for SVG rendering."""

    resolution: int = 0
    x_min: float = 0.0
    x_max: float = 0.0
    y_min: float = 0.0
    y_max: float = 0.0
    outer_loops: list[np.ndarray] = field(default_factory=list)
    outer_seg_bins: list[np.ndarray] = field(default_factory=list)
    esp_bands: list[tuple[list[np.ndarray], str]] = field(default_factory=list)
    wire_palette: list[str] = field(default_factory=list)
    rim_bands: list[tuple[list[np.ndarray], float]] = field(default_factory=list)
    specular_bands: list[tuple[list[np.ndarray], float]] = field(default_factory=list)
    layers: list[LobeContour2D] = field(default_factory=list)
    layer_seg_bins: list[list[np.ndarray]] = field(default_factory=list)
    mesh_lines: list[np.ndarray] = field(default_factory=list)
    mesh_seg_bins: list[np.ndarray] = field(default_factory=list)
    esp_vmin: float = 0.0
    esp_vmax: float = 0.0
    img_bounds: tuple[float, float, float, float] | None = None
    surface_style: str = "banded"
    base_color: str = "#808080"
    palette: str = "rainbow"
    z_depth: float = 0.0


def esp_isosurface_range(
    dens_cube: CubeData,
    esp_cube: CubeData,
    isovalue: float,
    *,
    symm: bool = False,
) -> tuple[float, float] | None:
    """Compute a rotation-invariant scalar ``(vmin, vmax)`` over the full 3D isosurface shell."""
    dens = dens_cube.grid_data
    above = dens >= np.float32(isovalue)
    if not above.any():
        return None
    shell = boundary_mask_3d(above, pad_value=False)
    if not shell.any():
        shell = above

    if (
        esp_cube.grid_shape == dens_cube.grid_shape
        and np.allclose(esp_cube.origin, dens_cube.origin, atol=1e-6)
        and np.allclose(esp_cube.steps, dens_cube.steps, atol=1e-6)
    ):
        vals = esp_cube.grid_data[shell]
    else:
        ijk = np.argwhere(shell).astype(np.float64)
        world_bohr = dens_cube.origin + ijk @ dens_cube.steps
        esp_ijk = (world_bohr - esp_cube.origin) @ np.linalg.inv(esp_cube.steps)
        in_bounds = (
            (esp_ijk[:, 0] >= 0.0)
            & (esp_ijk[:, 0] <= esp_cube.grid_shape[0] - 1)
            & (esp_ijk[:, 1] >= 0.0)
            & (esp_ijk[:, 1] <= esp_cube.grid_shape[1] - 1)
            & (esp_ijk[:, 2] >= 0.0)
            & (esp_ijk[:, 2] <= esp_cube.grid_shape[2] - 1)
        )
        esp_ijk = esp_ijk[in_bounds]
        vals = (
            sample_cube_trilinear(
                esp_cube,
                esp_ijk[:, 0].astype(np.float32),
                esp_ijk[:, 1].astype(np.float32),
                esp_ijk[:, 2].astype(np.float32),
            )
            if esp_ijk.size
            else np.empty(0, dtype=np.float32)
        )
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None
    if symm:
        abs_max = max(abs(float(vals.min())), abs(float(vals.max())))
        return (-abs_max, abs_max)
    lo_v, hi_v = map(float, np.percentile(vals, [4, 96]))
    return (lo_v, hi_v)


def _esp_band_color(
    palette: str,
    t: float,
    *,
    stylised: bool,
    fog_blend: float,
    fog_col: Color,
    wireframe: bool = False,
) -> str:
    """Resolve one mapped-surface colour with optional stylised chroma lift and depth fog."""
    col = palette_color(palette, t)
    if stylised:
        h_val, l_val, s_val = col.to_hls()
        col = Color.from_hls(h_val, l_val * 0.94, min(1.0, s_val * 1.40))
    elif wireframe:
        h_val, l_val, s_val = col.to_hls()
        if l_val > 0.76:
            col = Color.from_hls(h_val, 0.76, max(s_val, 0.06))
    if fog_blend > 0:
        col = col.blend(fog_col, fog_blend)
    return col.hex


def _sample_esp_seg_bins(
    pts: np.ndarray,
    esp_norm: np.ndarray,
    crop: CropWindow,
    n_bins: int,
    *,
    closed: bool,
) -> np.ndarray:
    """Sample quantized palette bin index at the midpoint of each wireframe curve segment."""
    if len(pts) < 2:
        return np.empty(0, dtype=np.int32)
    mids = 0.5 * (pts + np.roll(pts, -1, axis=0)) if closed else 0.5 * (pts[:-1] + pts[1:])
    val = bilinear_sample(esp_norm, mids[:, 0] - crop.r0, mids[:, 1] - crop.c0)
    return np.clip(np.floor(val * n_bins).astype(np.int32), 0, n_bins - 1)


def build_esp_surface(
    dens_cube: CubeData,
    esp_cube: CubeData,
    params: ESPParams,
    *,
    palette: str = "rainbow",
    rot: np.ndarray | None = None,
    atom_centroid: np.ndarray | None = None,
    target_centroid: np.ndarray | None = None,
    atom_pos: np.ndarray | None = None,
    fixed_bounds: tuple[float, float, float, float] | None = None,
    n_layers: int = _N_LAYERS,
    esp_range: tuple[float, float] | None = None,
    esp_symm: bool = False,
    fog_strength: float = 0.0,
    fog_col: Color = WHITE,
    surface_opacity: float = 1.0,
    surface_style: str = "banded",
    surface_bands: int | None = None,
    surface_gradient_strength: float = 1.25,
    upper_dens: float | None = None,
) -> ESPSurface:
    """Build a pure-vector scalar-mapped surface via exact 3D cube ray-casting."""
    dens_cube = prepare_cube(dens_cube, params.isovalue)
    esp_cube = prepare_cube(esp_cube)
    isovalue = params.isovalue

    rc = raycast_cube_isosurface(
        dens_cube,
        isovalue,
        rot,
        atom_centroid,
        target_centroid,
        esp_cube=esp_cube,
        negate_normal=True,
        compute_normals=(surface_style in SHADED_STYLES and surface_gradient_strength > 0),
        full_max=(surface_style in SCHEMATIC_STYLES),
        res=125 if fixed_bounds is not None else 140,
        fixed_bounds=fixed_bounds,
    )
    if rc is None or not rc.hit.any() or rc.esp_front is None:
        x_min, x_max, y_min, y_max = fixed_bounds if fixed_bounds is not None else (0.0, 0.0, 0.0, 0.0)
        return ESPSurface(
            x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, surface_style=surface_style, palette=palette
        )

    z_depth = raycast_effective_z(rc, _resolve_atom_pos(dens_cube, atom_pos, rot, atom_centroid, target_centroid))

    hit = rc.hit
    res = rc.resolution
    crop = crop_nonzero_grid(hit, pad=6) or CropWindow(0, res, 0, res, res)
    hit_c = crop.slice_of(hit)
    esp_c = crop.slice_of(rc.esp_front)
    mv_c = crop.slice_of(rc.max_val)
    nrm_c = rc.normals[crop.r0 : crop.r1, crop.c0 : crop.c1]
    esp_above = esp_c[hit_c]

    if esp_range is not None:
        esp_vmin, esp_vmax = float(esp_range[0]), float(esp_range[1])
        if not (isfinite(esp_vmin) and isfinite(esp_vmax)) or esp_vmin > esp_vmax:
            raise ValueError("ESP range must have finite bounds with vmin <= vmax")
    elif esp_symm:
        abs_max = max(abs(float(esp_above.min())), abs(float(esp_above.max())))
        esp_vmin, esp_vmax = -abs_max, abs_max
    else:
        esp_vmin, esp_vmax = map(float, np.percentile(esp_above, [4, 96]))

    is_wireframe = surface_style in WIREFRAME_STYLES
    dens_max_sm = gaussian_blur_2d(mv_c, 1.0)
    outer_loops = pad_and_contour(
        dens_max_sm,
        isovalue,
        crop,
        min_perimeter=MIN_LOOP_PERIMETER,
        spacing=2.0 if is_wireframe else 1.8,
        adaptive_tol=None if is_wireframe else 0.20,
    )
    if not outer_loops:
        return ESPSurface(
            resolution=res,
            x_min=rc.x_min,
            x_max=rc.x_max,
            y_min=rc.y_min,
            y_max=rc.y_max,
            esp_vmin=esp_vmin,
            esp_vmax=esp_vmax,
            surface_style=surface_style,
        )

    lx0, lx1, ly0, ly1 = tight_loop_bounds(outer_loops, res, rc.x_min, rc.x_max, rc.y_min, rc.y_max)
    img_bounds = (
        (lx0, lx1, ly0, ly1) if (lx0 is not None and lx1 is not None and ly0 is not None and ly1 is not None) else None
    )

    fog_blend = float(fog_alpha(0.30, fog_strength)) * min(1.0, surface_opacity) if fog_strength > 0 else 0.0
    is_stylised = surface_style in SCHEMATIC_STYLES
    min_bands = 6 if surface_style == "smooth" else 4
    n_esp_bands = (
        max(min_bands, resolve_surface_bands(surface_style, surface_bands, default_banded=24, default_smooth=30))
        if surface_style in (*SHADED_STYLES, "flat")
        else 24
    )
    esp_norm, _, base_color, esp_bands, rim_bands, specular_bands = _extract_scalar_and_shade(
        crop,
        hit_c,
        esp_c,
        nrm_c,
        esp_vmin,
        esp_vmax,
        lambda t: _esp_band_color(palette, t, stylised=is_stylised, fog_blend=fog_blend, fog_col=fog_col),
        n_bands=n_esp_bands,
        surface_style=surface_style,
        want_shade=(surface_style in SHADED_STYLES and surface_gradient_strength > 0),
        surface_gradient_strength=surface_gradient_strength,
        scalar_blur=1.0,
        shade_blur=1.0,
        band_min_perimeter=6.0,
        band_spacing=3.0 if surface_style != "banded" else 2.6,
        band_tol=0.30,
        shade_min_perimeter=8.0,
        shade_spacing=4.0,
        extract_bands=not is_wireframe,
    )
    wire_palette = (
        [
            _esp_band_color(
                palette,
                k / max(n_esp_bands - 1, 1),
                stylised=False,
                fog_blend=fog_blend,
                fog_col=fog_col,
                wireframe=True,
            )
            for k in range(n_esp_bands)
        ]
        if is_wireframe
        else []
    )

    layers: list[LobeContour2D] = []
    mesh_lines: list[np.ndarray] = []
    outer_seg_bins: list[np.ndarray] = []
    layer_seg_bins: list[list[np.ndarray]] = []
    mesh_seg_bins: list[np.ndarray] = []
    if surface_style in (*SHADED_STYLES, "flat"):
        layers.append(LobeContour2D(loops=outer_loops, phase="pos", z_depth=0.0))
    elif is_wireframe:
        outer_seg_bins = [_sample_esp_seg_bins(lp, esp_norm, crop, n_esp_bands, closed=True) for lp in outer_loops]
        layers.append(LobeContour2D(loops=outer_loops, phase="pos", z_depth=0.0))
        zf_c = crop.slice_of(rc.z_front)
        z_above = zf_c[hit_c]
        z_lo, z_hi = map(float, np.percentile(z_above, [2, 98])) if z_above.size else (0.0, 1.0)
        zf_sm = gaussian_blur_2d(extrapolate_outside_mask(zf_c, hit_c, 1.4, outside_value=z_lo), 0.9)
        z_norm = np.clip((zf_sm - z_lo) / max(z_hi - z_lo, 1e-6), 0.0, 1.0)
        if surface_style == "mesh":
            d_ratio = dens_max_sm / max(isovalue, 1e-12)
            dome = np.where(
                d_ratio >= 1.0,
                np.minimum(1.0, (d_ratio - 1.0) * 0.6) * (0.18 + 0.82 * z_norm),
                d_ratio - 1.0,
            )
            n_lines = max(6, int(surface_bands)) if surface_bands is not None else 18
            _, mesh_lines = extract_mesh_geometry(
                dome, 0.0, np.array([crop.r0, crop.c0], dtype=float), n_iso_levels=0, n_lines=n_lines, warp=0.14
            )
            mesh_seg_bins = [_sample_esp_seg_bins(pts, esp_norm, crop, n_esp_bands, closed=False) for pts in mesh_lines]
        else:
            n_rings = max(3, int(surface_bands)) if surface_bands is not None else 12
            for lps in extract_elevation_contours(
                zf_c,
                hit_c,
                crop,
                n_levels=n_rings,
                min_perimeter=MIN_LOOP_PERIMETER * 0.7,
                spacing=2.4,
                adaptive_tol=None,
                level_lo=0.06,
                level_hi=0.94,
            ):
                if lps:
                    layers.append(LobeContour2D(loops=lps, phase="pos", z_depth=0.0))
                    layer_seg_bins.append(
                        [_sample_esp_seg_bins(lp, esp_norm, crop, n_esp_bands, closed=True) for lp in lps]
                    )
    else:
        n_rings = max(2, int(surface_bands)) if surface_bands is not None else n_layers
        layers = extract_schematic_rings(
            dens_cube, dens_max_sm, outer_loops, isovalue, crop, n_rings, upper_dens=upper_dens
        )

    logger.debug(
        "Pure-SVG Ray-Cast ESP (%s): %d ESP bands, %d layers, %d mesh lines, ESP [%.4g, %.4g]",
        surface_style,
        len(esp_bands),
        len(layers),
        len(mesh_lines),
        esp_vmin,
        esp_vmax,
    )
    return ESPSurface(
        resolution=res,
        x_min=rc.x_min,
        x_max=rc.x_max,
        y_min=rc.y_min,
        y_max=rc.y_max,
        outer_loops=outer_loops,
        outer_seg_bins=outer_seg_bins,
        esp_bands=esp_bands,
        wire_palette=wire_palette,
        rim_bands=rim_bands,
        specular_bands=specular_bands,
        layers=layers,
        layer_seg_bins=layer_seg_bins,
        mesh_lines=mesh_lines,
        mesh_seg_bins=mesh_seg_bins,
        esp_vmin=esp_vmin,
        esp_vmax=esp_vmax,
        img_bounds=img_bounds,
        surface_style=surface_style,
        base_color=base_color,
        palette=palette,
        z_depth=z_depth,
    )


def prime_esp_cache(
    dens_cube: CubeData,
    esp_cube: CubeData,
    params: ESPParams,
    config: RenderConfig,
    cache: dict,
) -> None:
    """Populate rotation-invariant ESP range and schematic upper density once per cube."""
    dens_r = prepare_cube(dens_cube, params.isovalue)
    esp_r = prepare_cube(esp_cube)
    if config.surface_style in SCHEMATIC_STYLES and "_upper_dens" not in cache:
        cache["_upper_dens"] = schematic_upper_density(dens_r, params.isovalue)
    if config.cmap_range is None and "_esp_range" not in cache:
        iso_range = esp_isosurface_range(dens_r, esp_r, params.isovalue, symm=config.cmap_symm)
        if iso_range is not None:
            cache["_esp_range"] = iso_range


def recompute_esp(
    graph: nx.Graph,
    config: RenderConfig,
    params: ESPParams,
    dens_cube: CubeData,
    esp_cube: CubeData,
    surface_opacity: float,
    _cache: dict,
    *,
    _pose: RigidTransform | None = None,
) -> None:
    """Recompute pure-vector ray-cast ESP surface for one GIF rotation frame."""
    from xyzrender.colors import DEFAULT_ESP_PALETTE, fog_target

    rot, atom_centroid, target_centroid, fixed_bounds = cube_frame_bounds(dens_cube, graph, _cache, _pose)
    prime_esp_cache(dens_cube, esp_cube, params, config, _cache)
    esp_range = config.cmap_range if config.cmap_range is not None else _cache.get("_esp_range")
    config.esp_surface = build_esp_surface(
        dens_cube,
        esp_cube,
        params,
        palette=config.cmap_palette or params.palette or DEFAULT_ESP_PALETTE,
        rot=rot,
        atom_centroid=atom_centroid,
        target_centroid=target_centroid,
        atom_pos=_graph_real_positions(graph),
        fixed_bounds=fixed_bounds,
        esp_range=esp_range,
        esp_symm=config.cmap_symm and esp_range is None,
        fog_strength=config.fog_strength if config.fog else 0.0,
        fog_col=fog_target(config.background, config.fog_color),
        surface_opacity=surface_opacity,
        surface_style=config.surface_style,
        surface_bands=config.surface_bands,
        surface_gradient_strength=config.surface_gradient_strength,
        upper_dens=_cache.get("_upper_dens"),
    )
    config.surface_opacity = surface_opacity


def _bucket_colored_curve(
    pts: np.ndarray,
    seg_bins: np.ndarray,
    esp: ESPSurface,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
    buckets: list[list[str]],
    *,
    closed: bool,
    dot_spacing: float = 0.0,
) -> None:
    """Append C1-smooth cubic Bezier (or dot) subpaths into colour-bin *buckets*."""
    n = len(pts)
    n_buckets = len(buckets)
    if n < 2 or len(seg_bins) == 0 or n_buckets == 0:
        return
    sx, sy = grid_to_svg_coords(pts, esp, scale, cx, cy, canvas_w, canvas_h)
    max_b = n_buckets - 1

    if dot_spacing > 0:
        xs = np.append(sx, sx[0]) if closed else sx
        ys = np.append(sy, sy[0]) if closed else sy
        dx = np.diff(xs)
        dy = np.diff(ys)
        seg_len = np.hypot(dx, dy)
        total = float(seg_len.sum())
        if total < 1e-3:
            return
        n_dots = max(2, round(total / dot_spacing))
        targets = np.linspace(0.0, total, n_dots, endpoint=not closed)
        cum = np.empty(len(seg_len) + 1)
        cum[0] = 0.0
        np.cumsum(seg_len, out=cum[1:])
        idx = np.clip(np.searchsorted(cum[1:], targets, side="right"), 0, len(seg_len) - 1)
        slen = seg_len[idx]
        t = np.where(slen > 1e-9, (targets - cum[idx]) / np.where(slen > 1e-9, slen, 1.0), 0.0)
        px = xs[idx] + t * dx[idx]
        py = ys[idx] + t * dy[idx]
        bins = np.clip(seg_bins[np.minimum(idx, len(seg_bins) - 1)], 0, max_b)
        for x_i, y_i, b_i in zip(px.tolist(), py.tolist(), bins.tolist(), strict=False):
            buckets[b_i].append(f"M{fmt_coord(x_i)} {fmt_coord(y_i)}h.1")
        return

    p1x, p1y, cp1x, cp1y, cp2x, cp2y, p2x, p2y = catmull_rom_controls(sx, sy, closed=closed)
    n_seg = min(len(p1x), len(seg_bins))
    prev_b = -1
    cur_parts: list[str] = []
    for i in range(n_seg):
        b = min(max(int(seg_bins[i]), 0), max_b)
        seg_str = (
            f"{fmt_coord(float(cp1x[i]))} {fmt_coord(float(cp1y[i]))} "
            f"{fmt_coord(float(cp2x[i]))} {fmt_coord(float(cp2y[i]))} "
            f"{fmt_coord(float(p2x[i]))} {fmt_coord(float(p2y[i]))}"
        )
        if b == prev_b:
            cur_parts.append(seg_str)
        else:
            if cur_parts and prev_b >= 0:
                buckets[prev_b].append(" ".join(cur_parts))
            prev_b = b
            cur_parts = [f"M{fmt_coord(float(p1x[i]))} {fmt_coord(float(p1y[i]))}C{seg_str}"]
    if cur_parts and prev_b >= 0:
        buckets[prev_b].append(" ".join(cur_parts))


def esp_surface_svg(
    esp: ESPSurface,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
    surface_opacity: float = 1.0,
    *,
    stroke_width: float = 1.5,
    mesh_inner_width: float = 0.8,
    outline_width: float = 0.0,
    outline_color: str = "#000000",
    clip_id: str | None = None,
) -> list[str]:
    """Render pure-vector scalar-mapped surface as SVG 1.0 ``<path>`` + ``<clipPath>`` elements."""
    if not esp.outer_loops:
        return []
    d_outer = combined_path_d(esp.outer_loops, esp, scale, cx, cy, canvas_w, canvas_h)
    if not d_outer:
        return []
    cid_base = clip_id or f"esp_{next(_ESP_CLIP_SEQ)}"

    if esp.surface_style in WIREFRAME_STYLES:
        opacity = min(1.0, surface_opacity)
        is_dot = esp.surface_style == "dot"
        is_mesh = esp.surface_style == "mesh"
        outer_sw = stroke_width * (1.2 if is_dot else 1.15)
        inner_sw = mesh_inner_width * (1.8 if is_dot else (1.1 if is_mesh else 1.25))
        dot_sp = max(2.5, outer_sw * 2.2) if is_dot else 0.0
        inner_w = f"{inner_sw:.2f}"
        outer_w = f"{outer_sw:.2f}"

        n_bins = max(len(esp.wire_palette), 1)
        inner_buckets: list[list[str]] = [[] for _ in range(n_bins)]
        outer_buckets: list[list[str]] = [[] for _ in range(n_bins)]
        for lp, sb in zip(esp.outer_loops, esp.outer_seg_bins, strict=False):
            _bucket_colored_curve(
                lp, sb, esp, scale, cx, cy, canvas_w, canvas_h, outer_buckets, closed=True, dot_spacing=dot_sp
            )
        if is_mesh:
            for pts, sb in zip(esp.mesh_lines, esp.mesh_seg_bins, strict=False):
                _bucket_colored_curve(
                    pts, sb, esp, scale, cx, cy, canvas_w, canvas_h, inner_buckets, closed=False, dot_spacing=0.0
                )
        else:
            for layer, lp_bins in zip(esp.layers[1:], esp.layer_seg_bins, strict=False):
                for lp, sb in zip(layer.loops, lp_bins, strict=False):
                    _bucket_colored_curve(
                        lp, sb, esp, scale, cx, cy, canvas_w, canvas_h, inner_buckets, closed=True, dot_spacing=dot_sp
                    )

        cid = f"{cid_base}_wire"
        cap = ' stroke-linecap="round"'
        lines: list[str] = [
            "  <defs>",
            f'    <clipPath id="{cid}"><path d="{d_outer}" clip-rule="evenodd"/></clipPath>',
            "  </defs>",
            f'  <g opacity="{opacity:.3f}">',
            f'    <g clip-path="url(#{cid})">',
        ]
        for b_idx, parts in enumerate(inner_buckets):
            if parts:
                col = esp.wire_palette[b_idx] if b_idx < len(esp.wire_palette) else esp.base_color
                lines.append(
                    f'      <path d="{" ".join(parts)}" fill="none" stroke="{col}" stroke-width="{inner_w}"{cap}/>'
                )
        lines.append("    </g>")
        for b_idx, parts in enumerate(outer_buckets):
            if parts:
                col = esp.wire_palette[b_idx] if b_idx < len(esp.wire_palette) else esp.base_color
                lines.append(
                    f'      <path d="{" ".join(parts)}" fill="none" stroke="{col}" stroke-width="{outer_w}"{cap}/>'
                )
        lines.append("  </g>")
        return lines

    field_paths = scalar_bands_svg(d_outer, esp.base_color, esp.esp_bands, esp, scale, cx, cy, canvas_w, canvas_h)
    shade_paths = neutral_shade_svg(esp.rim_bands, esp.specular_bands, esp, scale, cx, cy, canvas_w, canvas_h)

    if esp.surface_style in (*SHADED_STYLES, "flat"):
        return render_clipped_bands_svg(
            d_outer,
            f"{cid_base}_outer",
            min(1.0, surface_opacity),
            [*field_paths, *shade_paths],
            outline_width=outline_width,
            outline_color=outline_color,
        )

    if not esp.layers:
        return []
    n = len(esp.layers)
    per_layer = min(1.0, surface_opacity) / n
    field_id = f"{cid_base}_vec"
    lines = ["  <defs>", f'    <g id="{field_id}" fill-rule="evenodd" stroke="none">', *field_paths, "    </g>"]
    clip_ids: list[str] = []
    for i, lobe in enumerate(esp.layers):
        d = combined_path_d(lobe.loops, esp, scale, cx, cy, canvas_w, canvas_h)
        if d:
            cid = f"{cid_base}_{i}"
            clip_ids.append(cid)
            lines.extend(
                [f'    <clipPath id="{cid}">', f'      <path d="{d}" clip-rule="evenodd"/>', "    </clipPath>"]
            )
    lines.append("  </defs>")
    for cid in clip_ids:
        lines.extend(
            [
                f'  <g opacity="{per_layer:.3f}">',
                f'    <g clip-path="url(#{cid})">',
                f'      <use href="#{field_id}"/>',
                "    </g>",
                "  </g>",
            ]
        )
    if outline_width > 0:
        lines.append(
            outline_path_svg(d_outer, outline_width, outline_color, indent="  ", opacity=min(1.0, surface_opacity))
        )
    return lines


# ---------------------------------------------------------------------------
# 3. Bipolar Molecular Orbitals (--mo / bipolar --cube)
# ---------------------------------------------------------------------------


def find_3d_lobes(grid_3d: np.ndarray, isovalue: float, steps: np.ndarray | None = None) -> list[Lobe3D]:
    """Find connected 3D orbital lobes at ±isovalue via shared flat-index 3D BFS."""
    if steps is not None:
        voxel_vol = abs(float(np.linalg.det(steps)))
        min_cells = max(2, int(MIN_LOBE_VOLUME_BOHR3 / voxel_vol + 0.5))
    else:
        min_cells = 5
    lobes: list[Lobe3D] = []
    for phase in ("pos", "neg"):
        mask = grid_3d >= isovalue if phase == "pos" else grid_3d <= -isovalue
        for comp in connected_components_3d_flat(mask, min_cells=min_cells):
            lobes.append(Lobe3D(flat_indices=comp, phase=phase))
    logger.debug("Found %d 3D lobes at isovalue %.4g", len(lobes), isovalue)
    return lobes


def build_mo_contours(
    cube: CubeData,
    params: MOParams,
    *,
    rot: np.ndarray | None = None,
    atom_centroid: np.ndarray | None = None,
    target_centroid: np.ndarray | None = None,
    resolution: int | None = None,
    lobes_3d: list[Lobe3D] | None = None,
    lobe_pos_list: list[np.ndarray] | None = None,
    lobe_batch: MOLobeBatch | None = None,
    fixed_bounds: tuple[float, float, float, float] | None = None,
    surface_style: str = "banded",
    surface_bands: int | None = None,
    surface_gradient_strength: float = 1.25,
) -> SurfaceContours:
    """Build bipolar MO contours via single-pass batched 3D DDA ray-casting."""
    isovalue = params.isovalue
    if lobes_3d is None and lobe_batch is None:
        cube = prepare_cube(cube, isovalue)
    pos_color = resolve_color(params.pos_color)
    neg_color = resolve_color(params.neg_color)

    if lobes_3d is None:
        lobes_3d = find_3d_lobes(cube.grid_data, isovalue, steps=cube.steps)
    if not lobes_3d:
        x_min, x_max, y_min, y_max = fixed_bounds if fixed_bounds is not None else (0.0, 0.0, 0.0, 0.0)
        logger.warning("No MO contours at isovalue %.4g — try a smaller value with --iso", isovalue)
        return MOContours(
            lobes=[],
            resolution=0,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            pos_color=pos_color,
            neg_color=neg_color,
        )

    batch = (
        lobe_batch
        if lobe_batch is not None
        else prepare_mo_lobe_batch(cube, isovalue, [lb.flat_indices for lb in lobes_3d], [lb.phase for lb in lobes_3d])
    )
    bounds = _square_lobe_bounds(batch, fixed_bounds, rot, atom_centroid, target_centroid, pad_min=0.4)
    if bounds is None:
        logger.warning("No MO contours at isovalue %.4g — try a smaller value with --iso", isovalue)
        return MOContours(lobes=[], resolution=0, pos_color=pos_color, neg_color=neg_color)

    ray_res = resolution if resolution is not None else 120
    lobe_contours, (lx0, lx1, ly0, ly1) = _raycast_and_contour_lobes(
        cube,
        lobes_3d,
        batch,
        isovalue,
        bounds,
        ray_res=ray_res,
        rot=rot,
        atom_centroid=atom_centroid,
        target_centroid=target_centroid,
        lobe_pos_list=lobe_pos_list,
        surface_style=surface_style,
        surface_bands=surface_bands,
        surface_gradient_strength=surface_gradient_strength,
        outer_blur=_MO_OUTER_BLUR,
        min_perimeter=8.0,
        outer_spacing=2.2,
        band_min_perimeter=5.0,
        blur_sigma=0.9,
        wire_defaults=(10, 5, 16, 6),
    )
    total_loops = sum(len(lc.loops) for lc in lobe_contours)
    if total_loops == 0:
        logger.warning("No MO contours at isovalue %.4g — try a smaller value with --iso", isovalue)
    logger.debug("MO contours: %d lobes (%d loops total, isovalue=%.4g)", len(lobe_contours), total_loops, isovalue)
    x_min, x_max, y_min, y_max = bounds
    return MOContours(
        lobes=lobe_contours,
        resolution=ray_res,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        pos_color=pos_color,
        neg_color=neg_color,
        lobe_x_min=lx0,
        lobe_x_max=lx1,
        lobe_y_min=ly0,
        lobe_y_max=ly1,
    )


def mo_lobe_svg_items(
    mo: SurfaceContours,
    surface_opacity: float,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
    *,
    surface_style: str = "banded",
    stroke_width: float = 1.5,
    mesh_inner_width: float = 0.8,
    outline_width: float = 0.0,
    outline_color: str = "#000000",
    atom_pos: np.ndarray | None = None,
    atom_radii: np.ndarray | None = None,
    fog_enabled: bool = False,
    fog_strength: float = 0.0,
    fog_col: Color | None = None,
    fog_z_front: float = 0.0,
    fog_z_range: float = 1.0,
    config: RenderConfig | None = None,
) -> list[tuple[float, list[str]]]:
    """Return per-lobe ``(queue_z, svg_lines)`` items for z-interleaved MO rendering."""
    fog_params = (fog_strength, fog_col, fog_z_front, fog_z_range) if (fog_enabled and fog_col is not None) else None
    return _render_lobe_svg_items(
        mo,
        surface_opacity,
        scale,
        cx,
        cy,
        canvas_w,
        canvas_h,
        color_for_lobe=lambda lb: mo.pos_color if lb.phase == "pos" else mo.neg_color,
        clip_prefix="mo_clip_",
        surface_style=surface_style,
        stroke_width=stroke_width,
        mesh_inner_width=mesh_inner_width,
        outline_width=outline_width,
        outline_color=outline_color,
        atom_pos=atom_pos,
        atom_radii=atom_radii,
        fog_params=fog_params,
        config=config,
    )


_WORKER_LOBE_BATCHES: dict[tuple[int, int, float], tuple[weakref.ref[CubeData], MOLobeBatch]] = {}


def _get_mo_lobe_batch(cube: CubeData, isovalue: float, lobes_3d: list[Lobe3D]) -> MOLobeBatch:
    """Lazily build and cache multi-lobe ownership/halo tables per worker process."""
    key = (id(cube), id(cube.grid_data), float(isovalue))
    cached = weak_cube_cache_get(_WORKER_LOBE_BATCHES, key, cube)
    if cached is not None:
        return cached
    batch = prepare_mo_lobe_batch(cube, isovalue, [lb.flat_indices for lb in lobes_3d], [lb.phase for lb in lobes_3d])
    weak_cube_cache_put(_WORKER_LOBE_BATCHES, key, cube, batch, max_entries=4)
    return batch


def prime_mo_cache(cube: CubeData, isovalue: float, cache: dict) -> None:
    """Populate compact 3D lobe indices and voxel coordinates once per cube."""
    if "lobes_3d" not in cache:
        cube_r = prepare_cube(cube, isovalue)
        lobes = find_3d_lobes(cube_r.grid_data, isovalue, steps=cube_r.steps)
        cache["lobes_3d"] = lobes
        cache["lobe_pos_list"] = [voxel_positions_ang(cube_r, lb.flat_indices) for lb in lobes]


def recompute_mo(
    graph: nx.Graph,
    config: RenderConfig,
    params: MOParams,
    cube: CubeData,
    surface_opacity: float,
    _cache: dict,
    *,
    _pose: RigidTransform | None = None,
) -> None:
    """Recompute MO contours for the current graph orientation (GIF frames)."""
    prime_mo_cache(cube, params.isovalue, _cache)
    cube_r = prepare_cube(cube, params.isovalue)
    rot, atom_centroid, target_centroid, fixed_bounds = cube_frame_bounds(cube_r, graph, _cache, _pose)
    config.mo_contours = build_mo_contours(
        cube_r,
        params,
        rot=rot,
        atom_centroid=atom_centroid,
        target_centroid=target_centroid,
        lobes_3d=_cache["lobes_3d"],
        lobe_pos_list=_cache.get("lobe_pos_list"),
        lobe_batch=_get_mo_lobe_batch(cube_r, params.isovalue, _cache["lobes_3d"]),
        fixed_bounds=fixed_bounds,
        surface_style=config.surface_style,
        surface_bands=config.surface_bands,
        surface_gradient_strength=config.surface_gradient_strength,
    )
    config.surface_opacity = surface_opacity


# ---------------------------------------------------------------------------
# 4. Non-Covalent Interaction Surfaces (--nci-surf: NCIPLOT RDG & Multiwfn IGMH)
# ---------------------------------------------------------------------------

NCI_COLORMAP: list[tuple[float, str]] = [
    (0.00, "midnightblue"),  # strong attractive (H-bond)
    (0.50, "limegreen"),  # weak / vdW contact
    (1.00, "maroon"),  # steric repulsion
]

_NCI_VMIN: float = -0.5
_NCI_VMAX: float = +0.5
_SURFACE_MODE_AUTO = "auto"
_SURFACE_MODE_LOW = "low_field"
_SURFACE_MODE_HIGH = "high_field"
_DEFAULT_LOW_ISOVALUE = 0.3
_DEFAULT_HIGH_ISOVALUE = 0.005
_NEAR_ZERO_FLOOR = 0.01


def _build_nci_lut(stops: list[tuple[float, str]]) -> np.ndarray:
    """Build a 256-entry RGB LUT from NCI's colour-stop definition."""
    color_stops = [Color.from_str(name) for _, name in stops]
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        t = i / 255.0
        for j in range(len(color_stops) - 1):
            c0, c1 = color_stops[j], color_stops[j + 1]
            t0, t1 = j / (len(color_stops) - 1), (j + 1) / (len(color_stops) - 1)
            if t <= t1:
                s = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
                lut[i] = (int(c0.r + s * (c1.r - c0.r)), int(c0.g + s * (c1.g - c0.g)), int(c0.b + s * (c1.b - c0.b)))
                break
        else:
            c = color_stops[-1]
            lut[i] = (c.r, c.g, c.b)
    return lut


_NCI_LUT = _build_nci_lut(NCI_COLORMAP)


def _nci_lut_hex_t(t: float) -> str:
    idx = int(max(0.0, min(1.0, t)) * 255)
    return f"#{int(_NCI_LUT[idx, 0]):02x}{int(_NCI_LUT[idx, 1]):02x}{int(_NCI_LUT[idx, 2]):02x}"


def _nci_colormap_hex(value: float, vmin: float = _NCI_VMIN, vmax: float = _NCI_VMAX) -> str:
    span = vmax - vmin
    return _nci_lut_hex_t(0.5 if span <= 0.0 else (value - vmin) / span)


@dataclass
class NCIContours:
    """Pre-computed pure-vector NCI contour data ready for SVG rendering."""

    lobes: list[LobeContour2D] = field(default_factory=list)
    resolution: int = 0
    x_min: float = 0.0
    x_max: float = 0.0
    y_min: float = 0.0
    y_max: float = 0.0
    color: str = "#228b22"
    lobe_x_min: float | None = None
    lobe_x_max: float | None = None
    lobe_y_min: float | None = None
    lobe_y_max: float | None = None


def _validate_surface_cube_compatibility(color_cube: CubeData, surface_cube: CubeData) -> None:
    if color_cube.grid_shape != surface_cube.grid_shape:
        raise ValueError("Color cube and interaction surface cube must share the same grid shape")
    if not np.allclose(color_cube.origin, surface_cube.origin, atol=1e-6):
        raise ValueError("Color cube and interaction surface cube must share the same grid origin")
    if not np.allclose(color_cube.steps, surface_cube.steps, atol=1e-6):
        raise ValueError("Color cube and interaction surface cube must share the same grid step vectors")


def classify_surface_field(surface_data: np.ndarray) -> str:
    """Classify a surface cube as ``"low_field"`` (NCIPLOT RDG) or ``"high_field"`` (IGMH δg)."""
    finite = surface_data[np.isfinite(surface_data)]
    if finite.size == 0 or np.isclose(float(np.max(finite)), 0.0):
        return _SURFACE_MODE_LOW
    return _SURFACE_MODE_LOW if float(np.percentile(finite, 5)) >= _NEAR_ZERO_FLOOR else _SURFACE_MODE_HIGH


def resolve_nci_mode_and_iso(
    grad_data: np.ndarray,
    isovalue: float,
    *,
    surface_mode: str = _SURFACE_MODE_AUTO,
    iso_was_explicit: bool = False,
) -> tuple[str, float]:
    """Resolve ``surface_mode`` and effective isovalue for an NCI/IGMH cube."""
    mode = classify_surface_field(grad_data) if surface_mode == _SURFACE_MODE_AUTO else surface_mode
    if mode not in (_SURFACE_MODE_LOW, _SURFACE_MODE_HIGH):
        raise ValueError(f"Unknown surface mode: {mode!r}")
    if not iso_was_explicit and mode == _SURFACE_MODE_HIGH and np.isclose(isovalue, _DEFAULT_LOW_ISOVALUE):
        logger.info(
            "High-field surface detected; using isovalue %.4g instead of low-field default %.4g",
            _DEFAULT_HIGH_ISOVALUE,
            _DEFAULT_LOW_ISOVALUE,
        )
        isovalue = _DEFAULT_HIGH_ISOVALUE
    return mode, float(isovalue)


def build_nci_field_cube(
    grad_cube: CubeData,
    dens_cube: CubeData,
    isovalue: float,
    *,
    surface_mode: str,
    dens_cutoff: float | None = None,
) -> CubeData:
    """Transform NCIPLOT/IGMH scalar data into a smooth positive-inside float32 field."""
    g32 = np.asarray(grad_cube.grid_data, dtype=np.float32)
    iso32 = np.float32(max(float(isovalue), 1e-12))
    if surface_mode == _SURFACE_MODE_LOW:
        two_iso = np.float32(2.0 * float(iso32))
        field_3d = two_iso - np.minimum(g32, two_iso)
    elif surface_mode == _SURFACE_MODE_HIGH:
        field_3d = np.maximum(g32, np.float32(0.0))
    else:
        raise ValueError(f"Unknown surface mode: {surface_mode!r}")
    if dens_cutoff is not None:
        d32 = np.asarray(dens_cube.grid_data, dtype=np.float32)
        field_3d = np.where(np.abs(d32) <= np.float32(dens_cutoff), field_3d, np.float32(0.0))
    return CubeData(
        atoms=grad_cube.atoms,
        origin=grad_cube.origin,
        steps=grad_cube.steps,
        grid_shape=grad_cube.grid_shape,
        grid_data=np.ascontiguousarray(field_3d, dtype=np.float32),
        mo_index=None,
    )


def _prepare_nci_cubes(
    grad_cube: CubeData,
    dens_cube: CubeData,
    isovalue: float,
    *,
    surface_mode: str,
    dens_cutoff: float | None = None,
) -> tuple[CubeData, CubeData]:
    """Build normalized positive-inside NCI field cube and refine both cubes along the exact same axes."""
    raw_field = build_nci_field_cube(grad_cube, dens_cube, isovalue, surface_mode=surface_mode, dens_cutoff=dens_cutoff)
    field_cube = refine_coarse_cube(raw_field)
    refined_axes = tuple(ax for ax in range(3) if field_cube.grid_shape[ax] != grad_cube.grid_shape[ax])
    dens_r = refine_coarse_cube(dens_cube, axes=refined_axes) if refined_axes else dens_cube
    return field_cube, dens_r


def find_nci_regions(
    grad_data: np.ndarray,
    steps: np.ndarray,
    isovalue: float = 0.3,
    *,
    mode: str = _SURFACE_MODE_LOW,
    dens_data: np.ndarray | None = None,
    dens_cutoff: float | None = None,
) -> list[Lobe3D]:
    """Find connected 3D interaction regions via shared 26-connected flat-index BFS."""
    voxel_vol = abs(float(np.linalg.det(steps)))
    min_cells = max(2, int(_NCI_MIN_REGION_VOLUME_BOHR3 / voxel_vol + 0.5))
    if mode == _SURFACE_MODE_AUTO:
        mode = classify_surface_field(grad_data)
    if mode == _SURFACE_MODE_LOW:
        mask = grad_data < isovalue
    elif mode == _SURFACE_MODE_HIGH:
        mask = grad_data > isovalue
    else:
        raise ValueError(f"Unknown surface mode: {mode!r}")
    if dens_data is not None and dens_cutoff is not None:
        mask = mask & (np.abs(dens_data) <= dens_cutoff)
    regions = [
        Lobe3D(flat_indices=comp, phase="pos")
        for comp in connected_components_3d_flat(mask, min_cells=min_cells, connectivity=26)
    ]
    logger.debug("Found %d interaction regions at isovalue %.4g (mode=%s)", len(regions), isovalue, mode)
    return regions


def _auto_nci_color_range(regions_3d: list[Lobe3D], dens_flat: np.ndarray) -> tuple[float, float]:
    if not regions_3d:
        return _NCI_VMIN, _NCI_VMAX
    all_vals = np.concatenate([dens_flat[r.flat_indices] for r in regions_3d])
    p = max(abs(float(np.percentile(all_vals, 2))), abs(float(np.percentile(all_vals, 98))), 0.01)
    return -p, +p


def build_nci_contours(
    grad_cube: CubeData,
    dens_cube: CubeData,
    params: NCIParams,
    *,
    rot: np.ndarray | None = None,
    atom_centroid: np.ndarray | None = None,
    target_centroid: np.ndarray | None = None,
    fixed_bounds: tuple[float, float, float, float] | None = None,
    regions_3d: list[Lobe3D] | None = None,
    field_cube: CubeData | None = None,
    lobe_batch: MOLobeBatch | None = None,
    lobe_pos_list: list[np.ndarray] | None = None,
    color_range: tuple[float, float] | None = None,
    surface_style: str = "banded",
    surface_bands: int | None = None,
    surface_gradient_strength: float = 1.25,
    surface_mode: str = _SURFACE_MODE_AUTO,
    iso_was_explicit: bool = False,
) -> NCIContours:
    """Build pure-vector NCI/IGMH contour data via single-pass batched 3D DDA ray-casting."""
    from xyzrender.config import _VALID_NCI_MODES

    _validate_surface_cube_compatibility(dens_cube, field_cube if field_cube is not None else grad_cube)
    surface_mode, isovalue = resolve_nci_mode_and_iso(
        grad_cube.grid_data, params.isovalue, surface_mode=surface_mode, iso_was_explicit=iso_was_explicit
    )
    color = resolve_color(params.color)
    color_mode = params.color_mode
    if color_mode not in _VALID_NCI_MODES:
        msg = f"Unknown nci color_mode: {color_mode!r} (expected {', '.join(repr(m) for m in _VALID_NCI_MODES)})"
        raise ValueError(msg)

    if regions_3d is None and field_cube is None:
        field_cube, dens_cube = _prepare_nci_cubes(
            grad_cube, dens_cube, isovalue, surface_mode=surface_mode, dens_cutoff=params.dens_cutoff
        )
        regions_3d = find_nci_regions(
            field_cube.grid_data, field_cube.steps, isovalue=isovalue, mode=_SURFACE_MODE_HIGH
        )
    elif regions_3d is None:
        assert field_cube is not None
        regions_3d = find_nci_regions(
            field_cube.grid_data, field_cube.steps, isovalue=isovalue, mode=_SURFACE_MODE_HIGH
        )

    if not regions_3d:
        x_min, x_max, y_min, y_max = fixed_bounds if fixed_bounds is not None else (0.0, 0.0, 0.0, 0.0)
        logger.warning(
            "No interaction patches found at isovalue %.4g (mode=%s) — try adjusting --iso", isovalue, surface_mode
        )
        return NCIContours(resolution=0, x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, color=color)

    if field_cube is None:
        field_cube = build_nci_field_cube(
            grad_cube, dens_cube, isovalue, surface_mode=surface_mode, dens_cutoff=params.dens_cutoff
        )
    batch = (
        lobe_batch
        if lobe_batch is not None
        else prepare_mo_lobe_batch(
            field_cube, isovalue, [r.flat_indices for r in regions_3d], ["pos"] * len(regions_3d)
        )
    )
    bounds = _square_lobe_bounds(batch, fixed_bounds, rot, atom_centroid, target_centroid, pad_min=0.5)
    if bounds is None:
        logger.warning(
            "No interaction patches found at isovalue %.4g (mode=%s) — try adjusting --iso", isovalue, surface_mode
        )
        return NCIContours(resolution=0, color=color)

    ray_res = 180 if fixed_bounds is None else 170
    use_dens_color = color_mode in ("mapped", "avg")
    dens_flat = dens_cube.grid_data.ravel() if use_dens_color else None
    if color_range is not None:
        vmin, vmax = color_range
    elif use_dens_color and dens_flat is not None:
        vmin, vmax = _auto_nci_color_range(regions_3d, dens_flat)
    else:
        vmin, vmax = _NCI_VMIN, _NCI_VMAX

    is_wire = surface_style in WIREFRAME_STYLES
    is_mapped = color_mode == "mapped" and not is_wire
    want_shade = surface_style in SHADED_STYLES and surface_gradient_strength > 0

    def _color_nci_lobe(_idx: int, region: Lobe3D, rc: CubeRaycast2D, lc: LobeContour2D) -> None:
        if use_dens_color and dens_flat is not None:
            lc.lobe_color = _nci_colormap_hex(float(dens_flat[region.flat_indices].mean()), vmin, vmax)
        if is_mapped:
            _extract_lobe_scalar_and_shade(
                lc,
                rc,
                vmin,
                vmax,
                _nci_lut_hex_t,
                surface_style=surface_style,
                surface_bands=surface_bands,
                want_shade=want_shade,
                surface_gradient_strength=surface_gradient_strength,
                min_perimeter=_NCI_MIN_PERIMETER,
            )

    lobe_contours, (lx0, lx1, ly0, ly1) = _raycast_and_contour_lobes(
        field_cube,
        regions_3d,
        batch,
        isovalue,
        bounds,
        ray_res=ray_res,
        rot=rot,
        atom_centroid=atom_centroid,
        target_centroid=target_centroid,
        lobe_pos_list=lobe_pos_list,
        surface_style=surface_style,
        surface_bands=surface_bands,
        surface_gradient_strength=surface_gradient_strength,
        outer_blur=_NCI_OUTER_BLUR,
        min_perimeter=_NCI_MIN_PERIMETER,
        outer_spacing=1.6,
        band_min_perimeter=_NCI_MIN_PERIMETER,
        blur_sigma=0.8,
        wire_defaults=(6, 3, 10, 4),
        esp_cube=dens_cube if is_mapped else None,
        shaded_lobes=not is_mapped,
        post_lobe=_color_nci_lobe,
    )
    x_min, x_max, y_min, y_max = bounds
    return NCIContours(
        lobes=lobe_contours,
        resolution=ray_res,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        color=color,
        lobe_x_min=lx0,
        lobe_x_max=lx1,
        lobe_y_min=ly0,
        lobe_y_max=ly1,
    )


_WORKER_NCI_DATA: dict[
    tuple,
    tuple[weakref.ref[CubeData], tuple[weakref.ref[CubeData], CubeData, CubeData, MOLobeBatch | None]],
] = {}


def _get_nci_worker_data(
    grad_cube: CubeData,
    dens_cube: CubeData,
    isovalue: float,
    *,
    surface_mode: str,
    dens_cutoff: float | None,
    regions: list[Lobe3D],
) -> tuple[CubeData, CubeData, MOLobeBatch | None]:
    """Lazily build and cache refined NCI cubes + DDA batch per worker process."""
    key = (
        id(grad_cube),
        id(grad_cube.grid_data),
        id(dens_cube),
        id(dens_cube.grid_data),
        surface_mode,
        float(isovalue),
        dens_cutoff,
    )
    entry = weak_cube_cache_get(_WORKER_NCI_DATA, key, grad_cube)
    if entry is not None and entry[0]() is dens_cube:
        return entry[1], entry[2], entry[3]
    field_cube, dens_r = _prepare_nci_cubes(
        grad_cube, dens_cube, isovalue, surface_mode=surface_mode, dens_cutoff=dens_cutoff
    )
    batch = (
        prepare_mo_lobe_batch(field_cube, isovalue, [r.flat_indices for r in regions], ["pos"] * len(regions))
        if regions
        else None
    )
    weak_cube_cache_put(
        _WORKER_NCI_DATA, key, grad_cube, (weakref.ref(dens_cube), field_cube, dens_r, batch), max_entries=4
    )
    weakref.finalize(dens_cube, _WORKER_NCI_DATA.pop, key, None)
    return field_cube, dens_r, batch


def prime_nci_cache(
    dens_cube: CubeData,
    grad_cube: CubeData,
    params: NCIParams,
    cache: dict,
    *,
    surface_mode: str = _SURFACE_MODE_AUTO,
    iso_was_explicit: bool = False,
) -> None:
    """Populate compact rotation-invariant 3D NCI region indices and colour bounds once per cube."""
    if "nci_regions" in cache:
        return
    _validate_surface_cube_compatibility(dens_cube, grad_cube)
    mode, isovalue = resolve_nci_mode_and_iso(
        grad_cube.grid_data, params.isovalue, surface_mode=surface_mode, iso_was_explicit=iso_was_explicit
    )
    field_cube, dens_r = _prepare_nci_cubes(
        grad_cube, dens_cube, isovalue, surface_mode=mode, dens_cutoff=params.dens_cutoff
    )
    regions = find_nci_regions(field_cube.grid_data, field_cube.steps, isovalue=isovalue, mode=_SURFACE_MODE_HIGH)
    cache["nci_mode"] = mode
    cache["nci_iso"] = isovalue
    cache["nci_regions"] = regions
    cache["nci_lobe_pos_list"] = [voxel_positions_ang(field_cube, r.flat_indices) for r in regions]
    cache["nci_color_range"] = (
        _auto_nci_color_range(regions, dens_r.grid_data.ravel()) if regions else (_NCI_VMIN, _NCI_VMAX)
    )


def recompute_nci(
    graph: nx.Graph,
    cfg: RenderConfig,
    params: NCIParams,
    dens_cube: CubeData,
    grad_cube: CubeData,
    surface_opacity: float,
    cache: dict,
    *,
    iso_was_explicit: bool = False,
    _pose: RigidTransform | None = None,
) -> None:
    """Recompute NCI contours for a rotated GIF frame using the shared run cache."""
    prime_nci_cache(dens_cube, grad_cube, params, cache, iso_was_explicit=iso_was_explicit)
    rot, atom_centroid, target_centroid, fixed_bounds = cube_frame_bounds(dens_cube, graph, cache, _pose)
    regions: list[Lobe3D] = cache["nci_regions"]
    resolved_params = replace(params, isovalue=cache["nci_iso"])
    if regions:
        field_cube, dens_r, batch = _get_nci_worker_data(
            grad_cube,
            dens_cube,
            cache["nci_iso"],
            surface_mode=cache["nci_mode"],
            dens_cutoff=params.dens_cutoff,
            regions=regions,
        )
    else:
        field_cube, dens_r, batch = None, dens_cube, None
    cfg.nci_contours = build_nci_contours(
        grad_cube,
        dens_r,
        resolved_params,
        rot=rot,
        atom_centroid=atom_centroid,
        target_centroid=target_centroid,
        fixed_bounds=fixed_bounds,
        regions_3d=regions,
        field_cube=field_cube,
        lobe_batch=batch,
        lobe_pos_list=cache["nci_lobe_pos_list"],
        color_range=cache["nci_color_range"],
        surface_style=cfg.surface_style,
        surface_bands=cfg.surface_bands,
        surface_gradient_strength=cfg.surface_gradient_strength,
        surface_mode=cache["nci_mode"],
        iso_was_explicit=True,
    )
    cfg.surface_opacity = surface_opacity


def nci_lobe_svg_items(
    nci: NCIContours,
    surface_opacity: float,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
    *,
    surface_style: str = "banded",
    stroke_width: float = 1.5,
    mesh_inner_width: float = 0.8,
    outline_width: float = 0.0,
    outline_color: str = "#000000",
    atom_pos: np.ndarray | None = None,
    atom_radii: np.ndarray | None = None,
    config: RenderConfig | None = None,
) -> list[tuple[float, list[str]]]:
    """Return per-lobe ``(queue_z, svg_lines)`` items for z-interleaved NCI rendering."""
    return _render_lobe_svg_items(
        nci,
        surface_opacity,
        scale,
        cx,
        cy,
        canvas_w,
        canvas_h,
        color_for_lobe=lambda lb: lb.lobe_color if lb.lobe_color is not None else nci.color,
        clip_prefix="nci_",
        mapped_clip_prefix="nci_p",
        surface_style=surface_style,
        stroke_width=stroke_width,
        mesh_inner_width=mesh_inner_width,
        outline_width=outline_width,
        outline_color=outline_color,
        atom_pos=atom_pos,
        atom_radii=atom_radii,
        config=config,
    )


def nci_loops_svg(
    nci: NCIContours,
    surface_opacity: float,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
    *,
    surface_style: str = "flat",
    stroke_width: float = 1.5,
    mesh_inner_width: float = 0.8,
) -> list[str]:
    """Render NCI patches as flat closed ``<path>`` elements (or wireframe lines)."""
    if not nci.lobes:
        return []
    if surface_style in WIREFRAME_STYLES:
        items = nci_lobe_svg_items(
            nci,
            surface_opacity,
            scale,
            cx,
            cy,
            canvas_w,
            canvas_h,
            surface_style=surface_style,
            stroke_width=stroke_width,
            mesh_inner_width=mesh_inner_width,
        )
        return [line for _, lines in items for line in lines]
    out: list[str] = []
    for lobe in nci.lobes:
        color = lobe.lobe_color if lobe.lobe_color is not None else nci.color
        d = combined_path_d(lobe.loops, nci, scale, cx, cy, canvas_w, canvas_h)
        if d:
            out.append(
                f'  <path d="{d}" fill="{color}" fill-rule="evenodd" stroke="none" opacity="{surface_opacity:.3f}"/>'
            )
    return out


# ---------------------------------------------------------------------------
# Unified renderer overlay hook (replaces 4 parallel surface blocks in renderer.py)
# ---------------------------------------------------------------------------


def cube_surface_overlays(
    cfg: RenderConfig,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
    *,
    stroke_width: float,
    mesh_inner_width: float,
    outline_width: float,
    atom_pos: np.ndarray,
    atom_radii: np.ndarray,
    fog_col: Color,
) -> list[tuple[float, list[str]]]:
    """Emit depth-sortable ``(z_depth, svg_lines)`` items for all active cube surfaces on *cfg*."""
    from xyzrender.config import effective_surface_opacity

    overlays: list[tuple[float, list[str]]] = []
    if cfg.nci_contours is not None:
        overlays.extend(
            nci_lobe_svg_items(
                cfg.nci_contours,
                effective_surface_opacity(cfg, default=cfg.nci_opacity),
                scale,
                cx,
                cy,
                canvas_w,
                canvas_h,
                surface_style=cfg.surface_style,
                stroke_width=stroke_width,
                mesh_inner_width=mesh_inner_width,
                outline_width=outline_width,
                outline_color=cfg.surface_outline_color,
                atom_pos=atom_pos,
                atom_radii=atom_radii,
                config=cfg,
            )
        )
    if cfg.mo_contours is not None:
        mo_fog_z_front = float(atom_pos[:, 2].max()) if len(atom_pos) > 0 else 0.0
        mo_fog_z_range = float(max(atom_pos[:, 2].max() - atom_pos[:, 2].min(), 1e-6)) if len(atom_pos) > 0 else 1.0
        overlays.extend(
            mo_lobe_svg_items(
                cfg.mo_contours,
                effective_surface_opacity(cfg),
                scale,
                cx,
                cy,
                canvas_w,
                canvas_h,
                surface_style=cfg.surface_style,
                stroke_width=stroke_width,
                mesh_inner_width=mesh_inner_width,
                outline_width=outline_width,
                outline_color=cfg.surface_outline_color,
                atom_pos=atom_pos,
                atom_radii=atom_radii,
                fog_enabled=cfg.fog,
                fog_strength=cfg.fog_strength,
                fog_col=fog_col,
                fog_z_front=mo_fog_z_front,
                fog_z_range=mo_fog_z_range,
                config=cfg,
            )
        )
    if cfg.dens_contours is not None and cfg.dens_contours.lobes:
        dens_lines = dens_layers_svg(
            cfg.dens_contours,
            effective_surface_opacity(cfg),
            scale,
            cx,
            cy,
            canvas_w,
            canvas_h,
            surface_style=cfg.surface_style,
            stroke_width=stroke_width,
            mesh_inner_width=mesh_inner_width,
            outline_width=outline_width,
            outline_color=cfg.surface_outline_color,
            config=cfg,
        )
        if dens_lines:
            overlays.append((cfg.dens_contours.lobes[0].z_depth, dens_lines))
    if cfg.esp_surface is not None and cfg.esp_surface.outer_loops:
        esp_lines = esp_surface_svg(
            cfg.esp_surface,
            scale,
            cx,
            cy,
            canvas_w,
            canvas_h,
            effective_surface_opacity(cfg),
            stroke_width=stroke_width,
            mesh_inner_width=mesh_inner_width,
            outline_width=outline_width,
            outline_color=cfg.surface_outline_color,
            clip_id="esp",
        )
        if esp_lines:
            overlays.append((cfg.esp_surface.z_depth, esp_lines))
    return overlays

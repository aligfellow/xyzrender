"""MO (molecular orbital) contour extraction, classification, and SVG rendering."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from xyzrender.colors import _FOG_NEAR, Color, blend_fog, fog_alpha
from xyzrender.contours import (
    MIN_LOBE_VOLUME_BOHR3,
    SHADED_STYLES,
    WIREFRAME_STYLES,
    CropWindow,
    CubeRaycast2D,
    Lobe3D,
    LobeContour2D,
    MOContours,
    MOLobeBatch,
    SurfaceContours,
    connected_components_3d_flat,
    crop_nonzero_grid,
    cube_frame_bounds,
    extract_mesh_geometry,
    gaussian_blur_2d,
    lobe_effective_z,
    prepare_mo_lobe_batch,
    raycast_cube_lobes,
    raycast_to_shaded_lobe,
    render_lobe_svg,
    tight_loop_bounds,
    voxel_positions_ang,
)
from xyzrender.cube import prepare_cube, weak_cube_cache_get, weak_cube_cache_put
from xyzrender.utils import transform_points

if TYPE_CHECKING:
    import weakref

    import networkx as nx

    from xyzrender.cube import CubeData
    from xyzrender.types import MOParams, RenderConfig
    from xyzrender.utils import RigidTransform

logger = logging.getLogger(__name__)

# Sub-pixel Gaussian anti-aliasing on the 2D screen-space raycast grid before marching squares.
_MO_OUTER_BLUR = 0.7


# ---------------------------------------------------------------------------
# 3D connected component labeling (BFS flood-fill)
# ---------------------------------------------------------------------------


def find_3d_lobes(grid_3d: np.ndarray, isovalue: float, steps: np.ndarray | None = None) -> list[Lobe3D]:
    """Find connected 3D orbital lobes at ±isovalue via shared flat-index 3D BFS."""
    if steps is not None:
        voxel_vol = abs(float(np.linalg.det(steps)))
        min_cells = max(2, int(MIN_LOBE_VOLUME_BOHR3 / voxel_vol + 0.5))
    else:
        min_cells = 5  # fallback for callers without cube metadata
    logger.debug("Voxel volume: %.4g Bohr³, min lobe cells: %d", voxel_vol if steps is not None else 0.0, min_cells)

    lobes: list[Lobe3D] = []
    for phase in ("pos", "neg"):
        mask = grid_3d >= isovalue if phase == "pos" else grid_3d <= -isovalue
        for comp in connected_components_3d_flat(mask, min_cells=min_cells):
            lobes.append(Lobe3D(flat_indices=comp, phase=phase))

    logger.debug("Found %d 3D lobes at isovalue %.4g", len(lobes), isovalue)
    return lobes


# ---------------------------------------------------------------------------
# Per-lobe 2D contouring from batched ray-cast results
# ---------------------------------------------------------------------------


def _lobe_from_raycast(
    lobe: Lobe3D,
    rc: CubeRaycast2D,
    lobe_pos_raw: np.ndarray,
    isovalue: float,
    *,
    rot: np.ndarray | None = None,
    atom_centroid: np.ndarray | None = None,
    target_centroid: np.ndarray | None = None,
    surface_style: str = "banded",
    surface_bands: int | None = None,
    surface_gradient_strength: float = 1.25,
) -> LobeContour2D | None:
    """Convert one lobe's ray-cast 2D buffers into shaded contour loops."""
    lobe_pos = transform_points(lobe_pos_raw.copy(), rot, atom_centroid, target_centroid)
    want_shade = surface_style in SHADED_STYLES and surface_gradient_strength > 0
    is_wire = surface_style in WIREFRAME_STYLES
    z_depth = float(lobe_pos[:, 2].mean())
    # Fixed physical lighting range prevents per-frame percentile wobble on small rotating lobes
    lc = raycast_to_shaded_lobe(
        rc,
        isovalue,
        phase=lobe.phase,
        surface_style=surface_style,
        surface_bands=surface_bands,
        outer_blur=_MO_OUTER_BLUR,
        min_perimeter=8.0,
        outer_spacing=2.2,
        outer_tol=None if is_wire else 0.20,
        band_min_perimeter=5.0,
        extrap_sigma=1.4,
        blur_sigma=0.9,
        fixed_range=(0.24, 0.94),
        z_depth=z_depth,
        voxel_pos=lobe_pos.astype(np.float32, copy=False),
        shaded=want_shade,
    )
    if lc is not None and is_wire:
        rc_crop = crop_nonzero_grid(rc.hit, pad=6) or CropWindow(0, rc.resolution, 0, rc.resolution, rc.resolution)
        mv_sm = gaussian_blur_2d(rc_crop.slice_of(rc.max_val), _MO_OUTER_BLUR)
        n_iso = (
            0
            if surface_style == "mesh"
            else (max(2, int(surface_bands)) if surface_bands is not None else (10 if surface_style == "dot" else 5))
        )
        n_lines = max(6, int(surface_bands)) if (surface_style == "mesh" and surface_bands is not None) else 16
        iso_loops, grid_lines = extract_mesh_geometry(
            mv_sm,
            isovalue,
            np.array([rc_crop.r0, rc_crop.c0], dtype=float),
            n_iso_levels=n_iso,
            n_lines=n_lines if surface_style == "mesh" else 0,
            min_perimeter=6.0,
        )
        lc.mesh_iso_loops = iso_loops
        lc.mesh_grid_lines = grid_lines
    return lc


# ---------------------------------------------------------------------------
# Integration: build MO contours from cube data
# ---------------------------------------------------------------------------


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
    """Build MO contour data from a parsed cube file via single-pass batched 3D ray-casting."""
    from xyzrender.colors import resolve_color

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

    if fixed_bounds is not None:
        x_min, x_max, y_min, y_max = fixed_bounds
    elif not batch.valid_lobe.any():
        logger.warning("No MO contours at isovalue %.4g — try a smaller value with --iso", isovalue)
        return MOContours(
            lobes=[],
            resolution=0,
            x_min=0.0,
            x_max=0.0,
            y_min=0.0,
            y_max=0.0,
            pos_color=pos_color,
            neg_color=neg_color,
        )
    else:
        corners_rot = transform_points(
            batch.lobe_corners_ang[batch.valid_lobe].reshape(-1, 3).copy(), rot, atom_centroid, target_centroid
        )
        x_min, x_max = float(corners_rot[:, 0].min()), float(corners_rot[:, 0].max())
        y_min, y_max = float(corners_rot[:, 1].min()), float(corners_rot[:, 1].max())
        pad = max(0.4, 0.08 * max(x_max - x_min, y_max - y_min))
        x_min -= pad
        x_max += pad
        y_min -= pad
        y_max += pad

    # Ensure square bounds so raycast grid matches SurfaceContours coordinates identically
    cx_b, cy_b = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
    half_b = 0.5 * max(x_max - x_min, y_max - y_min, 1e-6)
    x_min, x_max = cx_b - half_b, cx_b + half_b
    y_min, y_max = cy_b - half_b, cy_b + half_b

    ray_res = resolution if resolution is not None else 120
    lobe_contours: list[LobeContour2D] = []
    want_shade = surface_style in SHADED_STYLES and surface_gradient_strength > 0
    is_wire = surface_style in WIREFRAME_STYLES
    raycasts = raycast_cube_lobes(
        cube,
        batch,
        isovalue,
        rot,
        atom_centroid,
        target_centroid,
        res=ray_res,
        fixed_bounds=(x_min, x_max, y_min, y_max),
        compute_normals=want_shade,
        full_max=is_wire,
    )

    # Extract per-lobe contours from batched raycast results
    for idx_l, (lobe, rc) in enumerate(zip(lobes_3d, raycasts, strict=True)):
        if rc is None:
            continue
        lobe_pos_raw = (
            lobe_pos_list[idx_l] if lobe_pos_list is not None else voxel_positions_ang(cube, lobe.flat_indices)
        )
        lc = _lobe_from_raycast(
            lobe,
            rc,
            lobe_pos_raw,
            isovalue,
            rot=rot,
            atom_centroid=atom_centroid,
            target_centroid=target_centroid,
            surface_style=surface_style,
            surface_bands=surface_bands,
            surface_gradient_strength=surface_gradient_strength,
        )
        if lc is not None:
            lobe_contours.append(lc)

    # Sort back-to-front by z-depth
    lobe_contours.sort(key=lambda lc: lc.z_depth)

    total_loops = sum(len(lc.loops) for lc in lobe_contours)
    if total_loops == 0:
        logger.warning(
            "No MO contours at isovalue %.4g — try a smaller value with --iso",
            isovalue,
        )

    logger.debug(
        "MO contours: %d lobes (%d loops total, isovalue=%.4g)",
        len(lobe_contours),
        total_loops,
        isovalue,
    )
    all_loops = [loop for lc in lobe_contours for loop in lc.loops]
    lobe_x_min, lobe_x_max, lobe_y_min, lobe_y_max = tight_loop_bounds(all_loops, ray_res, x_min, x_max, y_min, y_max)

    return MOContours(
        lobes=lobe_contours,
        resolution=ray_res,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        pos_color=pos_color,
        neg_color=neg_color,
        lobe_x_min=lobe_x_min,
        lobe_x_max=lobe_x_max,
        lobe_y_min=lobe_y_min,
        lobe_y_max=lobe_y_max,
    )


# ---------------------------------------------------------------------------
# MO SVG rendering
# ---------------------------------------------------------------------------


# Shared occlusion-aware effective z helper (re-exported for backward compatibility)
_lobe_effective_z = lobe_effective_z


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
    """Return per-lobe ``(z_depth, svg_lines)`` items for z-interleaved rendering.

    Each lobe is rendered independently — the painter's-algorithm drain in the
    renderer places each lobe at its own z among the atoms.

    When ``atom_pos`` and ``atom_radii`` are supplied, the lobe's queue z is
    resolved via per-atom occlusion constraints (see :func:`_lobe_effective_z`);
    otherwise it falls back to the lobe's centroid z.

    Depth cueing comes from the z-interleaved drawing order plus the same fog blend the
    atoms use (disable with ``fog=False``).

    Items are returned sorted ascending by their queue z; the caller pools them
    with other surface overlays and re-sorts.
    """
    items: list[tuple[float, list[str]]] = []
    use_constraints = atom_pos is not None and atom_radii is not None
    use_fog = fog_enabled and fog_col is not None and fog_strength > 0 and fog_z_range > 0
    for idx_lobe, lobe in enumerate(mo.lobes):
        color_hex = mo.pos_color if lobe.phase == "pos" else mo.neg_color
        if use_fog:
            assert fog_col is not None
            # Scaled by opacity: a lobe at opacity o is already (1 - o) of the way to the
            # background, so it has only o of its contrast left to spend on fog.
            depth = max(fog_z_front - lobe.z_depth, 0.0)
            d = float(np.clip((depth - _FOG_NEAR) / fog_z_range, 0.0, 1.0))
            color_hex = blend_fog(color_hex, fog_col, surface_opacity * float(fog_alpha(d, fog_strength)))
        if use_constraints:
            assert atom_pos is not None
            assert atom_radii is not None
            queue_z = _lobe_effective_z(lobe, atom_pos, atom_radii)
        else:
            queue_z = lobe.z_depth
        svg_lines = render_lobe_svg(
            lobe,
            mo,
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
            clip_id=f"mo_clip_{idx_lobe}",
        )
        if svg_lines:
            items.append((queue_z, svg_lines))

    items.sort(key=lambda x: x[0])
    return items


# ---------------------------------------------------------------------------
# Per-frame MO recomputation for gif-rot
# ---------------------------------------------------------------------------


_WORKER_LOBE_BATCHES: dict[tuple[int, int, float], tuple[weakref.ref[CubeData], MOLobeBatch]] = {}


def _get_mo_lobe_batch(
    cube: CubeData,
    isovalue: float,
    lobes_3d: list[Lobe3D],
) -> MOLobeBatch:
    """Lazily build and cache multi-lobe ownership/halo tables per worker process (GC-safe, zero IPC pickling)."""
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

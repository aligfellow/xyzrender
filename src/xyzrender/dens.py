"""Density isosurface extraction and SVG rendering."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from xyzrender.contours import (
    MIN_LOOP_PERIMETER,
    UPSAMPLE_FACTOR,
    LobeContour2D,
    SurfaceContours,
    chain_segments,
    combined_path_d,
    compute_grid_positions,
    cube_corners_ang,
    extract_mesh_geometry,
    gaussian_blur_2d,
    loop_perimeter,
    marching_squares,
    render_lobe_svg,
    resample_loop,
)
from xyzrender.utils import transform_points

if TYPE_CHECKING:
    import networkx as nx

    from xyzrender.cube import CubeData
    from xyzrender.types import DensParams, RenderConfig
    from xyzrender.utils import RigidTransform

logger = logging.getLogger(__name__)

_N_LAYERS = 6  # number of threshold levels for depth-graded rendering
_PROJ_MULT = 2  # projection grid multiplier to reduce Moiré when tilted
_DENS_BLUR = 1.8  # larger blur (vs MO 0.8) to fill gaps in tilted projection


# ---------------------------------------------------------------------------
# Multi-threshold projection: one 2D projection, many contour rings
# ---------------------------------------------------------------------------


def build_density_contours(
    cube: CubeData,
    isovalue: float,
    color: str,
    *,
    rot: np.ndarray | None = None,
    atom_centroid: np.ndarray | None = None,
    target_centroid: np.ndarray | None = None,
    pos_flat_ang: np.ndarray | None = None,
    flat_indices: np.ndarray | None = None,
    fixed_bounds: tuple[float, float, float, float] | None = None,
    n_layers: int = _N_LAYERS,
    surface_style: str = "solid",
) -> SurfaceContours:
    """Build density contours from a parsed cube file.

    Projects all above-isovalue voxels to a 2D grid (max-intensity), then
    extracts contours at *n_layers* threshold levels.  Outer rings (at the
    base isovalue) cover the full surface extent; inner rings (at higher
    thresholds) are smaller concentric shapes.  Stacking them with per-layer
    opacity produces a depth-graded appearance.

    In mesh/wire mode, produces a single outer contour + mesh geometry instead
    of the multi-layer opacity stacking.
    """
    n1, n2, n3 = cube.grid_shape
    base_res = max(n1, n2, n3)

    if pos_flat_ang is None:
        pos_flat_ang = compute_grid_positions(cube)

    if flat_indices is None:
        mask = cube.grid_data >= isovalue
        flat_indices = np.flatnonzero(mask)

    if flat_indices.size == 0:
        x_min, x_max, y_min, y_max = fixed_bounds if fixed_bounds is not None else (0.0, 0.0, 0.0, 0.0)
        return SurfaceContours(x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, pos_color=color, neg_color=color)

    values_flat = cube.grid_data.ravel()
    lobe_pos = pos_flat_ang[flat_indices].copy()
    lobe_vals = values_flat[flat_indices]

    # Rotate positions
    lobe_pos = transform_points(lobe_pos, rot, atom_centroid, target_centroid)

    z_depth = float(lobe_pos[:, 2].mean())

    # Tight bounds from actual voxel positions (for canvas fitting)
    vx_xmin, vx_xmax = float(lobe_pos[:, 0].min()), float(lobe_pos[:, 0].max())
    vx_ymin, vx_ymax = float(lobe_pos[:, 1].min()), float(lobe_pos[:, 1].max())
    vx_xpad = (vx_xmax - vx_xmin) * 0.02 + 1e-9
    vx_ypad = (vx_ymax - vx_ymin) * 0.02 + 1e-9

    # 2D projection bounds (use tight voxel bounds, not full cube grid)
    if fixed_bounds is not None:
        x_min, x_max, y_min, y_max = fixed_bounds
    else:
        x_min = vx_xmin - vx_xpad
        x_max = vx_xmax + vx_xpad
        y_min = vx_ymin - vx_ypad
        y_max = vx_ymax + vx_ypad

    # Use a finer projection grid to avoid artifacts when the
    # molecule is tilted relative to the cube grid axes.
    proj_res = base_res * _PROJ_MULT

    # Max-intensity projection to 2D (single pass over all voxels)
    grid_2d = np.zeros((proj_res, proj_res))
    lx, ly = lobe_pos[:, 0], lobe_pos[:, 1]
    xi = np.clip(((lx - x_min) / (x_max - x_min) * (proj_res - 1)).astype(int), 0, proj_res - 1)
    yi = np.clip(((ly - y_min) / (y_max - y_min) * (proj_res - 1)).astype(int), 0, proj_res - 1)
    np.maximum.at(grid_2d, (yi, xi), lobe_vals)

    # Crop to non-zero bounding box + blur padding
    nz_rows, nz_cols = np.nonzero(grid_2d)
    if len(nz_rows) == 0:
        return SurfaceContours(x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, pos_color=color, neg_color=color)

    pad = max(3, int(_DENS_BLUR * 4) + 1)
    r0 = max(0, int(nz_rows.min()) - pad)
    r1 = min(proj_res, int(nz_rows.max()) + pad + 1)
    c0 = max(0, int(nz_cols.min()) - pad)
    c1 = min(proj_res, int(nz_cols.max()) + pad + 1)
    cropped = grid_2d[r0:r1, c0:c1]

    # Blur (on cropped grid — much smaller than full projection)
    blurred = np.maximum(gaussian_blur_2d(cropped, _DENS_BLUR), 0.0)

    # Multi-level contour extraction on the blurred grid (before upsample).
    # Running marching squares on the smaller grid is much faster;
    # coordinates are scaled by _up to match the final resolution.
    _up = max(1, UPSAMPLE_FACTOR // _PROJ_MULT + 1)
    above = blurred[blurred > isovalue]
    if above.size == 0:
        return SurfaceContours(x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, pos_color=color, neg_color=color)

    scale_offset = np.array([r0 * _up, c0 * _up])
    res = proj_res * _up

    if surface_style in ("mesh", "contour", "dot"):
        # Single outer contour + mesh geometry instead of multi-layer stacking
        raw_loops = chain_segments(marching_squares(blurred, float(isovalue)))
        offset_loops = [loop * _up + scale_offset for loop in raw_loops]
        loops = [resample_loop(lp) for lp in offset_loops if loop_perimeter(lp) >= MIN_LOOP_PERIMETER]
        layers: list[LobeContour2D] = []
        if loops:
            lc = LobeContour2D(loops=loops, phase="pos", z_depth=z_depth)
            if surface_style in ("mesh", "contour", "dot"):
                # Density mesh falls back to contour — nuclear cusps make
                # field-based grid warp unusable
                if surface_style == "mesh":
                    logger.info("Density: mesh style not supported, using contour instead")
                _n_iso = 15 if surface_style == "dot" else 10
                iso_loops, _grid = extract_mesh_geometry(
                    blurred,
                    float(isovalue),
                    np.zeros(2),
                    n_iso_levels=_n_iso,
                    n_lines=0,
                )
                lc.mesh_iso_loops = [lp * _up + scale_offset for lp in iso_loops]
            layers.append(lc)
    else:
        # Solid mode: multi-threshold concentric layers
        # Use 85th percentile as upper bound to avoid nuclear-peak outliers
        upper = float(np.percentile(above, 85))
        upper = max(upper, isovalue * 1.5)  # ensure at least some spread
        thresholds = np.geomspace(isovalue, upper, n_layers)

        layers = []
        for threshold in thresholds:
            raw_loops = chain_segments(marching_squares(blurred, float(threshold)))
            # Scale from blurred-grid coords to upsampled-grid coords + crop offset
            offset_loops = [loop * _up + scale_offset for loop in raw_loops]
            loops = [resample_loop(lp) for lp in offset_loops if loop_perimeter(lp) >= MIN_LOOP_PERIMETER]
            if loops:
                layers.append(LobeContour2D(loops=loops, phase="pos", z_depth=z_depth))

    total_loops = sum(len(lc.loops) for lc in layers)
    if total_loops == 0:
        logger.warning("No density contours at isovalue %.4g — try a smaller value with --iso", isovalue)
    else:
        logger.debug("Density contours: %d layers (%d loops total, isovalue=%.4g)", len(layers), total_loops, isovalue)

    return SurfaceContours(
        lobes=layers,
        resolution=res,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        pos_color=color,
        neg_color=color,
    )


# ---------------------------------------------------------------------------
# Per-frame density recomputation for gif-rot
# ---------------------------------------------------------------------------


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
    """Recompute density contours for the current graph orientation (GIF frames).

    *_cache* is a mutable dict managed by the caller across frames.  On the
    first call it is populated with pre-computed flat voxel indices, grid
    positions, and a bounding sphere radius.

    Parameters
    ----------
    graph:
        Molecular graph at the current GIF frame orientation.
    config:
        Render configuration; ``dens_contours`` and ``surface_opacity`` are
        updated in-place.
    params:
        Density surface parameters (isovalue, color).
    cube:
        Gaussian cube file data (read-only; cached values stored in ``_cache``).
    surface_opacity:
        Opacity to apply to the density surface.
    _cache:
        Mutable dict for inter-frame caching.  Populated on first call.
    _pose:
        Resolved cube-to-frame pose with the cube atom centroid as its source
        center. Rotation workers supply this known pose instead of fitting
        atom coordinates. Omit only for direct calls with untracked geometry.
    """
    from xyzrender.utils import align_cube_to_atoms

    # Cache invariants on first call
    if "flat_indices" not in _cache:
        mask = cube.grid_data >= params.isovalue
        _cache["flat_indices"] = np.flatnonzero(mask)
        _cache["pos_flat_ang"] = compute_grid_positions(cube)
    if _pose is None:
        rot, atom_centroid, target_centroid = align_cube_to_atoms(cube, graph)
    else:
        rot = _pose.rotation
        atom_centroid = _pose.source_center
        target_centroid = _pose.target_center
    if "_bounding_radius" not in _cache:
        corners = cube_corners_ang(cube)
        r_max = float(np.linalg.norm(corners - atom_centroid, axis=1).max())
        _cache["_bounding_radius"] = r_max + r_max * 0.01 + 1e-9

    r = _cache["_bounding_radius"]
    fixed_bounds = (
        float(target_centroid[0] - r),
        float(target_centroid[0] + r),
        float(target_centroid[1] - r),
        float(target_centroid[1] + r),
    )

    from xyzrender.colors import resolve_color

    config.dens_contours = build_density_contours(
        cube,
        isovalue=params.isovalue,
        color=resolve_color(params.color),
        rot=rot,
        atom_centroid=atom_centroid,
        target_centroid=target_centroid,
        flat_indices=_cache["flat_indices"],
        pos_flat_ang=_cache["pos_flat_ang"],
        fixed_bounds=fixed_bounds,
        surface_style=config.surface_style,
    )
    config.surface_opacity = surface_opacity


# ---------------------------------------------------------------------------
# Density SVG rendering
# ---------------------------------------------------------------------------


_DENS_BASE_OPACITY = 0.95  # base opacity for density surface (scaled by surface_opacity)


def dens_layers_svg(
    dens: SurfaceContours,
    surface_opacity: float,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
    *,
    surface_style: str = "solid",
    stroke_width: float = 1.5,
    mesh_inner_width: float = 0.8,
) -> list[str]:
    """Render density threshold layers as stacked semi-transparent paths.

    Each layer gets a fraction of the total opacity.  Where more layers
    overlap (inner rings at higher thresholds stack on top of outer rings),
    opacity accumulates, creating a depth-graded appearance from edge to center.

    In mesh/wire mode there is only one lobe; it is rendered via
    :func:`~xyzrender.contours.render_lobe_svg`.
    """
    n = len(dens.lobes)
    if n == 0:
        return []

    color = dens.pos_color

    if surface_style in ("mesh", "contour", "dot"):
        # mesh falls back to contour rendering for density
        _style = "contour" if surface_style == "mesh" else surface_style
        opacity = _DENS_BASE_OPACITY * surface_opacity
        lines: list[str] = []
        for lobe in dens.lobes:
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
                )
            )
        return lines

    # Solid mode: layered opacity stacking
    per_layer = _DENS_BASE_OPACITY * surface_opacity / n
    lines = []
    for lobe in dens.lobes:
        d_all = combined_path_d(lobe.loops, dens, scale, cx, cy, canvas_w, canvas_h)
        if d_all:
            lines.append(f'  <g opacity="{per_layer:.3f}">')
            lines.append(f'    <path d="{d_all}" fill="{color}" fill-rule="evenodd" stroke="none"/>')
            lines.append("  </g>")
    return lines

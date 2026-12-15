"""Density isosurface extraction and SVG rendering."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from xyzrender.contours import (
    SCHEMATIC_STYLES,
    SHADED_STYLES,
    WIREFRAME_STYLES,
    CropWindow,
    LobeContour2D,
    SurfaceContours,
    combined_path_d,
    crop_nonzero_grid,
    cube_frame_bounds,
    extract_elevation_contours,
    extract_schematic_rings,
    gaussian_blur_2d,
    outline_path_svg,
    pad_and_contour,
    raycast_cube_isosurface,
    raycast_effective_z,
    raycast_to_shaded_lobe,
    render_lobe_svg,
    schematic_upper_density,
    tight_loop_bounds,
)
from xyzrender.cube import prepare_cube
from xyzrender.utils import transform_points

if TYPE_CHECKING:
    import networkx as nx

    from xyzrender.cube import CubeData
    from xyzrender.types import DensParams, RenderConfig
    from xyzrender.utils import RigidTransform

logger = logging.getLogger(__name__)

_N_LAYERS = 6  # default contour ring count for schematic density mode


# ---------------------------------------------------------------------------
# Unified 3D ray-cast density surface builder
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
    """Build density surface contours from a parsed cube file via 3D ray-casting.

    All styles share the same orthographic 3D trilinear ray-cast so silhouettes
    stay rotation-invariant and identical across ``banded``, ``smooth``,
    ``flat``, ``schematic``, ``contour``, and ``dot`` modes. Painter's-algorithm
    z-depth is resolved directly from ``rc.z_front`` against atom coordinates
    via :func:`~xyzrender.contours.raycast_effective_z`.
    """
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

    if atom_pos is None and cube.atoms:
        raw_atoms = np.array([pos for _, pos in cube.atoms], dtype=float)
        atom_pos = transform_points(raw_atoms, rot, atom_centroid, target_centroid)
    z_depth = raycast_effective_z(rc, atom_pos)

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
                # Density mesh falls back to contour — nuclear cusps make field-based grid warp unusable
                if surface_style == "mesh":
                    logger.info("Density: mesh style not supported, using contour instead")
                # Topographic 3D front-surface elevation rings (cleanly spaced over atomic domes
                # instead of bunching tightly around nuclear density cusps).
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
                    cube,
                    dens_max_sm,
                    outer_loops,
                    isovalue,
                    crop,
                    n_rings,
                    z_depth=z_depth,
                    upper_dens=upper_dens,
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


# ---------------------------------------------------------------------------
# Per-frame density recomputation for gif-rot
# ---------------------------------------------------------------------------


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
    from xyzrender.colors import resolve_color

    rot, atom_centroid, target_centroid, fixed_bounds = cube_frame_bounds(cube, graph, _cache, _pose)
    prime_dens_cache(cube, params.isovalue, config.surface_style, _cache)
    atom_pos = np.array(
        [d["position"] for _, d in graph.nodes(data=True) if d.get("symbol") != "*" and not d.get("image")],
        dtype=float,
    )
    config.dens_contours = build_density_contours(
        cube,
        isovalue=params.isovalue,
        color=resolve_color(params.color),
        rot=rot,
        atom_centroid=atom_centroid,
        target_centroid=target_centroid,
        atom_pos=atom_pos if len(atom_pos) > 0 else None,
        fixed_bounds=fixed_bounds,
        surface_style=config.surface_style,
        surface_bands=config.surface_bands,
        surface_gradient_strength=config.surface_gradient_strength,
        upper_dens=_cache.get("_upper_dens"),
    )
    config.surface_opacity = surface_opacity


# ---------------------------------------------------------------------------
# Density SVG rendering
# ---------------------------------------------------------------------------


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
    """Render density threshold layers as stacked semi-transparent paths.

    Each layer gets a fraction of the total opacity.  Where more layers
    overlap (inner rings at higher thresholds stack on top of outer rings),
    opacity accumulates, creating a depth-graded appearance from edge to center.

    In mesh/wire or shaded (banded/smooth) modes there is only one lobe; it
    is rendered via :func:`~xyzrender.contours.render_lobe_svg`.
    """
    n = len(dens.lobes)
    if n == 0:
        return []

    color = dens.pos_color

    opacity = min(1.0, surface_opacity)
    if surface_style in (*SHADED_STYLES, "flat", *WIREFRAME_STYLES):
        # mesh falls back to contour rendering for density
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

    # Schematic mode: layered opacity stacking (optional outer outline only if requested)
    per_layer = opacity / n
    out_op = opacity
    lines = []
    outline_drawn = False
    for lobe in dens.lobes:
        d_all = combined_path_d(lobe.loops, dens, scale, cx, cy, canvas_w, canvas_h)
        if d_all:
            lines.append(f'  <g opacity="{per_layer:.3f}">')
            lines.append(f'    <path d="{d_all}" fill="{color}" fill-rule="evenodd" stroke="none"/>')
            lines.append("  </g>")
            if not outline_drawn and outline_width > 0:
                lines.append(outline_path_svg(d_all, outline_width, outline_color, indent="  ", opacity=out_op))
                outline_drawn = True
    return lines

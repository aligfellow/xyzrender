"""Pure-vector SVG ESP (electrostatic potential) surface rendering.

Uses exact front-to-back trilinear 3D ray-casting of the density cube
(``raycast_cube_isosurface``) to locate the exact front isosurface crossing
``P_front(x, y)``, sample the quantitative ESP value ``V(P_front)`` right on
the isosurface, and extract exact outward front normals and ray thickness.

All SVG output uses pure SVG 1.0 ``<path>`` + ``<clipPath>`` + ``<g opacity>``
primitives (zero raster ``<image>`` elements), so translucency and clipping
render identically in ``resvg``, ``cairosvg`` PDF (fixing #130), browsers,
and Inkscape.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from xyzrender.colors import WHITE, Color, fog_alpha, palette_color
from xyzrender.contours import (
    MIN_LOOP_PERIMETER,
    SCHEMATIC_STYLES,
    SHADED_STYLES,
    WIREFRAME_STYLES,
    CropWindow,
    LobeContour2D,
    bilinear_sample,
    boundary_mask_3d,
    catmull_rom_controls,
    combined_path_d,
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
    mask_far_outside,
    neutral_shade_svg,
    normalize_scalar_field,
    outline_path_svg,
    pad_and_contour,
    raycast_cube_isosurface,
    raycast_effective_z,
    render_clipped_bands_svg,
    resolve_surface_bands,
    sample_cube_trilinear,
    scalar_bands_svg,
    schematic_upper_density,
    tight_loop_bounds,
)
from xyzrender.cube import prepare_cube
from xyzrender.utils import transform_points

if TYPE_CHECKING:
    import networkx as nx

    from xyzrender.cube import CubeData
    from xyzrender.types import ESPParams, RenderConfig
    from xyzrender.utils import RigidTransform

logger = logging.getLogger(__name__)

_N_LAYERS = 6  # contour threshold levels for stylised depth-graded rings
_ESP_CLIP_SEQ = itertools.count(1)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ESPSurface:
    """Pre-computed pure-vector ESP surface ready for SVG rendering."""

    resolution: int = 0
    x_min: float = 0.0
    x_max: float = 0.0
    y_min: float = 0.0
    y_max: float = 0.0
    # Outer silhouette contour loops
    outer_loops: list[np.ndarray] = field(default_factory=list)
    # Per-segment palette colour bins for wireframe outer_loops (contour/dot/mesh)
    outer_seg_bins: list[np.ndarray] = field(default_factory=list)
    # Cumulative quantitative ESP palette bands: list of (loops, hex_color)
    esp_bands: list[tuple[list[np.ndarray], str]] = field(default_factory=list)
    # Discrete palette colours for wireframe segment bucketing
    wire_palette: list[str] = field(default_factory=list)
    # Optional neutral rim shadows (extreme grazing edge only — never shifts ESP hue!)
    rim_bands: list[tuple[list[np.ndarray], float]] = field(default_factory=list)
    # Pure-white 3D specular highlights on front-facing bumps (preserves exact ESP hue!)
    specular_bands: list[tuple[list[np.ndarray], float]] = field(default_factory=list)
    # Depth-graded thickness/density contour layers (schematic & topographic contour/dot modes)
    layers: list[LobeContour2D] = field(default_factory=list)
    # Per-segment palette colour bins for wireframe inner loops (parallel to layers[1:])
    layer_seg_bins: list[list[np.ndarray]] = field(default_factory=list)
    # Warped wireframe scan lines for "mesh" style (open polylines in grid coords)
    mesh_lines: list[np.ndarray] = field(default_factory=list)
    # Per-segment palette colour bins for mesh_lines
    mesh_seg_bins: list[np.ndarray] = field(default_factory=list)
    # ESP value range used for color mapping (for colorbar & GIF frame caching)
    esp_vmin: float = 0.0
    esp_vmax: float = 0.0
    # World-space (x_min, x_max, y_min, y_max) of the active surface extent
    img_bounds: tuple[float, float, float, float] | None = None
    # Active rendering style: "banded" (default matte 3D), "smooth" (high-band matte 3D),
    # "flat", "schematic" (fading 6-ring), "contour", "dot", "mesh"
    surface_style: str = "banded"
    # Base silhouette colour (first palette stop)
    base_color: str = "#808080"
    # Resolved colormap palette (used by colorbar rendering)
    palette: str = "rainbow"
    # Camera-space painter's-algorithm z resolved via raycast_effective_z
    z_depth: float = 0.0


# ---------------------------------------------------------------------------
# ESP surface building
# ---------------------------------------------------------------------------


def esp_isosurface_range(
    dens_cube: CubeData,
    esp_cube: CubeData,
    isovalue: float,
    *,
    symm: bool = False,
) -> tuple[float, float] | None:
    """Compute a rotation-invariant ESP ``(vmin, vmax)`` over the full 3D isosurface shell.

    Sampling the 3D boundary shell of ``dens >= isovalue`` covers both front and
    back hemispheres so rotating a dipolar molecule during a GIF never clips the
    initially hidden side.
    """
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
    """Resolve one ESP band colour with optional stylised chroma lift and depth fog."""
    col = palette_color(palette, t)
    if stylised:
        # Mild chroma lift keeps stacked semi-transparent fading rings vibrant over white.
        h_val, l_val, s_val = col.to_hls()
        col = Color.from_hls(h_val, l_val * 0.94, min(1.0, s_val * 1.40))
    elif wireframe:
        # Cap near-white diverging midpoints (e.g. vik/bwr) so thin lines stay legible on white.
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
    """Sample quantized ESP palette bin index at the midpoint of each curve segment."""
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
    """Build a pure-vector ESP surface via exact 3D cube ray-casting.

    Styles:
    - ``"banded"``: Pure-vector matte directional 3D ESP (gentle neutral
      half-Lambert shading preserving exact ESP hues; zero white bleach).
    - ``"smooth"``: High-band smooth matte directional 3D ESP.
    - ``"flat"``: Single crisp silhouette filled with pure-vector ESP bands.
    - ``"schematic"``: Airy depth-graded fading rings clipping pure-vector ESP
      (ring count controlled by *surface_bands*, default 6).
    - ``"contour"`` / ``"dot"`` / ``"mesh"``: Coloured vector iso-contour ESP.
    """
    dens_r = prepare_cube(dens_cube, params.isovalue)
    esp_r = prepare_cube(esp_cube)
    dens_cube, esp_cube = dens_r, esp_r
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

    if atom_pos is None and dens_cube.atoms:
        raw_atoms = np.array([pos for _, pos in dens_cube.atoms], dtype=float)
        atom_pos = transform_points(raw_atoms, rot, atom_centroid, target_centroid)
    z_depth = raycast_effective_z(rc, atom_pos)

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

    esp_smooth = gaussian_blur_2d(extrapolate_outside_mask(esp_c, hit_c, 1.5, outside_value=esp_vmin), 1.0)
    esp_norm, is_const_esp = normalize_scalar_field(esp_smooth, esp_vmin, esp_vmax)
    esp_norm_masked = mask_far_outside(esp_norm, hit_c, fill=-1.0)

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

    # Tight world bounds of the rendered outer loops (avoids inflating canvas beyond drawn paths)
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
    spacing = 3.0 if surface_style != "banded" else 2.6

    base_t = 0.5 if is_const_esp else 0.0
    base_color = _esp_band_color(palette, base_t, stylised=is_stylised, fog_blend=fog_blend, fog_col=fog_col)
    esp_bands: list[tuple[list[np.ndarray], str]] = []
    wire_palette: list[str] = []
    if is_wireframe:
        # Discrete palette lookup for per-segment coloured curves (skips 18 filled-band extractions!).
        wire_palette = [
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
    elif not is_const_esp:
        esp_bands = extract_scalar_bands(
            esp_norm_masked,
            crop,
            n_esp_bands,
            lambda t: _esp_band_color(palette, t, stylised=is_stylised, fog_blend=fog_blend, fog_col=fog_col),
            min_perimeter=6.0,
            spacing=spacing,
            adaptive_tol=0.30,
        )

    # Full-dome pure-neutral matte directional shading ONLY in shaded modes
    rim_bands: list[tuple[list[np.ndarray], float]] = []
    specular_bands: list[tuple[list[np.ndarray], float]] = []
    if surface_style in SHADED_STYLES and surface_gradient_strength > 0:
        shade_f = half_lambert_field(nrm_c, hit_c, extrap_sigma=1.4, blur_sigma=1.0)
        rim_bands, specular_bands = extract_neutral_shade_bands(
            shade_f,
            hit_c,
            crop,
            surface_style=surface_style,
            surface_gradient_strength=surface_gradient_strength,
            min_perimeter=8.0,
            spacing=4.0,
        )

    # Geometry layers for schematic and wireframe
    # ("contour", "dot", "mesh") modes.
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
            # Build a smooth field that crosses 0.0 on the exact isovalue silhouette
            # and rises with 3D front-surface elevation inside so warped scan lines
            # wrap cleanly over atomic domes.
            d_ratio = dens_max_sm / max(isovalue, 1e-12)
            dome = np.where(
                d_ratio >= 1.0,
                np.minimum(1.0, (d_ratio - 1.0) * 0.6) * (0.18 + 0.82 * z_norm),
                d_ratio - 1.0,
            )
            n_lines = max(6, int(surface_bands)) if surface_bands is not None else 18
            _, mesh_lines = extract_mesh_geometry(
                dome,
                0.0,
                np.array([crop.r0, crop.c0], dtype=float),
                n_iso_levels=0,
                n_lines=n_lines,
                warp=0.14,
            )
            mesh_seg_bins = [_sample_esp_seg_bins(pts, esp_norm, crop, n_esp_bands, closed=False) for pts in mesh_lines]
        else:
            # Topographic 3D elevation contours: evenly spaced in z_front so steep
            # dome sides show dense height contours and flatter tops stay clean.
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


# ---------------------------------------------------------------------------
# Per-frame ESP recomputation for gif-rot
# ---------------------------------------------------------------------------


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
    atom_pos = np.array(
        [d["position"] for _, d in graph.nodes(data=True) if d.get("symbol") != "*" and not d.get("image")],
        dtype=float,
    )
    surf = build_esp_surface(
        dens_cube,
        esp_cube,
        params,
        palette=config.cmap_palette or params.palette or DEFAULT_ESP_PALETTE,
        rot=rot,
        atom_centroid=atom_centroid,
        target_centroid=target_centroid,
        atom_pos=atom_pos if len(atom_pos) > 0 else None,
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
    config.esp_surface = surf
    config.surface_opacity = surface_opacity


# ---------------------------------------------------------------------------
# Pure-vector ESP SVG rendering (100% cairosvg PDF & resvg compatible)
# ---------------------------------------------------------------------------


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
        # Uniform SVG arc-length dot sampling: zero double-dots at colour transitions
        # and 100% identical in resvg and cairosvg PDF (using M x y h.1 with round cap).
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

    # Group consecutive segments of the same colour bin into continuous M...C... runs.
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
    """Render pure-vector ESP surface as SVG 1.0 ``<path>`` + ``<clipPath>`` elements."""
    if not esp.outer_loops:
        return []

    d_outer = combined_path_d(esp.outer_loops, esp, scale, cx, cy, canvas_w, canvas_h)
    if not d_outer:
        return []

    cid_base = clip_id or f"esp_{next(_ESP_CLIP_SEQ)}"

    # Contour / dot / mesh wireframe ESP: pure SVG 1.0 per-segment coloured curves
    # grouped into <=18 palette-bucketed <path> elements (zero <mask>, 100% cairosvg PDF safe!).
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
                    f'    <path d="{" ".join(parts)}" fill="none" stroke="{col}" stroke-width="{outer_w}"{cap}/>'
                )
        lines.append("  </g>")
        return lines

    # Quantitative ESP colour band paths
    field_paths = scalar_bands_svg(d_outer, esp.base_color, esp.esp_bands, esp, scale, cx, cy, canvas_w, canvas_h)
    shade_paths = neutral_shade_svg(esp.rim_bands, esp.specular_bands, esp, scale, cx, cy, canvas_w, canvas_h)

    # Shaded or flat modes: single outer clipPath + pure-vector ESP (+ full-dome matte shading)
    if esp.surface_style in (*SHADED_STYLES, "flat"):
        return render_clipped_bands_svg(
            d_outer,
            f"{cid_base}_outer",
            min(1.0, surface_opacity),
            [*field_paths, *shade_paths],
            outline_width=outline_width,
            outline_color=outline_color,
        )

    # Schematic mode: airy depth-graded rings clipping pure-vector ESP
    if not esp.layers:
        return []

    n = len(esp.layers)
    per_layer = min(1.0, surface_opacity) / n
    field_id = f"{cid_base}_vec"

    lines = ["  <defs>"]
    lines.append(f'    <g id="{field_id}" fill-rule="evenodd" stroke="none">')
    lines.extend(field_paths)
    lines.append("    </g>")

    clip_ids: list[str] = []
    for i, lobe in enumerate(esp.layers):
        d = combined_path_d(lobe.loops, esp, scale, cx, cy, canvas_w, canvas_h)
        if d:
            cid = f"{cid_base}_{i}"
            clip_ids.append(cid)
            lines.append(f'    <clipPath id="{cid}">')
            lines.append(f'      <path d="{d}" clip-rule="evenodd"/>')
            lines.append("    </clipPath>")
    lines.append("  </defs>")

    for cid in clip_ids:
        lines.append(f'  <g opacity="{per_layer:.3f}">')
        lines.append(f'    <g clip-path="url(#{cid})">')
        lines.append(f'      <use href="#{field_id}"/>')
        lines.append("    </g>")
        lines.append("  </g>")
    if outline_width > 0:
        lines.append(
            outline_path_svg(d_outer, outline_width, outline_color, indent="  ", opacity=min(1.0, surface_opacity))
        )

    return lines

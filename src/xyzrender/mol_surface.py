"""External 2.5D molecular surfaces (``--surf``) and 3D percolation cavities (``--void``)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from xyzrender.colors import Color, palette_color, resolve_color
from xyzrender.contours import (
    MIN_LOOP_PERIMETER,
    SHADED_STYLES,
    WIREFRAME_STYLES,
    CropWindow,
    LobeContour2D,
    combined_path_d,
    connected_components_3d_flat,
    crop_nonzero_grid,
    depth_crease_jump,
    extract_depth_creases,
    extract_elevation_contours,
    extract_neutral_shade_bands,
    extract_scalar_and_shade,
    extract_shaded_bands,
    extrapolate_outside_mask,
    gaussian_blur_2d,
    half_lambert_field,
    next_clip_id,
    pad_and_contour,
    raycast_to_shaded_lobe,
    render_lobe_svg,
    render_scalar_bands_svg,
    resolve_surface_bands,
    tight_loop_bounds,
)
from xyzrender.cube import BOHR_TO_ANG, CubeData, edt_3d, gaussian_blur_3d, prepare_cube
from xyzrender.raycast import raycast_cube_isosurface, square_ray_grid

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xyzrender.types import RenderConfig, SurfaceCache

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _SphereProjection25D:
    """Intermediate 2.5D depth/normal/scalar projection of atom spheres."""

    bounds: tuple[float, float, float, float]
    occ: np.ndarray
    z_smooth: np.ndarray
    z_raw: np.ndarray
    normals: np.ndarray
    scalars: np.ndarray | None
    groups: np.ndarray | None = None


@dataclass
class MolecularSurface:
    """Pre-computed pure-vector external or internal molecular surface."""

    lobe: LobeContour2D | None = None
    resolution: int = 0
    x_min: float = 0.0
    x_max: float = 0.0
    y_min: float = 0.0
    y_max: float = 0.0
    lobe_x_min: float | None = None
    lobe_x_max: float | None = None
    lobe_y_min: float | None = None
    lobe_y_max: float | None = None
    color: str = "#6898c8"
    surface_style: str = "banded"  # "banded" | "smooth" | "flat" | "creased" | "schematic" | "contour" | "dot" | "mesh"
    opacity: float = 0.7
    outline_width: float | None = None
    outline_color: str = ""
    # Depth placement: "front" (drawn after atoms), "back" (behind atoms), "interleaved" (at z_depth)
    layer: str = "front"
    categorical_prop: bool = False


@dataclass(frozen=True)
class CavityVolume3D:
    """Cached 3D rolling-ball sealed cavity SDF (rotation-invariant for GIFs)."""

    voxels_3d: np.ndarray  # (M, 3) Å interior sample points
    spacing: float
    cube: CubeData | None = None  # smoothed 3D signed-distance field F_cav(x)
    r_max: float = 0.0
    approx_volume: float = 0.0  # approximate voxel volume (~A^3), informational only
    n_cavities: int = 1  # number of emitted enclosed cavity components


def effective_surf_radii(radii: np.ndarray, probe_radius: float = 1.4) -> np.ndarray:
    """Effective inflated sphere radii (vdW + partial rolling probe) for ``--surf``."""
    return np.asarray(radii, dtype=float) + probe_radius * 0.55


def _project_25d_spheres(
    positions: np.ndarray,
    radii: np.ndarray,
    *,
    probe_radius: float = 1.4,
    smooth_sigma: float = 1.0,
    grid_res: int = 160,
    fixed_bounds: tuple[float, float, float, float] | None = None,
    atom_scalars: np.ndarray | None = None,
    atom_groups: np.ndarray | None = None,
) -> _SphereProjection25D:
    """Fast vectorized 2.5D smoothed solvent-excluded depth + normal projection.

    Inflates each atom by ``radii + probe_radius * 0.55``, rasterizes exact
    hemispherical depth buffers in NumPy (O(N_atoms) local bounding-box updates),
    smooths inter-sphere seams, and derives analytic 3D camera-space outward
    normals ``(grid_res, grid_res, 3)`` from ``(-dz/dx, -dz/dy, 1)``.
    """
    eff_r = effective_surf_radii(radii, probe_radius)
    max_r = float(eff_r.max()) if eff_r.size else 2.0

    if fixed_bounds is not None:
        x_min, x_max, y_min, y_max = fixed_bounds
    else:
        pad = max_r + 1.2
        x_min = float(positions[:, 0].min()) - pad
        x_max = float(positions[:, 0].max()) + pad
        y_min = float(positions[:, 1].min()) - pad
        y_max = float(positions[:, 1].max()) + pad

    x_min, x_max, y_min, y_max, span, xs, ys = square_ray_grid(x_min, x_max, y_min, y_max, grid_res)
    cell = span / max(grid_res - 1, 1)

    z_buf = np.full((grid_res, grid_res), -np.inf, dtype=np.float32)
    occ = np.zeros((grid_res, grid_res), dtype=np.float32)
    want_scalars = atom_scalars is not None
    scalar_num = np.zeros((grid_res, grid_res), dtype=np.float32) if want_scalars else None
    scalar_wt = np.zeros((grid_res, grid_res), dtype=np.float32) if want_scalars else None
    group_buf = np.full((grid_res, grid_res), -1, dtype=np.int16) if atom_groups is not None else None

    aa_width = np.float32(max(cell, 0.15))
    min_grid_r = np.float32(0.75 * cell)

    # Single-pass front-to-back exact z-buffer, AA occupancy, and online-rescaled scalar weighting.
    # Online softmax rescaling (exp(-4*(z_new - z_old))) maintains the exact exponential depth average
    # sum(s_i * exp(-4*(z_max - z_i))) / sum(exp(-4*(z_max - z_i))) in O(1) memory, 100% invariant to atom order.
    pos32 = np.asarray(positions, dtype=np.float32)
    r_cov_all = np.maximum(eff_r.astype(np.float32), min_grid_r)
    r_box_all = r_cov_all + np.float32(0.5) * aa_width
    inv_cell = 1.0 / cell
    c0_all = np.maximum(0, ((pos32[:, 0] - r_box_all - x_min) * inv_cell).astype(np.int32))
    c1_all = np.minimum(grid_res, ((pos32[:, 0] + r_box_all - x_min) * inv_cell).astype(np.int32) + 2)
    r0_all = np.maximum(0, ((pos32[:, 1] - r_box_all - y_min) * inv_cell).astype(np.int32))
    r1_all = np.minimum(grid_res, ((pos32[:, 1] + r_box_all - y_min) * inv_cell).astype(np.int32) + 2)
    in_view = (c0_all < c1_all) & (r0_all < r1_all)
    active_ids = np.flatnonzero(in_view)
    if active_ids.size > 1:
        active_ids = active_ids[np.argsort(-(pos32[active_ids, 2] + r_cov_all[active_ids]))]
    sc_cutoff = np.float32(2.5)  # exp(-4 * 2.5) = 4.5e-5 -> negligible scalar contribution
    decay_k = np.float32(-4.0)
    zero32 = np.float32(0.0)

    for idx in active_ids.tolist():
        c0, c1 = int(c0_all[idx]), int(c1_all[idx])
        r0, r1 = int(r0_all[idx]), int(r1_all[idx])
        pz = pos32[idx, 2]
        r_cov = r_cov_all[idx]
        patch_z = z_buf[r0:r1, c0:c1]
        patch_occ = occ[r0:r1, c0:c1]
        z_top = pz + r_cov
        min_pz = float(patch_z.min())
        fully_occluded = z_top <= min_pz and float(patch_occ.min()) >= 1.0
        if fully_occluded and (not want_scalars or (min_pz - float(z_top)) > float(sc_cutoff)):
            continue
        px = pos32[idx, 0]
        py = pos32[idx, 1]
        dx = xs[c0:c1][None, :] - px
        dy = ys[r0:r1][:, None] - py
        d2 = dx * dx + dy * dy
        r2 = r_cov * r_cov
        inside = d2 < r2
        if not inside.any():
            continue
        dz = np.sqrt(np.maximum(r2 - d2, zero32))
        z_local = pz + dz
        closer = inside & (z_local > patch_z)
        if scalar_num is not None and scalar_wt is not None and atom_scalars is not None:
            sc_val = np.float32(atom_scalars[idx])
            p_num = scalar_num[r0:r1, c0:c1]
            p_wt = scalar_wt[r0:r1, c0:c1]
            if closer.any():
                rescale = closer & np.isfinite(patch_z)
                if rescale.any():
                    factor = np.exp(decay_k * (z_local[rescale] - patch_z[rescale]))
                    p_num[rescale] *= factor
                    p_wt[rescale] *= factor
                patch_z[closer] = z_local[closer]
                if group_buf is not None and atom_groups is not None:
                    group_buf[r0:r1, c0:c1][closer] = np.int16(atom_groups[idx])
            w_in = np.exp(decay_k * np.maximum(patch_z[inside] - z_local[inside], zero32))
            p_num[inside] += w_in * sc_val
            p_wt[inside] += w_in
        elif closer.any():
            patch_z[closer] = z_local[closer]
            if group_buf is not None and atom_groups is not None:
                group_buf[r0:r1, c0:c1][closer] = np.int16(atom_groups[idx])
        if not fully_occluded:
            soft = np.clip((r_cov - np.sqrt(d2)) / aa_width + np.float32(0.5), zero32, np.float32(1.0))
            np.maximum(patch_occ, soft, out=patch_occ)

    valid = np.isfinite(z_buf)
    normals = np.zeros((grid_res, grid_res, 3), dtype=np.float32)
    normals[:, :, 2] = 1.0
    if not valid.any():
        empty_z = np.full_like(occ, np.nan)
        return _SphereProjection25D(
            bounds=(x_min, x_max, y_min, y_max),
            occ=occ,
            z_smooth=np.zeros_like(occ),
            z_raw=empty_z,
            normals=normals,
            scalars=None,
        )

    z_raw = np.where(valid, z_buf, np.float32(np.nan))
    z_min_val = np.float32(float(z_buf[valid].min()) - max_r * 0.5)
    z_filled = np.where(valid, z_buf, z_min_val)

    # Cap pixel-space blur in physical Angstroms so very large macromolecules (>150 A) don't blur away.
    sigma_px = min(float(smooth_sigma), max(0.45, 0.45 / max(cell, 1e-6))) if smooth_sigma > 0 else 0.0
    occ_smooth = gaussian_blur_2d(occ, sigma_px * 0.75) if sigma_px > 0 else np.where(valid, occ, np.float32(0.0))
    w_valid = valid.astype(np.float32)
    w_blur = gaussian_blur_2d(w_valid, sigma_px)
    z_num = gaussian_blur_2d(z_filled * w_valid, sigma_px)
    z_smooth = np.divide(z_num, w_blur, out=np.full_like(z_filled, z_min_val), where=w_blur > np.float32(1e-6))

    dz_dy, dz_dx = np.gradient(z_smooth, np.float32(cell))
    slope_cap = np.float32(3.5)
    nx_arr = np.clip(-dz_dx, -slope_cap, slope_cap)
    ny_arr = np.clip(-dz_dy, -slope_cap, slope_cap)
    nz_arr = np.ones_like(nx_arr)
    n_len = np.sqrt(nx_arr * nx_arr + ny_arr * ny_arr + nz_arr * nz_arr)
    normals[:, :, 0] = nx_arr / n_len
    normals[:, :, 1] = ny_arr / n_len
    normals[:, :, 2] = nz_arr / n_len

    scalar_smooth = None
    if scalar_num is not None and scalar_wt is not None:
        raw_sc = np.divide(scalar_num, scalar_wt, out=np.zeros_like(scalar_num), where=scalar_wt > np.float32(1e-12))
        sc_extrap = extrapolate_outside_mask(raw_sc, scalar_wt > np.float32(1e-12), max(1.4, sigma_px * 1.4))
        scalar_smooth = gaussian_blur_2d(sc_extrap, sigma_px * 1.4) if sigma_px > 0 else sc_extrap

    return _SphereProjection25D(
        bounds=(x_min, x_max, y_min, y_max),
        occ=occ_smooth,
        z_smooth=z_smooth,
        z_raw=z_raw,
        normals=normals,
        scalars=scalar_smooth,
        groups=group_buf,
    )


def build_molecular_surface(
    positions: np.ndarray,
    radii: np.ndarray,
    *,
    color: str = "steelblue",
    surface_style: str = "banded",
    surface_bands: int | None = None,
    surface_gradient_strength: float = 1.25,
    opacity: float = 0.65,
    probe_radius: float = 1.4,
    smooth_sigma: float = 1.0,
    grid_res: int = 150,
    fixed_bounds: tuple[float, float, float, float] | None = None,
    atom_scalars: np.ndarray | None = None,
    atom_groups: np.ndarray | None = None,
    group_colors: Sequence[str] | None = None,
    palette: str = "vik",
    scalar_range: tuple[float, float] | None = None,
    outline_width: float | None = None,
    outline_color: str = "",
    layer: str = "front",
) -> MolecularSurface:
    """Build a pure-vector external molecular/protein surface.

    Supports both uniform-colour matte-satin shading (``flat`` / ``schematic`` /
    ``banded`` / ``smooth`` / ``contour`` / ``dot``) and per-atom scalar
    colouring (hydrophobicity, electrostatic charge, chain, or B-factor) using
    the shared directional half-Lambert engine (zero white glare bleaching).
    """
    if grid_res < 2:
        raise ValueError(f"grid_res must be >= 2, got {grid_res}")
    pos = np.asarray(positions, dtype=float)
    rad = np.asarray(radii, dtype=float)
    if len(pos) == 0:
        return MolecularSurface(color=color, surface_style=surface_style, opacity=opacity, layer=layer)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3), got {pos.shape}")
    if rad.ndim != 1 or len(rad) != len(pos):
        raise ValueError(f"radii length ({len(rad)}) must match positions length ({len(pos)})")
    if atom_scalars is not None:
        sc_arr = np.asarray(atom_scalars, dtype=float)
        if sc_arr.ndim != 1 or len(sc_arr) != len(pos):
            raise ValueError(f"atom_scalars length ({len(sc_arr)}) must match positions length ({len(pos)})")
    grp_arr: np.ndarray | None = None
    if atom_groups is not None:
        grp_arr = np.asarray(atom_groups, dtype=np.int16)
        if grp_arr.ndim != 1 or len(grp_arr) != len(pos):
            raise ValueError(f"atom_groups length ({len(grp_arr)}) must match positions length ({len(pos)})")

    proj = _project_25d_spheres(
        pos,
        rad,
        probe_radius=probe_radius,
        smooth_sigma=smooth_sigma,
        grid_res=grid_res,
        fixed_bounds=fixed_bounds,
        atom_scalars=atom_scalars,
        atom_groups=grp_arr,
    )
    x_min, x_max, y_min, y_max = proj.bounds
    iso = 0.44
    mask_full = proj.occ >= iso
    crop = crop_nonzero_grid(mask_full, pad=6) if mask_full.any() else None
    outer_loops = (
        pad_and_contour(
            crop.slice_of(proj.occ), iso, crop, min_perimeter=MIN_LOOP_PERIMETER * 0.6, spacing=2.0, adaptive_tol=0.20
        )
        if crop is not None
        else []
    )
    if crop is None or not outer_loops:
        return MolecularSurface(
            resolution=grid_res,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            color=color,
            surface_style=surface_style,
            opacity=opacity,
            layer=layer,
        )

    z_c = crop.slice_of(proj.z_smooth)
    mask = crop.slice_of(mask_full)
    nrm_c = crop.slice_of(proj.normals)
    sc_c = crop.slice_of(proj.scalars) if proj.scalars is not None else None

    z_mean = float(z_c[mask].mean())
    want_shade = surface_style in SHADED_STYLES and surface_gradient_strength > 0
    light_field = half_lambert_field(nrm_c, mask, extrap_sigma=1.4, blur_sigma=0.9) if want_shade else None
    lobe = LobeContour2D(loops=outer_loops, phase="pos", z_depth=z_mean)

    if proj.groups is not None and group_colors:
        # Categorical front-owner surface colouring (e.g. --surf-color chain) — zero inter-group colour bleeding
        grp_c = crop.slice_of(proj.groups)
        resolved_gc = [resolve_color(c) for c in group_colors]
        valid_g = grp_c[mask]
        valid_g = valid_g[valid_g >= 0]
        if valid_g.size > 0:
            uniq_g, cnt_g = np.unique(valid_g, return_counts=True)
            order = [int(uniq_g[i]) for i in np.argsort(-cnt_g)]
            lobe.prop_base_color = resolved_gc[order[0] % len(resolved_gc)]
            for g_id in order[1:]:
                g_field = gaussian_blur_2d((grp_c == g_id).astype(np.float32), 0.7)
                g_loops = pad_and_contour(g_field, 0.5, crop, min_perimeter=6.0, spacing=2.4, adaptive_tol=0.20)
                if g_loops:
                    lobe.prop_bands.append((g_loops, resolved_gc[g_id % len(resolved_gc)]))
            if light_field is not None:
                lobe.shadow_bands, lobe.highlight_bands = extract_neutral_shade_bands(
                    light_field,
                    mask,
                    crop,
                    surface_style=surface_style,
                    surface_gradient_strength=surface_gradient_strength,
                    min_perimeter=7.0,
                    spacing=3.8,
                )
        else:
            lobe.prop_base_color = resolve_color(color)
    elif sc_c is not None:
        # Property-coloured surface (hydrophobicity / charge / B-factor)
        sc_vals = sc_c[mask]
        if scalar_range is not None:
            vmin, vmax = float(scalar_range[0]), float(scalar_range[1])
            if not (isfinite(vmin) and isfinite(vmax)) or vmin > vmax:
                raise ValueError("scalar_range must have finite bounds with vmin <= vmax")
        else:
            vmin, vmax = map(float, np.percentile(sc_vals, [3, 97]))
        n_prop = resolve_surface_bands(surface_style, surface_bands, default_banded=16, default_smooth=24)
        bands = extract_scalar_and_shade(
            crop,
            mask,
            sc_c,
            None,
            vmin,
            vmax,
            lambda t: palette_color(palette, t).hex,
            n_bands=n_prop,
            surface_style=surface_style,
            want_shade=light_field is not None,
            surface_gradient_strength=surface_gradient_strength,
            scalar_blur=0.0,
            band_min_perimeter=6.0,
            band_spacing=3.8,
            shade_min_perimeter=7.0,
            shade_spacing=3.8,
            light_field=light_field,
        )
        lobe.prop_base_color = bands.base_color
        lobe.prop_bands = bands.prop_bands
        lobe.shadow_bands = bands.shadow_bands
        lobe.highlight_bands = bands.highlight_bands
    elif light_field is not None:
        n_bands = resolve_surface_bands(surface_style, surface_bands)
        sp = 4.4 if n_bands >= 12 else 4.0
        lobe.shade_bands = extract_shaded_bands(
            light_field,
            mask,
            crop,
            n_bands=n_bands,
            min_perimeter=5.0,
            spacing=sp,
        )
    elif surface_style in WIREFRAME_STYLES:
        n_iso = max(2, int(surface_bands)) if surface_bands is not None else (12 if surface_style == "dot" else 8)
        for lps in extract_elevation_contours(
            z_c,
            mask,
            crop,
            n_levels=n_iso,
            min_perimeter=8.0,
            spacing=3.4,
            extrap_sigma=0.0,
            blur_sigma=0.0,
            lo_pct=0.0,
            hi_pct=100.0,
            level_lo=0.10,
            level_hi=0.92,
        ):
            lobe.mesh_iso_loops.extend(lps)

    if surface_style == "creased":
        span = max(x_max - x_min, y_max - y_min)
        lobe.crease_lines = extract_depth_creases(
            crop.slice_of(proj.z_raw), mask, crop, dz_jump=depth_crease_jump(span)
        )

    color = resolve_color(color)
    outline_color = resolve_color(outline_color) if outline_color else ""
    lx_min, lx_max, ly_min, ly_max = tight_loop_bounds(lobe.loops, grid_res, x_min, x_max, y_min, y_max)
    return MolecularSurface(
        lobe=lobe,
        resolution=grid_res,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        lobe_x_min=lx_min,
        lobe_x_max=lx_max,
        lobe_y_min=ly_min,
        lobe_y_max=ly_max,
        color=color,
        surface_style=surface_style,
        opacity=opacity,
        outline_width=outline_width,
        outline_color=outline_color,
        layer=layer,
        categorical_prop=grp_arr is not None,
    )


# ---------------------------------------------------------------------------
# Exact rolling-ball percolation 3D internal cavity SDF
# ---------------------------------------------------------------------------


def _minimax_bottleneck_3d(d_grid: np.ndarray) -> np.ndarray:
    """Compute exact 3D minimax escape radius ``B(x) = max_{P: x -> box} min_{y in P} D(y)``.

    Uses exact 6-direction alternating slice Gauss-Seidel fast sweeping to full
    convergence (zero premature iteration cap, so tortuous winding channels
    always escape cleanly), with exact boundary condition ``B(x_b) == D(x_b)``
    on all 6 outer faces.
    """
    nx, ny, nz = d_grid.shape
    b = np.full_like(d_grid, -np.inf, dtype=np.float32)
    b[0, :, :] = d_grid[0, :, :]
    b[-1, :, :] = d_grid[-1, :, :]
    b[:, 0, :] = d_grid[:, 0, :]
    b[:, -1, :] = d_grid[:, -1, :]
    b[:, :, 0] = d_grid[:, :, 0]
    b[:, :, -1] = d_grid[:, :, -1]
    eps = np.float32(1e-6)
    while True:
        prev = b[1:-1, 1:-1, 1:-1].copy()
        for i in range(1, nx - 1):
            np.maximum(
                b[i, 1:-1, 1:-1],
                np.minimum(d_grid[i, 1:-1, 1:-1], b[i - 1, 1:-1, 1:-1]),
                out=b[i, 1:-1, 1:-1],
            )
        for i in range(nx - 2, 0, -1):
            np.maximum(
                b[i, 1:-1, 1:-1],
                np.minimum(d_grid[i, 1:-1, 1:-1], b[i + 1, 1:-1, 1:-1]),
                out=b[i, 1:-1, 1:-1],
            )
        for j in range(1, ny - 1):
            np.maximum(
                b[1:-1, j, 1:-1],
                np.minimum(d_grid[1:-1, j, 1:-1], b[1:-1, j - 1, 1:-1]),
                out=b[1:-1, j, 1:-1],
            )
        for j in range(ny - 2, 0, -1):
            np.maximum(
                b[1:-1, j, 1:-1],
                np.minimum(d_grid[1:-1, j, 1:-1], b[1:-1, j + 1, 1:-1]),
                out=b[1:-1, j, 1:-1],
            )
        for k in range(1, nz - 1):
            np.maximum(
                b[1:-1, 1:-1, k],
                np.minimum(d_grid[1:-1, 1:-1, k], b[1:-1, 1:-1, k - 1]),
                out=b[1:-1, 1:-1, k],
            )
        for k in range(nz - 2, 0, -1):
            np.maximum(
                b[1:-1, 1:-1, k],
                np.minimum(d_grid[1:-1, 1:-1, k], b[1:-1, 1:-1, k + 1]),
                out=b[1:-1, 1:-1, k],
            )
        if not np.any(b[1:-1, 1:-1, 1:-1] > prev + eps):
            break
    return b


def _min_dist_grid_3d(
    pos: np.ndarray,
    rad: np.ndarray,
    lo: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
    step: float,
) -> np.ndarray:
    """Slab-by-slab float32 BLAS GEMM host clearance field ``D(x) = min_a(|x - r_a| - r_a)``.

    Avoids allocating 3D coordinate meshgrids (zero ``(N, 3)`` array), keeping peak scratch
    RAM below ~0.5 MB regardless of grid size.
    """
    ref = (pos - lo).astype(np.float32)
    r32 = rad.astype(np.float32)
    ref_sq = np.einsum("ij,ij->i", ref, ref)
    zero32 = np.float32(0.0)
    ry = np.arange(ny, dtype=np.float32) * np.float32(step)
    rz = np.arange(nz, dtype=np.float32) * np.float32(step)
    yy, zz = np.meshgrid(ry, rz, indexing="ij")
    slab_yz = np.column_stack([yy.ravel(), zz.ravel()])
    yz_sq = np.einsum("ij,ij->i", slab_yz, slab_yz)
    n_slab = len(slab_yz)
    q_buf = np.empty((n_slab, 3), dtype=np.float32)
    q_buf[:, 1:] = slab_yz
    d_grid = np.empty((nx, ny, nz), dtype=np.float32)
    chunk = max(128, min(n_slab, 65_536 // max(len(ref), 1)))
    for i in range(nx):
        xi = np.float32(i * step)
        q_buf[:, 0] = xi
        qsq = yz_sq + xi * xi
        out_s = d_grid[i].ravel()
        for s in range(0, n_slab, chunk):
            e = min(n_slab, s + chunk)
            d2 = q_buf[s:e] @ ref.T
            d2 *= np.float32(-2.0)
            d2 += qsq[s:e, None]
            d2 += ref_sq[None, :]
            np.maximum(d2, zero32, out=d2)
            np.sqrt(d2, out=d2)
            d2 -= r32[None, :]
            out_s[s:e] = d2.min(axis=1)
    return d_grid


def compute_cavity_volume(
    host_positions: np.ndarray,
    host_radii: np.ndarray,
    *,
    probe_radius: float | None = None,
    probe_out: float | None = None,
    trim: float | None = None,
    min_volume: float = 4.0,
    grid_n: int = 44,
    smooth_sigma: float = 0.72,
) -> CavityVolume3D | None:
    """Compute a two-probe rolling-ball solvent-excluded internal cavity SDF.

    Algorithm:
    1. Exact host clearance field ``D(x) = min_a (|x - r_a| - r_vdw_a)`` on a
       center-symmetric grid via low-RAM slab-by-slab float32 BLAS GEMM.
    2. Single-pass exact minimax escape-radius transform ``B(x)`` from the 6
       outer faces — discovers each cavity's window radius ``B(x*)`` and
       topological prominence ``D(x*) - B(x*)``, preventing both large-pore
       hollowing (MOFs, large cages) and exterior false positives (flat sheets,
       parallel plates, crevices between separated cages).
    3. Two-probe SES subtraction using exact anisotropic ``edt_3d``: an outer rolling
       probe (automatic proportional minimax ``max(b_pk + 0.25, min(4.0, 2.5*b_pk))``
       or explicit *probe_out*) seals open windows with exact additive 6-face BC,
       while an inner probe rolls strictly inside the sealed zone and dilates back
       to ``D = 0``.
    """
    if probe_radius is not None and (not isfinite(float(probe_radius)) or float(probe_radius) < 0.0):
        raise ValueError(f"probe_radius must be finite and >= 0, got {probe_radius}")
    if probe_out is not None and (not isfinite(float(probe_out)) or float(probe_out) <= 0.0):
        raise ValueError(f"probe_out must be finite and > 0, got {probe_out}")
    if probe_radius is not None and probe_out is not None and float(probe_radius) >= float(probe_out):
        raise ValueError(f"probe_radius ({probe_radius}) must be < probe_out ({probe_out})")
    if trim is not None and (not isfinite(float(trim)) or float(trim) < 0.0):
        raise ValueError(f"trim must be finite and >= 0, got {trim}")
    if not isfinite(float(min_volume)) or float(min_volume) < 0.0:
        raise ValueError(f"min_volume must be finite and >= 0, got {min_volume}")
    if isinstance(grid_n, bool) or not isinstance(grid_n, int) or grid_n < 16:
        raise ValueError(f"grid_n must be an integer >= 16, got {grid_n}")
    pos = np.asarray(host_positions, dtype=float)
    rad = np.asarray(host_radii, dtype=float)
    if len(pos) < 4:
        return None

    c_mid = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
    pad = max(float(rad.max()) + 0.8, (float(probe_radius) + 0.8) if probe_radius is not None else 2.8)
    span = (pos.max(axis=0) - pos.min(axis=0)) + 2.0 * pad
    # Keep physical voxel spacing <= ~0.65 A on elongated supercells (auto floor capped at 96),
    # while always honoring larger explicit user grid_n requests (e.g. grid_n=160).
    grid_n = max(grid_n, min(96, int(np.ceil(float(span.max()) / 0.65)) + 1))
    step = float(span.max()) / max(grid_n - 1, 1)
    nx = max(14, int(np.ceil(span[0] / step)) + 1)
    ny = max(14, int(np.ceil(span[1] / step)) + 1)
    nz = max(14, int(np.ceil(span[2] / step)) + 1)
    # Center-symmetric grid origin so symmetric cages sample symmetrically
    lo = c_mid - 0.5 * np.array([nx - 1, ny - 1, nz - 1], dtype=float) * step
    gx = lo[0] + np.arange(nx) * step
    gy = lo[1] + np.arange(ny) * step
    gz = lo[2] + np.arange(nz) * step

    # 1. Exact clearance field D(x) = min_a(|x - r_a| - r_vdw_a)
    d_grid = _min_dist_grid_3d(pos, rad, lo, nx, ny, nz, step)

    # 2. Single-pass exact minimax escape-radius field B(x)
    b_grid = _minimax_bottleneck_3d(d_grid)

    r_in_req = float(probe_radius) if probe_radius is not None else None
    r_out_req = float(probe_out) if probe_out is not None else None
    min_d = r_in_req if r_in_req is not None else 0.15

    if r_out_req is not None:
        trapped = (d_grid >= np.float32(min_d)) & (b_grid < np.float32(r_out_req))
    else:
        prom = d_grid - np.maximum(b_grid, np.float32(0.0))
        trapped = (d_grid >= np.float32(min_d)) & (prom > np.float32(0.08))

    if not trapped.any():
        return None

    d_flat = d_grid.ravel()
    b_flat = b_grid.ravel()
    kept_comps: list[tuple[np.ndarray, float, float, float]] = []
    for flat in connected_components_3d_flat(trapped):
        ds = d_flat[flat]
        bs = b_flat[flat]
        pk = int(np.argmax(ds))
        d_pk = float(ds[pk])
        b_pk = max(0.0, float(bs[pk]))
        p_pk = d_pk - b_pk
        if r_out_req is not None:
            if len(flat) >= 2 or d_pk >= min_d + 0.1:
                r_trim_c = float(trim) if trim is not None else min(0.5, 0.12 * r_out_req)
                kept_comps.append((flat, d_pk, r_out_req, r_trim_c))
        elif p_pk >= max(0.28, 0.16 * d_pk) and (
            (r_in_req is not None and (len(flat) >= 2 or d_pk >= r_in_req + 0.1)) or (d_pk >= 0.45 and len(flat) >= 2)
        ):
            if b_pk > 0.0:
                r_seal_c = max(b_pk + 0.25, min(4.0, 2.5 * b_pk))
                if r_in_req is not None:
                    r_seal_c = max(r_seal_c, r_in_req)
                r_trim_c = float(trim) if trim is not None else min(0.5, 0.12 * r_seal_c)
            else:
                r_seal_c, r_trim_c = 0.0, 0.0
            kept_comps.append((flat, d_pk, r_seal_c, r_trim_c))

    if not kept_comps:
        return None

    # 3. Two-probe SES sealing per constricted cavity component.
    s32, zero32 = np.float32(step), np.float32(0.0)
    ix = np.arange(nx, dtype=np.float32) * s32
    iy = np.arange(ny, dtype=np.float32) * s32
    iz = np.arange(nz, dtype=np.float32) * s32
    d_ext_cache: dict[float, np.ndarray] = {}

    def _exterior_probe_dist(r_seal: float) -> np.ndarray:
        key = round(r_seal, 3)
        cached = d_ext_cache.get(key)
        if cached is not None:
            return cached
        r32 = np.float32(r_seal)
        d_ext = edt_3d(b_grid >= r32, step)
        # Exact additive normal distance h + max(0, r_seal - d_face) beyond all 6 box faces
        np.minimum(d_ext, ix[:, None, None] + np.maximum(zero32, r32 - d_grid[0:1, :, :]), out=d_ext)
        np.minimum(d_ext, ix[::-1, None, None] + np.maximum(zero32, r32 - d_grid[-1:, :, :]), out=d_ext)
        np.minimum(d_ext, iy[None, :, None] + np.maximum(zero32, r32 - d_grid[:, 0:1, :]), out=d_ext)
        np.minimum(d_ext, iy[None, ::-1, None] + np.maximum(zero32, r32 - d_grid[:, -1:, :]), out=d_ext)
        np.minimum(d_ext, iz[None, None, :] + np.maximum(zero32, r32 - d_grid[:, :, 0:1]), out=d_ext)
        np.minimum(d_ext, iz[None, None, ::-1] + np.maximum(zero32, r32 - d_grid[:, :, -1:]), out=d_ext)
        d_ext_cache[key] = d_ext
        return d_ext

    n_vox = nx * ny * nz
    seed_mask_flat = np.zeros(n_vox, dtype=bool)
    vox_vol = step**3
    candidates: list[tuple[int, tuple[int, int, int, int, int, int], np.ndarray, float]] = []

    for c_core, d_pk, r_seal_c, r_trim_c in kept_comps:
        r_in = (
            r_in_req
            if r_in_req is not None
            else (min(1.0, 0.65 * d_pk, r_seal_c) if r_seal_c > 0.0 else min(1.0, 0.65 * d_pk))
        )
        r_eff = r_seal_c + r_trim_c

        d_ext: np.ndarray | None = None
        if r_seal_c > 0.0:
            d_ext = _exterior_probe_dist(r_seal_c)
            small_ok = (d_grid >= np.float32(r_in)) & (d_ext >= np.float32(r_eff))
            if r_trim_c > 0.0 and not small_ok.ravel()[c_core].any():
                r_eff = r_seal_c
                small_ok = (d_grid >= np.float32(r_in)) & (d_ext >= np.float32(r_eff))
        else:
            small_ok = (d_grid >= np.float32(r_in)) & (b_grid <= zero32)

        seed_mask_flat.fill(False)
        seed_mask_flat[c_core] = True
        in_flat = np.zeros(n_vox, dtype=bool)
        if small_ok.any():
            for cc in connected_components_3d_flat(small_ok):
                if seed_mask_flat[cc].any():
                    in_flat[cc] = True
        if not in_flat.any():
            in_flat[c_core] = True
        in_m = in_flat.reshape(nx, ny, nz)

        # Local EDT bounding box around the full resolved in_m (never clips tunnels!)
        in_idx = np.argwhere(in_m)
        pad_in = int(np.ceil(r_in / step)) + 3
        i0, i1 = max(0, int(in_idx[:, 0].min()) - pad_in), min(nx, int(in_idx[:, 0].max()) + pad_in + 1)
        j0, j1 = max(0, int(in_idx[:, 1].min()) - pad_in), min(ny, int(in_idx[:, 1].max()) + pad_in + 1)
        k0, k1 = max(0, int(in_idx[:, 2].min()) - pad_in), min(nz, int(in_idx[:, 2].max()) + pad_in + 1)

        in_loc = in_m[i0:i1, j0:j1, k0:k1]
        d_loc = d_grid[i0:i1, j0:j1, k0:k1]
        d_in = edt_3d(in_loc, step)
        f_loc = np.where(in_loc, d_loc, np.minimum(d_loc, np.float32(r_in) - d_in))
        if d_ext is not None:
            f_loc = np.minimum(f_loc, d_ext[i0:i1, j0:j1, k0:k1] - np.float32(r_eff))
        n_pos = int((f_loc > 0.0).sum())
        if n_pos > 0:
            candidates.append((n_pos, (i0, i1, j0, j1, k0, k1), f_loc, d_pk))

    d_ext_cache.clear()
    if not candidates:
        return None
    emitted = [cand for cand in candidates if cand[0] * vox_vol >= min_volume]
    if not emitted:
        return None

    def _assemble_smoothed_field(
        selected: list[tuple[int, tuple[int, int, int, int, int, int], np.ndarray, float]],
    ) -> tuple[np.ndarray, float]:
        f_out = np.full((nx, ny, nz), -3.0, dtype=np.float32)
        depth = 0.0
        for _, (i0, i1, j0, j1, k0, k1), f_loc, d_pk in selected:
            depth = max(depth, d_pk)
            f_out[i0:i1, j0:j1, k0:k1] = np.maximum(
                f_out[i0:i1, j0:j1, k0:k1],
                np.maximum(f_loc, np.float32(-3.0)),
            )
        if smooth_sigma > 0:
            f_blurred = gaussian_blur_3d(f_out, sigma=smooth_sigma)
            if (f_blurred > 0.0).any():
                f_out = f_blurred
        return f_out, depth

    f_cav, best_depth = _assemble_smoothed_field(emitted)
    pos_mask = f_cav > 0.0
    final_comps = connected_components_3d_flat(pos_mask)
    if not final_comps:
        return None
    if min_volume > 0.0:
        passing = [cc for cc in final_comps if len(cc) * vox_vol >= min_volume]
        if not passing:
            return None
        if len(passing) < len(final_comps):
            passing_mask = np.zeros(n_vox, dtype=bool)
            for cc in passing:
                passing_mask[cc] = True
            passing_3d = passing_mask.reshape(nx, ny, nz)
            emitted = [
                cand
                for cand in emitted
                if (
                    passing_3d[cand[1][0] : cand[1][1], cand[1][2] : cand[1][3], cand[1][4] : cand[1][5]]
                    & (cand[2] > 0.0)
                ).any()
            ]
            if not emitted:
                return None
            f_cav, best_depth = _assemble_smoothed_field(emitted)
            pos_mask = f_cav > 0.0
            final_comps = connected_components_3d_flat(pos_mask)
            if not final_comps:
                return None
    pos_idx = np.argwhere(pos_mask)
    if pos_idx.size == 0:
        return None
    approx_vol = float(len(pos_idx)) * vox_vol
    if approx_vol < min_volume:
        return None
    n_cavities = len(final_comps)
    cube = CubeData(
        atoms=[],
        origin=lo / BOHR_TO_ANG,
        steps=np.eye(3) * (step / BOHR_TO_ANG),
        grid_shape=(nx, ny, nz),
        grid_data=f_cav,
        mo_index=None,
    )
    voxels = np.column_stack([gx[pos_idx[:, 0]], gy[pos_idx[:, 1]], gz[pos_idx[:, 2]]])
    voxels.setflags(write=False)
    logger.info(
        "Void cavity: %d pocket(s), ~%.0f A^3 (max clearance %.2f A, voxel %.2f A)",
        n_cavities,
        approx_vol,
        best_depth,
        step,
    )
    return CavityVolume3D(
        voxels_3d=voxels,
        spacing=step,
        cube=cube,
        r_max=best_depth,
        approx_volume=approx_vol,
        n_cavities=n_cavities,
    )


def project_cavity_surface(
    volume: CavityVolume3D,
    *,
    rot: np.ndarray | None = None,
    source_center: np.ndarray | None = None,
    target_center: np.ndarray | None = None,
    color: str = "peru",
    surface_style: str = "banded",
    surface_bands: int | None = None,
    surface_gradient_strength: float = 1.25,
    opacity: float = 0.7,
    grid_res: int = 145,
    fixed_bounds: tuple[float, float, float, float] | None = None,
    outline_width: float | None = None,
    outline_color: str = "",
    cache: SurfaceCache | None = None,
) -> MolecularSurface:
    """Project a precomputed :class:`CavityVolume3D` to a pure-vector shaded surface."""
    color = resolve_color(color)
    outline_color = resolve_color(outline_color) if outline_color else ""
    iso = 0.0
    sc = np.zeros(3) if source_center is None else np.asarray(source_center, dtype=float)
    tc = np.zeros(3) if target_center is None else np.asarray(target_center, dtype=float)
    x_min, x_max, y_min, y_max = fixed_bounds if fixed_bounds is not None else (0.0, 0.0, 0.0, 0.0)
    want_shade = surface_style in SHADED_STYLES and surface_gradient_strength > 0
    rc = (
        raycast_cube_isosurface(
            prepare_cube(volume.cube, cache=cache, cache_key="cavity"),
            iso,
            rot,
            sc,
            tc,
            compute_normals=want_shade,
            res=grid_res,
            fixed_bounds=fixed_bounds,
        )
        if volume.cube is not None
        else None
    )
    if rc is None or not rc.hit.any():
        return MolecularSurface(
            resolution=grid_res,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            color=color,
            surface_style=surface_style,
            opacity=opacity,
            outline_width=outline_width,
            outline_color=outline_color,
            layer="interleaved",
        )
    lobe = raycast_to_shaded_lobe(
        rc,
        iso,
        surface_style=surface_style,
        surface_bands=surface_bands,
        min_perimeter=MIN_LOOP_PERIMETER * 0.6,
        outer_spacing=2.0,
        extrap_sigma=1.5,
        blur_sigma=1.0,
        z_depth=rc.z_mid,
        shaded=want_shade,
    )
    if lobe is not None and surface_style in WIREFRAME_STYLES:
        crop = crop_nonzero_grid(rc.hit, pad=6) or CropWindow(0, rc.resolution, 0, rc.resolution, rc.resolution)
        n_iso = max(2, int(surface_bands)) if surface_bands is not None else (12 if surface_style == "dot" else 8)
        for lps in extract_elevation_contours(
            crop.slice_of(rc.z_front), crop.slice_of(rc.hit), crop, n_levels=n_iso, min_perimeter=6.0, spacing=2.4
        ):
            lobe.mesh_iso_loops.extend(lps)
    lx_min, lx_max, ly_min, ly_max = (
        tight_loop_bounds(lobe.loops, rc.resolution, rc.x_min, rc.x_max, rc.y_min, rc.y_max)
        if lobe is not None
        else (None, None, None, None)
    )
    return MolecularSurface(
        lobe=lobe,
        resolution=rc.resolution,
        x_min=rc.x_min,
        x_max=rc.x_max,
        y_min=rc.y_min,
        y_max=rc.y_max,
        lobe_x_min=lx_min,
        lobe_x_max=lx_max,
        lobe_y_min=ly_min,
        lobe_y_max=ly_max,
        color=color,
        surface_style=surface_style,
        opacity=opacity,
        outline_width=outline_width,
        outline_color=outline_color,
        layer="interleaved",
    )


# ---------------------------------------------------------------------------
# SVG emission
# ---------------------------------------------------------------------------


def molecular_surface_svg(
    surf: MolecularSurface,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
    *,
    stroke_width: float = 1.5,
    mesh_inner_width: float = 0.8,
    outline_width: float | None = None,
    outline_color: str | None = None,
    config: RenderConfig | None = None,
    clip_id: str | None = None,
) -> list[str]:
    """Emit pure core SVG 1.1 elements for a :class:`MolecularSurface`."""
    lobe = surf.lobe
    if lobe is None or not lobe.loops:
        return []

    eff_out_w = (surf.outline_width or 0.0) if outline_width is None else outline_width
    raw_out_col = surf.outline_color if outline_color is None else outline_color
    eff_out_col = resolve_color(raw_out_col) if raw_out_col else ""
    fill_hex = resolve_color(surf.color)
    cid = clip_id or next_clip_id("ms")

    if lobe.prop_base_color:
        d_outer = combined_path_d(lobe.loops, surf, scale, cx, cy, canvas_w, canvas_h)
        if not d_outer:
            return []
        out_col = eff_out_col or "#243044"
        out_w = eff_out_w if eff_out_w > 0 else 0.0
        if surf.surface_style in WIREFRAME_STYLES:
            sw_in = mesh_inner_width * 1.4 if surf.surface_style == "dot" else mesh_inner_width
            sw_out = max(out_w, stroke_width * 1.2 if surf.surface_style == "dot" else stroke_width)
            dash_in = (
                f' stroke-dasharray="0 {max(2.0, sw_in * 1.8):.1f}" stroke-linecap="round"'
                if surf.surface_style == "dot"
                else ""
            )
            dash_out = (
                f' stroke-dasharray="0 {max(2.5, sw_out * 1.8):.1f}" stroke-linecap="round"'
                if surf.surface_style == "dot"
                else ""
            )
            lines: list[str] = [
                "  <defs>",
                f'    <clipPath id="{cid}"><path d="{d_outer}" clip-rule="evenodd"/></clipPath>',
                "  </defs>",
                f'  <g opacity="{surf.opacity:.3f}">',
                f'    <g clip-path="url(#{cid})">',
            ]
            for loops, col in lobe.prop_bands:
                d = combined_path_d(loops, surf, scale, cx, cy, canvas_w, canvas_h)
                if d:
                    lines.append(
                        f'      <path d="{d}" fill="none" stroke="{col}" stroke-width="{sw_in:.2f}"{dash_in}/>'
                    )
            lines.append("    </g>")
            lines.append(
                f'    <path d="{d_outer}" fill="none" stroke="{out_col}" '
                f'stroke-width="{sw_out:.2f}" stroke-linejoin="round"{dash_out}/>'
            )
            lines.append("  </g>")
            return lines
        return render_scalar_bands_svg(
            d_outer,
            cid,
            surf.opacity,
            lobe.prop_base_color,
            lobe.prop_bands,
            lobe.shadow_bands,
            lobe.highlight_bands,
            surf,
            scale,
            cx,
            cy,
            canvas_w,
            canvas_h,
            outline_width=out_w,
            outline_color=out_col,
            crease_lines=lobe.crease_lines,
            stroke_prop_bands=(surf.surface_style == "creased" and surf.categorical_prop),
        )

    # Single-colour surface delegates directly to contours.render_lobe_svg
    out_col = eff_out_col or Color.from_hex(fill_hex).darken(strength=1.2).hex
    style = "contour" if surf.surface_style == "mesh" else surf.surface_style
    return render_lobe_svg(
        lobe,
        surf,
        fill_hex,
        surf.opacity,
        scale,
        cx,
        cy,
        canvas_w,
        canvas_h,
        surface_style=style,
        stroke_width=stroke_width,
        mesh_inner_width=mesh_inner_width,
        outline_width=eff_out_w,
        outline_color=out_col,
        config=config,
        clip_id=cid,
    )

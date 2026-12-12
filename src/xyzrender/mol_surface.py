"""External 2.5D molecular surfaces (``--surf``) and 3D percolation cavities (``--void``)."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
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
    crop_nonzero_grid,
    extract_depth_creases,
    extract_mesh_geometry,
    extract_neutral_shade_bands,
    extract_shaded_bands,
    gaussian_blur_2d,
    half_lambert_field,
    mask_far_outside,
    neutral_shade_svg,
    pad_and_contour,
    raycast_cube_isosurface,
    raycast_to_shaded_lobe,
    render_clipped_bands_svg,
    render_lobe_svg,
    resolve_surface_bands,
)
from xyzrender.cube import BOHR_TO_ANG, CubeData

if TYPE_CHECKING:
    from xyzrender.types import RenderConfig

_MOL_SURF_SEQ = itertools.count(1)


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
    surface_style: str = "banded"  # "banded" | "smooth" | "flat" | "schematic" | "contour" | "dot" | "mesh"
    opacity: float = 0.65
    outline_width: float = 0.0
    outline_color: str = ""
    # Optional scalar property colour bands (e.g. hydrophobicity, charge, chain)
    prop_base_color: str = ""
    prop_bands: list[tuple[list[np.ndarray], str]] = field(default_factory=list)
    shadow_bands: list[tuple[list[np.ndarray], float]] = field(default_factory=list)
    highlight_bands: list[tuple[list[np.ndarray], float]] = field(default_factory=list)
    # Depth placement: "front" (drawn after atoms), "back" (behind atoms), "interleaved" (at z_depth)
    layer: str = "front"


@dataclass(frozen=True)
class CavityVolume3D:
    """Cached 3D rolling-ball sealed cavity SDF (rotation-invariant for GIFs)."""

    voxels_3d: np.ndarray  # (M, 3) Å interior sample points
    spacing: float
    cube: CubeData | None = None  # smoothed 3D signed-distance field F_cav(x)
    r_max: float = 0.0


def _project_25d_spheres(
    positions: np.ndarray,
    radii: np.ndarray,
    *,
    probe_radius: float = 1.4,
    smooth_sigma: float = 1.6,
    grid_res: int = 160,
    fixed_bounds: tuple[float, float, float, float] | None = None,
    atom_scalars: np.ndarray | None = None,
) -> tuple[tuple[float, float, float, float], np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Fast vectorized 2.5D smoothed solvent-excluded depth + normal projection.

    Inflates each atom by ``radii + probe_radius * 0.55``, rasterizes exact
    hemispherical depth buffers in NumPy (O(N_atoms) local bounding-box updates),
    smooths inter-sphere seams, and derives analytic 3D camera-space outward
    normals ``(grid_res, grid_res, 3)`` from ``(-dz/dx, -dz/dy, 1)``.
    """
    eff_r = np.asarray(radii, dtype=float) + probe_radius * 0.55
    max_r = float(eff_r.max()) if eff_r.size else 2.0

    if fixed_bounds is not None:
        x_min, x_max, y_min, y_max = fixed_bounds
    else:
        pad = max_r + 1.2
        x_min = float(positions[:, 0].min()) - pad
        x_max = float(positions[:, 0].max()) + pad
        y_min = float(positions[:, 1].min()) - pad
        y_max = float(positions[:, 1].max()) + pad

    span = max(x_max - x_min, y_max - y_min, 1e-6)
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    half = 0.5 * span
    x_min, x_max = cx - half, cx + half
    y_min, y_max = cy - half, cy + half
    cell = span / max(grid_res - 1, 1)

    z_buf = np.full((grid_res, grid_res), -np.inf, dtype=np.float32)
    occ = np.zeros((grid_res, grid_res), dtype=np.float32)
    scalar_num = np.zeros((grid_res, grid_res), dtype=np.float32) if atom_scalars is not None else None
    scalar_wt = np.zeros((grid_res, grid_res), dtype=np.float32) if atom_scalars is not None else None

    xs = np.linspace(x_min, x_max, grid_res, dtype=np.float32)
    ys = np.linspace(y_min, y_max, grid_res, dtype=np.float32)

    # Pass 1: Complete the exact front z-buffer and occupancy (commutative max -> permutation-invariant)
    n_atoms = len(positions)
    for idx in range(n_atoms):
        px = np.float32(positions[idx, 0])
        py = np.float32(positions[idx, 1])
        pz = np.float32(positions[idx, 2])
        r = np.float32(eff_r[idx])
        r2 = r * r
        c0 = max(0, int((float(px) - float(r) - x_min) / cell))
        c1 = min(grid_res, int((float(px) + float(r) - x_min) / cell) + 2)
        r0 = max(0, int((float(py) - float(r) - y_min) / cell))
        r1 = min(grid_res, int((float(py) + float(r) - y_min) / cell) + 2)
        if c0 >= c1 or r0 >= r1:
            continue
        dx = xs[c0:c1][None, :] - px
        dy = ys[r0:r1][:, None] - py
        d2 = dx * dx + dy * dy
        inside = d2 < r2
        if not inside.any():
            continue
        dz = np.sqrt(np.maximum(r2 - d2, np.float32(0.0)))
        z_local = pz + dz
        patch_z = z_buf[r0:r1, c0:c1]
        closer = inside & (z_local > patch_z)
        if closer.any():
            patch_z[closer] = z_local[closer]
        soft = np.clip((r - np.sqrt(d2)) / np.float32(max(cell * 1.4, 0.2)), np.float32(0.0), np.float32(1.0))
        occ[r0:r1, c0:c1] = np.maximum(occ[r0:r1, c0:c1], soft)

    # Pass 2: Accumulate scalar property weights against the COMPLETED z-buffer (100% invariant to atom order)
    if atom_scalars is not None and scalar_num is not None and scalar_wt is not None:
        for idx in range(n_atoms):
            px = np.float32(positions[idx, 0])
            py = np.float32(positions[idx, 1])
            pz = np.float32(positions[idx, 2])
            r = np.float32(eff_r[idx])
            r2 = r * r
            c0 = max(0, int((float(px) - float(r) - x_min) / cell))
            c1 = min(grid_res, int((float(px) + float(r) - x_min) / cell) + 2)
            r0 = max(0, int((float(py) - float(r) - y_min) / cell))
            r1 = min(grid_res, int((float(py) + float(r) - y_min) / cell) + 2)
            if c0 >= c1 or r0 >= r1:
                continue
            dx = xs[c0:c1][None, :] - px
            dy = ys[r0:r1][:, None] - py
            d2 = dx * dx + dy * dy
            inside = d2 < r2
            if not inside.any():
                continue
            dz = np.sqrt(np.maximum(r2 - d2, np.float32(0.0)))
            z_local = pz + dz
            depth_behind = np.maximum(z_buf[r0:r1, c0:c1] - z_local, np.float32(0.0))
            on_front = depth_behind <= np.float32(1e-4)
            w = np.where(
                inside,
                np.exp(-depth_behind * np.float32(1.5)) * np.where(on_front, np.float32(2.0), np.float32(0.3)),
                np.float32(0.0),
            )
            scalar_num[r0:r1, c0:c1] += w * np.float32(atom_scalars[idx])
            scalar_wt[r0:r1, c0:c1] += w

    valid = np.isfinite(z_buf)
    normals = np.zeros((grid_res, grid_res, 3), dtype=np.float32)
    normals[:, :, 2] = 1.0
    if not valid.any():
        return (x_min, x_max, y_min, y_max), occ, np.zeros_like(occ), normals, None

    z_min_val = np.float32(float(z_buf[valid].min()) - max_r * 0.5)
    z_filled = np.where(valid, z_buf, z_min_val)

    occ_smooth = gaussian_blur_2d(occ, smooth_sigma * 0.75)
    w_valid = valid.astype(np.float32)
    w_blur = gaussian_blur_2d(w_valid, smooth_sigma)
    z_num = gaussian_blur_2d(z_filled * w_valid, smooth_sigma)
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
        sb = gaussian_blur_2d(scalar_num, smooth_sigma * 1.4)
        sw = gaussian_blur_2d(scalar_wt, smooth_sigma * 1.4)
        scalar_smooth = np.divide(sb, sw, out=np.zeros_like(sb), where=sw > 1e-12)

    return (x_min, x_max, y_min, y_max), occ_smooth, z_smooth, normals, scalar_smooth


def _tight_loop_bounds(
    lobe: LobeContour2D | None,
    resolution: int,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Compute tight Angstrom XY bounds from contour loops (avoids forcing elongated molecules square)."""
    if lobe is None or not lobe.loops or resolution <= 1:
        return None, None, None, None
    pts = np.vstack(lobe.loops)
    if len(pts) == 0:
        return None, None, None, None
    dx = (x_max - x_min) / (resolution - 1)
    dy = (y_max - y_min) / (resolution - 1)
    return (
        float(x_min + pts[:, 1].min() * dx),
        float(x_min + pts[:, 1].max() * dx),
        float(y_min + pts[:, 0].min() * dy),
        float(y_min + pts[:, 0].max() * dy),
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
    smooth_sigma: float = 1.5,
    grid_res: int = 150,
    fixed_bounds: tuple[float, float, float, float] | None = None,
    atom_scalars: np.ndarray | None = None,
    palette: str = "vik",
    scalar_range: tuple[float, float] | None = None,
    outline_width: float = 0.0,
    outline_color: str = "",
    creases: bool = True,
    layer: str = "front",
) -> MolecularSurface:
    """Build a pure-vector external molecular/protein surface.

    Supports both uniform-colour matte-satin shading (``flat`` / ``solid`` /
    ``banded`` / ``smooth`` / ``contour`` / ``dot``) and per-atom scalar
    colouring (hydrophobicity, electrostatic charge, chain, or B-factor) using
    the shared directional half-Lambert engine (zero white glare bleaching).
    """
    pos = np.asarray(positions, dtype=float)
    rad = np.asarray(radii, dtype=float)
    if len(pos) == 0:
        return MolecularSurface(color=color, surface_style=surface_style, opacity=opacity, layer=layer)

    bounds, occ, z_s, normals, sc_s = _project_25d_spheres(
        pos,
        rad,
        probe_radius=probe_radius,
        smooth_sigma=smooth_sigma,
        grid_res=grid_res,
        fixed_bounds=fixed_bounds,
        atom_scalars=atom_scalars,
    )
    x_min, x_max, y_min, y_max = bounds
    iso = 0.44
    mask_full = occ >= iso
    crop = crop_nonzero_grid(mask_full, pad=6, up=1) if mask_full.any() else None
    outer_loops = (
        pad_and_contour(
            crop.slice_of(occ), iso, crop, min_perimeter=MIN_LOOP_PERIMETER * 0.6, spacing=2.0, adaptive_tol=0.20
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

    occ_c = crop.slice_of(occ)
    z_c = crop.slice_of(z_s)
    mask = crop.slice_of(mask_full)
    nrm_c = normals[crop.r0 : crop.r1, crop.c0 : crop.c1]
    sc_c = crop.slice_of(sc_s) if sc_s is not None else None

    z_mean = float(z_c[mask].mean())
    want_shade = surface_style in SHADED_STYLES and surface_gradient_strength > 0
    light_field = half_lambert_field(nrm_c, mask, extrap_sigma=1.4, blur_sigma=0.9) if want_shade else None
    lobe = LobeContour2D(loops=outer_loops, phase="pos", z_depth=z_mean)

    if creases and want_shade:
        lobe.crease_loops = extract_depth_creases(
            z_c,
            occ_c >= iso + 0.18,
            crop,
            percentile=94.0,
            factor=0.68,
            min_grad=0.25,
            spacing=3.4,
        )

    prop_base = ""
    prop_bands: list[tuple[list[np.ndarray], str]] = []
    shadow_bands: list[tuple[list[np.ndarray], float]] = []
    highlight_bands: list[tuple[list[np.ndarray], float]] = []

    if sc_c is not None:
        # Property-coloured surface (hydrophobicity / charge / B-factor / chain)
        sc_vals = sc_c[mask]
        if scalar_range is not None:
            vmin, vmax = scalar_range
        else:
            vmin, vmax = map(float, np.percentile(sc_vals, [3, 97]))
        sc_norm = mask_far_outside(np.clip((sc_c - vmin) / max(vmax - vmin, 1e-10), 0.0, 1.0), mask, fill=-1.0)
        n_prop = resolve_surface_bands(surface_style, surface_bands, default_banded=14, default_smooth=22)
        prop_base = palette_color(palette, 0.0).hex
        for k in range(1, n_prop):
            lps = pad_and_contour(sc_norm, k / n_prop, crop, min_perimeter=6.0, spacing=3.8)
            if lps:
                prop_bands.append((lps, palette_color(palette, k / (n_prop - 1)).hex))

        if light_field is not None:
            shadow_bands, highlight_bands = extract_neutral_shade_bands(
                light_field,
                mask,
                crop,
                surface_style=surface_style,
                surface_gradient_strength=surface_gradient_strength,
                min_perimeter=7.0,
                spacing=3.8,
            )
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
        z_surf = z_c[mask]
        z_lo, z_hi = float(z_surf.min()), float(z_surf.max())
        if z_hi > z_lo + 0.2:
            n_iso = max(2, int(surface_bands)) if surface_bands is not None else (12 if surface_style == "dot" else 8)
            for thr in np.linspace(z_lo + 0.1 * (z_hi - z_lo), z_hi - 0.08 * (z_hi - z_lo), n_iso):
                lps = pad_and_contour(np.where(mask, z_c, z_lo - 5.0), float(thr), crop, min_perimeter=8.0, spacing=3.4)
                lobe.mesh_iso_loops.extend(lps)

    color = resolve_color(color)
    outline_color = resolve_color(outline_color) if outline_color else ""
    lx_min, lx_max, ly_min, ly_max = _tight_loop_bounds(lobe, grid_res, x_min, x_max, y_min, y_max)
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
        prop_base_color=prop_base,
        prop_bands=prop_bands,
        shadow_bands=shadow_bands,
        highlight_bands=highlight_bands,
        layer=layer,
    )


# ---------------------------------------------------------------------------
# Exact rolling-ball percolation 3D internal cavity SDF
# ---------------------------------------------------------------------------


def _exterior_flood_3d(open_mask: np.ndarray) -> np.ndarray:
    """Vectorized 3D 6-connected flood-fill of *open_mask* from the 6 outer faces."""
    ext = np.zeros_like(open_mask)
    ext[0, :, :] = open_mask[0, :, :]
    ext[-1, :, :] = open_mask[-1, :, :]
    ext[:, 0, :] |= open_mask[:, 0, :]
    ext[:, -1, :] |= open_mask[:, -1, :]
    ext[:, :, 0] |= open_mask[:, :, 0]
    ext[:, :, -1] |= open_mask[:, :, -1]
    while True:
        prev = ext.copy()
        ext[1:, :, :] |= prev[:-1, :, :] & open_mask[1:, :, :]
        ext[:-1, :, :] |= prev[1:, :, :] & open_mask[:-1, :, :]
        ext[:, 1:, :] |= prev[:, :-1, :] & open_mask[:, 1:, :]
        ext[:, :-1, :] |= prev[:, 1:, :] & open_mask[:, :-1, :]
        ext[:, :, 1:] |= prev[:, :, :-1] & open_mask[:, :, 1:]
        ext[:, :, :-1] |= prev[:, :, 1:] & open_mask[:, :, :-1]
        if np.array_equal(ext, prev):
            break
    return ext


def _blur_3d(arr: np.ndarray, sigma: float = 0.7) -> np.ndarray:
    """Vectorized separable 3D Gaussian blur in float32 pure NumPy."""
    if sigma <= 0:
        return arr
    r = max(1, int(np.ceil(2.5 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / np.float32(sigma)) ** 2)
    k /= k.sum()
    out = arr.astype(np.float32, copy=True)
    for axis in range(3):
        pad_w = [(0, 0), (0, 0), (0, 0)]
        pad_w[axis] = (r, r)
        padded = np.pad(out, pad_w, mode="edge")
        acc = np.zeros_like(out)
        n = out.shape[axis]
        sl: list[slice] = [slice(None), slice(None), slice(None)]
        for i, w in enumerate(k.tolist()):
            sl[axis] = slice(i, i + n)
            acc += w * padded[tuple(sl)]
        out = acc
    return out


def compute_cavity_volume(
    host_positions: np.ndarray,
    host_radii: np.ndarray,
    *,
    probe_radius: float | None = None,
    grid_n: int = 44,
    smooth_sigma: float = 0.72,
) -> CavityVolume3D | None:
    """Compute an exact rolling-ball percolation internal cavity SDF.

    Algorithm:
    1. Exact host clearance field ``D(x) = min_a (|x - r_a| - r_vdw_a)`` via
       float32 BLAS GEMM.
    2. 2-stage coarse-to-fine exterior flood-fill from the 6 box faces through
       ``{D >= R}`` — any exterior alcove is absorbed into exterior space,
       automatically discovering the cage's critical window radius ``R_window``
       and sealing windows at ``R_seal`` just above ``R_window``.
    3. Signed-distance dilation ``F_cav(x) = min(D(x), R_seal - dist(x, Core))``
       clamped and lightly 3D-smoothed into a :class:`CubeData` so it plugs
       straight into :func:`raycast_cube_isosurface` and rotates cleanly across
       GIF frames without recomputing the 3D field.
    """
    pos = np.asarray(host_positions, dtype=float)
    rad = np.asarray(host_radii, dtype=float)
    if len(pos) < 4:
        return None

    lo = pos.min(axis=0) - 2.2
    hi = pos.max(axis=0) + 2.2
    span = hi - lo
    # Keep physical voxel spacing <= ~0.72 A on elongated supercells so
    # coarse percolation still resolves linkers without blowing up RAM.
    grid_n = min(96, max(grid_n, int(np.ceil(float(span.max()) / 0.72)) + 1))
    step = float(span.max()) / max(grid_n - 1, 1)
    nx = max(14, int(np.ceil(span[0] / step)) + 1)
    ny = max(14, int(np.ceil(span[1] / step)) + 1)
    nz = max(14, int(np.ceil(span[2] / step)) + 1)
    gx = lo[0] + np.arange(nx) * step
    gy = lo[1] + np.arange(ny) * step
    gz = lo[2] + np.arange(nz) * step
    rx = (np.arange(nx) * step).astype(np.float32)
    ry = (np.arange(ny) * step).astype(np.float32)
    rz = (np.arange(nz) * step).astype(np.float32)
    xx, yy, zz = np.meshgrid(rx, ry, rz, indexing="ij")
    pts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    # 1. Exact clearance field D(x) = min_a(|x - r_a| - r_vdw_a) via float32 BLAS GEMM
    # Coordinates shifted relative to lo in float64 first to avoid float32 cancellation on off-origin structures.
    hp32 = (pos - lo).astype(np.float32)
    hr32 = rad.astype(np.float32)
    hp_sq = np.einsum("ij,ij->i", hp32, hp32)
    d_clear = np.empty(len(pts), dtype=np.float32)
    for s in range(0, len(pts), 2048):
        c_pts = pts[s : s + 2048]
        c_sq = np.einsum("ij,ij->i", c_pts, c_pts)
        d2 = np.maximum(c_sq[:, None] + hp_sq[None, :] - 2.0 * (c_pts @ hp32.T), 0.0)
        d_clear[s : s + 2048] = (np.sqrt(d2) - hr32[None, :]).min(axis=1)
    d_grid = d_clear.reshape(nx, ny, nz)

    def _trapped(grid: np.ndarray, r_val: float) -> np.ndarray:
        om = grid >= r_val
        return om & ~_exterior_flood_3d(om)

    # 2. 2-stage coarse-to-fine rolling-ball window radius detection
    if probe_radius is not None:
        r_seal = float(probe_radius)
        core_mask = _trapped(d_grid, r_seal)
    else:
        d_coarse = d_grid[::2, ::2, ::2]
        r_hi_scan = min(8.0, float(span.min()) * 0.44)
        best_r_max = 0.0
        best_r_seal = 0.0
        found_coarse = False
        for r_try in np.linspace(0.5, r_hi_scan, 20):
            tr_c = _trapped(d_coarse, float(r_try))
            if int(tr_c.sum()) < 2:
                continue
            rm = float(d_coarse[tr_c].max())
            if rm > best_r_max + 0.18:
                best_r_max = rm
                best_r_seal = float(r_try)
                found_coarse = True
        if not found_coarse:
            return None

        # Refine window neck on the full-resolution grid (only 5 flood-fills!)
        delta = (r_hi_scan - 0.5) / 19.0
        lo_r = max(0.4, best_r_seal - 1.5 * delta)
        hi_r = min(best_r_max - 0.15, best_r_seal + 0.6 * delta)
        if hi_r <= lo_r:
            hi_r = best_r_seal
        tr_hi = _trapped(d_grid, hi_r)
        if not tr_hi.any():
            tr_hi = _trapped(d_grid, best_r_seal)
            hi_r = best_r_seal
        if not tr_hi.any():
            return None
        full_r_max = float(d_grid[tr_hi].max())
        best_core = tr_hi
        for _ in range(5):
            mid = 0.5 * (lo_r + hi_r)
            tr_m = _trapped(d_grid, mid)
            if int(tr_m.sum()) >= 4 and float(d_grid[tr_m].max()) >= full_r_max - 0.18:
                hi_r = mid
                best_core = tr_m
            else:
                lo_r = mid
        r_seal = max(hi_r, min(full_r_max - 0.20, hi_r + 0.12 * max(full_r_max - hi_r, 0.35)))
        core_mask = _trapped(d_grid, r_seal)
        if not core_mask.any():
            r_seal = hi_r
            core_mask = best_core

    if not core_mask.any():
        return None

    # Keep all significant trapped connected components (supports periodic supercells
    # with multiple replica cavities while rejecting tiny surface crevices).
    visited = np.zeros_like(core_mask)
    comps: list[tuple[list[tuple[int, int, int]], float]] = []
    best_comp: list[tuple[int, int, int]] = []
    best_depth = -1.0
    for start in np.argwhere(core_mask):
        si, sj, sk = int(start[0]), int(start[1]), int(start[2])
        if visited[si, sj, sk]:
            continue
        stack = [(si, sj, sk)]
        visited[si, sj, sk] = True
        comp: list[tuple[int, int, int]] = []
        comp_d = -1.0
        while stack:
            ci, cj, ck = stack.pop()
            comp.append((ci, cj, ck))
            comp_d = max(comp_d, float(d_grid[ci, cj, ck]))
            for di, dj, dk in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                ni, nj, nk = ci + di, cj + dj, ck + dk
                if 0 <= ni < nx and 0 <= nj < ny and 0 <= nk < nz and core_mask[ni, nj, nk] and not visited[ni, nj, nk]:
                    visited[ni, nj, nk] = True
                    stack.append((ni, nj, nk))
        comps.append((comp, comp_d))
        if (comp_d > best_depth + 0.2) or (abs(comp_d - best_depth) <= 0.2 and len(comp) > len(best_comp)):
            best_comp = comp
            best_depth = comp_d

    if not best_comp:
        return None

    min_vox = max(2, min(4, len(best_comp) // 2))
    kept_voxels: list[tuple[int, int, int]] = []
    for comp, comp_d in comps:
        if comp is best_comp or (len(comp) >= min_vox and comp_d >= best_depth * 0.75):
            kept_voxels.extend(comp)

    arr_c = np.array(kept_voxels, dtype=int)
    best_mask = np.zeros((nx, ny, nz), dtype=bool)
    best_mask[arr_c[:, 0], arr_c[:, 1], arr_c[:, 2]] = True
    interior = np.zeros_like(best_mask)
    interior[1:-1, 1:-1, 1:-1] = (
        best_mask[1:-1, 1:-1, 1:-1]
        & best_mask[:-2, 1:-1, 1:-1]
        & best_mask[2:, 1:-1, 1:-1]
        & best_mask[1:-1, :-2, 1:-1]
        & best_mask[1:-1, 2:, 1:-1]
        & best_mask[1:-1, 1:-1, :-2]
        & best_mask[1:-1, 1:-1, 2:]
    )
    bnd = np.argwhere(best_mask & ~interior)
    if bnd.size == 0:
        bnd = arr_c
    core_bnd_pts = np.column_stack([rx[bnd[:, 0]], ry[bnd[:, 1]], rz[bnd[:, 2]]])

    # 3. Dilate Core back out by R_seal, clipped by host vdW walls D(x)
    best_flat = best_mask.ravel()
    dist_core = np.full(len(pts), float(r_seal) + 3.0, dtype=np.float32)
    dist_core[best_flat] = 0.0
    c_lo = core_bnd_pts.min(axis=0) - (r_seal + step)
    c_hi = core_bnd_pts.max(axis=0) + (r_seal + step)
    in_cbox = (
        (pts[:, 0] >= c_lo[0])
        & (pts[:, 0] <= c_hi[0])
        & (pts[:, 1] >= c_lo[1])
        & (pts[:, 1] <= c_hi[1])
        & (pts[:, 2] >= c_lo[2])
        & (pts[:, 2] <= c_hi[2])
    )
    cand = np.flatnonzero((~best_flat) & (d_clear > -step) & in_cbox)
    cb_sq = np.einsum("ij,ij->i", core_bnd_pts, core_bnd_pts)
    for s in range(0, len(cand), 2048):
        idx_c = cand[s : s + 2048]
        c_pts = pts[idx_c]
        c_sq = np.einsum("ij,ij->i", c_pts, c_pts)
        d2 = np.maximum(c_sq[:, None] + cb_sq[None, :] - 2.0 * (c_pts @ core_bnd_pts.T), 0.0)
        dist_core[idx_c] = np.sqrt(d2.min(axis=1))

    f_cav = np.clip(np.minimum(d_clear, float(r_seal) - dist_core), -3.0, None).reshape(nx, ny, nz)
    if smooth_sigma > 0:
        f_cav = _blur_3d(f_cav, sigma=smooth_sigma)
    cube = CubeData(
        atoms=[("C", tuple(p.tolist())) for p in pos[:1]],
        origin=lo / BOHR_TO_ANG,
        steps=np.eye(3) * (step / BOHR_TO_ANG),
        grid_shape=(nx, ny, nz),
        grid_data=f_cav,
        mo_index=None,
    )
    pos_idx = np.argwhere(f_cav >= 0.15)
    if pos_idx.size == 0:
        pos_idx = arr_c
    voxels = np.column_stack([gx[pos_idx[:, 0]], gy[pos_idx[:, 1]], gz[pos_idx[:, 2]]])
    return CavityVolume3D(voxels_3d=voxels, spacing=step, cube=cube, r_max=best_depth)


def project_cavity_surface(
    volume: CavityVolume3D,
    *,
    rot: np.ndarray | None = None,
    source_center: np.ndarray | None = None,
    target_center: np.ndarray | None = None,
    color: str = "peru",
    surface_style: str = "banded",
    surface_bands: int | None = None,
    opacity: float = 0.78,
    grid_res: int = 145,
    fixed_bounds: tuple[float, float, float, float] | None = None,
    outline_width: float = 0.0,
    outline_color: str = "",
) -> MolecularSurface:
    """Project a precomputed :class:`CavityVolume3D` to a pure-vector shaded surface."""
    color = resolve_color(color)
    outline_color = resolve_color(outline_color) if outline_color else ""
    iso = 0.15
    sc = np.zeros(3) if source_center is None else np.asarray(source_center, dtype=float)
    tc = np.zeros(3) if target_center is None else np.asarray(target_center, dtype=float)
    x_min, x_max, y_min, y_max = fixed_bounds if fixed_bounds is not None else (0.0, 0.0, 0.0, 0.0)
    rc = (
        raycast_cube_isosurface(
            volume.cube,
            iso,
            rot,
            sc,
            tc,
            compute_normals=(surface_style in SHADED_STYLES),
            res=grid_res,
            nz=64,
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
    z_mid = float(np.median(rc.z_front[rc.hit] - 0.5 * rc.thickness[rc.hit]))
    lobe = raycast_to_shaded_lobe(
        rc,
        iso,
        surface_style=surface_style,
        surface_bands=surface_bands,
        min_perimeter=MIN_LOOP_PERIMETER * 0.6,
        outer_spacing=2.0,
        extrap_sigma=1.5,
        blur_sigma=1.0,
        z_depth=z_mid,
    )
    if lobe is not None and surface_style in WIREFRAME_STYLES:
        crop = crop_nonzero_grid(rc.hit, pad=6, up=1) or CropWindow(
            0, rc.resolution, 0, rc.resolution, rc.resolution, 1
        )
        mv_sm = gaussian_blur_2d(crop.slice_of(rc.max_val), 1.0)
        n_iso = max(2, int(surface_bands)) if surface_bands is not None else (12 if surface_style == "dot" else 8)
        iso_loops, _ = extract_mesh_geometry(
            mv_sm,
            iso,
            np.array([crop.r0, crop.c0], dtype=float),
            n_iso_levels=n_iso,
            n_lines=0,
            min_perimeter=6.0,
        )
        lobe.mesh_iso_loops = iso_loops
    lx_min, lx_max, ly_min, ly_max = _tight_loop_bounds(lobe, rc.resolution, rc.x_min, rc.x_max, rc.y_min, rc.y_max)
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
    outline_width: float | None = None,
    outline_color: str | None = None,
    config: RenderConfig | None = None,
) -> list[str]:
    """Emit pure core SVG 1.1 elements for a :class:`MolecularSurface`."""
    if surf.lobe is None or not surf.lobe.loops:
        return []

    eff_out_w = surf.outline_width if outline_width is None else outline_width
    raw_out_col = surf.outline_color if outline_color is None else outline_color
    eff_out_col = resolve_color(raw_out_col) if raw_out_col else ""
    fill_hex = resolve_color(surf.color)

    if surf.prop_base_color:
        d_outer = combined_path_d(surf.lobe.loops, surf, scale, cx, cy, canvas_w, canvas_h)
        if not d_outer:
            return []
        cid = f"msurf_clip_{next(_MOL_SURF_SEQ)}"
        out_col = eff_out_col or "#243044"
        out_w = eff_out_w if eff_out_w > 0 else 0.0
        if surf.surface_style in WIREFRAME_STYLES:
            dash = ' stroke-dasharray="0 4.5" stroke-linecap="round"' if surf.surface_style == "dot" else ""
            lines: list[str] = [
                "  <defs>",
                f'    <clipPath id="{cid}"><path d="{d_outer}" clip-rule="evenodd"/></clipPath>',
                "  </defs>",
                f'  <g opacity="{surf.opacity:.3f}">',
                f'    <g clip-path="url(#{cid})">',
            ]
            for loops, col in surf.prop_bands:
                d = combined_path_d(loops, surf, scale, cx, cy, canvas_w, canvas_h)
                if d:
                    lines.append(f'      <path d="{d}" fill="none" stroke="{col}" stroke-width="1.8"{dash}/>')
            lines.append("    </g>")
            lines.append(
                f'    <path d="{d_outer}" fill="none" stroke="{out_col}" '
                f'stroke-width="{max(out_w, 1.8):.2f}" stroke-linejoin="round"{dash}/>'
            )
            lines.append("  </g>")
            return lines
        inner_paths = [f'      <path d="{d_outer}" fill="{surf.prop_base_color}"/>']
        for loops, col in surf.prop_bands:
            d = combined_path_d(loops, surf, scale, cx, cy, canvas_w, canvas_h)
            if d:
                inner_paths.append(f'      <path d="{d}" fill="{col}"/>')
        inner_paths.extend(
            neutral_shade_svg(surf.shadow_bands, surf.highlight_bands, surf, scale, cx, cy, canvas_w, canvas_h)
        )
        if surf.lobe.crease_loops:
            d_cr = combined_path_d(surf.lobe.crease_loops, surf, scale, cx, cy, canvas_w, canvas_h)
            if d_cr:
                inner_paths.append(f'      <path d="{d_cr}" fill="{out_col}" fill-opacity="0.18"/>')
        return render_clipped_bands_svg(
            d_outer,
            cid,
            surf.opacity,
            inner_paths,
            outline_width=out_w,
            outline_color=out_col,
        )

    # Single-colour surface delegates directly to contours.render_lobe_svg
    out_col = eff_out_col or Color.from_hex(fill_hex).darken(strength=1.2).hex
    _style = "contour" if surf.surface_style == "mesh" else surf.surface_style
    return render_lobe_svg(
        surf.lobe,
        surf,
        fill_hex,
        surf.opacity,
        scale,
        cx,
        cy,
        canvas_w,
        canvas_h,
        surface_style=_style,
        outline_width=eff_out_w,
        outline_color=out_col,
        config=config,
    )

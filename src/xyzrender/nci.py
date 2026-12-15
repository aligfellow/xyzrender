"""NCI (Non-Covalent Interaction) surface extraction and pure-SVG rendering.

Finds connected 3D interaction regions — both NCIPLOT low-RDG (``grad < iso``)
and Multiwfn IGMH high-δg (``dg > iso``) — and renders each patch via the
shared exact float32 3D DDA engine in :mod:`xyzrender.contours` (pure-vector
SVG 1.1, PDF-safe, depth-interleaved, and 360° GIF-rotatable in ``mapped``,
``avg``, and ``uniform`` colour modes).

Usage::

    xyzrender mol-dens.cube --nci-surf mol-grad.cube -o nci.svg
"""

from __future__ import annotations

import logging
import weakref
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from xyzrender.contours import (
    SHADED_STYLES,
    WIREFRAME_STYLES,
    CropWindow,
    Lobe3D,
    LobeContour2D,
    MOLobeBatch,
    combined_path_d,
    connected_components_3d_flat,
    crop_nonzero_grid,
    cube_frame_bounds,
    extract_mesh_geometry,
    extract_neutral_shade_bands,
    extract_scalar_bands,
    extrapolate_outside_mask,
    gaussian_blur_2d,
    half_lambert_field,
    lobe_effective_z,
    mask_far_outside,
    neutral_shade_svg,
    normalize_scalar_field,
    prepare_mo_lobe_batch,
    raycast_cube_lobes,
    raycast_to_shaded_lobe,
    render_clipped_bands_svg,
    render_lobe_svg,
    resolve_surface_bands,
    scalar_bands_svg,
    tight_loop_bounds,
    voxel_positions_ang,
)
from xyzrender.cube import CubeData, refine_coarse_cube, weak_cube_cache_get, weak_cube_cache_put
from xyzrender.utils import transform_points

if TYPE_CHECKING:
    import networkx as nx

    from xyzrender.types import NCIParams, RenderConfig
    from xyzrender.utils import RigidTransform

logger = logging.getLogger(__name__)

_NCI_MIN_REGION_VOLUME_BOHR3 = 0.1  # discard 3D NCI regions smaller than this (Bohr^3)
_NCI_OUTER_BLUR = 0.65
_NCI_MIN_PERIMETER = 3.5

# ---------------------------------------------------------------------------
# NCI colormap — Blue (attractive H-bond) -> Green (vdW) -> Red (steric)
# ---------------------------------------------------------------------------
NCI_COLORMAP: list[tuple[float, str]] = [
    (0.00, "midnightblue"),  # strong attractive (H-bond)
    (0.50, "limegreen"),  # weak / vdW contact
    (1.00, "maroon"),  # steric repulsion
]

_NCI_VMIN: float = -0.5
_NCI_VMAX: float = +0.5


def _build_nci_lut(stops: list[tuple[float, str]]) -> np.ndarray:
    """Build a 256-entry RGB LUT from NCI's colour-stop definition."""
    from xyzrender.colors import Color

    color_stops = [Color.from_str(name) for _, name in stops]
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        t = i / 255.0
        for j in range(len(color_stops) - 1):
            c0 = color_stops[j]
            c1 = color_stops[j + 1]
            t0 = j / (len(color_stops) - 1)
            t1 = (j + 1) / (len(color_stops) - 1)
            if t <= t1:
                s = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
                lut[i] = (
                    int(c0.r + s * (c1.r - c0.r)),
                    int(c0.g + s * (c1.g - c0.g)),
                    int(c0.b + s * (c1.b - c0.b)),
                )
                break
        else:
            c = color_stops[-1]
            lut[i] = (c.r, c.g, c.b)
    return lut


_NCI_LUT = _build_nci_lut(NCI_COLORMAP)


def _nci_lut_hex_t(t: float) -> str:
    """Map normalized scalar ``t in [0, 1]`` to an NCI hex colour."""
    idx = int(max(0.0, min(1.0, t)) * 255)
    return f"#{int(_NCI_LUT[idx, 0]):02x}{int(_NCI_LUT[idx, 1]):02x}{int(_NCI_LUT[idx, 2]):02x}"


def _nci_colormap_hex(
    value: float,
    vmin: float = _NCI_VMIN,
    vmax: float = _NCI_VMAX,
) -> str:
    span = vmax - vmin
    t = 0.5 if span <= 0.0 else (value - vmin) / span
    return _nci_lut_hex_t(t)


_SURFACE_MODE_AUTO = "auto"
_SURFACE_MODE_LOW = "low_field"
_SURFACE_MODE_HIGH = "high_field"
_DEFAULT_LOW_ISOVALUE = 0.3
_DEFAULT_HIGH_ISOVALUE = 0.005
_NEAR_ZERO_FLOOR = 0.01


@dataclass
class NCIContours:
    """Pre-computed pure-vector NCI contour data ready for SVG rendering."""

    lobes: list[LobeContour2D] = field(default_factory=list)  # sorted back-to-front by z_depth
    resolution: int = 0
    x_min: float = 0.0
    x_max: float = 0.0
    y_min: float = 0.0
    y_max: float = 0.0
    color: str = "#228b22"  # fallback color for uniform mode
    # Tight Angstrom extent of actual lobe contours (for canvas fitting)
    lobe_x_min: float | None = None
    lobe_x_max: float | None = None
    lobe_y_min: float | None = None
    lobe_y_max: float | None = None


# ---------------------------------------------------------------------------
# Step 1: Classify field, normalize to positive-inside, and find 3D regions
# ---------------------------------------------------------------------------


def _validate_surface_cube_compatibility(color_cube: CubeData, surface_cube: CubeData) -> None:
    """Ensure the coloring cube and surface cube are voxel-aligned."""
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
    p5 = float(np.percentile(finite, 5))
    return _SURFACE_MODE_LOW if p5 >= _NEAR_ZERO_FLOOR else _SURFACE_MODE_HIGH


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
    """Transform NCIPLOT/IGMH scalar data into a smooth positive-inside float32 field.

    The transformed field satisfies ``field > isovalue`` strictly inside the
    interaction surface and ``0 <= field < isovalue`` outside (clamping NCIPLOT's
    artificial ``100.0`` sentinel background smoothly to ``0.0`` so thin wafers
    keep accurate sub-voxel thickness and bounded analytical gradients).
    """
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
    """Compute symmetric sign(lambda2)*rho colour bounds from active NCI region voxels."""
    if not regions_3d:
        return _NCI_VMIN, _NCI_VMAX
    all_vals = np.concatenate([dens_flat[r.flat_indices] for r in regions_3d])
    p = max(abs(float(np.percentile(all_vals, 2))), abs(float(np.percentile(all_vals, 98))), 0.01)
    return -p, +p


# ---------------------------------------------------------------------------
# Step 2: Build pure-vector NCI contours via batched 3D DDA ray-casting
# ---------------------------------------------------------------------------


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
    from xyzrender.colors import resolve_color

    _validate_surface_cube_compatibility(dens_cube, field_cube if field_cube is not None else grad_cube)
    surface_mode, isovalue = resolve_nci_mode_and_iso(
        grad_cube.grid_data, params.isovalue, surface_mode=surface_mode, iso_was_explicit=iso_was_explicit
    )
    from xyzrender.config import _VALID_NCI_MODES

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
            field_cube.grid_data,
            field_cube.steps,
            isovalue=isovalue,
            mode=_SURFACE_MODE_HIGH,
        )
    elif regions_3d is None:
        assert field_cube is not None
        regions_3d = find_nci_regions(
            field_cube.grid_data,
            field_cube.steps,
            isovalue=isovalue,
            mode=_SURFACE_MODE_HIGH,
        )

    if not regions_3d:
        x_min, x_max, y_min, y_max = fixed_bounds if fixed_bounds is not None else (0.0, 0.0, 0.0, 0.0)
        logger.warning(
            "No interaction patches found at isovalue %.4g (mode=%s) — try adjusting --iso",
            isovalue,
            surface_mode,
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

    if fixed_bounds is not None:
        x_min, x_max, y_min, y_max = fixed_bounds
    elif not batch.valid_lobe.any():
        logger.warning(
            "No interaction patches found at isovalue %.4g (mode=%s) — try adjusting --iso",
            isovalue,
            surface_mode,
        )
        return NCIContours(resolution=0, x_min=0.0, x_max=0.0, y_min=0.0, y_max=0.0, color=color)
    else:
        corners_rot = transform_points(
            batch.lobe_corners_ang[batch.valid_lobe].reshape(-1, 3).copy(), rot, atom_centroid, target_centroid
        )
        x_min, x_max = float(corners_rot[:, 0].min()), float(corners_rot[:, 0].max())
        y_min, y_max = float(corners_rot[:, 1].min()), float(corners_rot[:, 1].max())
        pad = max(0.5, 0.08 * max(x_max - x_min, y_max - y_min))
        x_min -= pad
        x_max += pad
        y_min -= pad
        y_max += pad

    # Square world bounds so raycast grid matches NCIContours coordinates identically
    cx_b, cy_b = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
    half_b = 0.5 * max(x_max - x_min, y_max - y_min, 1e-6)
    x_min, x_max = cx_b - half_b, cx_b + half_b
    y_min, y_max = cy_b - half_b, cy_b + half_b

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

    raycasts = raycast_cube_lobes(
        field_cube,
        batch,
        isovalue,
        rot,
        atom_centroid,
        target_centroid,
        res=ray_res,
        fixed_bounds=(x_min, x_max, y_min, y_max),
        esp_cube=dens_cube if is_mapped else None,
        compute_normals=want_shade,
        full_max=is_wire,
    )

    lobe_contours: list[LobeContour2D] = []
    for idx_r, (region, rc) in enumerate(zip(regions_3d, raycasts, strict=True)):
        if rc is None:
            continue
        pos_raw = (
            lobe_pos_list[idx_r] if lobe_pos_list is not None else voxel_positions_ang(field_cube, region.flat_indices)
        )
        lobe_pos = transform_points(pos_raw.copy(), rot, atom_centroid, target_centroid)
        z_depth = float(lobe_pos[:, 2].mean())

        lc = raycast_to_shaded_lobe(
            rc,
            isovalue,
            phase="pos",
            surface_style=surface_style,
            surface_bands=surface_bands,
            outer_blur=_NCI_OUTER_BLUR,
            min_perimeter=_NCI_MIN_PERIMETER,
            outer_spacing=1.6,
            outer_tol=None if is_wire else 0.20,
            band_min_perimeter=_NCI_MIN_PERIMETER,
            extrap_sigma=1.4,
            blur_sigma=0.8,
            fixed_range=(0.24, 0.94),
            z_depth=z_depth,
            voxel_pos=lobe_pos.astype(np.float32, copy=False),
            shaded=want_shade and not is_mapped,
        )
        if lc is None:
            continue

        if use_dens_color and dens_flat is not None:
            mean_dens = float(dens_flat[region.flat_indices].mean())
            lc.lobe_color = _nci_colormap_hex(mean_dens, vmin, vmax)

        if is_wire:
            rc_crop = crop_nonzero_grid(rc.hit, pad=6) or CropWindow(0, rc.resolution, 0, rc.resolution, rc.resolution)
            mv_sm = gaussian_blur_2d(rc_crop.slice_of(rc.max_val), _NCI_OUTER_BLUR)
            n_iso = (
                0
                if surface_style == "mesh"
                else (max(2, int(surface_bands)) if surface_bands is not None else (6 if surface_style == "dot" else 3))
            )
            n_lines = max(4, int(surface_bands)) if (surface_style == "mesh" and surface_bands is not None) else 10
            iso_loops, grid_lines = extract_mesh_geometry(
                mv_sm,
                isovalue,
                np.array([rc_crop.r0, rc_crop.c0], dtype=float),
                n_iso_levels=n_iso,
                n_lines=n_lines if surface_style == "mesh" else 0,
                min_perimeter=_NCI_MIN_PERIMETER,
            )
            lc.mesh_iso_loops = iso_loops
            lc.mesh_grid_lines = grid_lines
        elif is_mapped and rc.esp_front is not None:
            rc_crop = crop_nonzero_grid(rc.hit, pad=6) or CropWindow(0, rc.resolution, 0, rc.resolution, rc.resolution)
            hit_c = rc_crop.slice_of(rc.hit)
            sc_c = rc_crop.slice_of(rc.esp_front)
            sc_sm = gaussian_blur_2d(extrapolate_outside_mask(sc_c, hit_c, 1.5, outside_value=vmin), 0.7)
            sc_norm, is_const = normalize_scalar_field(sc_sm, vmin, vmax)
            if not is_const:
                n_prop = resolve_surface_bands(surface_style, surface_bands, default_banded=16, default_smooth=22)
                lc.prop_base_color = _nci_lut_hex_t(0.0)
                lc.prop_bands = extract_scalar_bands(
                    mask_far_outside(sc_norm, hit_c, fill=-1.0),
                    rc_crop,
                    n_prop,
                    _nci_lut_hex_t,
                    min_perimeter=_NCI_MIN_PERIMETER,
                    spacing=2.4,
                )
            else:
                lc.prop_base_color = _nci_lut_hex_t(0.5)
            if want_shade:
                nrm_c = rc_crop.slice_of(rc.normals)
                lf = half_lambert_field(nrm_c, hit_c, extrap_sigma=1.4, blur_sigma=0.8)
                lc.shadow_bands, lc.highlight_bands = extract_neutral_shade_bands(
                    lf,
                    hit_c,
                    rc_crop,
                    surface_style=surface_style,
                    surface_gradient_strength=surface_gradient_strength,
                    min_perimeter=_NCI_MIN_PERIMETER,
                    spacing=2.6,
                )

        lobe_contours.append(lc)

    lobe_contours.sort(key=lambda lc: lc.z_depth)

    all_loops = [lp for lc in lobe_contours for lp in lc.loops]
    lobe_x_min: float | None = None
    lobe_x_max: float | None = None
    lobe_y_min: float | None = None
    lobe_y_max: float | None = None
    if all_loops:
        lobe_x_min, lobe_x_max, lobe_y_min, lobe_y_max = tight_loop_bounds(
            all_loops, ray_res, x_min, x_max, y_min, y_max
        )

    return NCIContours(
        lobes=lobe_contours,
        resolution=ray_res,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        color=color,
        lobe_x_min=lobe_x_min,
        lobe_x_max=lobe_x_max,
        lobe_y_min=lobe_y_min,
        lobe_y_max=lobe_y_max,
    )


# ---------------------------------------------------------------------------
# GIF rotation cache helpers (mirrors mo.py)
# ---------------------------------------------------------------------------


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
    """Lazily build and cache refined NCI cubes + DDA batch per worker process (zero IPC pickling)."""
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
    regions = find_nci_regions(
        field_cube.grid_data,
        field_cube.steps,
        isovalue=isovalue,
        mode=_SURFACE_MODE_HIGH,
    )
    lobe_pos_list = [voxel_positions_ang(field_cube, r.flat_indices) for r in regions]
    color_range = _auto_nci_color_range(regions, dens_r.grid_data.ravel()) if regions else (_NCI_VMIN, _NCI_VMAX)
    cache["nci_mode"] = mode
    cache["nci_iso"] = isovalue
    cache["nci_regions"] = regions
    cache["nci_lobe_pos_list"] = lobe_pos_list
    cache["nci_color_range"] = color_range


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


# ---------------------------------------------------------------------------
# Step 3: Pure-SVG rendering — depth-interleaved NCI patches
# ---------------------------------------------------------------------------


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
    """Return per-lobe ``(z_depth, svg_lines)`` pairs for z-sorted rendering."""
    if not nci.lobes:
        return []

    use_occ = atom_pos is not None and atom_radii is not None
    items: list[tuple[float, list[str]]] = []
    for i, lobe in enumerate(nci.lobes):
        color = lobe.lobe_color if lobe.lobe_color is not None else nci.color
        if surface_style not in WIREFRAME_STYLES and (lobe.prop_base_color or lobe.prop_bands):
            d_all = combined_path_d(lobe.loops, nci, scale, cx, cy, canvas_w, canvas_h)
            if not d_all:
                continue
            inner = scalar_bands_svg(
                d_all, lobe.prop_base_color or color, lobe.prop_bands, nci, scale, cx, cy, canvas_w, canvas_h
            )
            inner.extend(
                neutral_shade_svg(lobe.shadow_bands, lobe.highlight_bands, nci, scale, cx, cy, canvas_w, canvas_h)
            )
            svg_lines = render_clipped_bands_svg(
                d_all,
                f"nci_p{i}",
                surface_opacity,
                inner,
                outline_width=outline_width,
                outline_color=outline_color,
            )
        else:
            svg_lines = render_lobe_svg(
                lobe,
                nci,
                color,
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
                clip_id=f"nci_{i}",
            )
        if svg_lines:
            eff_z = (
                lobe_effective_z(lobe, atom_pos, atom_radii)
                if use_occ and atom_pos is not None and atom_radii is not None
                else lobe.z_depth
            )
            items.append((eff_z, svg_lines))
    items.sort(key=lambda item: item[0])
    return items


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

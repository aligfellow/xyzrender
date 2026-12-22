"""Gaussian cube I/O, grid preparation and volume geometry."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from xyzgraph import DATA

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import TextIO

    from xyzrender.types import SurfaceCache
    from xyzrender.utils import RigidTransform

logger = logging.getLogger(__name__)

BOHR_TO_ANG = 0.52918
_PARSE_CHUNK_BYTES = 256 * 1024
_CROP_MIN_SAVINGS_RATIO = 0.75


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class CubeData:
    """Parsed Gaussian cube file."""

    atoms: list[tuple[str, tuple[float, float, float]]]  # symbol, (x,y,z) Angstrom
    origin: np.ndarray  # (3,) Bohr
    steps: np.ndarray  # (3, 3) row = step vector, Bohr
    grid_shape: tuple[int, int, int]  # (N1, N2, N3)
    grid_data: np.ndarray  # (N1, N2, N3) orbital values
    mo_index: int | None


# ---------------------------------------------------------------------------
# Cube file parser
# ---------------------------------------------------------------------------


def _read_cube_values(f: TextIO, expected: int, *, chunk_bytes: int = _PARSE_CHUNK_BYTES) -> np.ndarray:
    out = np.empty(expected, dtype=np.float32)
    filled = 0
    leftover = ""
    while True:
        raw = f.read(chunk_bytes)
        if not raw:
            text, leftover = leftover, ""
        else:
            buf = leftover + raw
            if buf[-1].isspace():
                text, leftover = buf, ""
            else:
                cut = next((i for i in range(len(buf) - 1, -1, -1) if buf[i].isspace()), -1)
                if cut < 0:
                    leftover = buf
                    continue
                text, leftover = buf[: cut + 1], buf[cut + 1 :]
        if text and not text.isspace():
            vals = np.fromstring(text, dtype=np.float32, sep=" ")
            end = filled + vals.size
            if end > expected:
                raise ValueError(f"Cube data count mismatch: got at least {end}, expected {expected}")
            out[filled:end] = vals
            filled = end
        if not raw:
            break
    if filled != expected:
        raise ValueError(f"Cube data count mismatch: got {filled}, expected {expected}")
    return out


def parse_cube(path: str | Path) -> CubeData:
    """Parse a Gaussian cube file.

    Handles both standard cube files (positive natoms) and MO cube files
    (negative natoms with extra MO-index line after atoms).
    """
    path = Path(path)
    with open(path) as f:
        # Lines 1-2: title and comment
        title = f.readline().strip()
        comment = f.readline().strip()
        logger.debug("Cube file: %s / %s", title, comment)

        # Line 3: natoms, origin
        parts = f.readline().split()
        natoms_raw = int(parts[0])
        is_mo = natoms_raw < 0
        natoms = abs(natoms_raw)
        origin = np.array([float(parts[1]), float(parts[2]), float(parts[3])])

        # Lines 4-6: grid dimensions and step vectors (negative N_i means step in Angstrom)
        grid_ns = []
        step_vecs = []
        for _ in range(3):
            parts = f.readline().split()
            n_axis = int(parts[0])
            vec = [float(parts[1]), float(parts[2]), float(parts[3])]
            if n_axis < 0:
                n_axis = abs(n_axis)
                vec = [v / BOHR_TO_ANG for v in vec]
            grid_ns.append(n_axis)
            step_vecs.append(vec)
        grid_shape = tuple(grid_ns)
        steps = np.array(step_vecs)

        # Atom lines
        atoms = []
        for _ in range(natoms):
            parts = f.readline().split()
            z = int(parts[0])
            sym = DATA.n2s.get(z, "X")
            coords = np.array([float(parts[2]), float(parts[3]), float(parts[4])])
            atoms.append((sym, tuple(coords * BOHR_TO_ANG)))

        # MO index line (only for MO cube files)
        mo_index = None
        if is_mo:
            mo_parts = f.readline().split()
            if len(mo_parts) >= 2:
                mo_index = int(mo_parts[1])

        expected = grid_shape[0] * grid_shape[1] * grid_shape[2]
        grid_data = _read_cube_values(f, expected)

    grid_data = grid_data.reshape(grid_shape)

    logger.debug(
        "Parsed cube: %d atoms, grid %s, MO index %s, range [%.4g, %.4g]",
        natoms,
        grid_shape,
        mo_index,
        grid_data.min(),
        grid_data.max(),
    )
    return CubeData(
        atoms=atoms,
        origin=origin,
        steps=steps,
        grid_shape=grid_shape,
        grid_data=grid_data,
        mo_index=mo_index,
    )


# ---------------------------------------------------------------------------
# Coarse-grid cubic refinement (in-place separable Catmull-Rom 2x)
# ---------------------------------------------------------------------------

_COARSE_STEP_BOHR = 0.40  # physical threshold: refine only coarse grids (> 0.40 Bohr / ~0.21 A)
_MAX_REFINED_VOXELS = 1_500_000  # hard 6 MB float32 ceiling so large coarse grids stay lightweight


def _pad_box(
    i0: int, i1: int, j0: int, j1: int, k0: int, k1: int, shape: tuple[int, int, int], pad: int
) -> tuple[int, int, int, int, int, int]:
    nx, ny, nz = shape
    return max(0, i0 - pad), min(nx, i1 + pad), max(0, j0 - pad), min(ny, j1 + pad), max(0, k0 - pad), min(nz, k1 + pad)


def active_box_3d(mask: np.ndarray, pad: int = 0) -> tuple[int, int, int, int, int, int] | None:
    """Tight padded ``(i0, i1, j0, j1, k0, k1)`` bounds of True voxels."""
    if mask.size == 0:
        return None
    xy = np.any(mask, axis=2)
    if not xy.any():
        return None
    xs = np.flatnonzero(np.any(xy, axis=1))
    ys = np.flatnonzero(np.any(xy, axis=0))
    i0, i1 = int(xs[0]), int(xs[-1]) + 1
    j0, j1 = int(ys[0]), int(ys[-1]) + 1
    zs = np.flatnonzero(np.any(mask[i0:i1, j0:j1, :], axis=(0, 1)))
    return _pad_box(i0, i1, j0, j1, int(zs[0]), int(zs[-1]) + 1, mask.shape, pad)


def _neighbors_2d(m: np.ndarray, *, include_self: bool = True) -> np.ndarray:
    p = np.pad(m, 1)
    h = p[:, :-2] | p[:, 1:-1] | p[:, 2:]
    if include_self:
        return h[:-2] | h[1:-1] | h[2:]
    return h[:-2] | p[1:-1, :-2] | p[1:-1, 2:] | h[2:]


def active_box_from_field(
    grid: np.ndarray,
    *,
    isovalue: float,
    mode: str = "ge",
    aux_grid: np.ndarray | None = None,
    aux_abs_max: float | None = None,
    pad: int = 4,
    ignore_isolated: bool = False,
) -> tuple[int, int, int, int, int, int] | None:
    """Slice-by-slice active bounds in O(ny * nz) RAM; optionally skips isolated 1-voxel spikes."""
    nx, ny, nz = grid.shape
    if grid.size == 0:
        return None
    scalar = grid.dtype.type if np.issubdtype(grid.dtype, np.floating) else np.float32
    iso_v, neg_iso_v = scalar(isovalue), scalar(-isovalue)
    cut_v = (
        None
        if aux_abs_max is None
        else (
            aux_grid.dtype.type(aux_abs_max)
            if aux_grid is not None and np.issubdtype(aux_grid.dtype, np.floating)
            else np.float32(aux_abs_max)
        )
    )
    neg_cut_v = None if cut_v is None else -cut_v

    def _slice_mask(i: int) -> np.ndarray:
        sl = grid[i]
        if mode == "ge":
            m = sl >= iso_v
        elif mode == "abs_ge":
            m = (sl >= iso_v) | (sl <= neg_iso_v)
        elif mode == "lt":
            m = sl < iso_v
        elif mode == "gt":
            m = sl > iso_v
        else:
            raise ValueError(f"Unknown active-box mode: {mode!r}")
        if aux_grid is not None and cut_v is not None and neg_cut_v is not None:
            asl = aux_grid[i]
            m &= (asl >= neg_cut_v) & (asl <= cut_v)
        return m

    yz = np.zeros((ny, nz), dtype=bool)
    i0, i1 = nx, -1
    m_prev: np.ndarray | None = None
    m_cur: np.ndarray | None = _slice_mask(0) if ignore_isolated else None
    for i in range(nx):
        if ignore_isolated:
            assert m_cur is not None
            m_next = _slice_mask(i + 1) if i + 1 < nx else None
            if m_cur.any():
                nb = _neighbors_2d(m_cur, include_self=False)
                if m_prev is not None and m_prev.any():
                    nb |= _neighbors_2d(m_prev)
                if m_next is not None and m_next.any():
                    nb |= _neighbors_2d(m_next)
                kept = m_cur & nb
            else:
                kept = m_cur
            m_prev, m_cur = m_cur, m_next
        else:
            kept = _slice_mask(i)
        if kept.any():
            if i0 == nx:
                i0 = i
            i1 = i
            yz |= kept
    if i1 < 0:
        return None
    ys = np.flatnonzero(np.any(yz, axis=1))
    zs = np.flatnonzero(np.any(yz, axis=0))
    return _pad_box(i0, i1 + 1, int(ys[0]), int(ys[-1]) + 1, int(zs[0]), int(zs[-1]) + 1, (nx, ny, nz), pad)


def slice_cube(
    cube: CubeData,
    box: tuple[int, int, int, int, int, int],
    *,
    min_savings_ratio: float = _CROP_MIN_SAVINGS_RATIO,
) -> CubeData:
    """Crop *cube* to ``(i0, i1, j0, j1, k0, k1)`` with an exact origin shift."""
    i0, i1, j0, j1, k0, k1 = box
    ni, nj, nk = i1 - i0, j1 - j0, k1 - k0
    if ni <= 0 or nj <= 0 or nk <= 0 or ni * nj * nk >= min_savings_ratio * cube.grid_data.size:
        return cube
    return CubeData(
        atoms=cube.atoms,
        origin=cube.origin + np.array([i0, j0, k0], dtype=float) @ cube.steps,
        steps=cube.steps,
        grid_shape=(ni, nj, nk),
        grid_data=np.ascontiguousarray(cube.grid_data[i0:i1, j0:j1, k0:k1]),
        mo_index=cube.mo_index,
    )


def _cube_corners_bohr(cube: CubeData) -> np.ndarray:
    n1, n2, n3 = cube.grid_shape
    ijk = np.array([[i, j, k] for i in (0, n1 - 1) for j in (0, n2 - 1) for k in (0, n3 - 1)], dtype=float)
    return cube.origin + ijk @ cube.steps


def cube_corners_ang(cube: CubeData) -> np.ndarray:
    """Return all eight grid corners in Angstrom."""
    return _cube_corners_bohr(cube) * BOHR_TO_ANG


def cube_frame_bounds(cube: CubeData, pose: RigidTransform, cache: SurfaceCache) -> tuple[float, float, float, float]:
    """Return rotation-invariant XY bounds around the already registered cube."""
    if cache.fixed_bounds is not None:
        return cache.fixed_bounds
    if cache.bounding_radius is None:
        pos_list = cache.mo_lobe_pos or cache.nci_lobe_pos
        if pos_list:
            pts = np.vstack(pos_list)
            r_max = float(np.linalg.norm(pts - pose.source_center, axis=1).max()) * 1.08 + 0.35
        else:
            corners = cube_corners_ang(cube)
            r_max = float(np.linalg.norm(corners - pose.source_center, axis=1).max())
            r_max = r_max + r_max * 0.01 + 1e-9
        cache.bounding_radius = r_max
    r = cache.bounding_radius
    return (
        float(pose.target_center[0] - r),
        float(pose.target_center[0] + r),
        float(pose.target_center[1] - r),
        float(pose.target_center[1] + r),
    )


def crop_cube_to_world_box(cube: CubeData, ref_cube: CubeData, *, pad: int = 4) -> CubeData:
    """Crop *cube* to the index box covering *ref_cube* (+ *pad* when unaligned)."""
    if min(cube.grid_shape) < 2 or min(ref_cube.grid_shape) < 1:
        return cube
    mapped = (_cube_corners_bohr(ref_cube) - cube.origin) @ np.linalg.inv(cube.steps)
    aligned = bool(np.allclose(mapped, np.rint(mapped), atol=1e-4))
    eff_pad = 0 if aligned else pad
    lo = np.maximum(0, (np.rint(mapped.min(axis=0)) if aligned else np.floor(mapped.min(axis=0))).astype(int) - eff_pad)
    hi = np.minimum(
        cube.grid_shape,
        (np.rint(mapped.max(axis=0)) if aligned else np.ceil(mapped.max(axis=0))).astype(int) + 1 + eff_pad,
    )
    if np.any(lo >= hi):
        return cube
    return slice_cube(cube, (int(lo[0]), int(hi[0]), int(lo[1]), int(hi[1]), int(lo[2]), int(hi[2])))


def unravel_flat_3d(
    flat_indices: np.ndarray,
    shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack C-order 3D flat voxel indices into ``(i, j, k)`` index arrays."""
    _, n2, n3 = shape
    s1 = n2 * n3
    ii = flat_indices // s1
    rem = flat_indices - ii * s1
    jj = rem // n3
    kk = rem - jj * n3
    return ii, jj, kk


def voxel_positions_ang(cube: CubeData, flat_indices: np.ndarray) -> np.ndarray:
    """Compute 3D Angstrom coordinates only for *flat_indices* (avoids full-grid allocation)."""
    if flat_indices.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    ijk = np.column_stack(unravel_flat_3d(flat_indices, cube.grid_shape)).astype(np.float64, copy=False)
    return ((cube.origin + ijk @ cube.steps) * BOHR_TO_ANG).astype(np.float32)


def _catmull_rom_axis_2x(a: np.ndarray, axis: int) -> np.ndarray:
    """In-place zero-temp 2x Catmull-Rom cubic subdivision along *axis* (float32)."""
    n = a.shape[axis]
    if n < 2:
        return a
    out_shape = list(a.shape)
    out_shape[axis] = 2 * n - 1
    out = np.empty(out_shape, dtype=np.float32)

    av = np.moveaxis(a, axis, 0)
    ov = np.moveaxis(out, axis, 0)
    ov[0::2] = av
    mid = ov[1::2]
    if n == 2:
        np.add(av[0], av[1], out=mid[0])
        mid[0] *= np.float32(0.5)
        return out
    # Exact quadratic boundary midpoint (3*a0 + 6*a1 - a2) / 8 (Catmull-Rom with quadratic ghost)
    np.multiply(av[0], np.float32(3.0), out=mid[0])
    mid[0] += np.float32(6.0) * av[1]
    mid[0] -= av[2]
    mid[0] *= np.float32(0.125)
    if n > 3:
        m_int = mid[1:-1]
        np.add(av[1:-2], av[2:-1], out=m_int)
        m_int *= np.float32(9.0)
        m_int -= av[:-3]
        m_int -= av[3:]
        m_int *= np.float32(0.0625)
    np.multiply(av[-1], np.float32(3.0), out=mid[-1])
    mid[-1] += np.float32(6.0) * av[-2]
    mid[-1] -= av[-3]
    mid[-1] *= np.float32(0.125)
    return out


def refine_coarse_cube(
    cube: CubeData,
    *,
    max_step_bohr: float = _COARSE_STEP_BOHR,
    max_voxels: int = _MAX_REFINED_VOXELS,
    axes: Sequence[int] | None = None,
    cache: SurfaceCache | None = None,
) -> CubeData:
    """Refine coarse cube axes (> *max_step_bohr*) once via 2x separable Catmull-Rom.

    Fine cubes (all voxel steps <= *max_step_bohr*) return *cube* directly with
    zero allocations. Coarse axes are refined smallest-first in-place to minimise
    peak RAM. When a per-operation :class:`SurfaceCache` is passed (e.g. a GIF
    worker's surface cache), the refined grid is reused across frames of that
    run without retaining cross-render global state.
    When *axes* is explicitly provided, those exact axes are refined (used by
    paired cubes such as NCI grad/dens to guarantee matching shapes).
    """
    key: tuple[int, int, tuple[int, ...]] | tuple[int, int, float, int]
    if axes is not None:
        selected = [int(ax) for ax in axes if cube.grid_shape[int(ax)] >= 2]
        if not selected:
            return cube
        key = (id(cube), id(cube.grid_data), tuple(selected))
    else:
        step_lens = np.linalg.norm(cube.steps, axis=1)
        coarse_axes = [ax for ax in range(3) if cube.grid_shape[ax] >= 2 and float(step_lens[ax]) > max_step_bohr]
        if not coarse_axes:
            return cube
        key = (id(cube), id(cube.grid_data), float(max_step_bohr), int(max_voxels))
        # Refine smallest coarse axes first while respecting the voxel memory cap.
        shape = list(cube.grid_shape)
        selected = []
        for ax in sorted(coarse_axes, key=lambda i: shape[i]):
            cand = list(shape)
            cand[ax] = 2 * shape[ax] - 1
            if cand[0] * cand[1] * cand[2] <= max_voxels:
                shape = cand
                selected.append(ax)
        if not selected:
            return cube

    if cache is not None and key in cache.refined_cubes:
        return cache.refined_cubes[key]

    arr = np.asarray(cube.grid_data, dtype=np.float32)
    new_steps = cube.steps.copy()
    for ax in selected:
        arr = _catmull_rom_axis_2x(arr, ax)
        new_steps[ax] *= 0.5
    refined = CubeData(
        atoms=cube.atoms,
        origin=cube.origin,
        steps=new_steps,
        grid_shape=(int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])),
        grid_data=np.ascontiguousarray(arr, dtype=np.float32),
        mo_index=cube.mo_index,
    )
    if cache is not None:
        cache.refined_cubes[key] = refined
    return refined


# ---------------------------------------------------------------------------
# Shared 3D grid primitives & binary-mask cube smoothing
# ---------------------------------------------------------------------------


def edt_3d(mask_3d: np.ndarray, step: float | tuple[float, float, float]) -> np.ndarray:
    """Exact separable 3D Euclidean distance transform to ``True`` voxels (anisotropic, low-RAM).

    Axis 0 uses an exact O(N) forward/backward linear scan on the binary mask;
    axes 1 and 2 use exact squared-distance parabolic shifts with mathematically
    exact early termination (``(delta * s)^2 >= max(out)``) and only a single
    work buffer of the same shape as the grid.
    """
    if not mask_3d.any():
        return np.full(mask_3d.shape, np.inf, dtype=np.float32)
    if isinstance(step, (int, float)):
        sx = sy = sz = float(step)
    else:
        sx, sy, sz = float(step[0]), float(step[1]), float(step[2])
    steps = (np.float32(sx), np.float32(sy), np.float32(sz))
    nx = mask_3d.shape[0]
    inf32 = np.float32(np.inf)

    # Axis 0: exact O(N) linear scan
    d = np.where(mask_3d, np.float32(0.0), inf32)
    s0 = steps[0]
    for i in range(1, nx):
        np.minimum(d[i], d[i - 1] + s0, out=d[i])
    for i in range(nx - 2, -1, -1):
        np.minimum(d[i], d[i + 1] + s0, out=d[i])
    d *= d

    # Axes 1 & 2: exact parabolic shift with exact early exit
    buf = np.empty_like(d)
    for ax in (1, 2):
        n = d.shape[ax]
        s2 = steps[ax] * steps[ax]
        d_ax = np.moveaxis(d, ax, 0)
        out_ax = np.moveaxis(buf, ax, 0)
        np.copyto(out_ax, d_ax)
        for delta in range(1, n):
            c = np.float32(delta * delta) * s2
            if c >= float(out_ax.max()):
                break
            np.minimum(out_ax[delta:], d_ax[:-delta] + c, out=out_ax[delta:])
            np.minimum(out_ax[:-delta], d_ax[delta:] + c, out=out_ax[:-delta])
        d, buf = buf, d

    np.sqrt(d, out=d)
    return d


def gaussian_blur_3d(arr: np.ndarray, sigma: float = 0.7) -> np.ndarray:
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


def binary_level_bounds(arr: np.ndarray) -> tuple[float, float] | None:
    """Return ``(lo_max, hi_min)`` if *arr* has strictly two discrete levels, else ``None``.

    Evaluates in native floating precision and checks each level against its own
    local scale so continuous all-electron nuclear cusps (e.g. ``[0..0.5]`` + peak
    ``1e5``) and narrow ``float64`` grids are never misclassified as binary masks.
    """
    if arr.size < 8:
        return None
    dtype = np.float64 if arr.dtype == np.float64 else np.float32
    a = np.asarray(arr, dtype=dtype)
    lo = float(a.min())
    hi = float(a.max())
    if not (hi > lo and isfinite(lo) and isfinite(hi)):
        return None
    mid = 0.5 * (lo + hi)
    lo_mask = a <= mid
    if not lo_mask.any() or lo_mask.all():
        return None
    lo_max = float(a[lo_mask].max())
    hi_min = float(a[~lo_mask].min())
    span = hi - lo
    tol_lo = 1e-5 * min(span, max(abs(lo), 1.0))
    tol_hi = 1e-5 * min(span, max(abs(hi), 1.0))
    if (lo_max - lo) <= tol_lo and (hi - hi_min) <= tol_hi:
        return lo_max, hi_min
    return None


def is_binary_grid(arr: np.ndarray) -> bool:
    """Return True if *arr* contains strictly two discrete levels (e.g. a 0/1 cavity mask)."""
    return binary_level_bounds(arr) is not None


def smooth_binary_cube(cube: CubeData, isovalue: float, *, cache: SurfaceCache | None = None) -> CubeData:
    """Convert a discrete binary mask cube (e.g. 0/1 pore mask) to a smooth SDF centered at *isovalue*.

    Continuous fields (QM density, MO, ESP, signed SDF) fail the O(N) two-level check in
    < 0.3 ms and are returned untouched. On binary mask cubes, running exact anisotropic
    3D EDT on the tight padded bounding box eliminates staircased voxel-face normals at
    any grid spacing.
    """
    key = (id(cube), id(cube.grid_data), float(isovalue))
    if cache is not None and key in cache.binary_cubes:
        return cache.binary_cubes[key]

    bounds = binary_level_bounds(cube.grid_data)
    if bounds is None:
        return cube
    lo_max, hi_min = bounds
    if not (lo_max < isovalue < hi_min):
        return cube

    arr = np.asarray(cube.grid_data, dtype=np.float32)
    mask = arr >= np.float32(isovalue)
    if not mask.any() or mask.all():
        return cube
    box = active_box_3d(mask, pad=4)
    if box is None:
        return cube
    i0, i1, j0, j1, k0, k1 = box
    step_xyz = tuple(float(v) for v in (np.linalg.norm(cube.steps, axis=1) * BOHR_TO_ANG))
    step_mean = sum(step_xyz) / 3.0
    m_loc = mask[i0:i1, j0:j1, k0:k1]
    d_in = edt_3d(~m_loc, (step_xyz[0], step_xyz[1], step_xyz[2]))
    d_out = edt_3d(m_loc, (step_xyz[0], step_xyz[1], step_xyz[2]))
    sdf_loc = gaussian_blur_3d(np.where(m_loc, d_in, -d_out).astype(np.float32), sigma=0.75)

    iso32 = np.float32(isovalue)
    amp = np.float32(min(isovalue - lo_max, hi_min - isovalue))
    scale = np.float32(max(1.5 * step_mean, 1e-4))
    out = np.full(arr.shape, np.float32(isovalue - float(amp)), dtype=np.float32)
    out[i0:i1, j0:j1, k0:k1] = iso32 + amp * np.tanh(sdf_loc / scale)
    smoothed = CubeData(
        atoms=cube.atoms,
        origin=cube.origin,
        steps=cube.steps,
        grid_shape=cube.grid_shape,
        grid_data=out,
        mo_index=cube.mo_index,
    )
    if cache is not None:
        cache.binary_cubes[key] = smoothed
    return smoothed


def prepare_cube(
    cube: CubeData,
    isovalue: float | None = None,
    *,
    bipolar: bool = False,
    cache: SurfaceCache | None = None,
    cache_key: str | None = None,
) -> CubeData:
    """Prepare a volumetric cube for smooth 3D ray-casting (active crop + binary EDT + Catmull-Rom 2x)."""
    key = (cache_key, None if isovalue is None else float(isovalue), bipolar) if cache_key else None
    if cache is not None and key is not None and key in cache.prepared_cubes:
        return cache.prepared_cubes[key]
    out = cube
    if isovalue is not None:
        box = active_box_from_field(
            out.grid_data,
            isovalue=isovalue,
            mode="abs_ge" if bipolar else "ge",
            pad=4,
            ignore_isolated=bipolar,
        )
        if box is None:
            if cache is not None and key is not None:
                cache.prepared_cubes[key] = out
            return out
        out = slice_cube(out, box)
        out = smooth_binary_cube(out, isovalue, cache=cache if key is None else None)
    out = refine_coarse_cube(out, cache=cache if key is None else None)
    if cache is not None and key is not None:
        cache.prepared_cubes[key] = out
    return out


def prepare_nci_cubes(
    grad_cube: CubeData,
    dens_cube: CubeData,
    isovalue: float,
    *,
    low_field: bool,
    dens_cutoff: float | None = None,
) -> tuple[CubeData, CubeData]:
    """Crop an NCI/IGMH pair together and refine the density on exactly the field's axes."""
    if dens_cube.grid_shape != grad_cube.grid_shape:
        raise ValueError("Color cube and interaction surface cube must share the same grid shape")
    if not np.allclose(dens_cube.origin, grad_cube.origin, atol=1e-6):
        raise ValueError("Color cube and interaction surface cube must share the same grid origin")
    if not np.allclose(dens_cube.steps, grad_cube.steps, atol=1e-6):
        raise ValueError("Color cube and interaction surface cube must share the same grid step vectors")

    box = active_box_from_field(
        grad_cube.grid_data,
        isovalue=isovalue,
        mode="lt" if low_field else "gt",
        aux_grid=dens_cube.grid_data if dens_cutoff is not None else None,
        aux_abs_max=dens_cutoff,
        pad=4,
        ignore_isolated=True,
    )
    if box is None:
        tiny = tuple(min(2, n) for n in grad_cube.grid_shape)
        t0, t1, t2 = tiny
        return (
            replace(grad_cube, grid_shape=tiny, grid_data=np.zeros(tiny, dtype=np.float32), mo_index=None),
            replace(
                dens_cube,
                grid_shape=tiny,
                grid_data=np.ascontiguousarray(dens_cube.grid_data[:t0, :t1, :t2], dtype=np.float32),
            ),
        )
    grad_sub = slice_cube(grad_cube, box)
    dens_sub = slice_cube(dens_cube, box)
    # Ray casting expects a positive-inside field for both low RDG and high δg.
    values = np.asarray(grad_sub.grid_data, dtype=np.float32)
    if low_field:
        two_iso = np.float32(2.0 * max(float(isovalue), 1e-12))
        values = two_iso - np.minimum(values, two_iso)
    else:
        values = np.maximum(values, np.float32(0.0))
    if dens_cutoff is not None:
        density = np.asarray(dens_sub.grid_data, dtype=np.float32)
        values = np.where(np.abs(density) <= np.float32(dens_cutoff), values, np.float32(0.0))
    raw_field = replace(grad_sub, grid_data=np.ascontiguousarray(values), mo_index=None)
    field_cube = refine_coarse_cube(raw_field)
    refined_axes = tuple(ax for ax in range(3) if field_cube.grid_shape[ax] != grad_sub.grid_shape[ax])
    return field_cube, refine_coarse_cube(dens_sub, axes=refined_axes)

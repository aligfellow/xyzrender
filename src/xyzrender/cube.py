"""Gaussian cube file parsing."""

from __future__ import annotations

import logging
import weakref
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, overload

import numpy as np
from xyzgraph import DATA

if TYPE_CHECKING:
    from collections.abc import Sequence

_T = TypeVar("_T")
_D = TypeVar("_D")

logger = logging.getLogger(__name__)

BOHR_TO_ANG = 0.52918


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

        # Volumetric data — parse all remaining floats directly as float32 (halves RAM & avoids copies)
        grid_data = np.fromstring(f.read(), dtype=np.float32, sep=" ")

    expected = grid_shape[0] * grid_shape[1] * grid_shape[2]
    if grid_data.size != expected:
        msg = f"Cube data count mismatch: got {grid_data.size}, expected {expected}"
        raise ValueError(msg)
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
_REFINED_CUBE_CACHE: dict[tuple, tuple[weakref.ref[CubeData], CubeData]] = {}
_BINARY_CUBE_CACHE: dict[tuple, tuple[weakref.ref[CubeData], CubeData]] = {}


@overload
def weak_cube_cache_get(
    cache: dict[tuple, tuple[weakref.ref[CubeData], _T]],
    key: tuple,
    owner: CubeData,
) -> _T | None: ...


@overload
def weak_cube_cache_get(
    cache: dict[tuple, tuple[weakref.ref[CubeData], _T]],
    key: tuple,
    owner: CubeData,
    default: _D,
) -> _T | _D: ...


def weak_cube_cache_get(
    cache: dict[tuple, tuple[weakref.ref[CubeData], _T]],
    key: tuple,
    owner: CubeData,
    default: _D | None = None,
) -> _T | _D | None:
    """Look up a GC-safe weakref-bound cache entry keyed by *owner* cube."""
    cached = cache.get(key)
    return cached[1] if cached is not None and cached[0]() is owner else default


def weak_cube_cache_put(
    cache: dict[tuple, tuple[weakref.ref[CubeData], _T]],
    key: tuple,
    owner: CubeData,
    value: _T,
    *,
    max_entries: int = 8,
) -> None:
    """Insert a GC-safe weakref-bound cache entry, auto-evicting when *owner* is collected."""
    if len(cache) >= max_entries:
        cache.clear()
    cache[key] = (weakref.ref(owner), value)
    weakref.finalize(owner, cache.pop, key, None)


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
) -> CubeData:
    """Refine coarse cube axes (> *max_step_bohr*) once via 2x separable Catmull-Rom.

    Fine cubes (all voxel steps <= *max_step_bohr*) return *cube* directly with
    zero allocations. Coarse axes are refined smallest-first in-place to minimise
    peak RAM, and results are cached per-process via ``weakref`` for GIF reuse.
    When *axes* is explicitly provided, those exact axes are refined (used by
    paired cubes such as NCI grad/dens to guarantee matching shapes).
    """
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

    cached = weak_cube_cache_get(_REFINED_CUBE_CACHE, key, cube)
    if cached is not None:
        return cached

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
    weak_cube_cache_put(_REFINED_CUBE_CACHE, key, cube, refined)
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


def smooth_binary_cube(cube: CubeData, isovalue: float) -> CubeData:
    """Convert a discrete binary mask cube (e.g. 0/1 pore mask) to a smooth SDF centered at *isovalue*.

    Continuous fields (QM density, MO, ESP, signed SDF) fail the O(N) two-level check in
    < 0.3 ms and are returned untouched. On binary mask cubes, running exact anisotropic
    3D EDT on the tight padded bounding box eliminates staircased voxel-face normals at
    any grid spacing.
    """
    bounds = binary_level_bounds(cube.grid_data)
    if bounds is None:
        return cube
    lo_max, hi_min = bounds
    if not (lo_max < isovalue < hi_min):
        return cube

    key = (id(cube), id(cube.grid_data), float(isovalue))
    cached = weak_cube_cache_get(_BINARY_CUBE_CACHE, key, cube)
    if cached is not None:
        return cached

    arr = np.asarray(cube.grid_data, dtype=np.float32)
    mask = arr >= np.float32(isovalue)
    if not mask.any() or mask.all():
        return cube
    idx = np.argwhere(mask)
    pad = 4
    nx, ny, nz = arr.shape
    i0, i1 = max(0, int(idx[:, 0].min()) - pad), min(nx, int(idx[:, 0].max()) + pad + 1)
    j0, j1 = max(0, int(idx[:, 1].min()) - pad), min(ny, int(idx[:, 1].max()) + pad + 1)
    k0, k1 = max(0, int(idx[:, 2].min()) - pad), min(nz, int(idx[:, 2].max()) + pad + 1)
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
    weak_cube_cache_put(_BINARY_CUBE_CACHE, key, cube, smoothed)
    return smoothed


def prepare_cube(cube: CubeData, isovalue: float | None = None) -> CubeData:
    """Prepare a volumetric cube for smooth 3D ray-casting (binary EDT smooth + Catmull-Rom 2x)."""
    if isovalue is not None:
        cube = smooth_binary_cube(cube, isovalue)
    return refine_coarse_cube(cube)

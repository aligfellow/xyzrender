"""Shared contour extraction infrastructure for surface modules."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from xyzrender.cube import BOHR_TO_ANG, CubeData

if TYPE_CHECKING:
    import networkx as nx

    from xyzrender.types import RenderConfig
    from xyzrender.utils import RigidTransform

# Shared key-light direction (top-left-front, matching atom sphere gradients)
LIGHT_DIR: np.ndarray = np.array([-0.50, 0.55, 0.67], dtype=float)
LIGHT_DIR = LIGHT_DIR / np.linalg.norm(LIGHT_DIR)

SHADED_STYLES: frozenset[str] = frozenset({"banded", "smooth"})
SCHEMATIC_STYLES: frozenset[str] = frozenset({"schematic", "solid"})
WIREFRAME_STYLES: frozenset[str] = frozenset({"mesh", "contour", "dot"})
DEFAULT_BANDED_COUNT: int = 9
DEFAULT_SMOOTH_COUNT: int = 18
_CLIP_SEQ = itertools.count(1)


def resolve_surface_bands(
    surface_style: str,
    surface_bands: int | None = None,
    *,
    default_banded: int = DEFAULT_BANDED_COUNT,
    default_smooth: int = DEFAULT_SMOOTH_COUNT,
) -> int:
    """Resolve the active band count for shaded surface styles."""
    if surface_bands is not None:
        return max(2, int(surface_bands))
    if surface_style == "smooth":
        return default_smooth
    return default_banded


def half_lambert_field(
    normals: np.ndarray,
    hit: np.ndarray,
    *,
    light_dir: np.ndarray = LIGHT_DIR,
    extrap_sigma: float = 1.4,
    blur_sigma: float = 0.9,
) -> np.ndarray:
    """Compute smooth directional matte half-Lambert ``[0, 1]`` shading from outward normals."""
    ld = np.asarray(light_dir, dtype=np.float32)
    ndotl = normals[:, :, 0] * ld[0] + normals[:, :, 1] * ld[1] + normals[:, :, 2] * ld[2]
    lam = np.clip(np.float32(0.5) * ndotl + np.float32(0.5), np.float32(0.0), np.float32(1.0)).astype(
        np.float32, copy=False
    )
    mean_lam = float(lam[hit].mean()) if hit.any() else 0.5
    ext = extrapolate_outside_mask(lam, hit, extrap_sigma, outside_value=mean_lam) if extrap_sigma > 0 else lam
    return gaussian_blur_2d(ext, blur_sigma) if blur_sigma > 0 else ext


# --- Contour processing ---
# 3D lobe filtering (physical units — scales with cube grid spacing)
MIN_LOBE_VOLUME_BOHR3 = 0.1  # discard 3D orbital components smaller than this (Bohr^3)

# 2D projected-grid properties (grid-cell units, not related to cube spacing)
UPSAMPLE_FACTOR = 3  # 80x80 -> 400x400 -- smooth enough for publication
BLUR_SIGMA = 0.8  # Gaussian sigma in 2D grid cells before upsampling
MIN_LOOP_PERIMETER = 15.0  # upsampled grid units — discard tiny contour fragments


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class Lobe3D:
    """A spatially connected 3D orbital lobe (connected component)."""

    flat_indices: np.ndarray  # indices into flattened grid/position arrays
    phase: str  # "pos" or "neg"


@dataclass
class LobeContour2D:
    """Contour loops for one 3D lobe projected to 2D."""

    loops: list[np.ndarray]  # each (M, 2) array of [row, col] points
    phase: str  # "pos" or "neg"
    z_depth: float  # average z-coordinate (for front/back ordering)
    centroid_3d: tuple[float, float, float] = (0.0, 0.0, 0.0)  # for pairing
    lobe_color: str | None = None  # per-lobe color override (NCI avg coloring)
    # Rotated 3D voxel positions (Å) — lets the renderer resolve queue-z
    # against the atoms each lobe overlaps.  None when not needed.
    voxel_pos: np.ndarray | None = None
    # Mesh geometry (populated only when surface_style == "mesh")
    mesh_iso_loops: list[np.ndarray] = field(default_factory=list)  # closed inner contour rings
    mesh_grid_lines: list[np.ndarray] = field(default_factory=list)  # open grid scan lines (H + V clipped to surface)
    # 3D-normal shaded bands (populated when surface_style in ("banded", "smooth"))
    # Each entry is (loops, shade_t) where shade_t in (0, 1] maps along surface_shading_ramp.
    shade_bands: list[tuple[list[np.ndarray], float]] = field(default_factory=list)
    crease_loops: list[np.ndarray] = field(default_factory=list)


@runtime_checkable
class ContourGrid(Protocol):
    """Protocol for 2D projection grid metadata used by SVG path converters.

    Both :class:`SurfaceContours` and :class:`~xyzrender.nci.NCIContours`
    satisfy this protocol, allowing :func:`combined_path_d` to accept
    either type without inheritance coupling.
    """

    resolution: int
    x_min: float
    x_max: float
    y_min: float
    y_max: float


@dataclass
class SurfaceContours:
    """Pre-computed MO or density contour data ready for SVG rendering."""

    lobes: list[LobeContour2D] = field(default_factory=list)  # sorted by z_depth
    resolution: int = 0
    x_min: float = 0.0
    x_max: float = 0.0
    y_min: float = 0.0
    y_max: float = 0.0
    pos_color: str = "#2554A5"
    neg_color: str = "#851639"
    # Tight Angstrom extent of actual lobe contours (for canvas fitting)
    lobe_x_min: float | None = None
    lobe_x_max: float | None = None
    lobe_y_min: float | None = None
    lobe_y_max: float | None = None


# Backward-compatible alias (used by renderer and other callers)
MOContours = SurfaceContours


# ---------------------------------------------------------------------------
# Grid/projection functions
# ---------------------------------------------------------------------------


def cube_corners_ang(cube: CubeData) -> np.ndarray:
    """Compute the 8 corner positions of the cube grid in Angstrom."""
    n1, n2, n3 = cube.grid_shape
    ii, jj, kk = np.mgrid[0:2, 0:2, 0:2]
    ii = ii * (n1 - 1)
    jj = jj * (n2 - 1)
    kk = kk * (n3 - 1)
    corners = (
        cube.origin + ii[..., None] * cube.steps[0] + jj[..., None] * cube.steps[1] + kk[..., None] * cube.steps[2]
    ).reshape(-1, 3)
    return corners * BOHR_TO_ANG


def cube_frame_bounds(
    cube: CubeData,
    graph: nx.Graph,
    cache: dict,
    pose: RigidTransform | None = None,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Resolve cube-to-frame pose and rotation-invariant XY bounds for GIF recomputation."""
    from xyzrender.utils import align_cube_to_atoms

    if pose is None:
        rot, atom_centroid, target_centroid = align_cube_to_atoms(cube, graph)
    else:
        rot = pose.rotation
        atom_centroid = pose.source_center
        target_centroid = pose.target_center
    if "_bounding_radius" not in cache:
        corners = cube_corners_ang(cube)
        r_max = float(np.linalg.norm(corners - atom_centroid, axis=1).max())
        cache["_bounding_radius"] = r_max + r_max * 0.01 + 1e-9
    r = cache["_bounding_radius"]
    fixed_bounds = (
        float(target_centroid[0] - r),
        float(target_centroid[0] + r),
        float(target_centroid[1] - r),
        float(target_centroid[1] + r),
    )
    return rot, atom_centroid, target_centroid, fixed_bounds


def compute_grid_positions(cube: CubeData) -> np.ndarray:
    """Compute all grid positions in Angstrom (flattened float32). Cached for reuse."""
    n1, n2, n3 = cube.grid_shape
    ii, jj, kk = np.mgrid[0:n1, 0:n2, 0:n3]
    positions = (
        cube.origin + ii[..., None] * cube.steps[0] + jj[..., None] * cube.steps[1] + kk[..., None] * cube.steps[2]
    )
    return (positions.reshape(-1, 3) * BOHR_TO_ANG).astype(np.float32)


def voxel_positions_ang(cube: CubeData, flat_indices: np.ndarray) -> np.ndarray:
    """Compute 3D Angstrom coordinates only for *flat_indices* (avoids full-grid allocation)."""
    if flat_indices.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    _, n2, n3 = cube.grid_shape
    s1 = n2 * n3
    ii = flat_indices // s1
    rem = flat_indices - ii * s1
    jj = rem // n3
    kk = rem - jj * n3
    ijk = np.column_stack((ii, jj, kk)).astype(np.float64, copy=False)
    return ((cube.origin + ijk @ cube.steps) * BOHR_TO_ANG).astype(np.float32)


# ---------------------------------------------------------------------------
# Marching squares
# ---------------------------------------------------------------------------

# Lookup table: for each 4-bit case index, list of (edge_a, edge_b) pairs
# Corners: 0=top-left(i,j), 1=top-right(i,j+1), 2=bottom-right(i+1,j+1), 3=bottom-left(i+1,j)
# Edges: 0=top, 1=right, 2=bottom, 3=left
_MS_TABLE: dict[int, list[tuple[int, int]]] = {
    0: [],
    1: [(3, 0)],
    2: [(0, 1)],
    3: [(3, 1)],
    4: [(1, 2)],
    5: [(3, 0), (1, 2)],  # saddle — resolved below
    6: [(0, 2)],
    7: [(3, 2)],
    8: [(2, 3)],
    9: [(2, 0)],
    10: [(0, 3), (2, 1)],  # saddle — resolved below
    11: [(2, 1)],
    12: [(1, 3)],
    13: [(1, 0)],
    14: [(0, 3)],
    15: [],
}


def marching_squares(
    grid: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Extract contour line segments from a 2D scalar field.

    Returns (N, 4) array where each row is [row1, col1, row2, col2].
    """
    ny, nx = grid.shape
    _empty = np.empty((0, 4))
    if ny < 2 or nx < 2:
        return _empty

    # Corner values for all (ny-1) x (nx-1) cells
    v0 = grid[:-1, :-1]  # top-left
    v1 = grid[:-1, 1:]  # top-right
    v2 = grid[1:, 1:]  # bottom-right
    v3 = grid[1:, :-1]  # bottom-left

    # 4-bit case index per cell
    case = (
        (v0 >= threshold).view(np.uint8)
        | ((v1 >= threshold).view(np.uint8) << 1)
        | ((v2 >= threshold).view(np.uint8) << 2)
        | ((v3 >= threshold).view(np.uint8) << 3)
    )

    # Early exit and restrict interpolation strictly to active crossing cells (~5% of grid)
    active = (case != 0) & (case != 15)
    if not active.any():
        return _empty

    ar, ac = np.nonzero(active)
    ri = ar.astype(float)
    ci = ac.astype(float)
    a0 = v0[ar, ac].astype(float, copy=False)
    a1 = v1[ar, ac].astype(float, copy=False)
    a2 = v2[ar, ac].astype(float, copy=False)
    a3 = v3[ar, ac].astype(float, copy=False)
    acase = case[ar, ac]

    # Interpolation parameter t on each edge, clamped to [0, 1]
    def _t(va: np.ndarray, vb: np.ndarray) -> np.ndarray:
        dv = vb - va
        safe_dv = np.where(np.abs(dv) > 1e-12, dv, 1.0)
        t = np.where(np.abs(dv) > 1e-12, (threshold - va) / safe_dv, 0.5)
        return np.clip(t, 0.0, 1.0)

    # Canonical edge orientation: left→right for horizontal edges, top→bottom for vertical edges.
    # Both adjacent cells then evaluate the exact same IEEE-754 expression on every shared edge,
    # eliminating 1-ULP rounding splits across half-integer bucket boundaries in chain_segments.
    t_top = _t(a0, a1)
    t_bot = _t(a3, a2)
    t_right = _t(a1, a2)
    t_left = _t(a0, a3)

    # Edge crossing positions (row, col) for each of the 4 edges:
    er = [ri, ri + t_right, ri + 1.0, ri + t_left]
    ec = [ci + t_top, ci + 1.0, ci + t_bot, ci]

    # Saddle-point centre value (only used for cases 5 and 10)
    center = (a0 + a1 + a2 + a3) * 0.25

    # Gather segments per case (14 iterations over compact 1D active arrays)
    seg_r1, seg_c1, seg_r2, seg_c2 = [], [], [], []

    def _gather(mask: np.ndarray, ea: int, eb: int) -> None:
        seg_r1.append(er[ea][mask])
        seg_c1.append(ec[ea][mask])
        seg_r2.append(er[eb][mask])
        seg_c2.append(ec[eb][mask])

    for cv in range(1, 15):
        mask = acase == cv
        if not mask.any():
            continue

        if cv == 5:
            alt = mask & (center >= threshold)
            std = mask & ~alt
            if std.any():
                _gather(std, 3, 0)
                _gather(std, 1, 2)
            if alt.any():
                _gather(alt, 3, 2)
                _gather(alt, 1, 0)
        elif cv == 10:
            alt = mask & (center >= threshold)
            std = mask & ~alt
            if std.any():
                _gather(std, 0, 3)
                _gather(std, 2, 1)
            if alt.any():
                _gather(alt, 0, 1)
                _gather(alt, 2, 3)
        else:
            for ea, eb in _MS_TABLE[cv]:
                _gather(mask, ea, eb)

    if not seg_r1:
        return _empty

    return np.column_stack(
        [
            np.concatenate(seg_r1),
            np.concatenate(seg_c1),
            np.concatenate(seg_r2),
            np.concatenate(seg_c2),
        ]
    )


# ---------------------------------------------------------------------------
# Segment chaining into closed loops
# ---------------------------------------------------------------------------


def chain_segments(
    segments: np.ndarray,
    decimals: int = 4,
) -> list[np.ndarray]:
    """Connect line segments into closed contour loops."""
    n_seg = len(segments)
    if n_seg == 0:
        return []

    # 2*n_seg endpoints: endpoint 2i = start of segment i, 2i+1 = end
    endpoints = np.empty((2 * n_seg, 2))
    endpoints[0::2] = segments[:, :2]
    endpoints[1::2] = segments[:, 2:]

    # Integer keys for fast pair matching via sort
    kscale = 10.0**decimals
    ikeys = np.rint(endpoints * kscale).astype(np.int64)
    ikeys[:, 0] -= ikeys[:, 0].min()
    ikeys[:, 1] -= ikeys[:, 1].min()
    max_col = int(ikeys[:, 1].max()) + 1
    combined = ikeys[:, 0] * max_col + ikeys[:, 1]

    # Sort and pair-match consecutive equal keys using plain Python lists (zero numpy scalar overhead)
    order = np.argsort(combined, kind="mergesort").tolist()
    sorted_keys = combined[order].tolist()

    match = [-1] * (2 * n_seg)
    i = 0
    lim = 2 * n_seg - 1
    while i < lim:
        if sorted_keys[i] == sorted_keys[i + 1]:
            a = order[i]
            b = order[i + 1]
            match[a] = b
            match[b] = a
            i += 2
        else:
            i += 1

    # Defensive fallback: if external segments had slight float jitter across a rounding bucket,
    # pair any remaining unmatched endpoints within 1e-3 grid units.
    unmatched = [idx for idx, partner in enumerate(match) if partner < 0]
    if len(unmatched) >= 2:
        um_pts = endpoints[unmatched]
        used_um = bytearray(len(unmatched))
        for ui in range(len(unmatched)):
            if used_um[ui]:
                continue
            p = um_pts[ui]
            best_uj = -1
            best_d2 = 1e-6  # (1e-3)^2
            for uj in range(ui + 1, len(unmatched)):
                if used_um[uj]:
                    continue
                dx = float(um_pts[uj, 0] - p[0])
                dy = float(um_pts[uj, 1] - p[1])
                d2 = dx * dx + dy * dy
                if d2 < best_d2:
                    best_d2 = d2
                    best_uj = uj
            if best_uj >= 0:
                a, b = unmatched[ui], unmatched[best_uj]
                match[a] = b
                match[b] = a
                used_um[ui] = 1
                used_um[best_uj] = 1

    # Walk chains using plain Python floats (avoids per-vertex 2-element numpy array slicing)
    ep_x = endpoints[:, 0].tolist()
    ep_y = endpoints[:, 1].tolist()
    used = bytearray(n_seg)
    loops: list[np.ndarray] = []

    for start_seg in range(n_seg):
        if used[start_seg]:
            continue
        used[start_seg] = 1
        e0 = 2 * start_seg
        e1 = e0 + 1
        chain_x = [ep_x[e0], ep_x[e1]]
        chain_y = [ep_y[e0], ep_y[e1]]
        cur = e1

        while True:
            partner = match[cur]
            if partner < 0:
                break
            seg = partner >> 1
            if used[seg]:
                break
            used[seg] = 1
            exit_ep = partner ^ 1
            chain_x.append(ep_x[exit_ep])
            chain_y.append(ep_y[exit_ep])
            cur = exit_ep

        # Also walk backward from e0 if the chain did not close on itself
        if match[cur] != e0:
            back_x: list[float] = []
            back_y: list[float] = []
            cur_b = e0
            while True:
                partner = match[cur_b]
                if partner < 0:
                    break
                seg = partner >> 1
                if used[seg]:
                    break
                used[seg] = 1
                exit_ep = partner ^ 1
                back_x.append(ep_x[exit_ep])
                back_y.append(ep_y[exit_ep])
                cur_b = exit_ep
            if back_x:
                back_x.reverse()
                back_y.reverse()
                chain_x = back_x + chain_x
                chain_y = back_y + chain_y

        if len(chain_x) >= 3:
            loops.append(np.column_stack((chain_x, chain_y)))

    return loops


# ---------------------------------------------------------------------------
# Resample
# ---------------------------------------------------------------------------


def simplify_loop(
    loop: np.ndarray,
    tol: float = 0.32,
    *,
    max_segment: float = 10.0,
) -> np.ndarray:
    """Curvature-adaptive Ramer-Douglas-Peucker simplification for a closed contour loop.

    Drops near-collinear intermediate vertices whose perpendicular deviation from
    the chord is below *tol* (in grid-cell units) while preserving full knot
    density on tight bends and capping segment length at *max_segment* so
    Catmull-Rom cubic Bezier handles stay smooth without overshooting.
    """
    n = len(loop)
    if n <= 8:
        return loop

    # Split the closed loop at its two farthest vertices so vertex 0 creates no artificial seam
    d_from_0 = np.sum((loop - loop[0]) ** 2, axis=1)
    i_a = int(np.argmax(d_from_0))
    d_from_a = np.sum((loop - loop[i_a]) ** 2, axis=1)
    i_b = int(np.argmax(d_from_a))
    if i_a == i_b:
        return loop

    def _rdp_open(pts: np.ndarray) -> np.ndarray:
        m = len(pts)
        if m <= 2:
            return pts
        xs = pts[:, 0].tolist()
        ys = pts[:, 1].tolist()
        keep = bytearray(m)
        keep[0] = 1
        keep[-1] = 1
        stack = [(0, m - 1)]
        max_seg_sq = max_segment * max_segment
        tol_sq = tol * tol
        while stack:
            s, e = stack.pop()
            if e - s <= 1:
                continue
            p0x, p0y = xs[s], ys[s]
            segx = xs[e] - p0x
            segy = ys[e] - p0y
            seg_len_sq = segx * segx + segy * segy
            best_d = -1.0
            best_j = s + 1
            if seg_len_sq < 1e-12:
                for j in range(s + 1, e):
                    dx = xs[j] - p0x
                    dy = ys[j] - p0y
                    d = dx * dx + dy * dy
                    if d > best_d:
                        best_d = d
                        best_j = j
            else:
                inv_len = 1.0 / seg_len_sq
                for j in range(s + 1, e):
                    cross = (xs[j] - p0x) * segy - (ys[j] - p0y) * segx
                    d = cross * cross * inv_len
                    if d > best_d:
                        best_d = d
                        best_j = j
            if best_d > tol_sq or seg_len_sq > max_seg_sq:
                split_j = best_j if best_d > tol_sq else (s + e) // 2
                keep[split_j] = 1
                stack.append((s, split_j))
                stack.append((split_j, e))
        return pts[np.frombuffer(keep, dtype=bool)]

    if i_a > i_b:
        i_a, i_b = i_b, i_a
    arc1 = loop[i_a : i_b + 1]
    arc2 = np.vstack([loop[i_b:], loop[: i_a + 1]])
    s1 = _rdp_open(arc1)
    s2 = _rdp_open(arc2)
    merged = np.vstack([s1[:-1], s2[:-1]])
    return merged if len(merged) >= 6 else loop


def resample_loop(
    loop: np.ndarray,
    target_spacing: float = 1.5,
) -> np.ndarray:
    """Resample a closed contour loop at uniform arc-length intervals."""
    n = len(loop)
    if n < 3:
        return loop

    closed = np.vstack([loop, loop[:1]])
    diffs = np.diff(closed, axis=0)
    dists = np.hypot(diffs[:, 0], diffs[:, 1])
    total_len = float(dists.sum())
    if total_len < 1e-6:
        return loop

    n_pts = max(int(total_len / target_spacing + 0.5), 8)

    cum = np.empty(n + 1)
    cum[0] = 0.0
    np.cumsum(dists, out=cum[1:])

    targets = np.linspace(0, total_len, n_pts, endpoint=False)
    seg_idx = np.searchsorted(cum[1:], targets, side="right")
    seg_idx = np.clip(seg_idx, 0, n - 1)

    seg_len = dists[seg_idx]
    safe_len = np.where(seg_len > 1e-12, seg_len, 1.0)
    t = np.where(seg_len > 1e-12, (targets - cum[seg_idx]) / safe_len, 0.0)

    p0 = closed[seg_idx]
    p1 = closed[seg_idx + 1]
    return p0 + t[:, np.newaxis] * (p1 - p0)


# ---------------------------------------------------------------------------
# Gaussian smoothing + bilinear upsampling
# ---------------------------------------------------------------------------


def loop_perimeter(loop: np.ndarray) -> float:
    """Sum of segment lengths around a contour loop."""
    diffs = np.diff(np.vstack([loop, loop[:1]]), axis=0)
    return float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())


def gaussian_blur_2d(grid: np.ndarray, sigma: float) -> np.ndarray:
    """Apply separable Gaussian blur, preserving float32 dtype for ~2x faster 2D ops."""
    if sigma <= 0:
        return grid.copy()
    dtype = grid.dtype if np.issubdtype(grid.dtype, np.floating) else np.dtype(np.float32)
    g = grid if grid.dtype == dtype else grid.astype(dtype)
    size = int(4 * sigma + 0.5) * 2 + 1
    x = np.arange(size) - size // 2
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel = (kernel / kernel.sum()).astype(dtype)

    pad = size // 2
    ny, nx = g.shape

    # Horizontal pass: convolve each row via matrix multiply
    padded = np.pad(g, ((0, 0), (pad, pad)), mode="edge")
    idx = np.arange(nx)[:, None] + np.arange(size)[None, :]
    temp = padded[:, idx] @ kernel  # (ny, nx)

    # Vertical pass: convolve each column via matrix multiply
    padded = np.pad(temp, ((pad, pad), (0, 0)), mode="edge")
    idx = np.arange(ny)[:, None] + np.arange(size)[None, :]
    return padded[idx, :].transpose(0, 2, 1) @ kernel  # (ny, nx)


def upsampled_resolution(base_res: int, factor: int) -> int:
    """Grid size after exact ``1 / factor`` sub-pixel upsampling of *base_res* samples."""
    if base_res < 2 or factor <= 1:
        return base_res
    return (base_res - 1) * factor + 1


def upsample_2d(grid: np.ndarray, factor: int) -> np.ndarray:
    """Upsample 2D array by exact ``1 / factor`` spacing via separable bilinear interpolation."""
    if factor <= 1:
        return grid.copy()
    ny, nx = grid.shape
    temp = grid
    if nx >= 2:
        x_new = np.linspace(0, nx - 1, (nx - 1) * factor + 1)
        x0 = np.clip(np.searchsorted(np.arange(nx), x_new, side="right") - 1, 0, nx - 2)
        dx = x_new - x0
        temp = temp[:, x0] + dx * (temp[:, x0 + 1] - temp[:, x0])
    if ny >= 2:
        y_new = np.linspace(0, ny - 1, (ny - 1) * factor + 1)
        y0 = np.clip(np.searchsorted(np.arange(ny), y_new, side="right") - 1, 0, ny - 2)
        dy = (y_new - y0)[:, np.newaxis]
        temp = temp[y0] + dy * (temp[y0 + 1] - temp[y0])
    return temp.copy() if temp is grid else temp


# ---------------------------------------------------------------------------
# SVG path conversion
# ---------------------------------------------------------------------------


def fmt_coord(v: float) -> str:
    """Format an SVG coordinate compactly (1 decimal, strip trailing ``.0`` and ``-0``)."""
    s = f"{v:.1f}"
    if s == "-0.0":
        return "0"
    return s[:-2] if s.endswith(".0") else s


def _pack_svg_nums(vals: list[float]) -> str:
    """Pack SVG path numbers compactly, omitting the space separator before ``-``."""
    return " ".join(fmt_coord(v) for v in vals).replace(" -", "-")


def _catmull_rom_svg_d(sx: np.ndarray, sy: np.ndarray, *, closed: bool) -> str:
    """Encode Catmull-Rom cubic Bezier spline compactly using SVG 1.0 relative ``c``/``s``.

    Every Catmull-Rom segment ``k >= 1`` satisfies ``cp1_k = 2*p_k - cp2_{k-1}``
    identically, so the standard SVG 1.0 smooth cubic command ``s`` drops 1/3 of
    all control coordinates with zero geometric approximation.  Anchors and
    control points are rounded to 0.1 px before differencing so accumulated
    relative drift is strictly zero.
    """
    _, _, cp1x, cp1y, cp2x, cp2y, p2x, p2y = catmull_rom_controls(sx, sy, closed=closed)
    rcp2x = np.round(cp2x, 1)
    rcp2y = np.round(cp2y, 1)
    rp2x = np.round(p2x, 1)
    rp2y = np.round(p2y, 1)
    rx0 = float(rp2x[-1]) if closed else float(np.round(sx[0], 1))
    ry0 = float(rp2y[-1]) if closed else float(np.round(sy[0], 1))
    rcp1x0 = float(np.round(cp1x[0], 1))
    rcp1y0 = float(np.round(cp1y[0], 1))

    parts = [
        "M",
        _pack_svg_nums([rx0, ry0]),
        "c",
        _pack_svg_nums(
            [
                rcp1x0 - rx0,
                rcp1y0 - ry0,
                float(rcp2x[0]) - rx0,
                float(rcp2y[0]) - ry0,
                float(rp2x[0]) - rx0,
                float(rp2y[0]) - ry0,
            ]
        ),
    ]
    if len(rp2x) > 1:
        px = rp2x[:-1]
        py = rp2y[:-1]
        s_vals = np.column_stack([rcp2x[1:] - px, rcp2y[1:] - py, rp2x[1:] - px, rp2y[1:] - py]).ravel().tolist()
        parts.append("s")
        parts.append(_pack_svg_nums(s_vals))
    if closed:
        parts.append("z")
    return "".join(parts)


def grid_to_svg_coords(
    points: np.ndarray,
    grid: ContourGrid,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project grid ``(row, col)`` coordinates to SVG ``(sx, sy)`` pixel coordinates."""
    res = max(grid.resolution - 1, 1)
    x_ang = grid.x_min + (points[:, 1] / res) * (grid.x_max - grid.x_min)
    y_ang = grid.y_min + (points[:, 0] / res) * (grid.y_max - grid.y_min)
    return canvas_w / 2 + scale * (x_ang - cx), canvas_h / 2 - scale * (y_ang - cy)


def catmull_rom_controls(
    sx: np.ndarray,
    sy: np.ndarray,
    *,
    closed: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Catmull-Rom cubic Bezier ``(p1x, p1y, cp1x, cp1y, cp2x, cp2y, p2x, p2y)`` arrays."""
    n = len(sx)
    if closed:
        ex = np.empty(n + 3)
        ey = np.empty(n + 3)
        ex[1 : n + 1], ey[1 : n + 1] = sx, sy
        ex[0], ey[0] = sx[-1], sy[-1]
        ex[n + 1], ey[n + 1] = sx[0], sy[0]
        ex[n + 2], ey[n + 2] = sx[1 % n], sy[1 % n]
        p0x, p0y = ex[:-3], ey[:-3]
        p1x, p1y = ex[1:-2], ey[1:-2]
        p2x, p2y = ex[2:-1], ey[2:-1]
        p3x, p3y = ex[3:], ey[3:]
    else:
        ex = np.empty(n + 2)
        ey = np.empty(n + 2)
        ex[1:-1], ey[1:-1] = sx, sy
        ex[0], ey[0] = 2.0 * sx[0] - sx[1], 2.0 * sy[0] - sy[1]
        ex[-1], ey[-1] = 2.0 * sx[-1] - sx[-2], 2.0 * sy[-1] - sy[-2]
        p0x, p0y = ex[:-3], ey[:-3]
        p1x, p1y = ex[1:-2], ey[1:-2]
        p2x, p2y = ex[2:-1], ey[2:-1]
        p3x, p3y = ex[3:], ey[3:]
    cp1x = p1x + (p2x - p0x) / 6.0
    cp1y = p1y + (p2y - p0y) / 6.0
    cp2x = p2x - (p3x - p1x) / 6.0
    cp2y = p2y - (p3y - p1y) / 6.0
    return p1x, p1y, cp1x, cp1y, cp2x, cp2y, p2x, p2y


def loop_to_path_d(
    loop: np.ndarray,
    grid: ContourGrid,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
) -> str | None:
    """Convert a contour loop to a smooth SVG path (Catmull-Rom to cubic Bezier)."""
    if len(loop) < 3:
        return None
    sx, sy = grid_to_svg_coords(loop, grid, scale, cx, cy, canvas_w, canvas_h)
    return _catmull_rom_svg_d(sx, sy, closed=True)


def combined_path_d(
    loops: list[np.ndarray],
    grid: ContourGrid,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
) -> str | None:
    """Combine all contour loops of one phase into a single SVG path d-string.

    Uses fill-rule="evenodd" so inner loops become holes automatically.
    """
    parts = []
    for loop in loops:
        d = loop_to_path_d(loop, grid, scale, cx, cy, canvas_w, canvas_h)
        if d:
            parts.append(d)
    return " ".join(parts) if parts else None


def open_path_to_d(
    points: np.ndarray,
    grid: ContourGrid,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
) -> str | None:
    """Convert an open polyline to a smooth SVG path (Catmull-Rom, no Z closure)."""
    n = len(points)
    if n < 2:
        return None
    sx, sy = grid_to_svg_coords(points, grid, scale, cx, cy, canvas_w, canvas_h)
    if n == 2:
        x0, y0 = fmt_coord(float(sx[0])), fmt_coord(float(sy[0]))
        x1, y1 = fmt_coord(float(sx[1])), fmt_coord(float(sy[1]))
        return f"M{x0} {y0}L{x1} {y1}"
    return _catmull_rom_svg_d(sx, sy, closed=False)


# ---------------------------------------------------------------------------
# Mesh geometry extraction (shared by MO, density, NCI)
# ---------------------------------------------------------------------------

_MESH_N_ISO_LEVELS = 5  # number of intermediate iso-contour rings (contour style)
_MESH_N_LINES = 20  # number of lines per direction (mesh style)
_MESH_MIN_SEGMENT = 5  # minimum segment span (grid cells)
_MESH_N_PTS = 24  # points sampled per mesh line for SVG rendering
_MESH_WARP_STRENGTH = 0.25  # perpendicular warp amplitude
_MESH_SMOOTH_SIGMA = 3.0  # 1D Gaussian sigma for warp smoothing


def _smooth_1d(values: np.ndarray, sigma: float = _MESH_SMOOTH_SIGMA) -> np.ndarray:
    """Apply 1-D Gaussian smoothing to an array."""
    if len(values) < 3 or sigma < 0.5:
        return values
    size = int(4 * sigma + 0.5) * 2 + 1
    x = np.arange(size) - size // 2
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, size // 2, mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: len(values)]


def _find_iso_crossing(field_1d: np.ndarray, isovalue: float, from_start: bool) -> float:
    """Find fractional index where *field_1d* crosses *isovalue*.

    Scans from the start or end and linearly interpolates the exact crossing.
    Returns a fractional index into *field_1d*.
    """
    n = len(field_1d)

    # Define traversal parameters based on direction
    range_args = (0, n - 1, 1) if from_start else (n - 1, 0, -1)
    step = range_args[2]

    for i in range(*range_args):
        v_curr, v_next = field_1d[i], field_1d[i + step]

        if v_curr < isovalue <= v_next:
            t = (isovalue - v_curr) / max(v_next - v_curr, 1e-12)
            return i + t * step

    return float(range_args[0])


def bilinear_sample(field: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Sample *field* at fractional (row, col) positions with boundary-safe bilinear interpolation."""
    nr, nc = field.shape
    rr = np.clip(rows, 0.0, max(nr - 1.0001, 0.0))
    cc = np.clip(cols, 0.0, max(nc - 1.0001, 0.0))
    r0 = np.clip(np.floor(rr).astype(np.int32), 0, max(nr - 2, 0))
    c0 = np.clip(np.floor(cc).astype(np.int32), 0, max(nc - 2, 0))
    r1 = np.minimum(r0 + 1, nr - 1)
    c1 = np.minimum(c0 + 1, nc - 1)
    dr = rr - r0
    dc = cc - c0
    return (
        field[r0, c0] * (1.0 - dr) * (1.0 - dc)
        + field[r0, c1] * (1.0 - dr) * dc
        + field[r1, c0] * dr * (1.0 - dc)
        + field[r1, c1] * dr * dc
    )


def _warped_scan_lines(
    work: np.ndarray,
    isovalue: float,
    n_lines: int,
    axis: int,
    *,
    warp: float = _MESH_WARP_STRENGTH,
    n_pts: int = _MESH_N_PTS,
    min_segment: int = _MESH_MIN_SEGMENT,
) -> list[np.ndarray]:
    """Extract scan-line segments warped to emulate 3D surface curvature.

    Each scan line starts as a straight horizontal (*axis* = 0) or vertical
    (*axis* = 1) line.  Endpoints are interpolated to the exact isovalue
    crossing so the line starts and ends precisely on the outer contour.

    The warp amplitude is derived from the normalized scalar field *work*
    (smooth for MO/NCI lobes; density surfaces fall back to contour mode).

    Returns open polylines as ``(M, 2)`` arrays in ``[row, col]`` coords.
    """
    mask = work >= isovalue
    if not mask.any():
        return []

    peak = float(work.max())
    if peak <= isovalue:
        return []

    # Generalize axes:
    collapse_axis = 1 - axis
    active_indices = np.nonzero(mask.any(axis=collapse_axis))[0]

    if len(active_indices) < 2:
        return []

    p_min, p_max = int(active_indices[0]), int(active_indices[-1])
    span = p_max - p_min
    positions = np.linspace(p_min, p_max, n_lines + 2, dtype=int)[1:-1]
    line_length = work.shape[collapse_axis]

    lines: list[np.ndarray] = []

    for pi in positions:
        # Extract 1D field along the current line dynamically
        slices = [slice(None), slice(None)]
        slices[axis] = pi
        line_field = work[tuple(slices)]

        above = line_field >= isovalue
        changes = np.diff(above.astype(np.int8))
        entries = np.where(changes == 1)[0]
        exits = np.where(changes == -1)[0] + 1

        if above[0]:
            entries = np.concatenate([[0], entries])
        if above[-1]:
            exits = np.concatenate([exits, [line_length - 1]])

        for ei, xi in zip(entries, exits, strict=False):
            if xi - ei < min_segment:
                continue

            segment = line_field[ei : xi + 1]
            v_start = _find_iso_crossing(segment, isovalue, from_start=True) + ei
            v_end = _find_iso_crossing(segment, isovalue, from_start=False) + ei

            n_dense = max(xi - ei, 40)
            dense_sweep = np.linspace(v_start, v_end, n_dense)
            dense_fixed = np.full(n_dense, float(pi))

            # Assign row/col depending on orientation
            if axis == 0:
                rows_dense, cols_dense = dense_fixed, dense_sweep
            else:
                rows_dense, cols_dense = dense_sweep, dense_fixed

            # Bilinear field sample + smooth for warp
            f_vals = bilinear_sample(work, rows_dense, cols_dense)
            f_norm = np.clip((f_vals - isovalue) / (peak - isovalue), 0.0, 1.0)
            f_smooth = _smooth_1d(f_norm)
            f_smooth[0] = 0.0
            f_smooth[-1] = 0.0

            displacement = f_smooth * warp * span
            warped_fixed = pi + displacement

            # Apply warp to the correct dimension
            if axis == 0:
                warped_rows, warped_cols = warped_fixed, cols_dense
            else:
                warped_rows, warped_cols = rows_dense, warped_fixed

            idx = np.linspace(0, n_dense - 1, n_pts, dtype=int)
            pts = np.column_stack([warped_rows[idx], warped_cols[idx]])
            lines.append(pts)

    return lines


def extract_mesh_geometry(
    field_2d: np.ndarray,
    isovalue: float,
    crop_offset: np.ndarray,
    *,
    is_negative: bool = False,
    n_iso_levels: int = _MESH_N_ISO_LEVELS,
    n_lines: int = _MESH_N_LINES,
    warp: float = _MESH_WARP_STRENGTH,
    min_perimeter: float = MIN_LOOP_PERIMETER,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Extract contour rings and warped grid lines from a 2D projected scalar field.

    Two types of geometry are extracted:

    * **Iso-contour rings** (``contour`` style): concentric curved loops at
      intermediate field thresholds showing surface depth.
    * **Warped grid lines** (``mesh`` style): horizontal and vertical scan
      lines clipped to the exact outer contour and displaced perpendicular
      by the smoothed field value, emulating 3D surface curvature.

    Parameters
    ----------
    field_2d:
        The upsampled/blurred 2D scalar field (cropped region).
    isovalue:
        Outer contour threshold.
    crop_offset:
        ``[r0 * upsample, c0 * upsample]`` to map back to full-grid coords.
    is_negative:
        If True, negate the field (for neg-phase MO lobes).
    n_iso_levels:
        Number of intermediate iso-contour rings.
    n_lines:
        Number of grid lines per direction (horizontal and vertical).
    warp:
        Perpendicular warp amplitude (higher = more curvature).

    Returns
    -------
    (iso_loops, grid_lines):
        *iso_loops* — closed contour arrays in full-grid coords.
        *grid_lines* — open warped scan-line arrays in full-grid coords.
    """
    work = -field_2d if is_negative else field_2d

    # --- Iso-contour rings ---
    iso_loops: list[np.ndarray] = []
    if n_iso_levels > 0:
        above = work[work > isovalue]
        if above.size > 0:
            peak = float(np.percentile(above, 95))
            if peak > isovalue * 1.05:
                thresholds = np.linspace(isovalue * 1.05, peak * 0.9, n_iso_levels)
                for thr in thresholds:
                    raw = chain_segments(marching_squares(work, float(thr)))
                    for lp in raw:
                        offset_lp = lp + crop_offset
                        if loop_perimeter(offset_lp) >= min_perimeter:
                            iso_loops.append(resample_loop(offset_lp))

    # --- Warped grid lines clipped to surface ---
    if n_lines > 0:
        h_lines = _warped_scan_lines(work, isovalue, n_lines, axis=0, warp=warp)
        v_lines = _warped_scan_lines(work, isovalue, n_lines, axis=1, warp=warp)
        grid_lines = [pts + crop_offset for pts in h_lines + v_lines]
    else:
        grid_lines = []

    return iso_loops, grid_lines


# ---------------------------------------------------------------------------
# Shared 2D projection pipeline (used by MO and NCI)
# ---------------------------------------------------------------------------


def project_region_to_contours(
    grid_2d: np.ndarray,
    resolution: int,
    lobe_pos: np.ndarray,
    phase: str,
    threshold: float,
    *,
    blur_sigma: float = BLUR_SIGMA,
    upsample_factor: int = UPSAMPLE_FACTOR,
    surface_style: str = "solid",
    n_mesh_iso: int | None = None,
    n_mesh_lines: int = _MESH_N_LINES,
) -> LobeContour2D | None:
    """Crop, blur, upsample, and contour a 2D projected scalar field.

    Shared pipeline for MO and NCI surface modules.  The caller populates
    *grid_2d* (value-binned for MO, binary membership for NCI) and handles
    any pre-processing such as dilation.

    Parameters
    ----------
    grid_2d:
        ``(resolution, resolution)`` 2D projected scalar field.
    resolution:
        Grid side length.
    lobe_pos:
        ``(N, 3)`` transformed voxel positions in Angstrom (for z-depth
        and centroid).
    phase:
        ``"pos"`` or ``"neg"`` — controls blur clamping and marching-
        squares field negation.
    threshold:
        Marching-squares iso threshold.
    blur_sigma:
        Gaussian blur sigma in grid cells. Zero disables smoothing.
    upsample_factor:
        Integer upsampling factor before contouring.
    surface_style:
        ``"solid"``, ``"mesh"``, ``"contour"``, or ``"dot"``.
    n_mesh_iso:
        Intermediate iso-contour rings for mesh geometry (default:
        10 for ``"dot"``, :data:`_MESH_N_ISO_LEVELS` otherwise).
    n_mesh_lines:
        Grid lines per direction for mesh geometry.

    Returns
    -------
    LobeContour2D | None
        Contour data, or ``None`` if no contours survive filtering.
    """
    # Crop to bounding box + blur kernel padding
    nz_rows, nz_cols = np.nonzero(grid_2d)
    if len(nz_rows) == 0:
        return None
    pad = max(3, int(blur_sigma * 4) + 1)
    r0 = max(0, int(nz_rows.min()) - pad)
    r1 = min(resolution, int(nz_rows.max()) + pad + 1)
    c0 = max(0, int(nz_cols.min()) - pad)
    c1 = min(resolution, int(nz_cols.max()) + pad + 1)
    cropped = grid_2d[r0:r1, c0:c1]

    # Blur + phase-dependent clamp
    blurred = gaussian_blur_2d(cropped, blur_sigma)
    if phase == "pos":
        blurred = np.maximum(blurred, 0.0)
    else:
        blurred = np.minimum(blurred, 0.0)

    upsampled = upsample_2d(blurred, upsample_factor)

    # Marching squares (negate field for neg-phase lobes)
    if phase == "pos":
        raw_loops = chain_segments(marching_squares(upsampled, threshold))
    else:
        raw_loops = chain_segments(marching_squares(-upsampled, threshold))

    # Offset contour coords back to full-grid space
    offset = np.array([r0 * upsample_factor, c0 * upsample_factor])
    offset_loops = [loop + offset for loop in raw_loops]

    loops = [resample_loop(lp) for lp in offset_loops if loop_perimeter(lp) >= MIN_LOOP_PERIMETER]

    if not loops:
        return None

    z_depth = float(lobe_pos[:, 2].mean())
    cent_3d = (float(lobe_pos[:, 0].mean()), float(lobe_pos[:, 1].mean()), z_depth)
    lc = LobeContour2D(
        loops=loops,
        phase=phase,
        z_depth=z_depth,
        centroid_3d=cent_3d,
        voxel_pos=lobe_pos.copy(),
    )

    # Mesh geometry
    if surface_style in WIREFRAME_STYLES:
        if n_mesh_iso is None:
            n_mesh_iso = 10 if surface_style == "dot" else _MESH_N_ISO_LEVELS
        iso_loops, grid_lines = extract_mesh_geometry(
            upsampled,
            threshold,
            offset,
            is_negative=(phase == "neg"),
            n_iso_levels=n_mesh_iso,
            n_lines=n_mesh_lines,
        )
        lc.mesh_iso_loops = iso_loops
        lc.mesh_grid_lines = grid_lines

    return lc


# ---------------------------------------------------------------------------
# Shared mesh/wire SVG rendering
# ---------------------------------------------------------------------------


def _as_f32_flat(vol: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Return contiguous float32 ravelled view and 3D shape of *vol*."""
    vol32 = vol if (vol.dtype == np.float32 and vol.flags.c_contiguous) else np.ascontiguousarray(vol, dtype=np.float32)
    return vol32.ravel(), (vol32.shape[0], vol32.shape[1], vol32.shape[2])


def _trilinear_sample_flat(
    vflat: np.ndarray,
    shape: tuple[int, int, int],
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    oob_val: float | np.float32 = 0.0,
) -> np.ndarray:
    """Fast vectorized float32 trilinear interpolation via flat 1D stride indexing."""
    oob32 = np.float32(oob_val)
    n1, n2, n3 = shape
    if n1 < 2 or n2 < 2 or n3 < 2:
        return np.full_like(u, oob32, dtype=np.float32)
    s0, s1 = n2 * n3, n3
    in_b = (u >= 0.0) & (u < n1 - 1.0) & (v >= 0.0) & (v < n2 - 1.0) & (w >= 0.0) & (w < n3 - 1.0)
    uc = np.where(in_b, u, np.float32(0.0))
    vc = np.where(in_b, v, np.float32(0.0))
    wc = np.where(in_b, w, np.float32(0.0))
    f0, f1, f2 = np.floor(uc), np.floor(vc), np.floor(wc)
    i0, j0, k0 = f0.astype(np.int32), f1.astype(np.int32), f2.astype(np.int32)
    du = uc - f0
    dv = vc - f1
    dw = wc - f2
    base = i0 * s0 + j0 * s1 + k0
    c00 = vflat[base] + (vflat[base + 1] - vflat[base]) * dw
    c01 = vflat[base + s1] + (vflat[base + s1 + 1] - vflat[base + s1]) * dw
    c10 = vflat[base + s0] + (vflat[base + s0 + 1] - vflat[base + s0]) * dw
    c11 = vflat[base + s0 + s1] + (vflat[base + s0 + s1 + 1] - vflat[base + s0 + s1]) * dw
    c0 = c00 + (c01 - c00) * dv
    c1 = c10 + (c11 - c10) * dv
    return np.where(in_b, c0 + (c1 - c0) * du, oob32)


def _trilinear_sample(vol: np.ndarray, u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Vectorized float32 trilinear interpolation into a 3D cube volume ``vol[n1, n2, n3]``."""
    vflat, vshape = _as_f32_flat(vol)
    return _trilinear_sample_flat(
        vflat,
        vshape,
        u if u.dtype == np.float32 else np.asarray(u, dtype=np.float32),
        v if v.dtype == np.float32 else np.asarray(v, dtype=np.float32),
        w if w.dtype == np.float32 else np.asarray(w, dtype=np.float32),
    )


@dataclass
class CubeRaycast2D:
    """Exact front-to-back trilinear 3D ray-cast of a cube isosurface."""

    resolution: int
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    hit: np.ndarray  # (res, res) bool
    max_val: np.ndarray  # (res, res) float — smooth max along ray
    z_front: np.ndarray  # (res, res) float — exact sub-voxel front crossing (Å)
    thickness: np.ndarray  # (res, res) float — exact ray chord length through isosurface (Å)
    normals: np.ndarray  # (res, res, 3) float — unit outward front-surface normals in camera space
    esp_front: np.ndarray | None  # (res, res) float — exact ESP sampled at (x, y, z_front)
    gx: np.ndarray  # (res, res) float — world x (Å)
    gy: np.ndarray  # (res, res) float — world y (Å)


def _exact_cell_first_hit(
    vflat: np.ndarray,
    vshape: tuple[int, int, int],
    u0: np.ndarray,
    v0: np.ndarray,
    w0: np.ndarray,
    du: np.float32,
    dv: np.float32,
    dw: np.float32,
    z_in: np.ndarray,
    z_out: np.ndarray,
    iso32: np.float32,
    oob_val: np.float32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact first crossing of the trilinear cubic ``f(z) >= iso32`` on ``[z_in, z_out]`` inside one cell.

    Along any line segment inside a single trilinear voxel cell, the interpolated
    field is an exact cubic polynomial ``f(s) = a s^3 + b s^2 + c s + d`` on
    ``s in [0, 1]``.  Evaluating its closed-form critical points (roots of
    ``3 a s^2 + 2 b s + c = 0``) guarantees no superlevel excursion inside the
    cell can ever be skipped, regardless of thinness or cube aspect ratio.
    """
    dz = z_out - z_in
    z1 = z_in + np.float32(1.0 / 3.0) * dz
    z2 = z_in + np.float32(2.0 / 3.0) * dz
    f0 = _trilinear_sample_flat(vflat, vshape, u0 + z_in * du, v0 + z_in * dv, w0 + z_in * dw, oob_val)
    f1 = _trilinear_sample_flat(vflat, vshape, u0 + z1 * du, v0 + z1 * dv, w0 + z1 * dw, oob_val)
    f2 = _trilinear_sample_flat(vflat, vshape, u0 + z2 * du, v0 + z2 * dv, w0 + z2 * dw, oob_val)
    f3 = _trilinear_sample_flat(vflat, vshape, u0 + z_out * du, v0 + z_out * dv, w0 + z_out * dw, oob_val)

    # Exact cubic coefficients from Lagrange basis at s = 0, 1/3, 2/3, 1
    a = np.float32(4.5) * (f3 - np.float32(3.0) * f2 + np.float32(3.0) * f1 - f0)
    b = np.float32(4.5) * (np.float32(2.0) * f0 - np.float32(5.0) * f1 + np.float32(4.0) * f2 - f3)
    c = np.float32(0.5) * (np.float32(-11.0) * f0 + np.float32(18.0) * f1 - np.float32(9.0) * f2 + np.float32(2.0) * f3)

    disc = b * b - np.float32(3.0) * a * c
    has_q = (np.abs(a) > np.float32(1e-12)) & (disc >= np.float32(0.0))
    sq = np.sqrt(np.maximum(disc, np.float32(0.0)))
    denom = np.where(has_q, np.float32(3.0) * a, np.float32(1.0))
    r1 = np.where(has_q, (-b - sq) / denom, np.float32(-1.0))
    r2 = np.where(has_q, (-b + sq) / denom, np.float32(-1.0))
    is_quad = (~has_q) & (np.abs(b) > np.float32(1e-12))
    rq = np.where(is_quad, -c / np.where(is_quad, np.float32(2.0) * b, np.float32(1.0)), np.float32(-1.0))
    r1 = np.where(is_quad, rq, r1)

    c_lo, c_hi = np.minimum(r1, r2), np.maximum(r1, r2)
    s_c1 = np.where((c_lo > np.float32(0.0)) & (c_lo < np.float32(1.0)), c_lo, np.float32(0.5))
    s_c2 = np.where((c_hi > np.float32(0.0)) & (c_hi < np.float32(1.0)), c_hi, np.float32(0.5))
    fc1 = ((a * s_c1 + b) * s_c1 + c) * s_c1 + f0
    fc2 = ((a * s_c2 + b) * s_c2 + c) * s_c2 + f0

    f_max = np.maximum(np.maximum(f0, f3), np.maximum(fc1, fc2))
    hit = f_max >= iso32
    z_hit = np.full_like(f0, np.nan)
    if not hit.any():
        return hit, z_hit, f_max

    h_idx = np.nonzero(hit)[0]
    ah, bh, ch, dh = a[h_idx], b[h_idx], c[h_idx], f0[h_idx]
    f0h, f1h, f2h, f3h = f0[h_idx], fc1[h_idx], fc2[h_idx], f3[h_idx]
    s1h, s2h = s_c1[h_idx], s_c2[h_idx]

    at0 = f0h >= iso32
    in1 = (~at0) & (f1h >= iso32)
    in2 = (~at0) & (~in1) & (f2h >= iso32)
    in3 = (~at0) & (~in1) & (~in2) & (f3h >= iso32)
    sa = np.where(in1, np.float32(0.0), np.where(in2, s1h, np.where(in3, s2h, np.float32(0.0))))
    sb = np.where(in1, s1h, np.where(in2, s2h, np.where(in3, np.float32(1.0), np.float32(0.0))))
    # 7 iterations of pure polynomial bisection (no 3D memory lookups, <0.008 voxel precision)
    for _ in range(7):
        sm = np.float32(0.5) * (sa + sb)
        fm = ((ah * sm + bh) * sm + ch) * sm + dh
        above = fm >= iso32
        sb = np.where(above, sm, sb)
        sa = np.where(above, sa, sm)
    s_res = np.where(at0, np.float32(0.0), np.float32(0.5) * (sa + sb))
    z_hit[h_idx] = z_in[h_idx] + s_res * dz[h_idx]
    return hit, z_hit, f_max


def raycast_cube_isosurface(
    dens_cube: CubeData,
    isovalue: float,
    rot: np.ndarray | None,
    atom_centroid: np.ndarray | None,
    target_centroid: np.ndarray | None,
    *,
    esp_cube: CubeData | None = None,
    vol_override: np.ndarray | None = None,
    grad_vol: np.ndarray | None = None,
    active_pts_rot: np.ndarray | None = None,
    negate_normal: bool = True,
    compute_normals: bool = True,
    res: int = 140,
    nz: int = 64,
    fixed_bounds: tuple[float, float, float, float] | None = None,
) -> CubeRaycast2D | None:
    """March orthographic rays front-to-back through a 3D cube via exact active-cell 3D DDA.

    Uses a conservative 3D active-cell mask (trilinear maximum principle: a cell
    can cross ``isovalue`` only if at least one of its 8 corners is ``>= isovalue``),
    Amanatides-Woo voxel-face traversal, and closed-form cubic root bracketing
    inside active cells so thin front sheets can never be skipped at any cube size
    or rotation angle.
    """
    from xyzrender.utils import transform_points

    _ = nz  # retained for signature compatibility; 3D DDA never caps z traversal
    vol = vol_override if vol_override is not None else dens_cube.grid_data
    vflat, vshape = _as_f32_flat(vol)
    if vshape[0] < 2 or vshape[1] < 2 or vshape[2] < 2:
        return None
    vol32 = vflat.reshape(vshape)
    iso32 = np.float32(isovalue)
    v_min = float(vflat.min()) if vflat.size else 0.0
    oob_val = np.float32(min(0.0, v_min) if isovalue > 0.0 else min(v_min, float(isovalue) - 1.0))

    if rot is None:
        # Match transform_points(): no rotation means no centroid translation either.
        r_mat = np.eye(3, dtype=float)
        ac = np.zeros(3, dtype=float)
        tc = np.zeros(3, dtype=float)
    else:
        r_mat = np.asarray(rot, dtype=float)
        ac = np.zeros(3, dtype=float) if atom_centroid is None else np.asarray(atom_centroid, dtype=float)
        tc = np.zeros(3, dtype=float) if target_centroid is None else np.asarray(target_centroid, dtype=float)

    above_v = vol32 >= iso32
    if active_pts_rot is not None:
        if len(active_pts_rot) == 0:
            return None
        pts_rot = active_pts_rot
    else:
        active = np.argwhere(above_v)
        if active.size == 0:
            return None
        pts_rot = transform_points((dens_cube.origin + active @ dens_cube.steps) * BOHR_TO_ANG, r_mat, ac, tc)

    nx_c, ny_c, nz_c = vshape[0] - 1, vshape[1] - 1, vshape[2] - 1
    cell_active = (
        above_v[:-1, :-1, :-1]
        | above_v[1:, :-1, :-1]
        | above_v[:-1, 1:, :-1]
        | above_v[1:, 1:, :-1]
        | above_v[:-1, :-1, 1:]
        | above_v[1:, :-1, 1:]
        | above_v[:-1, 1:, 1:]
        | above_v[1:, 1:, 1:]
    )
    ca_idx = np.argwhere(cell_active)
    if ca_idx.size == 0:
        return None
    ca_flat = np.ascontiguousarray(cell_active).ravel()
    cs0, cs1 = ny_c * nz_c, nz_c
    lo_c = ca_idx.min(axis=0).astype(np.float32)
    hi_c = (ca_idx.max(axis=0) + 1).astype(np.float32)

    vox_ang = float(np.linalg.norm(dens_cube.steps, axis=1).max()) * BOHR_TO_ANG
    if fixed_bounds is not None:
        x_min, x_max, y_min, y_max = fixed_bounds
    else:
        pad = 1.6
        x_min, x_max = float(pts_rot[:, 0].min()) - pad, float(pts_rot[:, 0].max()) + pad
        y_min, y_max = float(pts_rot[:, 1].min()) - pad, float(pts_rot[:, 1].max()) + pad

    # Square isotropic XY grid for clean exact normals
    cx, cy = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
    span = max(x_max - x_min, y_max - y_min, 1e-6)
    half = 0.5 * span
    x_min, x_max = cx - half, cx + half
    y_min, y_max = cy - half, cy + half

    xs = np.linspace(x_min, x_max, res, dtype=np.float32)
    ys = np.linspace(y_min, y_max, res, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    # Dilated 2D active-pixel mask cropped strictly to the active voxel bounding box (~15x faster for small lobes)
    ax_i = np.clip(((pts_rot[:, 0] - x_min) / span * (res - 1)).astype(int), 0, res - 1)
    ay_i = np.clip(((pts_rot[:, 1] - y_min) / span * (res - 1)).astype(int), 0, res - 1)
    roi_sigma = min(max(2.0, vox_ang / span * res * 0.95), 14.0)
    roi_thresh = np.float32(0.125 / (2.0 * np.pi * roi_sigma * roi_sigma))
    roi_pad = int(4 * roi_sigma + 0.5) + 1
    r0 = max(0, int(ay_i.min()) - roi_pad)
    r1 = min(res, int(ay_i.max()) + roi_pad + 1)
    c0 = max(0, int(ax_i.min()) - roi_pad)
    c1 = min(res, int(ax_i.max()) + roi_pad + 1)
    roi_sub = np.zeros((r1 - r0, c1 - c0), dtype=np.float32)
    roi_sub[ay_i - r0, ax_i - c0] = 1.0
    ry_sub, rx_sub = np.nonzero(gaussian_blur_2d(roi_sub, roi_sigma) > roi_thresh)
    if ry_sub.size == 0:
        return None
    ry = ry_sub + r0
    rx = rx_sub + c0

    inv_steps = np.linalg.inv(dens_cube.steps)
    mat = ((r_mat @ inv_steps) / BOHR_TO_ANG).astype(np.float32)
    offset = (((ac - tc @ r_mat) / BOHR_TO_ANG - dens_cube.origin) @ inv_steps).astype(np.float32)

    px_r = gx[ry, rx].astype(np.float32)
    py_r = gy[ry, rx].astype(np.float32)
    u0 = px_r * mat[0, 0] + py_r * mat[1, 0] + offset[0]
    v0 = px_r * mat[0, 1] + py_r * mat[1, 1] + offset[1]
    w0 = px_r * mat[0, 2] + py_r * mat[1, 2] + offset[2]
    du_dz, dv_dz, dw_dz = mat[2, 0], mat[2, 1], mat[2, 2]
    du, dv, dw = -du_dz, -dv_dz, -dw_dz  # grid velocity as rays march front-to-back (+s = -z)

    # Exact ray-AABB slab intersection with active-cell box [lo_c, hi_c] in camera z
    n_pix = ry.size
    z_enter = np.full(n_pix, np.inf, dtype=np.float32)
    z_exit = np.full(n_pix, -np.inf, dtype=np.float32)
    valid_ray = np.ones(n_pix, dtype=bool)
    for p0_a, d_a, lo_a, hi_a in (
        (u0, du_dz, lo_c[0], hi_c[0]),
        (v0, dv_dz, lo_c[1], hi_c[1]),
        (w0, dw_dz, lo_c[2], hi_c[2]),
    ):
        if abs(float(d_a)) < 1e-8:
            valid_ray &= (p0_a >= lo_a) & (p0_a <= hi_a)
        else:
            za = (lo_a - p0_a) / d_a
            zb = (hi_a - p0_a) / d_a
            z_enter = np.minimum(z_enter, np.maximum(za, zb))
            z_exit = np.maximum(z_exit, np.minimum(za, zb))
    valid_ray &= z_enter >= z_exit

    hit_r = np.zeros(n_pix, dtype=bool)
    zf_r = np.full(n_pix, np.nan, dtype=np.float32)
    zb_r = np.full(n_pix, np.nan, dtype=np.float32)
    mv_r = np.full(n_pix, oob_val, dtype=np.float32)

    if valid_ray.any():
        idx_a = np.nonzero(valid_ray)[0]
        eps = np.float32(1e-5)
        z_start = z_enter[idx_a]
        z_end = z_exit[idx_a]
        u_a, v_a, w_a = u0[idx_a], v0[idx_a], w0[idx_a]
        z_nudge = z_start - eps * np.maximum(z_start - z_end, np.float32(1.0)) * np.float32(0.01)
        iu = np.floor(np.clip(u_a + z_nudge * du_dz, lo_c[0], hi_c[0] - eps)).astype(np.int32)
        iv = np.floor(np.clip(v_a + z_nudge * dv_dz, lo_c[1], hi_c[1] - eps)).astype(np.int32)
        iw = np.floor(np.clip(w_a + z_nudge * dw_dz, lo_c[2], hi_c[2] - eps)).astype(np.int32)

        su = 1 if float(du) > 1e-8 else (-1 if float(du) < -1e-8 else 0)
        sv = 1 if float(dv) > 1e-8 else (-1 if float(dv) < -1e-8 else 0)
        sw = 1 if float(dw) > 1e-8 else (-1 if float(dw) < -1e-8 else 0)

        def _init_dda_axis(p_a: np.ndarray, d_s: np.float32, ic: np.ndarray, step_i: int):
            if step_i == 0:
                return np.full_like(p_a, np.inf), np.float32(np.inf)
            nxt = (ic + (1 if step_i > 0 else 0)).astype(np.float32)
            z_nxt = (p_a - nxt) / d_s
            return np.maximum(z_start - z_nxt, np.float32(0.0)).astype(np.float32), np.float32(1.0 / abs(float(d_s)))

        t_max_u, d_tu = _init_dda_axis(u_a, du, iu, su)
        t_max_v, d_tv = _init_dda_axis(v_a, dv, iv, sv)
        t_max_w, d_tw = _init_dda_axis(w_a, dw, iw, sw)

        s_cur = np.zeros(idx_a.size, dtype=np.float32)
        s_max = np.maximum(z_start - z_end, np.float32(0.0)).astype(np.float32)
        max_dda = int((hi_c - lo_c).sum()) + 4
        alive = np.ones(idx_a.size, dtype=bool)

        for _ in range(max_dda):
            if not alive.any():
                break
            s_next = np.minimum(np.minimum(t_max_u, t_max_v), np.minimum(t_max_w, s_max))
            in_grid = alive & (iu >= 0) & (iu < nx_c) & (iv >= 0) & (iv < ny_c) & (iw >= 0) & (iw < nz_c)
            if in_grid.any():
                ig = np.nonzero(in_grid)[0]
                is_act = ca_flat[iu[ig] * cs0 + iv[ig] * cs1 + iw[ig]]
                if is_act.any():
                    ac_loc = ig[is_act]
                    g_ids = idx_a[ac_loc]
                    z_in_c = z_start[ac_loc] - s_cur[ac_loc]
                    z_out_c = z_start[ac_loc] - s_next[ac_loc]
                    unhit_m = ~hit_r[g_ids]
                    if unhit_m.any():
                        ac_u = ac_loc[unhit_m]
                        g_u = g_ids[unhit_m]
                        h_c, zh_c, fm_c = _exact_cell_first_hit(
                            vflat,
                            vshape,
                            u_a[ac_u],
                            v_a[ac_u],
                            w_a[ac_u],
                            du_dz,
                            dv_dz,
                            dw_dz,
                            z_in_c[unhit_m],
                            z_out_c[unhit_m],
                            iso32,
                            oob_val,
                        )
                        mv_r[g_u] = np.maximum(mv_r[g_u], fm_c)
                        if h_c.any():
                            hg = g_u[h_c]
                            hit_r[hg] = True
                            zf_r[hg] = zh_c[h_c]
                            zb_r[hg] = z_out_c[unhit_m][h_c]
                    hit_m = ~unhit_m
                    if hit_m.any():
                        # Already-hit rays only need cheap midpoint sample for max_val and z_back
                        ac_h = ac_loc[hit_m]
                        g_h = g_ids[hit_m]
                        zm = np.float32(0.5) * (z_in_c[hit_m] + z_out_c[hit_m])
                        vm = _trilinear_sample_flat(
                            vflat,
                            vshape,
                            u_a[ac_h] + zm * du_dz,
                            v_a[ac_h] + zm * dv_dz,
                            w_a[ac_h] + zm * dw_dz,
                            oob_val,
                        )
                        mv_r[g_h] = np.maximum(mv_r[g_h], vm)
                        ab_h = vm >= iso32
                        if ab_h.any():
                            zb_r[g_h[ab_h]] = z_out_c[hit_m][ab_h]

            adv_u = alive & (t_max_u <= t_max_v) & (t_max_u <= t_max_w)
            adv_v = alive & (~adv_u) & (t_max_v <= t_max_w)
            adv_w = alive & (~adv_u) & (~adv_v)
            s_cur = s_next
            iu = np.where(adv_u, iu + su, iu)
            t_max_u = np.where(adv_u, t_max_u + d_tu, t_max_u)
            iv = np.where(adv_v, iv + sv, iv)
            t_max_v = np.where(adv_v, t_max_v + d_tv, t_max_v)
            iw = np.where(adv_w, iw + sw, iw)
            t_max_w = np.where(adv_w, t_max_w + d_tw, t_max_w)
            alive &= (s_cur < s_max - eps) & (iu >= 0) & (iu < nx_c) & (iv >= 0) & (iv < ny_c) & (iw >= 0) & (iw < nz_c)

    hit = np.zeros((res, res), dtype=bool)
    z_front = np.full((res, res), np.nan, dtype=np.float32)
    z_back = np.full((res, res), np.nan, dtype=np.float32)
    max_val = np.full((res, res), oob_val, dtype=np.float32)
    hit[ry, rx] = hit_r
    z_front[ry, rx] = zf_r
    z_back[ry, rx] = zb_r
    max_val[ry, rx] = mv_r

    normals = np.zeros((res, res, 3), dtype=np.float32)
    normals[:, :, 2] = 1.0
    esp_front = np.zeros((res, res), dtype=np.float32) if esp_cube is not None else None

    if hit_r.any() and (compute_normals or esp_cube is not None):
        h_mask = hit_r
        zf_h = zf_r[h_mask]
        if compute_normals:
            uf = u0[h_mask] + zf_h * du_dz
            vf = v0[h_mask] + zf_h * dv_dz
            wf = w0[h_mask] + zf_h * dw_dz
            # Local central-difference gradient ONLY at hit pixels (avoids 6 MB full-cube np.gradient!)
            gflat, gshape = _as_f32_flat(grad_vol) if grad_vol is not None else (vflat, vshape)
            h_step = np.float32(0.5)
            gg = np.column_stack(
                [
                    _trilinear_sample_flat(gflat, gshape, uf + h_step, vf, wf, oob_val)
                    - _trilinear_sample_flat(gflat, gshape, uf - h_step, vf, wf, oob_val),
                    _trilinear_sample_flat(gflat, gshape, uf, vf + h_step, wf, oob_val)
                    - _trilinear_sample_flat(gflat, gshape, uf, vf - h_step, wf, oob_val),
                    _trilinear_sample_flat(gflat, gshape, uf, vf, wf + h_step, oob_val)
                    - _trilinear_sample_flat(gflat, gshape, uf, vf, wf - h_step, oob_val),
                ]
            )
            n_mat = (inv_steps.T @ r_mat.T).astype(np.float32)
            n_cam = gg @ n_mat
            if negate_normal:
                n_cam = -n_cam
            n_cam /= np.maximum(np.linalg.norm(n_cam, axis=1, keepdims=True), np.float32(1e-12))
            n_cam[:, 2] = np.maximum(n_cam[:, 2], np.float32(0.02))
            n_cam /= np.maximum(np.linalg.norm(n_cam, axis=1, keepdims=True), np.float32(1e-12))
            normals[ry[h_mask], rx[h_mask]] = n_cam

        if esp_cube is not None and esp_front is not None:
            inv_e = np.linalg.inv(esp_cube.steps)
            mat_e = ((r_mat @ inv_e) / BOHR_TO_ANG).astype(np.float32)
            off_e = (((ac - tc @ r_mat) / BOHR_TO_ANG - esp_cube.origin) @ inv_e).astype(np.float32)
            px_h, py_h = px_r[h_mask], py_r[h_mask]
            ue = px_h * mat_e[0, 0] + py_h * mat_e[1, 0] + zf_h * mat_e[2, 0] + off_e[0]
            ve = px_h * mat_e[0, 1] + py_h * mat_e[1, 1] + zf_h * mat_e[2, 1] + off_e[1]
            we = px_h * mat_e[0, 2] + py_h * mat_e[1, 2] + zf_h * mat_e[2, 2] + off_e[2]
            esp_front[ry[h_mask], rx[h_mask]] = _trilinear_sample(esp_cube.grid_data, ue, ve, we)

    thickness = np.where(hit, np.maximum(z_front - z_back, np.float32(0.0)), np.float32(0.0))
    return CubeRaycast2D(
        resolution=res,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        hit=hit,
        max_val=max_val,
        z_front=z_front,
        thickness=thickness,
        normals=normals,
        esp_front=esp_front,
        gx=gx,
        gy=gy,
    )


def extrapolate_outside_mask(
    field: np.ndarray,
    mask: np.ndarray,
    sigma: float = 1.4,
    *,
    outside_value: float = 0.0,
) -> np.ndarray:
    """Smoothly extrapolate *field* outside *mask* via normalized blur so edges stay clean.

    Pixels beyond the Gaussian kernel reach (``wb <= 1e-6``) are filled with
    *outside_value* so callers contouring signed or inverted fields do not emit
    spurious loops around empty crop corners.
    """
    dtype = field.dtype if np.issubdtype(field.dtype, np.floating) else np.dtype(np.float32)
    f = field if field.dtype == dtype else field.astype(dtype)
    w = mask.astype(dtype)
    wb = gaussian_blur_2d(w, sigma)
    fb = gaussian_blur_2d(np.where(mask, f, dtype.type(0.0)), sigma)
    filled = np.full_like(fb, dtype.type(outside_value))
    np.divide(fb, wb, out=filled, where=wb > dtype.type(1e-6))
    return np.where(mask, f, filled)


def mask_far_outside(
    field: np.ndarray, mask: np.ndarray, *, fill: float = -1.0, radius_sigma: float = 1.6
) -> np.ndarray:
    """Clamp pixels far outside *mask* to *fill* so clipped bands never emit spurious corner loops."""
    near = mask | (gaussian_blur_2d(mask.astype(np.float32), radius_sigma) > np.float32(1e-3))
    return np.where(near, field, field.dtype.type(fill))


def extract_neutral_shade_bands(
    shade_field: np.ndarray,
    mask: np.ndarray,
    crop: CropWindow,
    *,
    surface_style: str,
    surface_gradient_strength: float,
    min_perimeter: float = 8.0,
    spacing: float = 4.0,
) -> tuple[list[tuple[list[np.ndarray], float]], list[tuple[list[np.ndarray], float]]]:
    """Extract hue-preserving neutral shadow and specular highlight bands over a coloured surface."""
    if surface_style not in SHADED_STYLES or surface_gradient_strength <= 0 or not mask.any():
        return [], []
    scale_s = surface_gradient_strength / 1.25
    dark_total = min(0.72, 0.40 * scale_s)
    hi_total = min(0.40, 0.22 * scale_s)
    # Clamp far-outside crop corners below threshold so inverted shadow contours never loop around corners.
    inv_s = mask_far_outside(1.0 - shade_field, mask, fill=-1.0)
    hi_s = mask_far_outside(shade_field, mask, fill=-1.0)
    n_dark = 9 if surface_style == "smooth" else 6
    shadow_bands: list[tuple[list[np.ndarray], float]] = []
    for dt in np.linspace(0.24, 0.84, n_dark):
        lps = pad_and_contour(inv_s, float(dt), crop, min_perimeter=min_perimeter, spacing=spacing)
        if lps:
            shadow_bands.append((lps, dark_total / n_dark))
    n_hi = 5 if surface_style == "smooth" else 3
    highlight_bands: list[tuple[list[np.ndarray], float]] = []
    for ht in np.linspace(0.60, 0.92, n_hi):
        lps = pad_and_contour(hi_s, float(ht), crop, min_perimeter=min_perimeter, spacing=spacing)
        if lps:
            highlight_bands.append((lps, hi_total / n_hi))
    return shadow_bands, highlight_bands


def neutral_shade_svg(
    shadow_bands: list[tuple[list[np.ndarray], float]],
    highlight_bands: list[tuple[list[np.ndarray], float]],
    grid: ContourGrid,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
) -> list[str]:
    """Emit pure-neutral black shadow and warm-white specular ``<path>`` bands."""
    paths: list[str] = []
    for loops, op in shadow_bands:
        d = combined_path_d(loops, grid, scale, cx, cy, canvas_w, canvas_h)
        if d:
            paths.append(f'      <path d="{d}" fill="#000000" fill-opacity="{op:.3f}"/>')
    for loops, op in highlight_bands:
        d = combined_path_d(loops, grid, scale, cx, cy, canvas_w, canvas_h)
        if d:
            paths.append(f'      <path d="{d}" fill="#fffdf5" fill-opacity="{op:.3f}"/>')
    return paths


def outline_path_svg(
    d_path: str,
    outline_width: float,
    outline_color: str,
    *,
    indent: str = "    ",
    opacity: float | None = None,
) -> str:
    """Emit a consistent outer-silhouette outline ``<path>``."""
    op_attr = f' opacity="{opacity:.3f}"' if opacity is not None else ""
    return (
        f'{indent}<path d="{d_path}" fill="none" stroke="{outline_color}" '
        f'stroke-width="{outline_width:.2f}" stroke-linejoin="round"{op_attr}/>'
    )


def render_clipped_bands_svg(
    d_outer: str,
    clip_id: str,
    opacity: float,
    inner_paths: list[str],
    *,
    outline_width: float = 0.0,
    outline_color: str = "#000000",
) -> list[str]:
    """Emit a clipped ``<g>`` of filled contour/shade ``<path>`` layers with optional outline."""
    lines = [
        "  <defs>",
        f'    <clipPath id="{clip_id}"><path d="{d_outer}" clip-rule="evenodd"/></clipPath>',
        "  </defs>",
        f'  <g opacity="{opacity:.3f}">',
        f'    <g clip-path="url(#{clip_id})" fill-rule="evenodd" stroke="none">',
        *inner_paths,
        "    </g>",
    ]
    if outline_width > 0:
        lines.append(outline_path_svg(d_outer, outline_width, outline_color))
    lines.append("  </g>")
    return lines


def raycast_to_shaded_lobe(
    rc: CubeRaycast2D,
    isovalue: float,
    *,
    phase: str = "pos",
    surface_style: str = "banded",
    surface_bands: int | None = None,
    pad: int = 6,
    outer_blur: float = 1.0,
    min_perimeter: float = 8.0,
    outer_spacing: float = 1.8,
    outer_tol: float | None = 0.20,
    band_min_perimeter: float = 6.0,
    extrap_sigma: float = 1.5,
    blur_sigma: float = 0.9,
    fixed_range: tuple[float, float] | None = None,
    z_depth: float | None = None,
    centroid_3d: tuple[float, float, float] | None = None,
    voxel_pos: np.ndarray | None = None,
    shaded: bool = True,
) -> LobeContour2D | None:
    """Extract an outer silhouette and optional matte-satin shading bands from a :class:`CubeRaycast2D`."""
    if not rc.hit.any():
        return None
    rc_crop = crop_nonzero_grid(rc.hit, pad=pad, up=1) or CropWindow(
        0, rc.resolution, 0, rc.resolution, rc.resolution, 1
    )
    hit_c = rc_crop.slice_of(rc.hit)
    mv_c = rc_crop.slice_of(rc.max_val)
    nrm_c = rc_crop.slice_of(rc.normals)
    outer_loops = pad_and_contour(
        gaussian_blur_2d(mv_c, outer_blur),
        isovalue,
        rc_crop,
        min_perimeter=min_perimeter,
        spacing=outer_spacing,
        adaptive_tol=outer_tol,
    )
    if not outer_loops:
        return None
    z_val = float(np.nanmean(rc.z_front[rc.hit])) if z_depth is None else z_depth
    lobe = LobeContour2D(
        loops=outer_loops,
        phase=phase,
        z_depth=z_val,
        centroid_3d=centroid_3d if centroid_3d is not None else (0.0, 0.0, 0.0),
        voxel_pos=voxel_pos,
    )
    if shaded and surface_style in SHADED_STYLES:
        lf = half_lambert_field(nrm_c, hit_c, extrap_sigma=extrap_sigma, blur_sigma=blur_sigma)
        n_bands = resolve_surface_bands(surface_style, surface_bands)
        sp = 3.4 if n_bands >= 12 else 3.0
        lobe.shade_bands = extract_shaded_bands(
            lf,
            hit_c,
            rc_crop,
            n_bands=n_bands,
            min_perimeter=band_min_perimeter,
            spacing=sp,
            fixed_range=fixed_range,
        )
    return lobe


def schematic_upper_density(dens_cube: CubeData, isovalue: float) -> float:
    """Compute rotation-invariant 91st-percentile upper density threshold once per cube."""
    d3_above = dens_cube.grid_data[dens_cube.grid_data >= isovalue]
    if isovalue > 0.0:
        return max(isovalue * 4.0, float(np.percentile(d3_above, 91))) if d3_above.size else isovalue * 10.0
    return float(np.percentile(d3_above, 91)) if d3_above.size else isovalue + 1.0


def extract_schematic_rings(
    dens_cube: CubeData,
    dens_max_sm: np.ndarray,
    outer_loops: list[np.ndarray],
    isovalue: float,
    crop: CropWindow,
    n_rings: int,
    *,
    z_depth: float = 0.0,
    upper_dens: float | None = None,
) -> list[LobeContour2D]:
    """Extract rotation-invariant log-spaced schematic density rings on a raycast grid."""
    upper = schematic_upper_density(dens_cube, isovalue) if upper_dens is None else upper_dens
    n_r = max(2, n_rings)
    if isovalue > 0.0 and upper > isovalue:
        thresholds = np.geomspace(isovalue, upper, n_r)
    elif upper > isovalue:
        thresholds = np.linspace(isovalue, upper, n_r)
    else:
        return [LobeContour2D(loops=outer_loops, phase="pos", z_depth=z_depth)]
    layers = [LobeContour2D(loops=outer_loops, phase="pos", z_depth=z_depth)]
    for thr in thresholds[1:]:
        lps = pad_and_contour(dens_max_sm, float(thr), crop, min_perimeter=8.0, spacing=3.0)
        if lps:
            layers.append(LobeContour2D(loops=lps, phase="pos", z_depth=z_depth))
    return layers


def pad_and_contour(
    field: np.ndarray,
    threshold: float,
    crop: CropWindow,
    *,
    pre_upsampled: bool = False,
    min_perimeter: float = 8.0,
    spacing: float = 3.0,
    adaptive_tol: float | None = 0.35,
) -> list[np.ndarray]:
    """Extract guaranteed-closed iso-contours by padding *field* below *threshold*.

    Padding by 1 cell ensures no contour touches the array boundary, so
    ``fill-rule="evenodd"`` reproduces arbitrary nested peaks, basins, and
    holes without hairline seams between cumulative bands.  When *adaptive_tol*
    is set (default ``0.35`` grid cells), smooth resampled loops are further
    pruned by :func:`simplify_loop` to drop redundant knots on gentle arcs.
    """
    padded = np.pad(field, 1, mode="constant", constant_values=float(threshold) - 1.0)
    raw = chain_segments(marching_squares(padded, float(threshold)))
    if not raw:
        return []
    unpadded = [lp - 1.0 for lp in raw]
    mapped = crop.map_loops(unpadded, pre_upsampled=pre_upsampled)
    loops = [resample_loop(lp, target_spacing=spacing) for lp in mapped if loop_perimeter(lp) >= min_perimeter]
    if adaptive_tol is not None and adaptive_tol > 0:
        max_seg = max(spacing * 3.5, 12.0)
        return [simplify_loop(lp, tol=adaptive_tol, max_segment=max_seg) for lp in loops]
    return loops


def extract_shaded_bands(
    light_field: np.ndarray,
    mask: np.ndarray,
    crop: CropWindow,
    *,
    n_bands: int = 9,
    pre_upsampled: bool = False,
    min_perimeter: float = 6.0,
    spacing: float = 3.0,
    fixed_range: tuple[float, float] | None = None,
) -> list[tuple[list[np.ndarray], float]]:
    """Extract cumulative ``(loops, shade_t)`` bands for ``light_field >= threshold``."""
    if n_bands < 2 or not mask.any():
        return []
    if fixed_range is not None:
        lo, hi = fixed_range
    else:
        vals = light_field[mask]
        lo = float(np.percentile(vals, 5))
        hi = float(np.percentile(vals, 97))
    if hi - lo < 1e-4:
        return []
    lf_work = mask_far_outside(light_field, mask, fill=lo - 1.0)
    thresholds = lo + (np.arange(1, n_bands) / n_bands) * (hi - lo)
    bands: list[tuple[list[np.ndarray], float]] = []
    for idx, thr in enumerate(thresholds, start=1):
        loops = pad_and_contour(
            lf_work,
            float(thr),
            crop,
            pre_upsampled=pre_upsampled,
            min_perimeter=min_perimeter,
            spacing=spacing,
        )
        if loops:
            bands.append((loops, idx / (n_bands - 1)))
    return bands


def extract_depth_creases(
    z_field: np.ndarray,
    inner_mask: np.ndarray,
    crop: CropWindow,
    *,
    percentile: float = 95.0,
    factor: float = 0.68,
    min_grad: float = 0.08,
    pre_upsampled: bool = False,
    min_perimeter: float = 10.0,
    spacing: float = 3.0,
) -> list[np.ndarray]:
    """Extract internal depth-discontinuity crease contours where ``|∇z|`` spikes."""
    if not inner_mask.any():
        return []
    dz_y, dz_x = np.gradient(z_field)
    grad_z = np.where(inner_mask, np.hypot(dz_x, dz_y), 0.0)
    pos = grad_z[grad_z > 0]
    if pos.size == 0:
        return []
    g_ref = float(np.percentile(pos, percentile))
    if g_ref < min_grad:
        return []
    return pad_and_contour(
        grad_z,
        g_ref * factor,
        crop,
        pre_upsampled=pre_upsampled,
        min_perimeter=min_perimeter,
        spacing=spacing,
    )


def render_lobe_svg(
    lobe: LobeContour2D,
    grid: ContourGrid,
    fill_color: str,
    opacity: float,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
    surface_style: str = "banded",
    stroke_width: float = 1.5,
    mesh_inner_width: float = 0.8,
    outline_width: float = 0.0,
    outline_color: str = "#000000",
    *,
    config: RenderConfig | None = None,
    clip_id: str | None = None,
) -> list[str]:
    """Render one lobe in banded/smooth/flat/schematic/mesh/contour/dot style.

    ``outline_width`` and ``outline_color`` apply in filled modes; mesh /
    contour / dot styles already stroke the boundary.
    """
    d_all = combined_path_d(lobe.loops, grid, scale, cx, cy, canvas_w, canvas_h)
    if not d_all:
        return []

    if surface_style in SHADED_STYLES and lobe.shade_bands and (config is None or config.surface_gradient_strength > 0):
        from xyzrender.colors import surface_shading_ramp

        n_ramp = max(
            resolve_surface_bands(surface_style, config.surface_bands if config is not None else None),
            len(lobe.shade_bands) + 1,
            2,
        )
        ramp = surface_shading_ramp(fill_color, n_ramp, config, shadow_sat_floor=0.48)
        cid = clip_id or f"sclip_{next(_CLIP_SEQ)}"
        inner_paths = [f'      <path d="{d_all}" fill="{ramp[0]}"/>']
        for loops, shade_t in lobe.shade_bands:
            d_band = combined_path_d(loops, grid, scale, cx, cy, canvas_w, canvas_h)
            if d_band:
                bi = min(n_ramp - 1, max(1, round(shade_t * (n_ramp - 1))))
                inner_paths.append(f'      <path d="{d_band}" fill="{ramp[bi]}"/>')
        if lobe.crease_loops:
            d_cr = combined_path_d(lobe.crease_loops, grid, scale, cx, cy, canvas_w, canvas_h)
            if d_cr:
                crease_col = outline_color if outline_width > 0 else ramp[0]
                inner_paths.append(f'      <path d="{d_cr}" fill="{crease_col}" fill-opacity="0.18"/>')
        return render_clipped_bands_svg(
            d_all,
            cid,
            opacity,
            inner_paths,
            outline_width=outline_width,
            outline_color=outline_color,
        )

    if surface_style in (*SCHEMATIC_STYLES, "flat", *SHADED_STYLES):
        if outline_width > 0:
            stroke_attr = f' stroke="{outline_color}" stroke-width="{outline_width:.2f}"'
        else:
            stroke_attr = ' stroke="none"'
        return [
            f'  <g opacity="{opacity:.2f}">',
            f'    <path d="{d_all}" fill="{fill_color}" fill-rule="evenodd"{stroke_attr}/>',
            "  </g>",
        ]

    # Derive stroke color (darkened fill)
    from xyzrender.colors import Color

    stroke_hex = Color.from_str(fill_color).darken(strength=0.4).hex

    # --- dot: outer boundary + iso-contour rings, all as round dots ---
    if surface_style == "dot":
        dot_sw = stroke_width * 1.2
        dot_inner_sw = mesh_inner_width * 1.4
        dot_gap = max(2.5, dot_sw * 1.8)
        dot_inner_gap = max(2.0, dot_inner_sw * 1.8)
        lines: list[str] = [f'  <g opacity="{opacity:.2f}">']
        lines.append(
            f'    <path d="{d_all}" fill="none" fill-rule="evenodd"'
            f' stroke="{stroke_hex}" stroke-width="{dot_sw:.1f}"'
            f' stroke-dasharray="0 {dot_gap:.1f}" stroke-linecap="round"/>'
        )
        for iso_loop in lobe.mesh_iso_loops:
            d = loop_to_path_d(iso_loop, grid, scale, cx, cy, canvas_w, canvas_h)
            if d:
                lines.append(
                    f'    <path d="{d}" fill="none"'
                    f' stroke="{stroke_hex}" stroke-width="{dot_inner_sw:.1f}"'
                    f' stroke-dasharray="0 {dot_inner_gap:.1f}" stroke-linecap="round"/>'
                )
        lines.append("  </g>")
        return lines

    # --- contour / mesh: solid strokes ---
    lines = [f'  <g opacity="{opacity:.2f}">']
    lines.append(
        f'    <path d="{d_all}" fill="none" fill-rule="evenodd"'
        f' stroke="{stroke_hex}" stroke-width="{stroke_width:.1f}"/>'
    )
    if surface_style == "contour":
        for iso_loop in lobe.mesh_iso_loops:
            d = loop_to_path_d(iso_loop, grid, scale, cx, cy, canvas_w, canvas_h)
            if d:
                lines.append(
                    f'    <path d="{d}" fill="none" stroke="{stroke_hex}" stroke-width="{mesh_inner_width:.1f}"/>'
                )
    elif surface_style == "mesh":
        for grid_pts in lobe.mesh_grid_lines:
            d = open_path_to_d(grid_pts, grid, scale, cx, cy, canvas_w, canvas_h)
            if d:
                lines.append(
                    f'    <path d="{d}" fill="none" stroke="{stroke_hex}" stroke-width="{mesh_inner_width:.1f}"/>'
                )
    lines.append("  </g>")
    return lines


@dataclass(frozen=True)
class CropWindow:
    """Cropped slice of a 2D projection grid and its mapping back to full grid/world space."""

    r0: int
    r1: int
    c0: int
    c1: int
    proj_res: int
    up: int

    @property
    def res(self) -> int:
        """Full upsampled grid resolution matching ``upsample_2d`` spacing."""
        return upsampled_resolution(self.proj_res, self.up)

    def slice_of(self, grid: np.ndarray) -> np.ndarray:
        """Return the cropped sub-array of *grid*."""
        return grid[self.r0 : self.r1, self.c0 : self.c1]

    def map_loops(self, loops: list[np.ndarray], *, pre_upsampled: bool = False) -> list[np.ndarray]:
        """Map cropped-grid marching-squares loops into full upsampled grid coordinates."""
        offset = np.array([self.r0 * self.up, self.c0 * self.up])
        if pre_upsampled:
            return [loop + offset for loop in loops]
        return [loop * self.up + offset for loop in loops]

    def world_bounds(
        self,
        bounds: tuple[float, float, float, float],
        shape: tuple[int, int],
    ) -> tuple[float, float, float, float]:
        """Return world-space ``(x_min, x_max, y_min, y_max)`` for a cropped array of *shape* ``(h, w)``."""
        x_min, x_max, y_min, y_max = bounds
        h, w = shape
        denom = max(self.res - 1, 1)
        off_r, off_c = self.r0 * self.up, self.c0 * self.up
        return (
            x_min + off_c / denom * (x_max - x_min),
            x_min + (off_c + max(w - 1, 0)) / denom * (x_max - x_min),
            y_min + off_r / denom * (y_max - y_min),
            y_min + (off_r + max(h - 1, 0)) / denom * (y_max - y_min),
        )


def crop_nonzero_grid(grid: np.ndarray, *, pad: int, up: int) -> CropWindow | None:
    """Return a padded :class:`CropWindow` around non-zero pixels, or ``None`` if empty."""
    nz_rows, nz_cols = np.nonzero(grid)
    if len(nz_rows) == 0:
        return None
    n_rows, n_cols = grid.shape
    return CropWindow(
        r0=max(0, int(nz_rows.min()) - pad),
        r1=min(n_rows, int(nz_rows.max()) + pad + 1),
        c0=max(0, int(nz_cols.min()) - pad),
        c1=min(n_cols, int(nz_cols.max()) + pad + 1),
        proj_res=n_rows,
        up=up,
    )

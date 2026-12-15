"""Shared contour extraction infrastructure for surface modules."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from xyzrender.cube import BOHR_TO_ANG, CubeData, weak_cube_cache_get, weak_cube_cache_put

if TYPE_CHECKING:
    import weakref
    from collections.abc import Callable

    import networkx as nx

    from xyzrender.types import RenderConfig
    from xyzrender.utils import RigidTransform

# Shared key-light direction (top-left-front, matching atom sphere gradients)
LIGHT_DIR: np.ndarray = np.array([-0.50, 0.55, 0.67], dtype=float)
LIGHT_DIR = LIGHT_DIR / np.linalg.norm(LIGHT_DIR)

SHADED_STYLES: frozenset[str] = frozenset({"banded", "smooth"})
SCHEMATIC_STYLES: frozenset[str] = frozenset({"schematic"})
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
MIN_LOOP_PERIMETER = 15.0  # grid units — discard tiny contour fragments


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
    # Per-pixel scalar property bands (NCI mapped mode — pure-vector, zero raster PNG)
    prop_base_color: str = ""
    prop_bands: list[tuple[list[np.ndarray], str]] = field(default_factory=list)
    shadow_bands: list[tuple[list[np.ndarray], float]] = field(default_factory=list)
    highlight_bands: list[tuple[list[np.ndarray], float]] = field(default_factory=list)


@runtime_checkable
class ContourGrid(Protocol):
    """Protocol for 2D projection grid metadata used by SVG path converters.

    Both :class:`SurfaceContours` and :class:`~xyzrender.cube_surfaces.NCIContours`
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
    if "fixed_bounds" in cache:
        return rot, atom_centroid, target_centroid, cache["fixed_bounds"]
    if "_bounding_radius" not in cache:
        pos_list = cache.get("lobe_pos_list") or cache.get("nci_lobe_pos_list")
        if pos_list:
            pts = np.vstack(pos_list)
            r_max = float(np.linalg.norm(pts - atom_centroid, axis=1).max()) * 1.08 + 0.35
        else:
            corners = cube_corners_ang(cube)
            r_max = float(np.linalg.norm(corners - atom_centroid, axis=1).max())
            r_max = r_max + r_max * 0.01 + 1e-9
        cache["_bounding_radius"] = r_max
    r = cache["_bounding_radius"]
    fixed_bounds = (
        float(target_centroid[0] - r),
        float(target_centroid[0] + r),
        float(target_centroid[1] - r),
        float(target_centroid[1] + r),
    )
    return rot, atom_centroid, target_centroid, fixed_bounds


def tight_loop_bounds(
    loops: list[np.ndarray],
    resolution: int,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Compute tight Angstrom XY bounds from contour loops (avoids forcing elongated molecules square)."""
    if not loops or resolution <= 1:
        return None, None, None, None
    pts = np.vstack(loops)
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


def _unravel_flat_3d(
    flat_indices: np.ndarray, shape: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack C-order 3D flat voxel indices into ``(i, j, k)`` index arrays."""
    _, n2, n3 = shape
    s1 = n2 * n3
    ii = flat_indices // s1
    rem = flat_indices - ii * s1
    jj = rem // n3
    kk = rem - jj * n3
    return ii, jj, kk


def boundary_mask_3d(mask: np.ndarray, *, pad_value: bool = False) -> np.ndarray:
    """Return 6-connected boundary voxels of a 3D boolean mask.

    When ``pad_value=False``, outer box faces with ``mask == True`` are treated
    as boundary voxels (e.g. an isosurface touching a cube wall).  When
    ``pad_value=True``, outer faces are treated as interior so only voxels
    adjacent to ``~mask`` inside the box are returned.
    """
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        return m.copy()
    p = np.pad(m, 1, mode="constant", constant_values=pad_value)
    interior = (
        p[:-2, 1:-1, 1:-1]
        & p[2:, 1:-1, 1:-1]
        & p[1:-1, :-2, 1:-1]
        & p[1:-1, 2:, 1:-1]
        & p[1:-1, 1:-1, :-2]
        & p[1:-1, 1:-1, 2:]
    )
    return m & ~interior


def connected_components_3d_flat(mask: np.ndarray, *, min_cells: int = 1, connectivity: int = 6) -> list[np.ndarray]:
    """Return 6- or 26-connected 3D foreground components of *mask* as flat C-order index arrays."""
    m = np.asarray(mask) != 0
    if not m.any():
        return []
    n1, n2, n3 = m.shape
    s1, s2 = n2 * n3, n3
    ps2 = n3 + 2
    ps1 = (n2 + 2) * ps2
    if connectivity == 26:
        offsets = tuple(
            di * ps1 + dj * ps2 + dk
            for di in (-1, 0, 1)
            for dj in (-1, 0, 1)
            for dk in (-1, 0, 1)
            if (di, dj, dk) != (0, 0, 0)
        )
    else:
        offsets = (-ps1, ps1, -ps2, ps2, -1, 1)
    padded = np.zeros((n1 + 2, n2 + 2, n3 + 2), dtype=np.uint8)
    padded[1:-1, 1:-1, 1:-1] = m
    seeds = np.flatnonzero(padded).tolist()
    buf = bytearray(padded.tobytes())
    comps: list[np.ndarray] = []
    for seed in seeds:
        if not buf[seed]:
            continue
        buf[seed] = 0
        stack = [seed]
        comp_p: list[int] = []
        while stack:
            cur = stack.pop()
            comp_p.append(cur)
            for off in offsets:
                nb = cur + off
                if buf[nb]:
                    buf[nb] = 0
                    stack.append(nb)
        if len(comp_p) >= min_cells:
            cp = np.array(comp_p, dtype=np.intp)
            pi, pj, pk = _unravel_flat_3d(cp, (n1 + 2, n2 + 2, n3 + 2))
            comps.append((pi - 1) * s1 + (pj - 1) * s2 + (pk - 1))
    return comps


def voxel_positions_ang(cube: CubeData, flat_indices: np.ndarray) -> np.ndarray:
    """Compute 3D Angstrom coordinates only for *flat_indices* (avoids full-grid allocation)."""
    if flat_indices.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    ijk = np.column_stack(_unravel_flat_3d(flat_indices, cube.grid_shape)).astype(np.float64, copy=False)
    return ((cube.origin + ijk @ cube.steps) * BOHR_TO_ANG).astype(np.float32)


# ---------------------------------------------------------------------------
# Marching squares
# ---------------------------------------------------------------------------

# Direct lookup arrays for the 12 non-saddle marching-squares cases (cases 5 & 10 handled separately)
# Corners: 0=top-left(i,j), 1=top-right(i,j+1), 2=bottom-right(i+1,j+1), 3=bottom-left(i+1,j)
# Edges: 0=top(c0->c1), 1=right(c1->c2), 2=bottom(c3->c2), 3=left(c0->c3)
_MS_EA = np.array([-1, 3, 0, 3, 1, -1, 0, 3, 2, 2, -1, 2, 1, 1, 0, -1], dtype=np.intp)
_MS_EB = np.array([-1, 0, 1, 1, 2, -1, 2, 2, 3, 0, -1, 1, 3, 0, 3, -1], dtype=np.intp)
_EDGE_C0 = np.array([0, 1, 3, 0], dtype=np.intp)
_EDGE_C1 = np.array([1, 2, 2, 3], dtype=np.intp)
_EDGE_DR = np.array([0.0, 0.0, 1.0, 0.0])
_EDGE_DC = np.array([0.0, 1.0, 0.0, 0.0])
_EDGE_TR = np.array([0.0, 1.0, 0.0, 1.0])
_EDGE_TC = np.array([1.0, 0.0, 1.0, 0.0])


def _extract_ms_segments(
    ar: np.ndarray,
    ac: np.ndarray,
    a0: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    a3: np.ndarray,
    acase: np.ndarray,
    athr: float | np.ndarray,
    ny: int,
    nx: int,
    *,
    need_end_coords: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Compute directed segment start coords and grid-edge IDs strictly for crossed edges."""
    saddle = (acase == 5) | (acase == 10)
    if not saddle.any():
        seg_idx = np.arange(len(acase), dtype=np.intp)
        ea = _MS_EA[acase]
        eb = _MS_EB[acase]
    else:
        idx_parts: list[np.ndarray] = []
        ea_parts: list[np.ndarray] = []
        eb_parts: list[np.ndarray] = []
        simple = ~saddle
        if simple.any():
            s_idx = np.nonzero(simple)[0]
            idx_parts.append(s_idx)
            ea_parts.append(_MS_EA[acase[s_idx]])
            eb_parts.append(_MS_EB[acase[s_idx]])
        center = (a0.astype(np.float64) + a1 + a2 + a3) * 0.25
        for cv, std_pairs, alt_pairs in (
            (5, ((3, 0), (1, 2)), ((3, 2), (1, 0))),
            (10, ((0, 1), (2, 3)), ((0, 3), (2, 1))),
        ):
            cm = acase == cv
            if not cm.any():
                continue
            alt = cm & (center >= athr)
            std = cm & ~alt
            for m_sub, pairs in ((std, std_pairs), (alt, alt_pairs)):
                if m_sub.any():
                    mi = np.nonzero(m_sub)[0]
                    for e1, e2 in pairs:
                        idx_parts.append(mi)
                        ea_parts.append(np.full(mi.size, e1, dtype=np.intp))
                        eb_parts.append(np.full(mi.size, e2, dtype=np.intp))
        seg_idx = np.concatenate(idx_parts)
        ea = np.concatenate(ea_parts)
        eb = np.concatenate(eb_parts)

    corners = np.vstack((a0, a1, a2, a3)).astype(np.float64, copy=False)
    sr = ar[seg_idx]
    sc = ac[seg_idx]
    sr_f = sr.astype(np.float64)
    sc_f = sc.astype(np.float64)
    sthr: float | np.ndarray = np.take(athr, seg_idx) if isinstance(athr, np.ndarray) else athr
    base_id = sr * nx + sc
    id_off = np.array([0, ny * nx + 1, nx, ny * nx], dtype=np.intp)

    # Canonical edge orientation (left->right, top->bottom) for start edge ea
    va_a = corners[_EDGE_C0[ea], seg_idx]
    vb_a = corners[_EDGE_C1[ea], seg_idx]
    dv_a = vb_a - va_a
    ta = np.divide(sthr - va_a, dv_a, out=np.full(va_a.shape, 0.5), where=np.abs(dv_a) > 1e-12)
    ra = sr_f + _EDGE_DR[ea] + _EDGE_TR[ea] * ta
    ca = sc_f + _EDGE_DC[ea] + _EDGE_TC[ea] * ta
    eid_a = base_id + id_off[ea]
    eid_b = base_id + id_off[eb]

    if not need_end_coords:
        return seg_idx, eid_a, eid_b, ra, ca, None, None

    va_b = corners[_EDGE_C0[eb], seg_idx]
    vb_b = corners[_EDGE_C1[eb], seg_idx]
    dv_b = vb_b - va_b
    tb = np.divide(sthr - va_b, dv_b, out=np.full(vb_b.shape, 0.5), where=np.abs(dv_b) > 1e-12)
    rb = sr_f + _EDGE_DR[eb] + _EDGE_TR[eb] * tb
    cb = sc_f + _EDGE_DC[eb] + _EDGE_TC[eb] * tb
    return seg_idx, eid_a, eid_b, ra, ca, rb, cb


def _chain_directed_edges(
    ea: np.ndarray,
    eb: np.ndarray,
    ra: np.ndarray,
    ca: np.ndarray,
) -> list[np.ndarray]:
    """Chain closed directed marching-squares contours (every edge has out-degree 1)."""
    ea_l = ea.tolist()
    nxt = dict(zip(ea_l, eb.tolist(), strict=False))
    pts = dict(zip(ea_l, zip(ra.tolist(), ca.tolist(), strict=False), strict=False))
    pop = nxt.pop
    loops: list[np.ndarray] = []
    while nxt:
        cur, n = nxt.popitem()
        ring = [pts[cur]]
        while (nxt_n := pop(n, None)) is not None:
            ring.append(pts[n])
            n = nxt_n
        if len(ring) >= 3:
            loops.append(np.array(ring, dtype=np.float64))
    return loops


def _marching_squares_levels_chained(
    padded: np.ndarray,
    thresholds: np.ndarray,
) -> list[list[np.ndarray]]:
    """Extract and chain closed iso-contours for one or more sorted thresholds in a single pass."""
    n_lev = len(thresholds)
    out: list[list[np.ndarray]] = [[] for _ in range(n_lev)]
    ny, nx = padded.shape
    if ny < 2 or nx < 2 or n_lev == 0:
        return out

    v0 = padded[:-1, :-1]
    v1 = padded[:-1, 1:]
    v2 = padded[1:, 1:]
    v3 = padded[1:, :-1]

    if n_lev == 1:
        thr0 = float(thresholds[0])
        case = (
            (v0 >= thr0).view(np.uint8)
            | ((v1 >= thr0).view(np.uint8) << 1)
            | ((v2 >= thr0).view(np.uint8) << 2)
            | ((v3 >= thr0).view(np.uint8) << 3)
        )
        ar, ac = np.nonzero((case != 0) & (case != 15))
        if ar.size == 0:
            return out
        _, eid_a, eid_b, ra, ca, _, _ = _extract_ms_segments(
            ar,
            ac,
            v0[ar, ac],
            v1[ar, ac],
            v2[ar, ac],
            v3[ar, ac],
            case[ar, ac],
            thr0,
            ny,
            nx,
            need_end_coords=False,
        )
        out[0] = _chain_directed_edges(eid_a, eid_b, ra, ca)
        return out

    cmin = np.minimum(np.minimum(v0, v1), np.minimum(v2, v3))
    cmax = np.maximum(np.maximum(v0, v1), np.maximum(v2, v3))
    lo_k = np.searchsorted(thresholds, cmin, side="right")
    hi_k = np.searchsorted(thresholds, cmax, side="right")
    cnt = hi_k - lo_k
    cr, cc = np.nonzero(cnt > 0)
    if cr.size == 0:
        return out

    counts = cnt[cr, cc]
    tot = int(counts.sum())
    ar = np.repeat(cr, counts)
    ac = np.repeat(cc, counts)
    ends = np.cumsum(counts)
    ak = np.repeat(lo_k[cr, cc], counts) + (np.arange(tot) - np.repeat(ends - counts, counts))
    athr = thresholds[ak]
    a0, a1, a2, a3 = v0[ar, ac], v1[ar, ac], v2[ar, ac], v3[ar, ac]
    acase = (
        (a0 >= athr).view(np.uint8)
        | ((a1 >= athr).view(np.uint8) << 1)
        | ((a2 >= athr).view(np.uint8) << 2)
        | ((a3 >= athr).view(np.uint8) << 3)
    )
    seg_idx, eid_a, eid_b, ra, ca, _, _ = _extract_ms_segments(
        ar, ac, a0, a1, a2, a3, acase, athr, ny, nx, need_end_coords=False
    )
    sk = ak[seg_idx]
    order = np.argsort(sk, kind="mergesort")
    eid_a, eid_b = eid_a[order], eid_b[order]
    ra, ca = ra[order], ca[order]
    k_counts = np.bincount(sk, minlength=n_lev)
    pos = 0
    for k, kc in enumerate(k_counts.tolist()):
        if kc > 0:
            end = pos + kc
            out[k] = _chain_directed_edges(eid_a[pos:end], eid_b[pos:end], ra[pos:end], ca[pos:end])
            pos = end
    return out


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

    v0 = grid[:-1, :-1]
    v1 = grid[:-1, 1:]
    v2 = grid[1:, 1:]
    v3 = grid[1:, :-1]
    case = (
        (v0 >= threshold).view(np.uint8)
        | ((v1 >= threshold).view(np.uint8) << 1)
        | ((v2 >= threshold).view(np.uint8) << 2)
        | ((v3 >= threshold).view(np.uint8) << 3)
    )
    ar, ac = np.nonzero((case != 0) & (case != 15))
    if ar.size == 0:
        return _empty
    _, _, _, ra, ca, rb, cb = _extract_ms_segments(
        ar, ac, v0[ar, ac], v1[ar, ac], v2[ar, ac], v3[ar, ac], case[ar, ac], float(threshold), ny, nx
    )
    assert rb is not None
    assert cb is not None
    return np.column_stack((ra, ca, rb, cb))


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
                if used_um[uj] or (unmatched[ui] >> 1) == (unmatched[uj] >> 1):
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
                p1x = xs[e]
                p1y = ys[e]
                for j in range(s + 1, e):
                    dx = xs[j] - p0x
                    dy = ys[j] - p0y
                    dot = dx * segx + dy * segy
                    if dot <= 0.0:
                        d = dx * dx + dy * dy
                    elif dot >= seg_len_sq:
                        ex = xs[j] - p1x
                        ey = ys[j] - p1y
                        d = ex * ex + ey * ey
                    else:
                        cross = dx * segy - dy * segx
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


def _resample_loop_core(
    loop: np.ndarray,
    target_spacing: float,
    min_perimeter: float = 0.0,
) -> np.ndarray | None:
    """Resample a closed loop at uniform arc-length intervals, returning ``None`` if below *min_perimeter*."""
    n = len(loop)
    if n < 3:
        return None if min_perimeter > 0 else loop

    diffs = np.empty_like(loop)
    diffs[:-1] = loop[1:] - loop[:-1]
    diffs[-1] = loop[0] - loop[-1]
    dists = np.hypot(diffs[:, 0], diffs[:, 1])
    total_len = float(dists.sum())
    if total_len < min_perimeter or total_len < 1e-6:
        return None if min_perimeter > 0 else loop

    n_pts = max(int(total_len / target_spacing + 0.5), 8)
    cum = np.empty(n + 1)
    cum[0] = 0.0
    np.cumsum(dists, out=cum[1:])

    targets = np.linspace(0.0, total_len, n_pts, endpoint=False)
    seg_idx = np.clip(np.searchsorted(cum[1:], targets, side="right"), 0, n - 1)
    seg_len = dists[seg_idx]
    t = np.divide(targets - cum[seg_idx], seg_len, out=np.zeros(n_pts), where=seg_len > 1e-12)
    return loop[seg_idx] + t[:, np.newaxis] * diffs[seg_idx]


def resample_loop(
    loop: np.ndarray,
    target_spacing: float = 1.5,
) -> np.ndarray:
    """Resample a closed contour loop at uniform arc-length intervals."""
    res = _resample_loop_core(loop, target_spacing)
    return loop if res is None else res


# ---------------------------------------------------------------------------
# Gaussian smoothing + bilinear upsampling
# ---------------------------------------------------------------------------


def loop_perimeter(loop: np.ndarray) -> float:
    """Sum of segment lengths around a contour loop."""
    diffs = np.diff(np.vstack([loop, loop[:1]]), axis=0)
    return float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())


@lru_cache(maxsize=64)
def _gaussian_kernel_1d(sigma: float, dtype_str: str) -> np.ndarray:
    """Return cached normalised 1D Gaussian convolution kernel."""
    size = int(4 * sigma + 0.5) * 2 + 1
    x = np.arange(size, dtype=np.float64) - size // 2
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    return (kernel / kernel.sum()).astype(np.dtype(dtype_str))


def gaussian_blur_2d(grid: np.ndarray, sigma: float) -> np.ndarray:
    """Apply separable Gaussian blur, preserving float32 dtype for ~2x faster 2D ops."""
    if sigma <= 0 or grid.size == 0:
        return grid.copy()
    dtype = grid.dtype if np.issubdtype(grid.dtype, np.floating) else np.dtype(np.float32)
    g = grid if grid.dtype == dtype else grid.astype(dtype)
    kernel = _gaussian_kernel_1d(float(sigma), dtype.str)
    size = kernel.size
    pad = size // 2
    if pad == 0:
        return g.copy()

    # Direct slice edge-padding avoids numpy.pad dispatch overhead on small per-lobe crops.
    h, w = g.shape
    ph = np.empty((h, w + 2 * pad), dtype=dtype)
    ph[:, pad : pad + w] = g
    ph[:, :pad] = g[:, :1]
    ph[:, pad + w :] = g[:, -1:]
    temp = sliding_window_view(ph, size, axis=1) @ kernel

    pv = np.empty((h + 2 * pad, w), dtype=dtype)
    pv[pad : pad + h, :] = temp
    pv[:pad, :] = temp[:1, :]
    pv[pad + h :, :] = temp[-1:, :]
    return sliding_window_view(pv, size, axis=0) @ kernel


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
    """Pack SVG path numbers compactly (1 decimal, strip ``.0``/``-0`` and space before ``-``)."""
    if not vals:
        return ""
    s = " ".join(f"{v:.1f}" for v in vals) + " "
    return s.replace("-0.0 ", "0 ").replace(".0 ", " ")[:-1].replace(" -", "-")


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

            displacement = f_smooth * warp * min(float(span), max(0.0, v_end - v_start))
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
            span_hi = peak - isovalue
            lo_t = isovalue + 0.05 * span_hi
            hi_t = peak - 0.10 * span_hi
            if span_hi > 0.0 and hi_t > lo_t:
                thresholds = np.linspace(lo_t, hi_t, n_iso_levels)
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
# Shared mesh/wire SVG rendering
# ---------------------------------------------------------------------------


def _as_f32_flat(vol: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Return contiguous float32 ravelled view and 3D shape of *vol*."""
    vol32 = vol if (vol.dtype == np.float32 and vol.flags.c_contiguous) else np.ascontiguousarray(vol, dtype=np.float32)
    return vol32.ravel(), (vol32.shape[0], vol32.shape[1], vol32.shape[2])


def sample_cube_trilinear(
    cube: CubeData,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
) -> np.ndarray:
    """Sample *cube* at fractional ``(u, v, w)`` voxel indices via clamped float32 trilinear interpolation.

    Clamping coordinates to ``[0, n - 1]`` matches :func:`_trilinear_grad_flat` and prevents
    tiny float32 rotation roundoff on boundary faces from turning valid surface hits into false zeros.
    """
    vflat, (n1, n2, n3) = _as_f32_flat(cube.grid_data)
    if n1 < 2 or n2 < 2 or n3 < 2:
        return np.full_like(u, np.float32(vflat[0]) if vflat.size else np.float32(0.0), dtype=np.float32)
    s0, s1 = n2 * n3, n3
    uc = np.clip(u, np.float32(0.0), np.float32(n1 - 1.0))
    vc = np.clip(v, np.float32(0.0), np.float32(n2 - 1.0))
    wc = np.clip(w, np.float32(0.0), np.float32(n3 - 1.0))
    i0 = np.minimum(np.floor(uc).astype(np.int32), n1 - 2)
    j0 = np.minimum(np.floor(vc).astype(np.int32), n2 - 2)
    k0 = np.minimum(np.floor(wc).astype(np.int32), n3 - 2)
    du = uc - i0.astype(np.float32)
    dv = vc - j0.astype(np.float32)
    dw = wc - k0.astype(np.float32)
    base = i0 * s0 + j0 * s1 + k0
    c00 = vflat[base] + (vflat[base + 1] - vflat[base]) * dw
    c01 = vflat[base + s1] + (vflat[base + s1 + 1] - vflat[base + s1]) * dw
    c10 = vflat[base + s0] + (vflat[base + s0 + 1] - vflat[base + s0]) * dw
    c11 = vflat[base + s0 + s1] + (vflat[base + s0 + s1 + 1] - vflat[base + s0 + s1]) * dw
    c0 = c00 + (c01 - c00) * dv
    c1 = c10 + (c11 - c10) * dv
    return c0 + (c1 - c0) * du


def normalize_scalar_field(field: np.ndarray, vmin: float, vmax: float) -> tuple[np.ndarray, bool]:
    """Scale-invariantly normalize *field* onto ``[0, 1]``; return ``(norm_f32, is_constant)``."""
    v0, v1 = float(vmin), float(vmax)
    span = v1 - v0
    scale = max(abs(v0), abs(v1))
    if span <= max(float(np.finfo(np.float32).tiny), 1e-6 * scale):
        return np.full_like(field, np.float32(0.5), dtype=np.float32), True
    norm = np.clip((field.astype(np.float64) - v0) / span, 0.0, 1.0).astype(np.float32)
    return norm, False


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
    normals: np.ndarray  # (res, res, 3) float — unit outward front-surface normals in camera space
    esp_front: np.ndarray | None  # (res, res) float — exact ESP sampled at (x, y, z_front)
    z_mid: float = 0.0  # median 3D z-coordinate (Å) of active isosurface shell centers


def _trilinear_grad_flat(
    vflat: np.ndarray,
    vshape: tuple[int, int, int],
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
) -> np.ndarray:
    """Exact analytical trilinear gradient ``(dF/du, dF/dv, dF/dw)`` from a single 8-corner fetch."""
    n1, n2, n3 = vshape
    s0, s1 = n2 * n3, n3
    uc = np.clip(u, np.float32(0.0), np.float32(n1 - 1.0))
    vc = np.clip(v, np.float32(0.0), np.float32(n2 - 1.0))
    wc = np.clip(w, np.float32(0.0), np.float32(n3 - 1.0))
    i0 = np.minimum(np.floor(uc).astype(np.int32), n1 - 2)
    j0 = np.minimum(np.floor(vc).astype(np.int32), n2 - 2)
    k0 = np.minimum(np.floor(wc).astype(np.int32), n3 - 2)
    lu = uc - i0
    lv = vc - j0
    lw = wc - k0
    omu, omv, omw = np.float32(1.0) - lu, np.float32(1.0) - lv, np.float32(1.0) - lw
    base = i0 * s0 + j0 * s1 + k0
    c000 = vflat[base]
    c001 = vflat[base + 1]
    c010 = vflat[base + s1]
    c011 = vflat[base + s1 + 1]
    c100 = vflat[base + s0]
    c101 = vflat[base + s0 + 1]
    c110 = vflat[base + s0 + s1]
    c111 = vflat[base + s0 + s1 + 1]
    df_du = (c100 - c000) * omv * omw + (c101 - c001) * omv * lw + (c110 - c010) * lv * omw + (c111 - c011) * lv * lw
    df_dv = (c010 - c000) * omu * omw + (c011 - c001) * omu * lw + (c110 - c100) * lu * omw + (c111 - c101) * lu * lw
    df_dw = (c001 - c000) * omu * omv + (c011 - c010) * omu * lv + (c101 - c100) * lu * omv + (c111 - c110) * lu * lv
    return np.column_stack((df_du, df_dv, df_dw))


def _eval_cell_cubic_corners(
    c000: np.ndarray,
    c001: np.ndarray,
    c010: np.ndarray,
    c011: np.ndarray,
    c100: np.ndarray,
    c101: np.ndarray,
    c110: np.ndarray,
    c111: np.ndarray,
    iu: np.ndarray,
    iv: np.ndarray,
    iw: np.ndarray,
    u0: np.ndarray,
    v0: np.ndarray,
    w0: np.ndarray,
    du: np.float32,
    dv: np.float32,
    dw: np.float32,
    z_in: np.ndarray,
    z_out: np.ndarray,
    iso: float,
    need_front: np.ndarray,
    *,
    full_max: bool = False,
    cap: np.float32 | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact front crossing and peak of the trilinear cubic on ``[z_in, z_out]`` given 8 corner values."""
    zero32, one32, half32 = np.float32(0.0), np.float32(1.0), np.float32(0.5)
    iso32 = np.float32(iso)
    # Match the float32 entry test exactly in float64 so `at0` and `d64 < iso64` are strict complements.
    iso64 = float(iso32)
    lu0 = np.clip(u0 + z_in * du - iu, zero32, one32)
    lv0 = np.clip(v0 + z_in * dv - iv, zero32, one32)
    lw0 = np.clip(w0 + z_in * dw - iw, zero32, one32)

    # Exact entry value f0 = F(lu0, lv0, lw0)
    dw00 = c001 - c000
    dw01 = c011 - c010
    dw10 = c101 - c100
    dw11 = c111 - c110
    p00 = c000 + dw00 * lw0
    p01 = c010 + dw01 * lw0
    p10 = c100 + dw10 * lw0
    p11 = c110 + dw11 * lw0
    dp0 = p01 - p00
    dp1 = p11 - p10
    p0 = p00 + dp0 * lv0
    p1 = p10 + dp1 * lv0
    f0 = p0 + (p1 - p0) * lu0

    n = f0.shape[0]
    hit = np.zeros(n, dtype=bool)
    z_first = np.full(n, np.nan, dtype=np.float32)
    f_max = f0.copy()

    at0 = f0 >= iso32
    if at0.any():
        hit[at0] = True
        at0_f = at0 & need_front
        if at0_f.any():
            z_first[at0_f] = z_in[at0_f]

    # When symmetric saturation cap is active, rays already >= cap at cell entry need no cubic work.
    r_idx: np.ndarray | None = None
    f0_r = f0
    if not full_max and cap is not None:
        done = at0 & (f0 >= cap)
        if done.any():
            if done.all():
                return hit, z_first, f_max
            r_idx = np.nonzero(~done)[0]
            lu0, lv0, lw0 = lu0[r_idx], lv0[r_idx], lw0[r_idx]
            dw00, dw01, dw10, dw11 = dw00[r_idx], dw01[r_idx], dw10[r_idx], dw11[r_idx]
            dp0, dp1, p0, p1, f0_r = dp0[r_idx], dp1[r_idx], p0[r_idx], p1[r_idx], f0[r_idx]
            u0, v0, w0 = u0[r_idx], v0[r_idx], w0[r_idx]
            iu, iv, iw = iu[r_idx], iv[r_idx], iw[r_idx]
            z_in, z_out, need_front = z_in[r_idx], z_out[r_idx], need_front[r_idx]
            at0 = at0[r_idx]

    # Exact direct factored trilinear cubic F(s) = a*s^3 + b*s^2 + c*s + f0 on s in [0, 1]
    dlu = np.clip(u0 + z_out * du - iu, zero32, one32) - lu0
    dlv = np.clip(v0 + z_out * dv - iv, zero32, one32) - lv0
    dlw = np.clip(w0 + z_out * dw - iw, zero32, one32) - lw0
    q00, q01, q10, q11 = dw00 * dlw, dw01 * dlw, dw10 * dlw, dw11 * dlw
    dq0, dq1 = q01 - q00, q11 - q10
    q0 = q00 + dq0 * lv0 + dp0 * dlv
    q1 = q10 + dq1 * lv0 + dp1 * dlv
    r0, r1 = dq0 * dlv, dq1 * dlv
    c = q0 + (q1 - q0) * lu0 + (p1 - p0) * dlu
    b = r0 + (r1 - r0) * lu0 + (q1 - q0) * dlu
    a = (r1 - r0) * dlu
    f3 = a + b + c + f0_r
    # Smooth float32 cell maximum (endpoints + midpoint) for grazing misses and post-hit rays.
    f_mid = f0_r + c * half32 + b * np.float32(0.25) + a * np.float32(0.125)
    fm_approx = np.maximum(np.maximum(f0_r, f3), f_mid)
    if r_idx is None:
        f_max = fm_approx
    else:
        f_max[r_idx] = fm_approx

    # Exact Bernstein / Bezier convex-hull upper bound on [0, 1]:
    # Only rays still seeking a front crossing (or full_max=True) ever touch float64 cubic solving.
    g_map: np.ndarray | None = r_idx
    if not full_max:
        third = np.float32(1.0 / 3.0)
        b1 = f0_r + c * third
        b2 = f0_r + (np.float32(2.0) * c + b) * third
        iso_lo = np.float32(iso - 1e-6 * (abs(iso) + 1.0))
        cand = (~at0) & need_front & ((f3 >= iso_lo) | (b1 >= iso_lo) | (b2 >= iso_lo))
        if not cand.all():
            if not cand.any():
                return hit, z_first, f_max
            c_idx = np.nonzero(cand)[0]
            a, b, c, f0_r, f3 = a[c_idx], b[c_idx], c[c_idx], f0_r[c_idx], f3[c_idx]
            z_in, z_out, need_front = z_in[c_idx], z_out[c_idx], need_front[c_idx]
            g_map = c_idx if r_idx is None else r_idx[c_idx]

    a64, b64, c64, d64, f364 = (
        a.astype(np.float64),
        b.astype(np.float64),
        c.astype(np.float64),
        f0_r.astype(np.float64),
        f3.astype(np.float64),
    )
    z_in64 = z_in.astype(np.float64)
    dz64 = z_out.astype(np.float64) - z_in64

    # Closed-form float64 Citardauq stationary-point evaluation
    scale_a = np.maximum(np.abs(b64), np.abs(c64)) + 1e-15
    is_cubic = np.abs(a64) > 1e-11 * scale_a
    disc = b64 * b64 - 3.0 * a64 * c64
    has_roots = is_cubic & (disc >= 0.0)
    sq = np.sqrt(np.maximum(disc, 0.0))
    q_cit = -(b64 + np.copysign(sq, b64))
    r1_c = np.where(has_roots, q_cit / np.where(has_roots, 3.0 * a64, 1.0), -1.0)
    valid_q = has_roots & (np.abs(q_cit) > 1e-15)
    r2_c = np.where(valid_q, c64 / np.where(valid_q, q_cit, 1.0), -1.0)

    is_quad = (~is_cubic) & (np.abs(b64) > 1e-12 * (np.abs(c64) + 1e-15))
    r1_c = np.where(is_quad, -c64 / np.where(is_quad, 2.0 * b64, 1.0), r1_c)
    r2_c = np.where(is_quad, -1.0, r2_c)

    s_c1 = np.clip(np.minimum(r1_c, r2_c), 0.0, 1.0)
    s_c2 = np.clip(np.maximum(r1_c, r2_c), 0.0, 1.0)
    fc1 = ((a64 * s_c1 + b64) * s_c1 + c64) * s_c1 + d64
    fc2 = ((a64 * s_c2 + b64) * s_c2 + c64) * s_c2 + d64

    fm_c = np.maximum(np.maximum(d64, f364), np.maximum(fc1, fc2))
    hit_c = fm_c >= iso64
    if g_map is None:
        f_max = fm_c.astype(np.float32)
        hit |= hit_c
    else:
        f_max[g_map] = fm_c.astype(np.float32)
        hit[g_map] = hit_c

    need_bisect = hit_c & need_front & (d64 < iso64)
    if need_bisect.any():
        b_idx = np.nonzero(need_bisect)[0]
        ah, bh, ch, dh = a64[b_idx], b64[b_idx], c64[b_idx], d64[b_idx]
        f1h, f2h, f3h = fc1[b_idx], fc2[b_idx], f364[b_idx]
        s1h, s2h = s_c1[b_idx], s_c2[b_idx]
        in1 = f1h >= iso64
        in2 = (~in1) & (f2h >= iso64)
        in3 = (~in1) & (~in2) & (f3h >= iso64)
        sa = np.where(in1, 0.0, np.where(in2, s1h, np.where(in3, s2h, 0.0)))
        sb = np.where(in1, s1h, np.where(in2, s2h, np.where(in3, 1.0, 0.0)))
        for _ in range(6):
            sm = 0.5 * (sa + sb)
            fm = ((ah * sm + bh) * sm + ch) * sm + dh
            above = fm >= iso64
            sb = np.where(above, sm, sb)
            sa = np.where(above, sa, sm)
        zf_vals = (z_in64[b_idx] + 0.5 * (sa + sb) * dz64[b_idx]).astype(np.float32)
        z_first[b_idx if g_map is None else g_map[b_idx]] = zf_vals

    return hit, z_first, f_max


def _setup_ray_camera(
    cube: CubeData,
    rot: np.ndarray | None,
    atom_centroid: np.ndarray | None,
    target_centroid: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize camera pose and build Angstrom-camera -> cube-voxel affine transform."""
    if rot is None:
        r_mat = np.eye(3, dtype=float)
        ac = np.zeros(3, dtype=float)
        tc = np.zeros(3, dtype=float)
    else:
        r_mat = np.asarray(rot, dtype=float)
        ac = np.zeros(3, dtype=float) if atom_centroid is None else np.asarray(atom_centroid, dtype=float)
        tc = np.zeros(3, dtype=float) if target_centroid is None else np.asarray(target_centroid, dtype=float)
    inv_steps = np.linalg.inv(cube.steps)
    mat = ((r_mat @ inv_steps) / BOHR_TO_ANG).astype(np.float32)
    offset = (((ac - tc @ r_mat) / BOHR_TO_ANG - cube.origin) @ inv_steps).astype(np.float32)
    return r_mat, ac, tc, inv_steps, mat, offset


def square_ray_grid(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    res: int,
) -> tuple[float, float, float, float, float, np.ndarray, np.ndarray]:
    """Expand XY bounds into an isotropic square grid and return axis coordinates."""
    cx, cy = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
    span = max(x_max - x_min, y_max - y_min, 1e-6)
    half = 0.5 * span
    x0, x1, y0, y1 = cx - half, cx + half, cy - half, cy + half
    return x0, x1, y0, y1, span, np.linspace(x0, x1, res, dtype=np.float32), np.linspace(y0, y1, res, dtype=np.float32)


_UNIT_CELL_OFFSETS = np.array(
    [[a, b, c] for a in (-0.5, 0.5) for b in (-0.5, 0.5) for c in (-0.5, 0.5)], dtype=np.float64
)


def _cell_bounding_radius(steps: np.ndarray) -> float:
    """Return exact Euclidean half-diagonal (in Angstrom) of one parallelepiped cube voxel."""
    return float(np.linalg.norm(_UNIT_CELL_OFFSETS @ steps, axis=1).max()) * BOHR_TO_ANG


def _surface_shell_mask(above: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(any_above, surf_shell)`` 3D cell masks for a boolean vertex grid."""
    a000 = above[:-1, :-1, :-1]
    a100 = above[1:, :-1, :-1]
    a010 = above[:-1, 1:, :-1]
    a110 = above[1:, 1:, :-1]
    a001 = above[:-1, :-1, 1:]
    a101 = above[1:, :-1, 1:]
    a011 = above[:-1, 1:, 1:]
    a111 = above[1:, 1:, 1:]
    any_ab = a000 | a100 | a010 | a110 | a001 | a101 | a011 | a111
    all_ab = a000 & a100 & a010 & a110 & a001 & a101 & a011 & a111
    surf = any_ab & ~all_ab
    # Include active cells on the 6 cube faces so surfaces clipped by box borders stay exact.
    surf[0, :, :] |= any_ab[0, :, :]
    surf[-1, :, :] |= any_ab[-1, :, :]
    surf[:, 0, :] |= any_ab[:, 0, :]
    surf[:, -1, :] |= any_ab[:, -1, :]
    surf[:, :, 0] |= any_ab[:, :, 0]
    surf[:, :, -1] |= any_ab[:, :, -1]
    return any_ab, surf


def _project_surface_z_envelope(
    sc_rot: np.ndarray,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    x_min: float,
    y_min: float,
    inv_span: float,
    r_cell: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Project rotated surface-shell cell centers into a conservative per-ray ``[z_exit, z_enter]`` mask.

    Returns ``(ry, rx, z_enter_ray, z_exit_ray)`` for rays touching at least one dilated
    surface cell, or ``None`` if dilation would exceed the fast cutoff (caller falls back to ROI).
    """
    pad_px = int(np.ceil(r_cell * inv_span + 0.5))
    if pad_px > 6 or sc_rot.shape[0] == 0:
        return None
    hr, wr = r1 - r0, c1 - c0
    px_c = np.rint((sc_rot[:, 0] - x_min) * inv_span).astype(np.int32) - c0 + pad_px
    py_c = np.rint((sc_rot[:, 1] - y_min) * inv_span).astype(np.int32) - r0 + pad_px
    ph, pw = hr + 2 * pad_px, wr + 2 * pad_px
    in_buf = (px_c >= 0) & (px_c < pw) & (py_c >= 0) & (py_c < ph)
    if not in_buf.any():
        empty_i = np.empty(0, dtype=np.intp)
        empty_f = np.empty(0, dtype=np.float32)
        return empty_i, empty_i, empty_f, empty_f
    px_b = px_c[in_buf]
    py_b = py_c[in_buf]
    pz_b = sc_rot[in_buf, 2]
    z_pad = np.float32(r_cell + 1e-2)

    buf_hi = np.full((ph, pw), -np.inf, dtype=np.float32)
    buf_lo = np.full((ph, pw), np.inf, dtype=np.float32)
    np.maximum.at(buf_hi, (py_b, px_b), pz_b + z_pad)
    np.minimum.at(buf_lo, (py_b, px_b), pz_b - z_pad)
    win = 2 * pad_px + 1
    z_hi = sliding_window_view(sliding_window_view(buf_hi, win, axis=1).max(axis=-1), win, axis=0).max(axis=-1)
    z_lo = sliding_window_view(sliding_window_view(buf_lo, win, axis=1).min(axis=-1), win, axis=0).min(axis=-1)
    loc_y, loc_x = np.nonzero(z_hi > z_lo)
    return loc_y + r0, loc_x + c0, z_hi[loc_y, loc_x], z_lo[loc_y, loc_x]


def _roi_from_corners(
    corners_rot: np.ndarray,
    x_min: float,
    y_min: float,
    inv_span: float,
    res: int,
) -> tuple[int, int, int, int] | None:
    """Return conservative ``(r0, r1, c0, c1)`` pixel ROI covering projected 3D box corners."""
    c0 = max(0, int(np.floor((float(corners_rot[:, 0].min()) - x_min) * inv_span)) - 1)
    c1 = min(res, int(np.ceil((float(corners_rot[:, 0].max()) - x_min) * inv_span)) + 2)
    r0 = max(0, int(np.floor((float(corners_rot[:, 1].min()) - y_min) * inv_span)) - 1)
    r1 = min(res, int(np.ceil((float(corners_rot[:, 1].max()) - y_min) * inv_span)) + 2)
    return None if (c0 >= c1 or r0 >= r1) else (r0, r1, c0, c1)


def _run_dda_raycast(
    u0: np.ndarray,
    v0: np.ndarray,
    w0: np.ndarray,
    du_dz: np.float32,
    dv_dz: np.float32,
    dw_dz: np.float32,
    lo_bounds: np.ndarray,
    hi_bounds: np.ndarray,
    *,
    max_dda: int,
    isovalue: float,
    oob_val: np.float32,
    full_max: bool,
    is_active_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    corners_fn: Callable[
        [np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ],
    z_enter_clamp: np.ndarray | None = None,
    z_exit_clamp: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared exact Amanatides-Woo 3D DDA traversal + closed-form trilinear cubic root solver."""
    n_pix = u0.size
    z_enter = np.full(n_pix, np.inf, dtype=np.float32) if z_enter_clamp is None else z_enter_clamp.copy()
    z_exit = np.full(n_pix, -np.inf, dtype=np.float32) if z_exit_clamp is None else z_exit_clamp.copy()
    valid_ray = np.ones(n_pix, dtype=bool)
    per_ray_box = lo_bounds.shape[0] > 1
    for ax, (p0_a, d_a) in enumerate(((u0, du_dz), (v0, dv_dz), (w0, dw_dz))):
        lo_f = lo_bounds[:, ax].astype(np.float32) if per_ray_box else np.float32(lo_bounds[0, ax])
        hi_f = hi_bounds[:, ax].astype(np.float32) if per_ray_box else np.float32(hi_bounds[0, ax])
        if abs(float(d_a)) < 1e-8:
            valid_ray &= (p0_a >= lo_f) & (p0_a <= hi_f)
        else:
            za = (lo_f - p0_a) / d_a
            zb = (hi_f - p0_a) / d_a
            z_enter = np.minimum(z_enter, np.maximum(za, zb))
            z_exit = np.maximum(z_exit, np.minimum(za, zb))
    valid_ray &= z_enter >= z_exit

    hit_r = np.zeros(n_pix, dtype=bool)
    zf_r = np.full(n_pix, np.nan, dtype=np.float32)
    mv_r = np.full(n_pix, oob_val, dtype=np.float32)
    if not valid_ray.any():
        return hit_r, zf_r, mv_r

    idx_a = np.nonzero(valid_ray)[0]
    eps = np.float32(1e-5)
    z_start = z_enter[idx_a]
    z_end = z_exit[idx_a]
    u_a, v_a, w_a = u0[idx_a], v0[idx_a], w0[idx_a]
    lo_a_arr = lo_bounds[idx_a] if per_ray_box else lo_bounds
    hi_a_arr = hi_bounds[idx_a] if per_ray_box else hi_bounds
    lu_a = lo_a_arr[:, 0] if per_ray_box else int(lo_bounds[0, 0])
    lv_a = lo_a_arr[:, 1] if per_ray_box else int(lo_bounds[0, 1])
    lw_a = lo_a_arr[:, 2] if per_ray_box else int(lo_bounds[0, 2])
    hu_a = hi_a_arr[:, 0] if per_ray_box else int(hi_bounds[0, 0])
    hv_a = hi_a_arr[:, 1] if per_ray_box else int(hi_bounds[0, 1])
    hw_a = hi_a_arr[:, 2] if per_ray_box else int(hi_bounds[0, 2])

    u_start = u_a + z_start * du_dz
    v_start = v_a + z_start * dv_dz
    w_start = w_a + z_start * dw_dz
    # Integer clamp after floor avoids float32 ULP collapse for grids >= 258
    iu = np.clip(np.floor(u_start).astype(np.int32), lu_a, hu_a - 1)
    iv = np.clip(np.floor(v_start).astype(np.int32), lv_a, hv_a - 1)
    iw = np.clip(np.floor(w_start).astype(np.int32), lw_a, hw_a - 1)

    du, dv, dw = -du_dz, -dv_dz, -dw_dz  # grid velocity front-to-back (+s = -z)
    su = 1 if float(du) > 1e-8 else (-1 if float(du) < -1e-8 else 0)
    sv = 1 if float(dv) > 1e-8 else (-1 if float(dv) < -1e-8 else 0)
    sw = 1 if float(dw) > 1e-8 else (-1 if float(dw) < -1e-8 else 0)

    def _init_axis(p_s: np.ndarray, d_s: np.float32, ic: np.ndarray, step_i: int):
        if step_i == 0:
            return np.full_like(p_s, np.inf), np.float32(np.inf)
        nxt = (ic + (1 if step_i > 0 else 0)).astype(np.float32)
        return np.maximum((nxt - p_s) / d_s, np.float32(0.0)).astype(np.float32), np.float32(1.0 / abs(float(d_s)))

    t_max_u, d_tu = _init_axis(u_start, du, iu, su)
    t_max_v, d_tv = _init_axis(v_start, dv, iv, sv)
    t_max_w, d_tw = _init_axis(w_start, dw, iw, sw)

    s_cur = np.zeros(idx_a.size, dtype=np.float32)
    s_max = np.maximum(z_start - z_end, np.float32(0.0)).astype(np.float32)
    iso_f = float(isovalue)
    # Symmetric upper saturation cap: (oob_val + cap) / 2 == isovalue, avoiding step-jump
    # boundary snapping while keeping interior blur unbiased and stopping saturated rays early.
    cap = np.float32(2.0 * iso_f - float(oob_val))
    rem_steps = np.full(idx_a.size, -1, dtype=np.int16)

    for _ in range(max_dda):
        if idx_a.size == 0:
            break
        s_next = np.minimum(np.minimum(t_max_u, t_max_v), np.minimum(t_max_w, s_max))
        is_act = is_active_fn(iu, iv, iw, idx_a)
        if is_act.any():
            ac_loc = np.nonzero(is_act)[0]
            g_ids = idx_a[ac_loc]
            iu_c, iv_c, iw_c = iu[ac_loc], iv[ac_loc], iw[ac_loc]
            c000, c001, c010, c011, c100, c101, c110, c111 = corners_fn(iu_c, iv_c, iw_c, g_ids)
            need_f = ~hit_r[g_ids]
            h_c, zf_c, fm_c = _eval_cell_cubic_corners(
                c000,
                c001,
                c010,
                c011,
                c100,
                c101,
                c110,
                c111,
                iu_c,
                iv_c,
                iw_c,
                u_a[ac_loc],
                v_a[ac_loc],
                w_a[ac_loc],
                du_dz,
                dv_dz,
                dw_dz,
                z_start[ac_loc] - s_cur[ac_loc],
                z_start[ac_loc] - s_next[ac_loc],
                iso_f,
                need_f,
                full_max=full_max,
                cap=None if full_max else cap,
            )
            if not full_max:
                fm_eval = np.minimum(fm_c, cap)
                # Terminate only on strict descent across a non-degenerate cell step so
                # zero-length corner crossings do not prematurely truncate rising rays.
                falling = (~need_f) & (s_next[ac_loc] > s_cur[ac_loc] + eps) & (fm_eval < mv_r[g_ids])
                if falling.any():
                    rem_steps[ac_loc[falling]] = 0
                mv_r[g_ids] = np.maximum(mv_r[g_ids], fm_eval)
            else:
                mv_r[g_ids] = np.maximum(mv_r[g_ids], fm_c)
            first_hit = h_c & need_f
            if first_hit.any():
                hg = g_ids[first_hit]
                hit_r[hg] = True
                zf_r[hg] = zf_c[first_hit]
                if not full_max:
                    rem_steps[ac_loc[first_hit]] = np.where(mv_r[hg] >= cap, 0, 8)
            if not full_max:
                sat = (~need_f) & (mv_r[g_ids] >= cap)
                if sat.any():
                    rem_steps[ac_loc[sat]] = 0

        adv_u = (t_max_u <= t_max_v) & (t_max_u <= t_max_w)
        adv_v = (~adv_u) & (t_max_v <= t_max_w)
        adv_w = (~adv_u) & (~adv_v)
        s_cur = s_next
        iu[adv_u] += su
        t_max_u[adv_u] += d_tu
        iv[adv_v] += sv
        t_max_v[adv_v] += d_tv
        iw[adv_w] += sw
        t_max_w[adv_w] += d_tw
        keep = (
            (s_cur < s_max - eps) & (iu >= lu_a) & (iu < hu_a) & (iv >= lv_a) & (iv < hv_a) & (iw >= lw_a) & (iw < hw_a)
        )
        if not full_max:
            hit_now = rem_steps >= 0
            keep &= (~hit_now) | (rem_steps > 0)
            rem_steps = np.where(hit_now, rem_steps - 1, rem_steps)
        if not keep.all():
            if not keep.any():
                break
            idx_a = idx_a[keep]
            iu, iv, iw = iu[keep], iv[keep], iw[keep]
            t_max_u, t_max_v, t_max_w = t_max_u[keep], t_max_v[keep], t_max_w[keep]
            s_cur, s_max, z_start = s_cur[keep], s_max[keep], z_start[keep]
            u_a, v_a, w_a = u_a[keep], v_a[keep], w_a[keep]
            rem_steps = rem_steps[keep]
            if per_ray_box:
                lo_a_arr = lo_a_arr[keep]
                hi_a_arr = hi_a_arr[keep]
                lu_a, lv_a, lw_a = lo_a_arr[:, 0], lo_a_arr[:, 1], lo_a_arr[:, 2]
                hu_a, hv_a, hw_a = hi_a_arr[:, 0], hi_a_arr[:, 1], hi_a_arr[:, 2]

    return hit_r, zf_r, mv_r


def _compute_cam_normals(
    gflat: np.ndarray,
    gshape: tuple[int, int, int],
    u0: np.ndarray,
    v0: np.ndarray,
    w0: np.ndarray,
    du_dz: np.float32,
    dv_dz: np.float32,
    dw_dz: np.float32,
    zf_h: np.ndarray,
    h_mask: np.ndarray,
    inv_steps: np.ndarray,
    r_mat: np.ndarray,
    *,
    negate: bool | np.ndarray = True,
) -> np.ndarray:
    """Evaluate exact analytical trilinear camera-space unit normals on hitting rays."""
    uf = u0[h_mask] + zf_h * du_dz
    vf = v0[h_mask] + zf_h * dv_dz
    wf = w0[h_mask] + zf_h * dw_dz
    gg = _trilinear_grad_flat(gflat, gshape, uf, vf, wf)
    n_cam = gg @ (inv_steps.T @ r_mat.T).astype(np.float32)
    if isinstance(negate, bool):
        if negate:
            n_cam = -n_cam
    elif negate.any():
        n_cam[negate] *= np.float32(-1.0)
    n_cam /= np.maximum(np.linalg.norm(n_cam, axis=1, keepdims=True), np.float32(1e-12))
    n_cam[:, 2] = np.maximum(n_cam[:, 2], np.float32(0.02))
    n_cam /= np.maximum(np.linalg.norm(n_cam, axis=1, keepdims=True), np.float32(1e-12))
    return n_cam


_MISSING = object()
_ISOSURFACE_ACTIVE_CACHE: dict[tuple, tuple[weakref.ref[CubeData], object]] = {}


def _get_isosurface_active_cells(
    cube: CubeData,
    isovalue: float,
) -> tuple[np.ndarray, int, int, int, int, int, int, np.ndarray, np.ndarray, float] | None:
    """Return GC-safe cached active-cell mask, AABB corners, and surface-shell centers for ``cube >= isovalue``."""
    key = (id(cube), id(cube.grid_data), float(isovalue))
    cached = weak_cube_cache_get(_ISOSURFACE_ACTIVE_CACHE, key, cube, _MISSING)
    if cached is not _MISSING:
        return cached  # type: ignore[return-value]

    vflat, vshape = _as_f32_flat(cube.grid_data)
    if vshape[0] < 2 or vshape[1] < 2 or vshape[2] < 2:
        return None
    vol32 = vflat.reshape(vshape)
    above_v = vol32 >= np.float32(isovalue)
    full_act, surf_act = _surface_shell_mask(above_v)
    ca_idx = np.argwhere(full_act)
    result: tuple[np.ndarray, int, int, int, int, int, int, np.ndarray, np.ndarray, float] | None = None
    if ca_idx.size > 0:
        lo_i = ca_idx.min(axis=0)
        hi_i = ca_idx.max(axis=0) + 1
        li0, li1, li2 = int(lo_i[0]), int(lo_i[1]), int(lo_i[2])
        hi0, hi1, hi2 = int(hi_i[0]), int(hi_i[1]), int(hi_i[2])
        if li0 < hi0 and li1 < hi1 and li2 < hi2:
            ca_flat = np.ascontiguousarray(full_act[li0:hi0, li1:hi1, li2:hi2]).ravel()
            corners_ijk = np.array([[i, j, k] for i in (li0, hi0) for j in (li1, hi1) for k in (li2, hi2)], dtype=float)
            corners_ang = (cube.origin + corners_ijk @ cube.steps) * BOHR_TO_ANG
            corners_ang.flags.writeable = False
            s_ijk = np.argwhere(surf_act)
            surf_centers = ((cube.origin + (s_ijk + 0.5) @ cube.steps) * BOHR_TO_ANG).astype(np.float32)
            surf_centers.flags.writeable = False
            r_cell = _cell_bounding_radius(cube.steps)
            result = (ca_flat, li0, li1, li2, hi0, hi1, hi2, corners_ang, surf_centers, r_cell)
    weak_cube_cache_put(_ISOSURFACE_ACTIVE_CACHE, key, cube, result)
    return result


def raycast_cube_isosurface(
    dens_cube: CubeData,
    isovalue: float,
    rot: np.ndarray | None,
    atom_centroid: np.ndarray | None,
    target_centroid: np.ndarray | None,
    *,
    esp_cube: CubeData | None = None,
    negate_normal: bool = True,
    compute_normals: bool = True,
    full_max: bool = False,
    res: int = 140,
    fixed_bounds: tuple[float, float, float, float] | None = None,
) -> CubeRaycast2D | None:
    """March orthographic rays front-to-back through a 3D cube via exact active-cell 3D DDA."""
    from xyzrender.utils import transform_points

    active_info = _get_isosurface_active_cells(dens_cube, isovalue)
    if active_info is None:
        return None
    ca_flat, li0, li1, li2, hi0, hi1, hi2, corners_ang, surf_centers, r_cell = active_info
    vflat, vshape = _as_f32_flat(dens_cube.grid_data)
    # Symmetric floor below isovalue scaled to the field's positive excursion when isovalue <= 0,
    # preventing both deep-negative backgrounds and over-wide floors from shrinking thin/low-amplitude surfaces.
    if isovalue > 0.0:
        oob_val = np.float32(0.0)
    else:
        hi_exc = float(vflat.max()) - float(isovalue)
        band = min(0.8, max(hi_exc, 1e-6))
        oob_val = np.float32(float(isovalue) - band)

    r_mat, ac, tc, inv_steps, mat, offset = _setup_ray_camera(dens_cube, rot, atom_centroid, target_centroid)
    cs0, cs1 = (hi1 - li1) * (hi2 - li2), (hi2 - li2)

    corners_rot = transform_points(corners_ang.copy(), r_mat, ac, tc)
    if fixed_bounds is not None:
        xb0, xb1, yb0, yb1 = fixed_bounds
    else:
        xb0, xb1 = float(corners_rot[:, 0].min()) - 1.6, float(corners_rot[:, 0].max()) + 1.6
        yb0, yb1 = float(corners_rot[:, 1].min()) - 1.6, float(corners_rot[:, 1].max()) + 1.6
    x_min, x_max, y_min, y_max, span, xs, ys = square_ray_grid(xb0, xb1, yb0, yb1, res)
    inv_span = (res - 1) / span

    roi = _roi_from_corners(corners_rot, x_min, y_min, inv_span, res)
    if roi is None:
        return None
    r0, r1, c0, c1 = roi
    z_enter_clamp: np.ndarray | None = None
    z_exit_clamp: np.ndarray | None = None
    sc_rot = ((surf_centers - ac.astype(np.float32)) @ r_mat.T.astype(np.float32)) + tc.astype(np.float32)
    env = _project_surface_z_envelope(sc_rot, r0, r1, c0, c1, x_min, y_min, inv_span, r_cell)
    if env is not None:
        ry, rx, z_enter_clamp, z_exit_clamp = env
        if ry.size == 0:
            return None
    else:
        ry_grid, rx_grid = np.mgrid[r0:r1, c0:c1]
        ry, rx = ry_grid.ravel(), rx_grid.ravel()
    px_r, py_r = xs[rx], ys[ry]
    u0 = px_r * mat[0, 0] + py_r * mat[1, 0] + offset[0]
    v0 = px_r * mat[0, 1] + py_r * mat[1, 1] + offset[1]
    w0 = px_r * mat[0, 2] + py_r * mat[1, 2] + offset[2]
    du_dz, dv_dz, dw_dz = mat[2, 0], mat[2, 1], mat[2, 2]

    s0_v, s1_v = vshape[1] * vshape[2], vshape[2]

    def _single_active(iu: np.ndarray, iv: np.ndarray, iw: np.ndarray, _ids: np.ndarray) -> np.ndarray:
        return ca_flat[(iu - li0) * cs0 + (iv - li1) * cs1 + (iw - li2)]

    def _single_corners(iu: np.ndarray, iv: np.ndarray, iw: np.ndarray, _ids: np.ndarray):
        b = iu * s0_v + iv * s1_v + iw
        return (
            vflat[b],
            vflat[b + 1],
            vflat[b + s1_v],
            vflat[b + s1_v + 1],
            vflat[b + s0_v],
            vflat[b + s0_v + 1],
            vflat[b + s0_v + s1_v],
            vflat[b + s0_v + s1_v + 1],
        )

    hit_r, zf_r, mv_r = _run_dda_raycast(
        u0,
        v0,
        w0,
        du_dz,
        dv_dz,
        dw_dz,
        np.array([[li0, li1, li2]], dtype=np.int32),
        np.array([[hi0, hi1, hi2]], dtype=np.int32),
        max_dda=(hi0 - li0) + (hi1 - li1) + (hi2 - li2) + 4,
        isovalue=isovalue,
        oob_val=oob_val,
        full_max=full_max,
        is_active_fn=_single_active,
        corners_fn=_single_corners,
        z_enter_clamp=z_enter_clamp,
        z_exit_clamp=z_exit_clamp,
    )

    hit = np.zeros((res, res), dtype=bool)
    z_front = np.full((res, res), np.nan, dtype=np.float32)
    max_val = np.full((res, res), oob_val, dtype=np.float32)
    hit[ry, rx] = hit_r
    z_front[ry, rx] = zf_r
    max_val[ry, rx] = mv_r

    normals = np.zeros((res, res, 3), dtype=np.float32)
    normals[:, :, 2] = 1.0
    esp_front = np.zeros((res, res), dtype=np.float32) if esp_cube is not None else None

    if hit_r.any() and (compute_normals or esp_cube is not None):
        zf_h = zf_r[hit_r]
        if compute_normals:
            normals[ry[hit_r], rx[hit_r]] = _compute_cam_normals(
                vflat,
                vshape,
                u0,
                v0,
                w0,
                du_dz,
                dv_dz,
                dw_dz,
                zf_h,
                hit_r,
                inv_steps,
                r_mat,
                negate=negate_normal,
            )
        if esp_cube is not None and esp_front is not None:
            inv_e = np.linalg.inv(esp_cube.steps)
            mat_e = ((r_mat @ inv_e) / BOHR_TO_ANG).astype(np.float32)
            off_e = (((ac - tc @ r_mat) / BOHR_TO_ANG - esp_cube.origin) @ inv_e).astype(np.float32)
            px_h, py_h = px_r[hit_r], py_r[hit_r]
            ue = px_h * mat_e[0, 0] + py_h * mat_e[1, 0] + zf_h * mat_e[2, 0] + off_e[0]
            ve = px_h * mat_e[0, 1] + py_h * mat_e[1, 1] + zf_h * mat_e[2, 1] + off_e[1]
            we = px_h * mat_e[0, 2] + py_h * mat_e[1, 2] + zf_h * mat_e[2, 2] + off_e[2]
            esp_front[ry[hit_r], rx[hit_r]] = sample_cube_trilinear(esp_cube, ue, ve, we)

    return CubeRaycast2D(
        resolution=res,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        hit=hit,
        max_val=max_val,
        z_front=z_front,
        normals=normals,
        esp_front=esp_front,
        z_mid=float(np.median(sc_rot[:, 2])) if len(sc_rot) else 0.0,
    )


@dataclass
class MOLobeBatch:
    """Precomputed cube-space lookup tables for single-pass batched multi-lobe MO ray-casting."""

    vshape: tuple[int, int, int]
    abs_g: np.ndarray
    halos: np.ndarray
    lobe_id_flat: np.ndarray
    cell_owner_flat: np.ndarray
    lobe_lo: np.ndarray
    lobe_hi: np.ndarray
    lobe_is_pos: np.ndarray
    lobe_corners_ang: np.ndarray
    valid_lobe: np.ndarray
    surf_centers_ang: np.ndarray
    surf_offsets: np.ndarray
    cell_radius: float


def prepare_mo_lobe_batch(
    cube: CubeData,
    isovalue: float,
    lobe_indices: list[np.ndarray],
    lobe_phases: list[str],
) -> MOLobeBatch:
    """Build reusable multi-lobe ownership and halo lookup tables once per ``(cube, isovalue)``."""
    gflat, vshape = _as_f32_flat(cube.grid_data)
    n1, n2, n3 = vshape
    nx_c, ny_c, nz_c = max(n1 - 1, 0), max(n2 - 1, 0), max(n3 - 1, 0)
    iso32, zero32 = np.float32(isovalue), np.float32(0.0)
    abs_g = np.abs(gflat)
    # Preserve exact signed opposite-phase values across nodal planes while suppressing
    # same-sign voxels >= isovalue belonging to other lobes.
    halos = np.vstack(
        (
            np.where(-gflat < iso32, -gflat, zero32),
            np.where(gflat < iso32, gflat, zero32),
        )
    )

    n_lobes = len(lobe_indices)
    id_dtype = np.int16 if n_lobes < 32000 else np.int32
    lobe_id_flat = np.full(gflat.size, -1, dtype=id_dtype)
    cell_owner = np.full((nx_c, ny_c, nz_c), -1, dtype=id_dtype)
    lobe_lo = np.zeros((n_lobes, 3), dtype=np.int32)
    lobe_hi = np.zeros((n_lobes, 3), dtype=np.int32)
    lobe_is_pos = np.array([1 if p == "pos" else 0 for p in lobe_phases], dtype=np.int8)
    valid_lobe = np.zeros(n_lobes, dtype=bool)
    corners_ijk = np.zeros((n_lobes, 8, 3), dtype=np.float64)

    for lid, fidx in enumerate(lobe_indices):
        if fidx.size == 0 or nx_c == 0 or ny_c == 0 or nz_c == 0:
            continue
        lobe_id_flat[fidx] = lid
        ai, aj, ak = _unravel_flat_3d(fidx, vshape)
        lo0, lo1, lo2 = max(0, int(ai.min()) - 1), max(0, int(aj.min()) - 1), max(0, int(ak.min()) - 1)
        hi0, hi1, hi2 = min(nx_c, int(ai.max()) + 1), min(ny_c, int(aj.max()) + 1), min(nz_c, int(ak.max()) + 1)
        if lo0 >= hi0 or lo1 >= hi1 or lo2 >= hi2:
            continue
        valid_lobe[lid] = True
        lobe_lo[lid] = (lo0, lo1, lo2)
        lobe_hi[lid] = (hi0, hi1, hi2)
        corners_ijk[lid] = [[i, j, k] for i in (lo0, hi0) for j in (lo1, hi1) for k in (lo2, hi2)]
        for di in (0, -1):
            ii = ai + di
            mi = (ii >= 0) & (ii < nx_c)
            for dj in (0, -1):
                jj = aj + dj
                mij = mi & (jj >= 0) & (jj < ny_c)
                for dk in (0, -1):
                    kk = ak + dk
                    mijk = mij & (kk >= 0) & (kk < nz_c)
                    if mijk.any():
                        ii_m, jj_m, kk_m = ii[mijk], jj[mijk], kk[mijk]
                        cur = cell_owner[ii_m, jj_m, kk_m]
                        cell_owner[ii_m, jj_m, kk_m] = np.where((cur == -1) | (cur == lid), lid, -2)

    # Precompute compact per-lobe surface-shell cell centers for fast Z-envelope ray culling.
    lobe_id_3d = lobe_id_flat.reshape(vshape)
    surf_ijk_parts: list[np.ndarray] = []
    surf_offsets = np.zeros(n_lobes + 1, dtype=np.int32)
    off = 0
    for lid in range(n_lobes):
        if valid_lobe[lid]:
            lo0, lo1, lo2 = int(lobe_lo[lid, 0]), int(lobe_lo[lid, 1]), int(lobe_lo[lid, 2])
            hi0, hi1, hi2 = int(lobe_hi[lid, 0]), int(lobe_hi[lid, 1]), int(lobe_hi[lid, 2])
            sub_v = lobe_id_3d[lo0 : hi0 + 1, lo1 : hi1 + 1, lo2 : hi2 + 1] == lid
            _, surf_l = _surface_shell_mask(sub_v)
            s_loc = np.argwhere(surf_l)
            if s_loc.size > 0:
                s_loc[:, 0] += lo0
                s_loc[:, 1] += lo1
                s_loc[:, 2] += lo2
                surf_ijk_parts.append(s_loc)
                off += s_loc.shape[0]
        surf_offsets[lid + 1] = off
    if surf_ijk_parts:
        all_s_ijk = np.vstack(surf_ijk_parts)
        surf_centers_ang = ((cube.origin + (all_s_ijk + 0.5) @ cube.steps) * BOHR_TO_ANG).astype(np.float32)
    else:
        surf_centers_ang = np.empty((0, 3), dtype=np.float32)
    surf_centers_ang.flags.writeable = False

    lobe_corners_ang = (cube.origin + corners_ijk.reshape(-1, 3) @ cube.steps) * BOHR_TO_ANG
    lobe_corners_ang = lobe_corners_ang.reshape(n_lobes, 8, 3)
    lobe_corners_ang.flags.writeable = False
    return MOLobeBatch(
        vshape=vshape,
        abs_g=abs_g,
        halos=halos,
        lobe_id_flat=lobe_id_flat,
        cell_owner_flat=np.ascontiguousarray(cell_owner).ravel(),
        lobe_lo=lobe_lo,
        lobe_hi=lobe_hi,
        lobe_is_pos=lobe_is_pos,
        lobe_corners_ang=lobe_corners_ang,
        valid_lobe=valid_lobe,
        surf_centers_ang=surf_centers_ang,
        surf_offsets=surf_offsets,
        cell_radius=_cell_bounding_radius(cube.steps),
    )


def raycast_cube_lobes(
    cube: CubeData,
    batch: MOLobeBatch,
    isovalue: float,
    rot: np.ndarray | None,
    atom_centroid: np.ndarray | None,
    target_centroid: np.ndarray | None,
    *,
    res: int,
    fixed_bounds: tuple[float, float, float, float],
    esp_cube: CubeData | None = None,
    compute_normals: bool = True,
    full_max: bool = False,
) -> list[CubeRaycast2D | None]:
    """Ray-cast all connected cube lobes simultaneously via the shared exact 3D DDA engine."""
    from xyzrender.utils import transform_points

    n_lobes = len(batch.valid_lobe)
    results: list[CubeRaycast2D | None] = [None] * n_lobes
    n1, n2, n3 = batch.vshape
    if n_lobes == 0 or n1 < 2 or n2 < 2 or n3 < 2 or not batch.valid_lobe.any():
        return results

    r_mat, ac, tc, inv_steps, mat, offset = _setup_ray_camera(cube, rot, atom_centroid, target_centroid)
    x_min, x_max, y_min, y_max, span, xs, ys = square_ray_grid(*fixed_bounds, res)

    corners_rot = transform_points(batch.lobe_corners_ang.reshape(-1, 3).copy(), r_mat, ac, tc).reshape(n_lobes, 8, 3)
    inv_span = (res - 1) / span
    sc_all_rot = (
        ((batch.surf_centers_ang - ac.astype(np.float32)) @ r_mat.T.astype(np.float32)) + tc.astype(np.float32)
        if batch.surf_centers_ang.shape[0] > 0
        else batch.surf_centers_ang
    )
    ry_parts: list[np.ndarray] = []
    rx_parts: list[np.ndarray] = []
    lid_parts: list[np.ndarray] = []
    ze_parts: list[np.ndarray] = []
    zx_parts: list[np.ndarray] = []
    lobe_spans: list[tuple[int, int] | None] = [None] * n_lobes
    cursor = 0
    for lid in range(n_lobes):
        if not batch.valid_lobe[lid]:
            continue
        roi = _roi_from_corners(corners_rot[lid], x_min, y_min, inv_span, res)
        if roi is None:
            continue
        r0, r1, c0, c1 = roi
        o0, o1 = int(batch.surf_offsets[lid]), int(batch.surf_offsets[lid + 1])
        env = _project_surface_z_envelope(sc_all_rot[o0:o1], r0, r1, c0, c1, x_min, y_min, inv_span, batch.cell_radius)
        if env is not None:
            ry_l, rx_l, ze_l, zx_l = env
            n_roi = ry_l.size
            if n_roi == 0:
                continue
        else:
            ry_g, rx_g = np.mgrid[r0:r1, c0:c1]
            ry_l, rx_l = ry_g.ravel(), rx_g.ravel()
            n_roi = ry_l.size
            ze_l = np.full(n_roi, np.inf, dtype=np.float32)
            zx_l = np.full(n_roi, -np.inf, dtype=np.float32)
        ry_parts.append(ry_l)
        rx_parts.append(rx_l)
        ze_parts.append(ze_l)
        zx_parts.append(zx_l)
        lid_parts.append(np.full(n_roi, lid, dtype=batch.lobe_id_flat.dtype))
        lobe_spans[lid] = (cursor, cursor + n_roi)
        cursor += n_roi
    if cursor == 0:
        return results

    ry, rx = np.concatenate(ry_parts), np.concatenate(rx_parts)
    z_enter_all, z_exit_all = np.concatenate(ze_parts), np.concatenate(zx_parts)
    ray_lid_all = np.concatenate(lid_parts)
    ray_pos_all = batch.lobe_is_pos[ray_lid_all]
    px_r, py_r = xs[rx], ys[ry]
    u0 = px_r * mat[0, 0] + py_r * mat[1, 0] + offset[0]
    v0 = px_r * mat[0, 1] + py_r * mat[1, 1] + offset[1]
    w0 = px_r * mat[0, 2] + py_r * mat[1, 2] + offset[2]
    du_dz, dv_dz, dw_dz = mat[2, 0], mat[2, 1], mat[2, 2]

    lo_all = batch.lobe_lo[ray_lid_all]
    hi_all = batch.lobe_hi[ray_lid_all]
    co_flat = batch.cell_owner_flat
    cs0, cs1 = (n2 - 1) * (n3 - 1), n3 - 1
    s0_v, s1_v = n2 * n3, n3
    lid_flat, abs_g, halos = batch.lobe_id_flat, batch.abs_g, batch.halos

    def _lobe_active(iu: np.ndarray, iv: np.ndarray, iw: np.ndarray, ids: np.ndarray) -> np.ndarray:
        owner = co_flat[iu * cs0 + iv * cs1 + iw]
        return (owner == ray_lid_all[ids]) | (owner == -2)

    def _lobe_corners(iu: np.ndarray, iv: np.ndarray, iw: np.ndarray, ids: np.ndarray):
        b = iu * s0_v + iv * s1_v + iw
        rl_c, rp_c = ray_lid_all[ids], ray_pos_all[ids]
        b1, b2, b3 = b + 1, b + s1_v, b + s1_v + 1
        b4, b5, b6, b7 = b + s0_v, b + s0_v + 1, b + s0_v + s1_v, b + s0_v + s1_v + 1
        return (
            np.where(lid_flat[b] == rl_c, abs_g[b], halos[rp_c, b]),
            np.where(lid_flat[b1] == rl_c, abs_g[b1], halos[rp_c, b1]),
            np.where(lid_flat[b2] == rl_c, abs_g[b2], halos[rp_c, b2]),
            np.where(lid_flat[b3] == rl_c, abs_g[b3], halos[rp_c, b3]),
            np.where(lid_flat[b4] == rl_c, abs_g[b4], halos[rp_c, b4]),
            np.where(lid_flat[b5] == rl_c, abs_g[b5], halos[rp_c, b5]),
            np.where(lid_flat[b6] == rl_c, abs_g[b6], halos[rp_c, b6]),
            np.where(lid_flat[b7] == rl_c, abs_g[b7], halos[rp_c, b7]),
        )

    hit_r, zf_r, mv_r = _run_dda_raycast(
        u0,
        v0,
        w0,
        du_dz,
        dv_dz,
        dw_dz,
        lo_all,
        hi_all,
        max_dda=int((batch.lobe_hi[batch.valid_lobe] - batch.lobe_lo[batch.valid_lobe]).sum(axis=1).max()) + 4,
        isovalue=isovalue,
        oob_val=np.float32(0.0),
        full_max=full_max,
        is_active_fn=_lobe_active,
        corners_fn=_lobe_corners,
        z_enter_clamp=z_enter_all,
        z_exit_clamp=z_exit_all,
    )

    nrm_r = np.zeros((cursor, 3), dtype=np.float32)
    nrm_r[:, 2] = 1.0
    if compute_normals and hit_r.any():
        gflat, gshape = _as_f32_flat(cube.grid_data)
        nrm_r[hit_r] = _compute_cam_normals(
            gflat,
            gshape,
            u0,
            v0,
            w0,
            du_dz,
            dv_dz,
            dw_dz,
            zf_r[hit_r],
            hit_r,
            inv_steps,
            r_mat,
            negate=ray_pos_all[hit_r] == 1,
        )

    esp_r = np.zeros(cursor, dtype=np.float32) if esp_cube is not None else None
    if esp_cube is not None and esp_r is not None and hit_r.any():
        zf_h = zf_r[hit_r]
        esp_r[hit_r] = sample_cube_trilinear(
            esp_cube,
            u0[hit_r] + du_dz * zf_h,
            v0[hit_r] + dv_dz * zf_h,
            w0[hit_r] + dw_dz * zf_h,
        )

    for lid, sp in enumerate(lobe_spans):
        if sp is None:
            continue
        s_i, e_i = sp
        h_slice = hit_r[s_i:e_i]
        if not h_slice.any():
            continue
        ry_s, rx_s = ry[s_i:e_i], rx[s_i:e_i]
        hit_2d = np.zeros((res, res), dtype=bool)
        zf_2d = np.full((res, res), np.nan, dtype=np.float32)
        mv_2d = np.zeros((res, res), dtype=np.float32)
        nrm_2d = np.zeros((res, res, 3), dtype=np.float32)
        nrm_2d[:, :, 2] = 1.0
        hit_2d[ry_s, rx_s] = h_slice
        zf_2d[ry_s, rx_s] = zf_r[s_i:e_i]
        mv_2d[ry_s, rx_s] = mv_r[s_i:e_i]
        nrm_2d[ry_s, rx_s] = nrm_r[s_i:e_i]
        esp_2d: np.ndarray | None = None
        if esp_r is not None:
            esp_2d = np.zeros((res, res), dtype=np.float32)
            esp_2d[ry_s, rx_s] = esp_r[s_i:e_i]
        results[lid] = CubeRaycast2D(
            resolution=res,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            hit=hit_2d,
            max_val=mv_2d,
            z_front=zf_2d,
            normals=nrm_2d,
            esp_front=esp_2d,
        )
    return results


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


def dilate_mask_2d(mask: np.ndarray, steps: int = 2) -> np.ndarray:
    """Fast exact 8-connected binary dilation (*steps* grid cells past silhouette)."""
    out = np.asarray(mask, dtype=bool)
    for _ in range(steps):
        p = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            p[1:-1, 1:-1]
            | p[:-2, 1:-1]
            | p[2:, 1:-1]
            | p[1:-1, :-2]
            | p[1:-1, 2:]
            | p[:-2, :-2]
            | p[:-2, 2:]
            | p[2:, :-2]
            | p[2:, 2:]
        )
    return out


def mask_far_outside(field: np.ndarray, mask: np.ndarray, *, fill: float = -1.0, margin: int = 2) -> np.ndarray:
    """Clamp pixels beyond *margin* cells outside *mask* to *fill* (tight clipped band paths)."""
    return np.where(dilate_mask_2d(mask, margin), field, field.dtype.type(fill))


def extract_elevation_contours(
    z_field: np.ndarray,
    mask: np.ndarray,
    crop: CropWindow,
    *,
    n_levels: int,
    min_perimeter: float = 6.0,
    spacing: float = 2.4,
    adaptive_tol: float | None = 0.35,
    extrap_sigma: float = 1.4,
    blur_sigma: float = 0.9,
    lo_pct: float = 2.0,
    hi_pct: float = 98.0,
    level_lo: float = 0.08,
    level_hi: float = 0.92,
) -> list[list[np.ndarray]]:
    """Extract topographic 3D front-elevation contour levels on *z_field* inside *mask*."""
    valid = mask & np.isfinite(z_field)
    if n_levels < 1 or not valid.any():
        return []
    z_vals = z_field[valid]
    z_lo, z_hi = map(float, np.percentile(z_vals, [lo_pct, hi_pct]))
    if z_hi <= z_lo + 1e-4:
        return []
    z_work = extrapolate_outside_mask(z_field, valid, extrap_sigma, outside_value=z_lo) if extrap_sigma > 0 else z_field
    if blur_sigma > 0:
        z_work = gaussian_blur_2d(z_work, blur_sigma)
    z_norm = np.where(mask, np.clip((z_work - z_lo) / (z_hi - z_lo), 0.0, 1.0), -1.0)
    return pad_and_contour_levels(
        z_norm,
        np.linspace(level_lo, level_hi, n_levels),
        crop,
        min_perimeter=min_perimeter,
        spacing=spacing,
        adaptive_tol=adaptive_tol,
    )


def extract_scalar_bands(
    scalar_norm_masked: np.ndarray,
    crop: CropWindow,
    n_bands: int,
    color_fn: Callable[[float], str],
    *,
    min_perimeter: float = 6.0,
    spacing: float = 3.6,
    adaptive_tol: float | None = 0.35,
) -> list[tuple[list[np.ndarray], str]]:
    """Extract cumulative ``(loops, fill_hex)`` bands from a ``[0, 1]`` normalized masked field."""
    if n_bands < 2:
        return []
    thrs = np.arange(1, n_bands, dtype=np.float64) / n_bands
    all_loops = pad_and_contour_levels(
        scalar_norm_masked,
        thrs,
        crop,
        min_perimeter=min_perimeter,
        spacing=spacing,
        adaptive_tol=adaptive_tol,
    )
    return [(lps, color_fn(k / (n_bands - 1))) for k, lps in enumerate(all_loops, start=1) if lps]


def scalar_bands_svg(
    base_d: str,
    base_color: str,
    bands: list[tuple[list[np.ndarray], str]],
    grid: ContourGrid,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
) -> list[str]:
    """Emit base silhouette fill + cumulative colored scalar band ``<path>`` lines."""
    paths = [f'      <path d="{base_d}" fill="{base_color}"/>']
    for loops, col in bands:
        d = combined_path_d(loops, grid, scale, cx, cy, canvas_w, canvas_h)
        if d:
            paths.append(f'      <path d="{d}" fill="{col}"/>')
    return paths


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
    # Tight 2-cell dilation + exact stacked-alpha formula 1 - (1 - total)^(1/n)
    near = dilate_mask_2d(mask, 2)
    inv_s = np.where(near, 1.0 - shade_field, np.float32(-1.0))
    hi_s = np.where(near, shade_field, np.float32(-1.0))
    n_dark = 9 if surface_style == "smooth" else 6
    dark_layer_op = 1.0 - (1.0 - dark_total) ** (1.0 / n_dark)
    shadow_loops = pad_and_contour_levels(
        inv_s, np.linspace(0.24, 0.84, n_dark), crop, min_perimeter=min_perimeter, spacing=spacing
    )
    shadow_bands: list[tuple[list[np.ndarray], float]] = [(lps, dark_layer_op) for lps in shadow_loops if lps]
    n_hi = 5 if surface_style == "smooth" else 3
    hi_layer_op = 1.0 - (1.0 - hi_total) ** (1.0 / n_hi)
    hi_loops = pad_and_contour_levels(
        hi_s, np.linspace(0.60, 0.92, n_hi), crop, min_perimeter=min_perimeter, spacing=spacing
    )
    highlight_bands: list[tuple[list[np.ndarray], float]] = [(lps, hi_layer_op) for lps in hi_loops if lps]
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
    ]
    if outline_width > 0:
        lines.extend(
            [
                f'  <g opacity="{opacity:.3f}">',
                f'    <g clip-path="url(#{clip_id})" fill-rule="evenodd" stroke="none">',
                *inner_paths,
                "    </g>",
                outline_path_svg(d_outer, outline_width, outline_color),
                "  </g>",
            ]
        )
    else:
        # Single compositing group (eliminates redundant offscreen buffer pass in resvg!)
        lines.extend(
            [
                f'  <g opacity="{opacity:.3f}" clip-path="url(#{clip_id})" fill-rule="evenodd" stroke="none">',
                *inner_paths,
                "  </g>",
            ]
        )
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
    fixed_range: tuple[float, float] | None = (0.24, 0.94),
    z_depth: float | None = None,
    voxel_pos: np.ndarray | None = None,
    shaded: bool = True,
) -> LobeContour2D | None:
    """Extract an outer silhouette and optional matte-satin shading bands from a :class:`CubeRaycast2D`."""
    if not rc.hit.any():
        return None
    rc_crop = crop_nonzero_grid(rc.hit, pad=pad) or CropWindow(0, rc.resolution, 0, rc.resolution, rc.resolution)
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
    if n_rings <= 1:
        return [LobeContour2D(loops=outer_loops, phase="pos", z_depth=z_depth)]
    upper = schematic_upper_density(dens_cube, isovalue) if upper_dens is None else upper_dens
    n_r = n_rings
    if isovalue > 0.0 and upper > isovalue:
        thresholds = np.geomspace(isovalue, upper, n_r)
    elif upper > isovalue:
        thresholds = np.linspace(isovalue, upper, n_r)
    else:
        return [LobeContour2D(loops=outer_loops, phase="pos", z_depth=z_depth)]
    layers = [LobeContour2D(loops=outer_loops, phase="pos", z_depth=z_depth)]
    for lps in pad_and_contour_levels(dens_max_sm, thresholds[1:], crop, min_perimeter=8.0, spacing=3.0):
        if lps:
            layers.append(LobeContour2D(loops=lps, phase="pos", z_depth=z_depth))
    return layers


def _contour_levels_padded(
    padded: np.ndarray,
    thresholds: np.ndarray,
    crop: CropWindow,
    *,
    min_perimeter: float = 8.0,
    spacing: float = 3.0,
    adaptive_tol: float | None = 0.35,
) -> list[list[np.ndarray]]:
    """Extract, resample, and simplify closed iso-contours for sorted *thresholds* in one pass."""
    raw_by_level = _marching_squares_levels_chained(padded, thresholds)
    max_seg = max(spacing * 3.5, 12.0)
    results: list[list[np.ndarray]] = []
    for raw in raw_by_level:
        if not raw:
            results.append([])
            continue
        mapped = crop.map_loops([lp - 1.0 for lp in raw])
        out_lps: list[np.ndarray] = []
        for lp in mapped:
            rs = _resample_loop_core(lp, spacing, min_perimeter=min_perimeter)
            if rs is not None:
                if adaptive_tol is not None and adaptive_tol > 0:
                    out_lps.append(simplify_loop(rs, tol=adaptive_tol, max_segment=max_seg))
                else:
                    out_lps.append(rs)
        results.append(out_lps)
    return results


def pad_and_contour_levels(
    field: np.ndarray,
    thresholds: np.ndarray | list[float],
    crop: CropWindow,
    *,
    min_perimeter: float = 8.0,
    spacing: float = 3.0,
    adaptive_tol: float | None = 0.35,
) -> list[list[np.ndarray]]:
    """Extract guaranteed-closed iso-contours for *thresholds* with a single pad and grid pass."""
    thrs = np.asarray(thresholds, dtype=np.float64)
    if thrs.size == 0 or field.size == 0:
        return [[] for _ in range(thrs.size)]
    order: np.ndarray | None = None
    if thrs.size > 1 and not bool(np.all(thrs[:-1] <= thrs[1:])):
        order = np.argsort(thrs, kind="mergesort")
        thrs_s = thrs[order]
    else:
        thrs_s = thrs
    min_thr = float(thrs_s[0])
    pad_val = min_thr - max(1.0, abs(min_thr) * 1e-3)
    if np.isnan(field).any():
        work = np.where(np.isnan(field), field.dtype.type(pad_val), field)
    else:
        work = field
    if float(work.max()) < min_thr:
        return [[] for _ in range(thrs.size)]
    padded = np.pad(work, 1, mode="constant", constant_values=pad_val)
    res_s = _contour_levels_padded(
        padded,
        thrs_s,
        crop,
        min_perimeter=min_perimeter,
        spacing=spacing,
        adaptive_tol=adaptive_tol,
    )
    if order is None:
        return res_s
    out: list[list[np.ndarray]] = [[] for _ in range(thrs.size)]
    for sorted_i, orig_i in enumerate(order.tolist()):
        out[orig_i] = res_s[sorted_i]
    return out


def pad_and_contour(
    field: np.ndarray,
    threshold: float,
    crop: CropWindow,
    *,
    min_perimeter: float = 8.0,
    spacing: float = 3.0,
    adaptive_tol: float | None = 0.35,
) -> list[np.ndarray]:
    """Extract guaranteed-closed iso-contours by padding *field* below *threshold*."""
    return pad_and_contour_levels(
        field,
        np.array([float(threshold)], dtype=np.float64),
        crop,
        min_perimeter=min_perimeter,
        spacing=spacing,
        adaptive_tol=adaptive_tol,
    )[0]


def extract_shaded_bands(
    light_field: np.ndarray,
    mask: np.ndarray,
    crop: CropWindow,
    *,
    n_bands: int = 9,
    min_perimeter: float = 6.0,
    spacing: float = 3.0,
    fixed_range: tuple[float, float] | None = (0.24, 0.94),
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
    thresholds = lo + (np.arange(1, n_bands, dtype=np.float64) / n_bands) * (hi - lo)
    all_loops = pad_and_contour_levels(
        lf_work,
        thresholds,
        crop,
        min_perimeter=min_perimeter,
        spacing=spacing,
    )
    return [(lps, idx / (n_bands - 1)) for idx, lps in enumerate(all_loops, start=1) if lps]


def raycast_effective_z(rc: CubeRaycast2D, atom_pos: np.ndarray | None) -> float:
    """Resolve a single-surface painter's-algorithm z from exact raycast ``z_front`` vs atoms.

    Uses the exact camera-space front crossing ``rc.z_front(x, y)`` at each overlapping
    atom's projected ``(x, y)`` with no heuristic thresholds:
    - Enclosing surfaces and front-facing pockets (no overlapping atom has ``z > z_front``)
      drain in front of all overlapping atoms (``max(z_front) + eps``).
    - Back-facing pockets (all overlapping atoms have ``z > z_front``) drain behind them.
    - Internal cavities (atoms both in front and behind) drain at ``rc.z_mid`` between them.
    """
    if atom_pos is None or len(atom_pos) == 0 or not rc.hit.any():
        return rc.z_mid
    res = rc.resolution
    dx = (rc.x_max - rc.x_min) / max(res - 1, 1)
    dy = (rc.y_max - rc.y_min) / max(res - 1, 1)
    if dx <= 0.0 or dy <= 0.0:
        return rc.z_mid
    col = np.rint((atom_pos[:, 0] - rc.x_min) / dx).astype(np.intp)
    row = np.rint((atom_pos[:, 1] - rc.y_min) / dy).astype(np.intp)
    in_box = (row >= 0) & (row < res) & (col >= 0) & (col < res)
    if not in_box.any():
        return rc.z_mid
    idx = np.flatnonzero(in_box)
    hit_m = rc.hit[row[idx], col[idx]]
    if not hit_m.any():
        return rc.z_mid
    idx = idx[hit_m]
    zf = rc.z_front[row[idx], col[idx]].astype(np.float64)
    az = atom_pos[idx, 2]
    valid = np.isfinite(zf)
    if not valid.any():
        return rc.z_mid
    zf, az = zf[valid], az[valid]
    in_front = az > zf
    if not in_front.any():
        return float(np.nanmax(rc.z_front[rc.hit])) + 1e-3
    upper = float(az[in_front].min())
    behind = ~in_front
    if not behind.any():
        return min(rc.z_mid, upper - 1e-3)
    lower = float(az[behind].max())
    if lower < upper:
        return float(np.clip(rc.z_mid, lower + 1e-3, upper - 1e-3))
    return rc.z_mid


def lobe_effective_z(
    lobe: LobeContour2D,
    atom_pos: np.ndarray,
    atom_radii: np.ndarray,
) -> float:
    """Compute a single effective z for a 3D lobe via per-atom 2D occlusion constraints.

    Shared by MO and NCI depth-interleaved surfaces so tilted sheets and lobes
    sit on the physically correct side of every overlapping atom whenever a
    single painter's-algorithm z-slot can satisfy all overlapping atoms.
    """
    if lobe.voxel_pos is None or len(atom_pos) == 0:
        return lobe.z_depth

    vox = lobe.voxel_pos
    lower = -np.inf  # effective_z must be >= lower (lobe drains AFTER these atoms)
    upper = np.inf  # effective_z must be <= upper (lobe drains BEFORE these atoms)
    n_overlap = 0

    lx_min, ly_min = float(vox[:, 0].min()), float(vox[:, 1].min())
    lx_max, ly_max = float(vox[:, 0].max()), float(vox[:, 1].max())

    for ai in range(len(atom_pos)):
        ax, ay, az = atom_pos[ai]
        ar = max(float(atom_radii[ai]), 0.25)
        if ax + ar < lx_min or ax - ar > lx_max:
            continue
        if ay + ar < ly_min or ay - ar > ly_max:
            continue
        dx = vox[:, 0] - ax
        dy = vox[:, 1] - ay
        overlap = (dx * dx + dy * dy) < (ar * ar)
        if not overlap.any():
            continue
        local_z = float(vox[overlap, 2].mean())
        n_overlap += 1
        if local_z > az:
            lower = max(lower, float(az))
        elif az < upper:
            upper = float(az)

    if n_overlap == 0:
        return lobe.z_depth
    if upper > lower:
        lo_c = lower + 1e-3 if np.isfinite(lower) else -np.inf
        hi_c = upper - 1e-3 if np.isfinite(upper) else np.inf
        if lo_c <= hi_c:
            return float(np.clip(lobe.z_depth, lo_c, hi_c))
        return float(0.5 * (lower + upper))
    return float(lower + 1e-6)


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
            stroke_attr = f' stroke="{outline_color}" stroke-width="{outline_width:.2f}" stroke-linejoin="round"'
        else:
            stroke_attr = ' stroke="none"'
        return [
            f'  <g opacity="{opacity:.3f}">',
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
    """Cropped slice of a 2D raycast grid and its mapping back to full grid space."""

    r0: int
    r1: int
    c0: int
    c1: int
    res: int

    def slice_of(self, grid: np.ndarray) -> np.ndarray:
        """Return the cropped sub-array of *grid*."""
        return grid[self.r0 : self.r1, self.c0 : self.c1]

    def map_loops(self, loops: list[np.ndarray]) -> list[np.ndarray]:
        """Map cropped-grid marching-squares loops into full grid coordinates."""
        offset = np.array([self.r0, self.c0])
        return [loop + offset for loop in loops]


def crop_nonzero_grid(grid: np.ndarray, *, pad: int) -> CropWindow | None:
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
        res=n_rows,
    )

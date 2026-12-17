"""Shared contour extraction infrastructure for surface modules."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple, Protocol, runtime_checkable

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from xyzrender.cube import BOHR_TO_ANG, CubeData, active_box_3d, unravel_flat_3d

if TYPE_CHECKING:
    from collections.abc import Callable

    import networkx as nx

    from xyzrender.raycast import CubeRaycast2D
    from xyzrender.types import RenderConfig, SurfaceCache
    from xyzrender.utils import RigidTransform

# Shared key-light direction (top-left-front, matching atom sphere gradients)
LIGHT_DIR: np.ndarray = np.array([-0.50, 0.55, 0.67], dtype=float)
LIGHT_DIR = LIGHT_DIR / np.linalg.norm(LIGHT_DIR)

SHADED_STYLES: frozenset[str] = frozenset({"banded", "smooth"})
FLAT_STYLES: frozenset[str] = frozenset({"flat", "creased"})
WIREFRAME_STYLES: frozenset[str] = frozenset({"mesh", "contour", "dot"})
DEFAULT_CREASED_OUTLINE_WIDTH: float = 1.5
DEFAULT_BANDED_COUNT: int = 9
DEFAULT_SMOOTH_COUNT: int = 18
_CLIP_SEQ = itertools.count(1)


def next_clip_id(prefix: str = "sclip") -> str:
    """Return a process-unique SVG ``<clipPath>`` ID with *prefix*."""
    return f"{prefix}_{next(_CLIP_SEQ)}"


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
    # Interior occlusion creases (populated when surface_style == "creased")
    crease_lines: list[np.ndarray] = field(default_factory=list)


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


class CatmullRomControls(NamedTuple):
    """Catmull-Rom cubic Bezier control-point coordinate arrays."""

    p1x: np.ndarray
    p1y: np.ndarray
    cp1x: np.ndarray
    cp1y: np.ndarray
    cp2x: np.ndarray
    cp2y: np.ndarray
    p2x: np.ndarray
    p2y: np.ndarray


@dataclass(frozen=True, slots=True)
class ScalarShadeBands:
    """Extracted scalar property bands and optional neutral matte shading bands."""

    base_color: str
    prop_bands: list[tuple[list[np.ndarray], str]]
    shadow_bands: list[tuple[list[np.ndarray], float]]
    highlight_bands: list[tuple[list[np.ndarray], float]]
    scalar_norm: np.ndarray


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
    cache: SurfaceCache,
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
    if cache.fixed_bounds is not None:
        return rot, atom_centroid, target_centroid, cache.fixed_bounds
    if cache.bounding_radius is None:
        pos_list = cache.mo_lobe_pos or cache.nci_lobe_pos
        if pos_list:
            pts = np.vstack(pos_list)
            r_max = float(np.linalg.norm(pts - atom_centroid, axis=1).max()) * 1.08 + 0.35
        else:
            corners = cube_corners_ang(cube)
            r_max = float(np.linalg.norm(corners - atom_centroid, axis=1).max())
            r_max = r_max + r_max * 0.01 + 1e-9
        cache.bounding_radius = r_max
    r = cache.bounding_radius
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
    m = np.asarray(mask, dtype=bool)
    box = active_box_3d(m, pad=0)
    if box is None:
        return []
    i0, i1, j0, j1, k0, k1 = box
    _, n2, n3 = m.shape
    s1, s2 = n2 * n3, n3
    sub = m[i0:i1, j0:j1, k0:k1]
    l1, l2, l3 = sub.shape
    ps2 = l3 + 2
    ps1 = (l2 + 2) * ps2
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
    padded = np.zeros((l1 + 2, l2 + 2, l3 + 2), dtype=np.uint8)
    padded[1:-1, 1:-1, 1:-1] = sub
    seeds = np.flatnonzero(padded).tolist()
    buf = bytearray(padded.ravel())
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
            pi, pj, pk = unravel_flat_3d(cp, (l1 + 2, l2 + 2, l3 + 2))
            comps.append((pi - 1 + i0) * s1 + (pj - 1 + j0) * s2 + (pk - 1 + k0))
    return comps


def voxel_positions_ang(cube: CubeData, flat_indices: np.ndarray) -> np.ndarray:
    """Compute 3D Angstrom coordinates only for *flat_indices* (avoids full-grid allocation)."""
    if flat_indices.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    ijk = np.column_stack(unravel_flat_3d(flat_indices, cube.grid_shape)).astype(np.float64, copy=False)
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
    return seg_idx, eid_a, eid_b, ra, ca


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
        _, eid_a, eid_b, ra, ca = _extract_ms_segments(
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
    seg_idx, eid_a, eid_b, ra, ca = _extract_ms_segments(ar, ac, a0, a1, a2, a3, acase, athr, ny, nx)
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


# ---------------------------------------------------------------------------
# Gaussian smoothing + bilinear upsampling
# ---------------------------------------------------------------------------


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
) -> CatmullRomControls:
    """Compute Catmull-Rom cubic Bezier control-point arrays."""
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
    return CatmullRomControls(p1x, p1y, cp1x, cp1y, cp2x, cp2y, p2x, p2y)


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
    kernel = _gaussian_kernel_1d(float(sigma), "<f8")
    padded = np.pad(values, kernel.size // 2, mode="edge")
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
                unit_crop = CropWindow(0, work.shape[0], 0, work.shape[1], 0)
                for lps in pad_and_contour_levels(
                    work,
                    thresholds,
                    unit_crop,
                    min_perimeter=min_perimeter,
                    spacing=1.5,
                    adaptive_tol=None,
                ):
                    iso_loops.extend(lp + crop_offset for lp in lps)

    # --- Warped grid lines clipped to surface ---
    if n_lines > 0:
        h_lines = _warped_scan_lines(work, isovalue, n_lines, axis=0, warp=warp)
        v_lines = _warped_scan_lines(work, isovalue, n_lines, axis=1, warp=warp)
        grid_lines = [pts + crop_offset for pts in h_lines + v_lines]
    else:
        grid_lines = []

    return iso_loops, grid_lines


def normalize_scalar_field(field: np.ndarray, vmin: float, vmax: float) -> tuple[np.ndarray, bool]:
    """Scale-invariantly normalize *field* onto ``[0, 1]``; return ``(norm_f32, is_constant)``."""
    v0, v1 = float(vmin), float(vmax)
    span = v1 - v0
    scale = max(abs(v0), abs(v1))
    if span <= max(float(np.finfo(np.float32).tiny), 1e-6 * scale):
        return np.full_like(field, np.float32(0.5), dtype=np.float32), True
    norm = np.clip((field.astype(np.float64) - v0) / span, 0.0, 1.0).astype(np.float32)
    return norm, False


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


def depth_crease_jump(span_ang: float) -> float:
    """Scale depth-jump threshold smoothly from small molecules (~1.8 Å) to large complexes (~3.8 Å)."""
    return max(1.8, min(3.8, 0.044 * span_ang))


def _rdp_open(pts: np.ndarray, tol: float = 0.55) -> np.ndarray:
    """Ramer-Douglas-Peucker simplification for an open 2D polyline."""
    if len(pts) <= 2:
        return pts
    start, end = pts[0], pts[-1]
    vec = end - start
    norm = float(np.hypot(vec[0], vec[1]))
    if norm < 1e-9:
        dists = np.hypot(pts[:, 0] - start[0], pts[:, 1] - start[1])
    else:
        dists = np.abs(vec[0] * (pts[:, 1] - start[1]) - vec[1] * (pts[:, 0] - start[0])) / norm
    idx = int(np.argmax(dists))
    if dists[idx] > tol:
        return np.vstack([_rdp_open(pts[: idx + 1], tol)[:-1], _rdp_open(pts[idx:], tol)])
    return np.vstack([pts[0:1], pts[-1:]])


def extract_depth_creases(
    z_front: np.ndarray,
    hit_mask: np.ndarray,
    crop: CropWindow,
    *,
    dz_jump: float = 2.4,
    min_arc: float = 8.5,
) -> list[np.ndarray]:
    """Trace 1-pixel thinned foreground occlusion creases via directional NMS + hysteresis."""
    valid = np.asarray(hit_mask, dtype=bool) & np.isfinite(z_front)
    if int(valid.sum()) < 25:
        return []
    dz_lo = 0.62 * dz_jump
    z = np.where(valid, z_front, np.float32(0.0))
    h, w = valid.shape
    drop = np.zeros((h, w), dtype=np.float32)
    best_dr = np.zeros((h, w), dtype=np.int8)
    best_dc = np.zeros((h, w), dtype=np.int8)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ra, rb = slice(max(0, -dr), h - max(0, dr)), slice(max(0, dr), h - max(0, -dr))
        ca, cb = slice(max(0, -dc), w - max(0, dc)), slice(max(0, dc), w - max(0, -dc))
        d = np.where(valid[ra, ca] & valid[rb, cb], z[ra, ca] - z[rb, cb], np.float32(0.0))
        better = d > drop[ra, ca]
        drop[ra, ca] = np.where(better, d, drop[ra, ca])
        best_dr[ra, ca] = np.where(better, np.int8(dr), best_dr[ra, ca])
        best_dc[ra, ca] = np.where(better, np.int8(dc), best_dc[ra, ca])

    # Erode 2 px from outer silhouette so interior creases never double-trace the perimeter
    interior = valid.copy()
    for _ in range(2):
        interior[0, :] = interior[-1, :] = interior[:, 0] = interior[:, -1] = False
        if h > 2 and w > 2:
            interior[1:-1, 1:-1] &= interior[:-2, 1:-1] & interior[2:, 1:-1] & interior[1:-1, :-2] & interior[1:-1, 2:]
    drop = np.where(interior, drop, np.float32(0.0))

    # 1-pixel non-maximum suppression along each pixel's jump direction
    nms = drop > dz_lo
    ys_c, xs_c = np.nonzero(nms)
    for r, c in zip(ys_c.tolist(), xs_c.tolist(), strict=True):
        dr, dc = int(best_dr[r, c]), int(best_dc[r, c])
        v = drop[r, c]
        r1, c1, r2, c2 = r + dr, c + dc, r - dr, c - dc
        if (0 <= r1 < h and 0 <= c1 < w and drop[r1, c1] > v) or (0 <= r2 < h and 0 <= c2 < w and drop[r2, c2] >= v):
            nms[r, c] = False

    # Hysteresis: keep 8-connected ridge pixels linked to at least one strong cliff (>= dz_jump)
    strong = nms & (drop >= dz_jump)
    if not strong.any():
        return []
    keep = np.zeros_like(nms)
    stack = list(zip(*np.nonzero(strong), strict=True))
    for r, c in stack:
        keep[r, c] = True
    while stack:
        r, c = stack.pop()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and nms[nr, nc] and not keep[nr, nc]:
                    keep[nr, nc] = True
                    stack.append((nr, nc))

    ys, xs = np.nonzero(keep)
    if len(ys) < 4:
        return []
    pts = set(zip(ys.tolist(), xs.tolist(), strict=True))
    nbrs = {
        (r, c): [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr or dc) and (r + dr, c + dc) in pts]
        for r, c in pts
    }
    visited: set[tuple[int, int]] = set()
    starts = [p for p, adj in nbrs.items() if len(adj) == 1] + [p for p, adj in nbrs.items() if len(adj) != 1]
    out: list[np.ndarray] = []
    for start in starts:
        if start in visited:
            continue
        chain = [start]
        visited.add(start)
        cur, prev = start, None
        while True:
            cands = [nb for nb in nbrs[cur] if nb not in visited]
            if not cands:
                break
            if prev is not None and len(cands) > 1:
                vx, vy = cur[1] - prev[1], cur[0] - prev[0]
                cands.sort(key=lambda nb: -((nb[1] - cur[1]) * vx + (nb[0] - cur[0]) * vy))
            nxt = cands[0]
            visited.add(nxt)
            chain.append(nxt)
            prev, cur = cur, nxt
        arr = np.array(chain, dtype=float)
        if len(arr) < 4 or float(np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1])).sum()) < min_arc:
            continue
        for _ in range(2):
            sm = arr.copy()
            sm[1:-1] = 0.25 * arr[:-2] + 0.50 * arr[1:-1] + 0.25 * arr[2:]
            arr = sm
        arr = _rdp_open(arr, tol=0.55)
        if len(arr) >= 2:
            out.append(arr)
    return crop.map_loops(out)


def crease_paths_svg(
    crease_lines: list[np.ndarray],
    grid: ContourGrid,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
    *,
    outline_width: float,
    outline_color: str,
    indent: str = "    ",
) -> list[str]:
    """Emit combined SVG stroke ``<path>`` for flat-surface Goodsell depth creases."""
    if not crease_lines or outline_width <= 0:
        return []
    parts = [d for ln in crease_lines if (d := open_path_to_d(ln, grid, scale, cx, cy, canvas_w, canvas_h))]
    if not parts:
        return []
    sw = outline_width * 0.78
    return [
        f'{indent}<path d="{"".join(parts)}" fill="none" stroke="{outline_color}" '
        f'stroke-width="{sw:.2f}" stroke-linecap="round" stroke-linejoin="round" opacity="0.88"/>'
    ]


def extract_scalar_and_shade(
    crop: CropWindow,
    hit_c: np.ndarray,
    sc_c: np.ndarray,
    nrm_c: np.ndarray | None,
    vmin: float,
    vmax: float,
    color_fn: Callable[[float], str],
    *,
    n_bands: int,
    surface_style: str,
    want_shade: bool,
    surface_gradient_strength: float,
    scalar_blur: float = 0.0,
    shade_blur: float = 0.9,
    band_min_perimeter: float = 6.0,
    band_spacing: float = 3.8,
    band_tol: float | None = 0.35,
    shade_min_perimeter: float = 7.0,
    shade_spacing: float = 3.8,
    extract_bands: bool = True,
    light_field: np.ndarray | None = None,
) -> ScalarShadeBands:
    """Normalize a 2D scalar field and extract colour bands + neutral matte shading."""
    sc_in = (
        gaussian_blur_2d(extrapolate_outside_mask(sc_c, hit_c, 1.5, outside_value=vmin), scalar_blur)
        if scalar_blur > 0
        else sc_c
    )
    sc_norm, is_const = normalize_scalar_field(sc_in, vmin, vmax)
    base_color = color_fn(0.5 if is_const else 0.0)
    prop_bands: list[tuple[list[np.ndarray], str]] = []
    if extract_bands and not is_const:
        prop_bands = extract_scalar_bands(
            mask_far_outside(sc_norm, hit_c, fill=-1.0),
            crop,
            n_bands,
            color_fn,
            min_perimeter=band_min_perimeter,
            spacing=band_spacing,
            adaptive_tol=band_tol,
        )
    rim_bands: list[tuple[list[np.ndarray], float]] = []
    spec_bands: list[tuple[list[np.ndarray], float]] = []
    if want_shade:
        lf = (
            light_field
            if light_field is not None
            else (
                half_lambert_field(nrm_c, hit_c, extrap_sigma=1.4, blur_sigma=shade_blur) if nrm_c is not None else None
            )
        )
        if lf is not None:
            rim_bands, spec_bands = extract_neutral_shade_bands(
                lf,
                hit_c,
                crop,
                surface_style=surface_style,
                surface_gradient_strength=surface_gradient_strength,
                min_perimeter=shade_min_perimeter,
                spacing=shade_spacing,
            )
    return ScalarShadeBands(
        base_color=base_color,
        prop_bands=prop_bands,
        shadow_bands=rim_bands,
        highlight_bands=spec_bands,
        scalar_norm=sc_norm,
    )


def render_scalar_bands_svg(
    d_outer: str,
    clip_id: str,
    opacity: float,
    base_color: str,
    prop_bands: list[tuple[list[np.ndarray], str]],
    shadow_bands: list[tuple[list[np.ndarray], float]],
    highlight_bands: list[tuple[list[np.ndarray], float]],
    grid: ContourGrid,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
    *,
    outline_width: float = 0.0,
    outline_color: str = "#000000",
    crease_lines: list[np.ndarray] | None = None,
    stroke_prop_bands: bool = False,
) -> list[str]:
    """Emit clipped scalar-property + neutral-shade SVG bands with optional outline & depth creases."""
    inner = scalar_bands_svg(d_outer, base_color, prop_bands, grid, scale, cx, cy, canvas_w, canvas_h)
    inner.extend(neutral_shade_svg(shadow_bands, highlight_bands, grid, scale, cx, cy, canvas_w, canvas_h))
    if stroke_prop_bands and outline_width > 0 and prop_bands:
        seam_w = outline_width * 0.85
        for loops, _ in prop_bands:
            d_b = combined_path_d(loops, grid, scale, cx, cy, canvas_w, canvas_h)
            if d_b:
                inner.append(
                    f'      <path d="{d_b}" fill="none" stroke="{outline_color}" '
                    f'stroke-width="{seam_w:.2f}" stroke-linejoin="round"/>'
                )
    if crease_lines and outline_width > 0:
        inner.extend(
            crease_paths_svg(
                crease_lines,
                grid,
                scale,
                cx,
                cy,
                canvas_w,
                canvas_h,
                outline_width=outline_width,
                outline_color=outline_color,
                indent="      ",
            )
        )
    return render_clipped_bands_svg(
        d_outer,
        clip_id,
        opacity,
        inner,
        outline_width=outline_width,
        outline_color=outline_color,
    )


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
    elif surface_style == "creased":
        span = max(rc.x_max - rc.x_min, rc.y_max - rc.y_min)
        lobe.crease_lines = extract_depth_creases(
            rc_crop.slice_of(rc.z_front), hit_c, rc_crop, dz_jump=depth_crease_jump(span)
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
    if isovalue > 0.0 and upper > isovalue:
        thresholds = np.geomspace(isovalue, upper, n_rings)
    elif upper > isovalue:
        thresholds = np.linspace(isovalue, upper, n_rings)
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
        cid = clip_id or next_clip_id("sclip")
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

    if surface_style in ("schematic", *FLAT_STYLES, *SHADED_STYLES):
        if outline_width > 0:
            stroke_attr = f' stroke="{outline_color}" stroke-width="{outline_width:.2f}" stroke-linejoin="round"'
        else:
            stroke_attr = ' stroke="none"'
        lines = [
            f'  <g opacity="{opacity:.3f}">',
            f'    <path d="{d_all}" fill="{fill_color}" fill-rule="evenodd"{stroke_attr}/>',
        ]
        if surface_style == "creased" and outline_width > 0 and lobe.crease_lines:
            lines.extend(
                crease_paths_svg(
                    lobe.crease_lines,
                    grid,
                    scale,
                    cx,
                    cy,
                    canvas_w,
                    canvas_h,
                    outline_width=outline_width,
                    outline_color=outline_color,
                )
            )
        lines.append("  </g>")
        return lines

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

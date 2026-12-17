"""VDW interlocking-spheres silhouette.

Using the approach by David Meijer, github.com/moltools/cinemol.git.

For each atom we sample points around its outline (a circle perpendicular
to the view), drop the ones hidden by neighbouring spheres, and take the
2D hull of what remains.  Where two spheres overlap, the cut is sampled
once and added to both polygons so they meet on identical vertices.
Only clusters of overlapping atoms run through this path; isolated atoms
return None and the caller draws a plain circle.
"""

from __future__ import annotations

import numpy as np

from xyzrender.hull import _convex_hull_2d

_ARC_POINTS = 32  # samples per pairwise intersection circle
_FORWARD_OFFSETS: tuple[tuple[int, int, int], ...] = tuple(
    (dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) > (0, 0, 0)
)


_PERIMETER_CACHE: dict[int, np.ndarray] = {}


def _perimeter_unit(n: int) -> np.ndarray:
    """``n`` unit-circle points in the z=0 plane, shape (n, 3)."""
    pts = _PERIMETER_CACHE.get(n)
    if pts is None:
        thetas = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        pts = np.column_stack((np.cos(thetas), np.sin(thetas), np.zeros(n)))
        _PERIMETER_CACHE[n] = pts
    return pts


def _intersection_circles(
    c_a: np.ndarray,
    r_a: np.ndarray,
    c_b: np.ndarray,
    r_b: np.ndarray,
    n_arc: int = _ARC_POINTS,
) -> np.ndarray:
    """Intersection-circle points for P sphere pairs at once, shape (P, n_arc, 3).

    Pairs the caller already filtered to actually-intersecting (so no per-pair
    early-exit needed); numerically degenerate pairs collapse to a point.
    """
    d_vec = c_b - c_a  # (P, 3)
    d = np.linalg.norm(d_vec, axis=1)  # (P,)
    d_safe = np.where(d > 1e-9, d, 1.0)
    a = (d * d + r_a * r_a - r_b * r_b) / (2.0 * d_safe)
    h = np.sqrt(np.maximum(r_a * r_a - a * a, 0.0))
    normal = d_vec / d_safe[:, None]  # (P, 3)
    # Pick a helper axis not parallel to each normal (vectorised).
    helper = np.where(np.abs(normal[:, 2:3]) < 0.9, np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    u = np.cross(normal, helper)
    u_norm = np.linalg.norm(u, axis=1, keepdims=True)
    u = np.where(u_norm > 1e-12, u / np.maximum(u_norm, 1e-12), 0.0)
    v = np.cross(normal, u)
    centre = c_a + a[:, None] * normal  # (P, 3)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_arc, endpoint=False)
    cos_t = np.cos(thetas)[None, :, None]  # (1, n_arc, 1)
    sin_t = np.sin(thetas)[None, :, None]
    return centre[:, None, :] + h[:, None, None] * (cos_t * u[:, None, :] + sin_t * v[:, None, :])


def compute_interlock_polygons(
    centers_3d: np.ndarray,
    radii_3d: np.ndarray,
    *,
    samples: int = 64,
    min_clip_fraction: float = 0.03,
) -> list[np.ndarray | None]:
    """Per-atom convex, nondegenerate (K, 2) xy polygons, or ``None`` for circles."""
    n = centers_3d.shape[0]
    out: list[np.ndarray | None] = [None] * n
    if n < 2:
        return out

    max_r = float(radii_3d.max())
    if max_r <= 0.0:
        return out

    # 3D uniform spatial-hash cell list (cell size = 2 * max_r): every 3D-overlapping
    # pair lies in the same cell or one of the 13 forward half-space neighbour cells.
    cell_size = 2.0 * max_r
    origin = centers_3d.min(axis=0)
    cell_idx = np.floor((centers_3d - origin) / cell_size).astype(np.int64)
    cells: dict[tuple[int, int, int], list[int]] = {}
    for atom_idx, (r, key) in enumerate(
        zip(
            radii_3d.tolist(),
            zip(cell_idx[:, 0].tolist(), cell_idx[:, 1].tolist(), cell_idx[:, 2].tolist(), strict=True),
            strict=True,
        )
    ):
        if r > 0.0:
            cells.setdefault(key, []).append(atom_idx)

    atom_nbrs: list[list[int]] = [[] for _ in range(n)]
    inter_a: list[int] = []
    inter_b: list[int] = []

    def _record_pairs(a_ids: np.ndarray, b_ids: np.ndarray, d_sq: np.ndarray, r_a: np.ndarray, r_b: np.ndarray) -> None:
        r_sum_sq = (r_a + r_b) ** 2
        ov = d_sq < r_sum_sq
        if not ov.any():
            return
        r_diff_sq = (r_a - r_b) ** 2
        inter = ov & (d_sq > np.maximum(r_diff_sq, 1e-18))
        ov_a = a_ids[ov].tolist()
        ov_b = b_ids[ov].tolist()
        for a, b in zip(ov_a, ov_b, strict=True):
            atom_nbrs[a].append(b)
            atom_nbrs[b].append(a)
        if inter.any():
            inter_a.extend(a_ids[inter].tolist())
            inter_b.extend(b_ids[inter].tolist())

    for key, idxs in cells.items():
        arr_a = np.asarray(idxs, dtype=np.intp)
        ca = centers_3d[arr_a]
        ra = radii_3d[arr_a]
        if len(idxs) > 1:
            ii, jj = np.triu_indices(len(idxs), k=1)
            diff = ca[ii] - ca[jj]
            _record_pairs(arr_a[ii], arr_a[jj], np.einsum("ij,ij->i", diff, diff), ra[ii], ra[jj])
        kx, ky, kz = key
        for dx, dy, dz in _FORWARD_OFFSETS:
            nbr_idxs = cells.get((kx + dx, ky + dy, kz + dz))
            if nbr_idxs is None:
                continue
            arr_b = np.asarray(nbr_idxs, dtype=np.intp)
            cb = centers_3d[arr_b]
            rb = radii_3d[arr_b]
            diff = ca[:, None, :] - cb[None, :, :]
            d_sq = np.einsum("ijk,ijk->ij", diff, diff)
            ii, jj = np.nonzero(d_sq < (ra[:, None] + rb[None, :]) ** 2)
            if ii.size:
                _record_pairs(arr_a[ii], arr_b[jj], d_sq[ii, jj], ra[ii], rb[jj])

    if not any(atom_nbrs):
        return out

    atom_arcs: list[list[np.ndarray]] = [[] for _ in range(n)]
    if inter_a:
        ia = np.asarray(inter_a, dtype=np.intp)
        ib = np.asarray(inter_b, dtype=np.intp)
        for a_idx, b_idx, arc in zip(
            inter_a,
            inter_b,
            _intersection_circles(centers_3d[ia], radii_3d[ia], centers_3d[ib], radii_3d[ib]),
            strict=True,
        ):
            atom_arcs[a_idx].append(arc)
            atom_arcs[b_idx].append(arc)

    perim = _perimeter_unit(samples)  # (S, 3)

    for atom_idx, nbrs in enumerate(atom_nbrs):
        if not nbrs:
            continue
        sil = centers_3d[atom_idx] + perim * radii_3d[atom_idx]  # (S, 3) screen-stable perimeter

        arcs = atom_arcs[atom_idx]
        pts = np.concatenate([sil, *arcs], axis=0) if arcs else sil

        nbr_arr = np.asarray(nbrs, dtype=np.intp)
        others_c = centers_3d[nbr_arr]
        others_r = radii_3d[nbr_arr]
        eps = 1e-6 * float(radii_3d[atom_idx])
        others_r_eps_sq = (others_r - eps) ** 2
        diff = sil[:, None, :] - others_c[None, :, :]
        d_perim_sq = np.einsum("ijk,ijk->ij", diff, diff)
        perim_inside = (d_perim_sq < others_r_eps_sq[None, :]).any(axis=1)
        # Skip atoms whose clipped arc is too small to distinguish from a
        # plain circle — the polygon path is much more expensive.
        if perim_inside.sum() < min_clip_fraction * len(sil):
            continue
        if arcs:
            arc_pts = pts[len(sil) :]
            diff_a = arc_pts[:, None, :] - others_c[None, :, :]
            d_arc_sq = np.einsum("ijk,ijk->ij", diff_a, diff_a)
            arc_inside = (d_arc_sq < others_r_eps_sq[None, :]).any(axis=1)
            inside_any = np.concatenate([perim_inside, arc_inside])
        else:
            inside_any = perim_inside
        visible = pts[~inside_any]

        if visible.shape[0] < 3:
            continue
        hull_idx = _convex_hull_2d(visible[:, :2])
        if hull_idx.size < 3:
            continue
        out[atom_idx] = visible[hull_idx][:, :2]

    return out

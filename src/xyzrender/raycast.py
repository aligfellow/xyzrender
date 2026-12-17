"""3D volumetric DDA ray-casting for cube isosurfaces and multi-lobe surfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from xyzrender.cube import BOHR_TO_ANG, CubeData, active_box_3d, unravel_flat_3d
from xyzrender.utils import transform_points

if TYPE_CHECKING:
    from collections.abc import Callable

    from xyzrender.types import SurfaceCache


def _as_f32_flat(vol: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Return contiguous float32 ravelled view and 3D shape of *vol*."""
    vol32 = vol if (vol.dtype == np.float32 and vol.flags.c_contiguous) else np.ascontiguousarray(vol, dtype=np.float32)
    return vol32.ravel(), (vol32.shape[0], vol32.shape[1], vol32.shape[2])


def _trilinear_cell(
    vshape: tuple[int, int, int],
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Clamp fractional ``(u, v, w)`` indices to ``[0, n - 1]`` and return cell base/offsets."""
    n1, n2, n3 = vshape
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
    return i0 * s0 + j0 * s1 + k0, du, dv, dw, s0, s1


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
    vflat, vshape = _as_f32_flat(cube.grid_data)
    if vshape[0] < 2 or vshape[1] < 2 or vshape[2] < 2:
        return np.full_like(u, np.float32(vflat[0]) if vflat.size else np.float32(0.0), dtype=np.float32)
    base, du, dv, dw, s0, s1 = _trilinear_cell(vshape, u, v, w)
    c00 = vflat[base] + (vflat[base + 1] - vflat[base]) * dw
    c01 = vflat[base + s1] + (vflat[base + s1 + 1] - vflat[base + s1]) * dw
    c10 = vflat[base + s0] + (vflat[base + s0 + 1] - vflat[base + s0]) * dw
    c11 = vflat[base + s0 + s1] + (vflat[base + s0 + s1 + 1] - vflat[base + s0 + s1]) * dw
    c0 = c00 + (c01 - c00) * dv
    c1 = c10 + (c11 - c10) * dv
    return c0 + (c1 - c0) * du


@dataclass(frozen=True)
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
    base, lu, lv, lw, s0, s1 = _trilinear_cell(vshape, u, v, w)
    omu, omv, omw = np.float32(1.0) - lu, np.float32(1.0) - lv, np.float32(1.0) - lw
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


class _RayCamera(NamedTuple):
    rot: np.ndarray
    atom_centroid: np.ndarray
    target_centroid: np.ndarray
    inv_steps: np.ndarray
    mat: np.ndarray
    offset: np.ndarray


class RayGrid(NamedTuple):
    """Isotropic square 2D ray-casting grid in Angstrom camera coordinates."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    span: float
    xs: np.ndarray
    ys: np.ndarray


def _cube_voxel_affine(
    cube: CubeData,
    r_mat: np.ndarray,
    ac: np.ndarray,
    tc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build ``(inv_steps, mat, offset)`` mapping camera Angstroms to fractional *cube* voxel coords."""
    inv_steps = np.linalg.inv(cube.steps)
    mat = ((r_mat @ inv_steps) / BOHR_TO_ANG).astype(np.float32)
    offset = (((ac - tc @ r_mat) / BOHR_TO_ANG - cube.origin) @ inv_steps).astype(np.float32)
    return inv_steps, mat, offset


def _setup_ray_camera(
    cube: CubeData,
    rot: np.ndarray | None,
    atom_centroid: np.ndarray | None,
    target_centroid: np.ndarray | None,
) -> _RayCamera:
    """Normalize camera pose and build Angstrom-camera -> cube-voxel affine transform."""
    if rot is None:
        r_mat = np.eye(3, dtype=float)
        ac = np.zeros(3, dtype=float)
        tc = np.zeros(3, dtype=float)
    else:
        r_mat = np.asarray(rot, dtype=float)
        ac = np.zeros(3, dtype=float) if atom_centroid is None else np.asarray(atom_centroid, dtype=float)
        tc = np.zeros(3, dtype=float) if target_centroid is None else np.asarray(target_centroid, dtype=float)
    inv_steps, mat, offset = _cube_voxel_affine(cube, r_mat, ac, tc)
    return _RayCamera(r_mat, ac, tc, inv_steps, mat, offset)


def square_ray_grid(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    res: int,
) -> RayGrid:
    """Expand XY bounds into an isotropic square grid and return axis coordinates."""
    cx, cy = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
    span = max(x_max - x_min, y_max - y_min, 1e-6)
    half = 0.5 * span
    x0, x1, y0, y1 = cx - half, cx + half, cy - half, cy + half
    return RayGrid(
        x0, x1, y0, y1, span, np.linspace(x0, x1, res, dtype=np.float32), np.linspace(y0, y1, res, dtype=np.float32)
    )


_UNIT_CELL_OFFSETS = np.array(
    [[a, b, c] for a in (-0.5, 0.5) for b in (-0.5, 0.5) for c in (-0.5, 0.5)], dtype=np.float64
)


def _cell_bounding_radius(steps: np.ndarray) -> float:
    """Return exact Euclidean half-diagonal (in Angstrom) of one parallelepiped cube voxel."""
    return float(np.linalg.norm(_UNIT_CELL_OFFSETS @ steps, axis=1).max()) * BOHR_TO_ANG


def _any_corner_mask(above: np.ndarray) -> np.ndarray:
    """Return 3D cell mask where at least one of the 8 cell corners is True."""
    return (
        above[:-1, :-1, :-1]
        | above[1:, :-1, :-1]
        | above[:-1, 1:, :-1]
        | above[1:, 1:, :-1]
        | above[:-1, :-1, 1:]
        | above[1:, :-1, 1:]
        | above[:-1, 1:, 1:]
        | above[1:, 1:, 1:]
    )


def _dilate_3d_26_inplace(m: np.ndarray) -> np.ndarray:
    """26-connected 1-voxel 3D dilation via ping-pong over *m* and one scratch buffer.

    Mutates *m* (leaving it safe to reuse as scratch) and returns the dilated mask.
    """
    buf = np.empty_like(m)
    np.copyto(buf, m)
    buf[1:] |= m[:-1]
    buf[:-1] |= m[1:]
    np.copyto(m, buf)
    m[:, 1:] |= buf[:, :-1]
    m[:, :-1] |= buf[:, 1:]
    np.copyto(buf, m)
    buf[:, :, 1:] |= m[:, :, :-1]
    buf[:, :, :-1] |= m[:, :, 1:]
    return buf


def _outer_shell_3d_buf(m: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Write 6-connected outer boundary cells of *m* into pre-allocated *out*."""
    np.copyto(out, m)
    if min(m.shape) >= 3:
        out[1:-1, 1:-1, 1:-1] &= ~(
            m[:-2, 1:-1, 1:-1]
            & m[2:, 1:-1, 1:-1]
            & m[1:-1, :-2, 1:-1]
            & m[1:-1, 2:, 1:-1]
            & m[1:-1, 1:-1, :-2]
            & m[1:-1, 1:-1, 2:]
        )
    return out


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


@dataclass(frozen=True, slots=True)
class _ActiveIsosurfaceCells:
    active_flat: np.ndarray
    lo: tuple[int, int, int]
    hi: tuple[int, int, int]
    corners_ang: np.ndarray
    surf_centers: np.ndarray
    cell_radius: float


def _get_isosurface_active_cells(
    cube: CubeData,
    isovalue: float,
    *,
    cache: SurfaceCache | None = None,
) -> _ActiveIsosurfaceCells | None:
    """Return active-cell mask, AABB corners, and surface-shell centers for ``cube >= isovalue``."""
    key = (cube.grid_shape, float(isovalue))
    if cache is not None and key in cache.active_cells:
        return cache.active_cells[key]

    vflat, vshape = _as_f32_flat(cube.grid_data)
    if vshape[0] < 2 or vshape[1] < 2 or vshape[2] < 2:
        return None
    vol32 = vflat.reshape(vshape)
    above_v = vol32 >= np.float32(isovalue)
    full_act = _any_corner_mask(above_v)
    del above_v
    result: _ActiveIsosurfaceCells | None = None
    if full_act.any():
        # Include 1-voxel 26-connected halo so max_val stays continuous across isovalue.
        dil_act = _dilate_3d_26_inplace(full_act)
        box = active_box_3d(dil_act, pad=0)
        if box is not None:
            li0, hi0, li1, hi1, li2, hi2 = box
            if li0 < hi0 and li1 < hi1 and li2 < hi2:
                sub = dil_act[li0:hi0, li1:hi1, li2:hi2]
                ca_flat = np.ascontiguousarray(sub).ravel()
                corners_ijk = np.array(
                    [[i, j, k] for i in (li0, hi0) for j in (li1, hi1) for k in (li2, hi2)], dtype=float
                )
                corners_ang = (cube.origin + corners_ijk @ cube.steps) * BOHR_TO_ANG
                corners_ang.flags.writeable = False
                shell = _outer_shell_3d_buf(sub, full_act[li0:hi0, li1:hi1, li2:hi2])
                s_ijk = np.argwhere(shell)
                del dil_act, full_act
                if s_ijk.size > 0:
                    s_ijk[:, 0] += li0
                    s_ijk[:, 1] += li1
                    s_ijk[:, 2] += li2
                    surf_centers = ((cube.origin + (s_ijk + 0.5) @ cube.steps) * BOHR_TO_ANG).astype(np.float32)
                else:
                    surf_centers = np.empty((0, 3), dtype=np.float32)
                surf_centers.flags.writeable = False
                r_cell = _cell_bounding_radius(cube.steps)
                result = _ActiveIsosurfaceCells(
                    active_flat=ca_flat,
                    lo=(li0, li1, li2),
                    hi=(hi0, hi1, hi2),
                    corners_ang=corners_ang,
                    surf_centers=surf_centers,
                    cell_radius=r_cell,
                )
    if cache is not None:
        cache.active_cells[key] = result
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
    cache: SurfaceCache | None = None,
) -> CubeRaycast2D | None:
    """March orthographic rays front-to-back through a 3D cube via exact active-cell 3D DDA."""
    active_info = _get_isosurface_active_cells(dens_cube, isovalue, cache=cache)
    if active_info is None:
        return None
    ca_flat = active_info.active_flat
    li0, li1, li2 = active_info.lo
    hi0, hi1, hi2 = active_info.hi
    corners_ang = active_info.corners_ang
    surf_centers = active_info.surf_centers
    r_cell = active_info.cell_radius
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
            _, mat_e, off_e = _cube_voxel_affine(esp_cube, r_mat, ac, tc)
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


@dataclass(frozen=True)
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

    lobe_id_3d = lobe_id_flat.reshape(vshape)
    surf_ijk_parts: list[np.ndarray] = []
    surf_offsets = np.zeros(n_lobes + 1, dtype=np.int32)
    off = 0
    for lid, fidx in enumerate(lobe_indices):
        if fidx.size == 0 or nx_c == 0 or ny_c == 0 or nz_c == 0:
            surf_offsets[lid + 1] = off
            continue
        lobe_id_flat[fidx] = lid
        ai, aj, ak = unravel_flat_3d(fidx, vshape)
        # Expand cell box by 1 voxel for the 26-connected continuous silhouette halo.
        lo0, lo1, lo2 = max(0, int(ai.min()) - 2), max(0, int(aj.min()) - 2), max(0, int(ak.min()) - 2)
        hi0, hi1, hi2 = min(nx_c, int(ai.max()) + 2), min(ny_c, int(aj.max()) + 2), min(nz_c, int(ak.max()) + 2)
        if lo0 >= hi0 or lo1 >= hi1 or lo2 >= hi2:
            surf_offsets[lid + 1] = off
            continue
        valid_lobe[lid] = True
        lobe_lo[lid] = (lo0, lo1, lo2)
        lobe_hi[lid] = (hi0, hi1, hi2)
        corners_ijk[lid] = [[i, j, k] for i in (lo0, hi0) for j in (lo1, hi1) for k in (lo2, hi2)]
        sub_v = lobe_id_3d[lo0 : hi0 + 1, lo1 : hi1 + 1, lo2 : hi2 + 1] == lid
        any_ab = _any_corner_mask(sub_v)
        any_dil = _dilate_3d_26_inplace(any_ab)
        cur = cell_owner[lo0:hi0, lo1:hi1, lo2:hi2]
        cell_owner[lo0:hi0, lo1:hi1, lo2:hi2] = np.where(any_dil, np.where((cur == -1) | (cur == lid), lid, -2), cur)
        s_loc = np.argwhere(_outer_shell_3d_buf(any_dil, any_ab))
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
    scalar_cube: CubeData | None = None,
    compute_normals: bool = True,
    full_max: bool = False,
) -> list[CubeRaycast2D | None]:
    """Ray-cast all connected cube lobes simultaneously via the shared exact 3D DDA engine."""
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

    esp_r = np.zeros(cursor, dtype=np.float32) if scalar_cube is not None else None
    if scalar_cube is not None and esp_r is not None and hit_r.any():
        zf_h = zf_r[hit_r]
        same_grid = np.allclose(scalar_cube.origin, cube.origin) and np.allclose(scalar_cube.steps, cube.steps)
        if same_grid:
            us = u0[hit_r] + du_dz * zf_h
            vs = v0[hit_r] + dv_dz * zf_h
            ws = w0[hit_r] + dw_dz * zf_h
        else:
            _, mat_s, off_s = _cube_voxel_affine(scalar_cube, r_mat, ac, tc)
            px_h, py_h = px_r[hit_r], py_r[hit_r]
            us = px_h * mat_s[0, 0] + py_h * mat_s[1, 0] + zf_h * mat_s[2, 0] + off_s[0]
            vs = px_h * mat_s[0, 1] + py_h * mat_s[1, 1] + zf_h * mat_s[2, 1] + off_s[1]
            ws = px_h * mat_s[0, 2] + py_h * mat_s[1, 2] + zf_h * mat_s[2, 2] + off_s[2]
        esp_r[hit_r] = sample_cube_trilinear(scalar_cube, us, vs, ws)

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

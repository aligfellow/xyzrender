"""Tests for cube I/O, binary/EDT transforms, coarse refinement, marching squares, and contour primitives."""

from __future__ import annotations

from dataclasses import dataclass
from io import StringIO

import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view

from tests.conftest import STRUCTURES, make_cube, make_graph
from xyzrender.api import render
from xyzrender.contours import (
    CropWindow,
    LobeContour2D,
    _marching_squares_levels_chained,
    extract_depth_creases,
    extract_mesh_geometry,
    extract_neutral_shade_bands,
    extract_shaded_bands,
    gaussian_blur_2d,
    half_lambert_field,
    lobe_effective_z,
    open_path_to_d,
    pad_and_contour,
    pad_and_contour_levels,
    render_lobe_svg,
    simplify_loop,
)
from xyzrender.cube import (
    BOHR_TO_ANG,
    _read_cube_values,
    active_box_3d,
    active_box_from_field,
    crop_cube_to_world_box,
    cube_corners_ang,
    cube_frame_bounds,
    edt_3d,
    is_binary_grid,
    parse_cube,
    prepare_cube,
    prepare_nci_cubes,
    refine_coarse_cube,
    slice_cube,
    smooth_binary_cube,
    voxel_positions_ang,
)
from xyzrender.cube_surfaces import find_3d_lobes
from xyzrender.raycast import _get_isosurface_active_cells
from xyzrender.types import Molecule, SurfaceCache
from xyzrender.utils import RigidTransform

# ---------------------------------------------------------------------------
# Marching squares, contour extraction, simplification & shading bands
# ---------------------------------------------------------------------------


def _circle_grid(radius: float = 3.0, size: int = 20) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size]
    return radius**2 - ((x - size / 2) ** 2 + (y - size / 2) ** 2)


def test_pad_and_contour_circle_empty_and_tiny():
    grid = _circle_grid()
    crop = CropWindow(0, grid.shape[0], 0, grid.shape[1], grid.shape[0])
    loops = pad_and_contour(grid, 0.0, crop, min_perimeter=2.0, adaptive_tol=None)
    assert len(loops) == 1
    assert len(loops[0]) >= 8

    assert pad_and_contour(np.zeros((10, 10)), 1.0, CropWindow(0, 10, 0, 10, 10)) == []
    assert _marching_squares_levels_chained(np.ones((5, 5)), np.array([0.5])) == [[]]
    assert _marching_squares_levels_chained(np.array([[1.0]]), np.array([0.5])) == [[]]


def test_marching_squares_steps_saddles_and_float32_closure():
    """Vectorized marching squares closes step, saddle, and noisy float32 loops cleanly."""
    for arr in (
        np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
        np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]),
        np.array([[0.0, 0.0], [0.0, 1.0]]),
    ):
        assert len(_marching_squares_levels_chained(np.pad(arr, 1, constant_values=-1.0), np.array([0.5]))[0]) == 1

    # Case 5 & Case 10 saddles (center=0.5: 0.6 -> 2 loops, 0.4 -> 1 loop)
    g5 = np.array(
        [[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32
    )
    g10 = np.array(
        [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32
    )
    for arr in (g5, g10):
        assert len(_marching_squares_levels_chained(arr, np.array([0.6]))[0]) == 2
        assert len(_marching_squares_levels_chained(arr, np.array([0.4]))[0]) == 1

    # Shared horizontal/vertical edges in float32 must never split loops
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:60, 0:60]
    base = np.exp(-((xx - 30.0) ** 2 + (yy - 30.0) ** 2) / 140.0).astype(np.float32)
    for thr in np.linspace(0.05, 0.85, 25):
        field = np.pad(base + rng.normal(0.0, 1e-4, base.shape).astype(np.float32), 1, constant_values=-1.0)
        loops = _marching_squares_levels_chained(field, np.array([float(thr)]))[0]
        assert len(loops) >= 1
        for lp in loops:
            assert len(lp) >= 3
            assert float(np.linalg.norm(lp[0] - lp[-1])) < 1.5


def test_crop_window_and_pad_and_contour_levels_edge_cases():
    """CropWindow maps cropped contours back to world coordinates; unsorted/NaN/empty levels stay safe."""
    proj_res = 21
    crop = CropWindow(r0=5, r1=15, c0=4, c1=14, res=proj_res)
    yy, xx = np.mgrid[0:proj_res, 0:proj_res]
    grid = np.exp(-((xx - 8.5) ** 2 + (yy - 9.5) ** 2) / 4.0)
    loops = pad_and_contour(crop.slice_of(grid), 0.5, crop, min_perimeter=2.0, spacing=1.0, adaptive_tol=None)
    assert len(loops) == 1
    world_x = (loops[0][:, 1] / (crop.res - 1)) * 20.0
    world_y = (loops[0][:, 0] / (crop.res - 1)) * 20.0
    np.testing.assert_allclose([world_x.mean(), world_y.mean()], [8.5, 9.5], atol=0.1)

    field = np.zeros((12, 12), dtype=np.float32)
    field[3:9, 3:9] = 1.0
    field[5:7, 5:7] = 2.0
    crop12 = CropWindow(0, 12, 0, 12, 12)
    unsorted = pad_and_contour_levels(field, [1.5, 0.5, float("nan")], crop12, min_perimeter=2.0)
    assert len(unsorted) == 3
    assert unsorted[0]
    assert unsorted[1]
    assert unsorted[2] == []
    assert pad_and_contour_levels(np.empty((0, 0), dtype=np.float32), [0.5], crop12) == [[]]


def test_simplify_loop_bisects_collinear_edges_and_preserves_hairpin():
    """simplify_loop bisects long edges cleanly and retains far hairpin apices."""
    side = np.linspace(0.0, 40.0, 41)
    sq = np.vstack(
        [
            np.column_stack([np.zeros(40), side[:-1]]),
            np.column_stack([side[:-1], np.full(40, 40.0)]),
            np.column_stack([np.full(40, 40.0), side[:0:-1]]),
            np.column_stack([side[:0:-1], np.zeros(40)]),
        ]
    )
    assert len(simplify_loop(sq, tol=0.55, max_segment=12.0)) <= 24

    hairpin = np.array([[0.0, 0.0], [10.0, 0.0], [0.01, 0.05], [0.0, 0.0]])
    assert float(simplify_loop(hairpin, tol=0.5)[:, 0].max()) > 9.0


def test_shaded_neutral_bands_depth_creases_and_lobe_effective_z():
    """Shading bands, neutral flat-patch bands, occlusion depth creases, and lobe_effective_z invariants."""
    crop = CropWindow(0, 40, 0, 40, 40)

    # 1. Flat front patch emits zero spurious neutral shade loops
    mask_sq = np.zeros((40, 40), dtype=bool)
    mask_sq[15:25, 15:25] = True
    nrms = np.zeros((40, 40, 3), dtype=np.float32)
    nrms[:, :, 2] = 1.0
    shade = half_lambert_field(nrms, mask_sq, extrap_sigma=1.4, blur_sigma=1.0)
    sh_b, _ = extract_neutral_shade_bands(shade, mask_sq, crop, surface_style="banded", surface_gradient_strength=1.25)
    assert sh_b == []

    # 2. surface_bands=2 places threshold at midpoint (never collapsing 0.90-peak dome to 0 bands)
    yy, xx = np.mgrid[0:40, 0:40]
    r2 = (xx - 20.0) ** 2 + (yy - 20.0) ** 2
    lf = np.clip(0.90 - 0.55 * (r2 / 144.0), 0.25, 0.90).astype(np.float32)
    assert len(extract_shaded_bands(lf, r2 <= 12.0**2, crop, n_bands=2, fixed_range=(0.24, 0.94))) == 1

    # 3. Depth step produces interior crease chains; smooth ramp produces none
    mask_big = np.zeros((40, 40), dtype=bool)
    mask_big[4:36, 4:36] = True
    z_step = np.broadcast_to(np.where(np.arange(40)[None, :] < 20, 4.0, 0.0).astype(np.float32), (40, 40)).copy()
    creases = extract_depth_creases(z_step, mask_big, crop, dz_jump=1.5)
    assert len(creases) >= 1
    assert all(ch.ndim == 2 and ch.shape[1] == 2 and len(ch) >= 2 for ch in creases)
    z_smooth = np.broadcast_to(np.linspace(0.0, 2.0, 40, dtype=np.float32)[None, :], (40, 40)).copy()
    assert extract_depth_creases(z_smooth, mask_big, crop, dz_jump=1.5) == []

    # 4. MO lobe_effective_z preserves relative order of front lobes sharing an atom
    lobe_far = LobeContour2D(loops=[], phase="pos", z_depth=1.0, voxel_pos=np.array([[0.0, 0.0, 1.0]]))
    lobe_near = LobeContour2D(loops=[], phase="pos", z_depth=3.0, voxel_pos=np.array([[0.0, 0.0, 3.0]]))
    z_far = lobe_effective_z(lobe_far, np.array([[0.0, 0.0, 0.0]]), np.array([1.0]))
    z_near = lobe_effective_z(lobe_near, np.array([[0.0, 0.0, 0.0]]), np.array([1.0]))
    assert z_near > z_far > 0.0


@dataclass
class _Grid2D:
    resolution: int = 41
    x_min: float = -4.0
    x_max: float = 4.0
    y_min: float = -4.0
    y_max: float = 4.0


def test_extract_mesh_geometry_open_path_and_lobe_svg_styles():
    """extract_mesh_geometry, open_path_to_d, and render_lobe_svg cover schematic/contour/mesh/dot modes."""
    yy, xx = np.mgrid[0:41, 0:41]
    field = np.exp(-((xx - 20.0) ** 2 + (yy - 20.0) ** 2) / 50.0)
    loops = pad_and_contour(field, 0.3, CropWindow(0, 41, 0, 41, 41), min_perimeter=4.0, adaptive_tol=None)
    iso_loops, grid_lines = extract_mesh_geometry(field, 0.3, np.zeros(2), n_iso_levels=4, n_lines=6)
    assert iso_loops
    assert grid_lines

    # Border-touching field still yields closed contour rings (no open border chords)
    corner_field = np.exp(-((xx - 2.0) ** 2 + (yy - 2.0) ** 2) / 40.0)
    corner_loops, _ = extract_mesh_geometry(corner_field, 0.2, np.zeros(2), n_iso_levels=3, n_lines=0)
    assert corner_loops
    assert all(float(np.linalg.norm(lp[0] - lp[-1])) < 2.5 for lp in corner_loops)

    grid = _Grid2D()
    open_d = open_path_to_d(grid_lines[0], grid, 20.0, 0.0, 0.0, 200, 200)
    assert open_d is not None
    assert open_d.startswith("M")
    assert not open_d.endswith(("Z", "z"))

    lobe = LobeContour2D(loops=loops, phase="pos", z_depth=0.0, mesh_iso_loops=iso_loops, mesh_grid_lines=grid_lines)
    solid = "\n".join(render_lobe_svg(lobe, grid, "#3366cc", 0.7, 20.0, 0.0, 0.0, 200, 200, surface_style="schematic"))
    assert solid.count("<path ") == 1
    assert 'fill="#3366cc"' in solid
    assert 'stroke="none"' in solid
    solid_out = "\n".join(
        render_lobe_svg(
            lobe, grid, "#3366cc", 0.7, 20.0, 0.0, 0.0, 200, 200, surface_style="schematic", outline_width=1.2
        )
    )
    assert 'stroke="#000000" stroke-width="1.20"' in solid_out

    contour_paths = [
        ln
        for ln in render_lobe_svg(lobe, grid, "#3366cc", 0.7, 20.0, 0.0, 0.0, 200, 200, surface_style="contour")
        if "<path " in ln
    ]
    assert len(contour_paths) == 1 + len(iso_loops)
    assert all('fill="none"' in ln and 'z"' in ln and "stroke-dasharray=" not in ln for ln in contour_paths)

    mesh_paths = [
        ln
        for ln in render_lobe_svg(lobe, grid, "#3366cc", 0.7, 20.0, 0.0, 0.0, 200, 200, surface_style="mesh")
        if "<path " in ln
    ]
    assert len(mesh_paths) == 1 + len(grid_lines)
    assert 'z"' in mesh_paths[0]
    assert all('fill="none"' in ln and 'z"' not in ln for ln in mesh_paths[1:])

    dot_paths = [
        ln
        for ln in render_lobe_svg(lobe, grid, "#3366cc", 0.7, 20.0, 0.0, 0.0, 200, 200, surface_style="dot")
        if "<path " in ln
    ]
    assert len(dot_paths) == 1 + len(iso_loops)
    assert all('fill="none"' in ln and "stroke-dasharray=" in ln and 'stroke-linecap="round"' in ln for ln in dot_paths)


def test_gaussian_blur_2d_matches_edge_padded_reference():
    """Fast zero-np.pad gaussian_blur_2d matches edge-padded reference exactly."""
    arr = np.random.default_rng(7).random((19, 23), dtype=np.float32)
    got = gaussian_blur_2d(arr, 1.1)
    size = int(4 * 1.1 + 0.5) * 2 + 1
    kx = np.arange(size, dtype=np.float64) - size // 2
    k = np.exp(-0.5 * (kx / 1.1) ** 2)
    k = (k / k.sum()).astype(np.float32)
    pad = size // 2
    ref = sliding_window_view(np.pad(arr, ((0, 0), (pad, pad)), mode="edge"), size, axis=1) @ k
    ref = sliding_window_view(np.pad(ref, ((pad, pad), (0, 0)), mode="edge"), size, axis=0) @ k
    np.testing.assert_allclose(got, ref, atol=1e-6)


# ---------------------------------------------------------------------------
# Cube I/O, coordinates, 3D lobes, EDT, binary smoothing, refinement & cache
# ---------------------------------------------------------------------------


def test_find_3d_lobes_positive_bipolar_and_empty():
    g = np.zeros((10, 10, 10))
    g[1:4, 1:4, 1:4] = 1.0
    g[6:9, 6:9, 6:9] = 1.0
    assert len([lb for lb in find_3d_lobes(g, isovalue=0.5) if lb.phase == "pos"]) == 2
    g[6:9, 6:9, 6:9] = -1.0
    assert {lb.phase for lb in find_3d_lobes(g, isovalue=0.5)} == {"pos", "neg"}
    assert find_3d_lobes(np.zeros((5, 5, 5)), isovalue=0.5) == []


def test_cube_corners_and_voxel_positions_ang():
    """cube_corners_ang and voxel_positions_ang match origin + ijk @ steps on orthogonal and oblique grids."""
    cube = make_cube(np.zeros((3, 3, 3)), step=1.0, atoms=())
    corners = cube_corners_ang(cube)
    assert corners.shape == (8, 3)
    assert np.allclose(corners[0], [0.0, 0.0, 0.0])
    assert np.allclose(corners[-1], np.array([2.0, 2.0, 2.0]) * BOHR_TO_ANG)

    oblique = make_cube(
        np.zeros((7, 9, 11), dtype=np.float32),
        origin=(-1.5, -2.0, -1.0),
        steps=np.array([[0.3, 0.05, 0.0], [0.0, 0.25, 0.02], [0.01, 0.0, 0.4]]),
        atoms=[("C", (0.0, 0.0, 0.0))],
    )
    ii, jj, kk = np.meshgrid(np.arange(7), np.arange(9), np.arange(11), indexing="ij")
    full = (oblique.origin + np.column_stack((ii.ravel(), jj.ravel(), kk.ravel())) @ oblique.steps) * BOHR_TO_ANG
    corners = full.reshape(7, 9, 11, 3)[::6, ::8, ::10].reshape(8, 3)
    np.testing.assert_allclose(cube_corners_ang(oblique), corners)
    idx = np.array([0, 17, 123, 512, full.shape[0] - 1], dtype=np.intp)
    np.testing.assert_allclose(voxel_positions_ang(oblique, idx), full[idx], atol=1e-5)
    assert voxel_positions_ang(oblique, np.empty(0, dtype=np.intp)).shape == (0, 3)


def test_cube_frame_bounds_follow_the_target_without_refitting():
    cube = make_cube(np.zeros((2, 2, 2)), atoms=())
    cache = SurfaceCache()
    source = np.array([3.0, 1.0, 0.0])
    target = np.array([-2.0, 4.0, 0.0])
    base = cube_frame_bounds(cube, RigidTransform(np.eye(3), source, np.zeros(3)), cache)
    moved = cube_frame_bounds(cube, RigidTransform(np.eye(3), source, target), cache)
    np.testing.assert_allclose(np.subtract(moved, base), np.repeat(target[:2], 2))
    assert base[1] > np.linalg.norm(source)


@pytest.mark.parametrize(("kwargs", "message"), [({"origin": (1, 0, 0)}, "origin"), ({"step": 0.51}, "step vectors")])
def test_paired_cube_alignment_is_checked_even_for_empty_fields(kwargs, message):
    grid = np.zeros((3, 3, 3))
    with pytest.raises(ValueError, match=message):
        prepare_nci_cubes(make_cube(grid), make_cube(grid, **kwargs), 0.05, low_field=False)


@pytest.mark.parametrize("low_field", [False, True])
def test_paired_cube_cutoff_masks_voxels_inside_the_active_box(low_field):
    grad = make_cube(np.full((4, 4, 4), 0.1 if low_field else 0.5), step=0.25)
    dens = make_cube(np.zeros(grad.grid_shape), step=0.25)
    dens.grid_data[1, 1, 1:3] = [-0.1, 0.1]
    field, density = prepare_nci_cubes(grad, dens, 0.3, low_field=low_field, dens_cutoff=0.05)

    expected = np.full(grad.grid_shape, 0.5)
    expected[1, 1, 1:3] = 0.0
    np.testing.assert_allclose(field.grid_data, expected)
    np.testing.assert_allclose(density.grid_data[1, 1, 1:3], [-0.1, 0.1])


def test_parse_cube_synthetic_angstrom_and_mismatch(tmp_path):
    """parse_cube parses MO indices, Angstrom negative voxel counts, and rejects truncated data."""
    cube_file = tmp_path / "test.cube"
    cube_file.write_text(
        "title\ncomment\n -1   0.0  0.0  0.0\n  2   1.0  0.0  0.0\n  2   0.0  1.0  0.0\n  2   0.0  0.0  1.0\n"
        "  6   6.0   0.0  0.0  0.0\n    1   42\n 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8\n"
    )
    cube = parse_cube(cube_file)
    assert cube.atoms == [("C", (0.0, 0.0, 0.0))]
    assert cube.grid_shape == (2, 2, 2)
    assert cube.mo_index == 42
    assert np.isclose(cube.grid_data[0, 0, 0], 0.1)
    assert np.isclose(cube.grid_data[1, 1, 1], 0.8)

    for signs in ((-2, 2, 2), (-2, -2, 2), (-2, -2, -2)):
        p = tmp_path / f"ang_{signs}.cube"
        p.write_text(
            f"Angstrom\ntest\n    1 0.0 0.0 0.0\n"
            f"   {signs[0]:2d} 0.5 0.0 0.0\n   {signs[1]:2d} 0.0 0.5 0.0\n   {signs[2]:2d} 0.0 0.0 0.5\n"
            f"    1 1.0 0.0 0.0 0.0\n" + " ".join(["0.1"] * 8) + "\n"
        )
        c = parse_cube(p)
        assert c.grid_shape == (2, 2, 2)
        for ax, s in enumerate(signs):
            np.testing.assert_allclose(c.steps[ax, ax], 0.5 / BOHR_TO_ANG if s < 0 else 0.5, rtol=1e-6)

    bad = tmp_path / "truncated.cube"
    bad.write_text("c1\nc2\n1 0 0 0\n2 0.5 0 0\n2 0 0.5 0\n2 0 0 0.5\n1 1 0 0 0\n0.1 0.2 0.3\n")
    with pytest.raises(ValueError, match="Cube data count mismatch"):
        parse_cube(str(bad))


def test_binary_grid_smoothing_and_anisotropic_edt_3d():
    """is_binary_grid rejects cusps/narrow float64 ramps; smooth_binary_cube & edt_3d handle anisotropic grids."""
    cusp = np.linspace(0.0, 0.5, 1000, dtype=np.float32).reshape(10, 10, 10)
    cusp[5, 5, 5] = 1e5
    assert is_binary_grid(cusp) is False

    narrow = np.linspace(1.0, 1.0 + 1e-8, 1000, dtype=np.float64).reshape(10, 10, 10)
    assert is_binary_grid(narrow) is False

    bin_arr = np.zeros((10, 10, 10), dtype=np.float32)
    bin_arr[3:7, 3:7, 3:7] = 1.0
    assert is_binary_grid(bin_arr) is True
    bin_cube = make_cube(bin_arr, steps=np.diag([0.5, 1.0, 2.0]), atoms=())
    assert smooth_binary_cube(bin_cube, 0.0) is bin_cube
    assert smooth_binary_cube(bin_cube, 1.0) is bin_cube
    assert smooth_binary_cube(bin_cube, 0.5) is not bin_cube

    occ = np.zeros((70, 9, 7), dtype=bool)
    occ[12, 4, 3] = True
    sx, sy, sz = 0.4, 0.9, 1.7
    dist = edt_3d(occ, (sx, sy, sz))
    ii, jj, kk = np.indices(occ.shape)
    exact = np.sqrt(((ii - 12) * sx) ** 2 + ((jj - 4) * sy) ** 2 + ((kk - 3) * sz) ** 2)
    assert float(np.max(np.abs(dist - exact))) < 1e-4


def test_refine_coarse_cube_accuracy_cap_and_cache():
    """refine_coarse_cube refines only coarse axes with exact cubic accuracy and operation-scoped caching."""
    fine = make_cube(np.ones((6, 6, 6), dtype=np.float32), steps=np.diag([0.30, 0.35, 0.40]))
    assert refine_coarse_cube(fine) is fine

    xs, ys, zs = np.arange(8, dtype=np.float32), np.arange(5, dtype=np.float32), np.arange(6, dtype=np.float32)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    data = (0.05 * xx**3 - 0.3 * xx**2 + 1.2 * xx + 0.4 * yy + 0.25 * zz**2 - 0.5 * zz + 2.0).astype(np.float32)
    coarse = make_cube(data, origin=(-1.0, -1.0, -1.0), steps=np.diag([0.60, 0.30, 0.50]))
    refined = refine_coarse_cube(coarse)
    assert refined.grid_shape == (15, 5, 11)
    np.testing.assert_allclose(np.diag(refined.steps), [0.30, 0.30, 0.25])
    np.testing.assert_allclose(refined.grid_data[0::2, :, 0::2], data, atol=1e-6)

    xr = np.arange(15, dtype=np.float32) * 0.5
    zr = np.arange(11, dtype=np.float32) * 0.5
    xxr, yyr, zzr = np.meshgrid(xr, ys, zr, indexing="ij")
    expected = (0.05 * xxr**3 - 0.3 * xxr**2 + 1.2 * xxr + 0.4 * yyr + 0.25 * zzr**2 - 0.5 * zzr + 2.0).astype(
        np.float32
    )
    np.testing.assert_allclose(refined.grid_data[2:-2, :, :], expected[2:-2, :, :], atol=1e-5)

    assert refine_coarse_cube(coarse, max_voxels=500).grid_shape == (8, 5, 11)

    op_cache = SurfaceCache()
    cached_ref = refine_coarse_cube(coarse, cache=op_cache)
    assert refine_coarse_cube(coarse, cache=op_cache) is cached_ref
    coarse.grid_data[:] += 10.0
    mutated = refine_coarse_cube(coarse)
    np.testing.assert_allclose(mutated.grid_data[0::2, :, 0::2], coarse.grid_data, atol=1e-6)
    assert not np.allclose(mutated.grid_data, refined.grid_data)


def test_isosurface_active_cells_and_inplace_cube_mutation():
    """Active cells cache per operation and in-place cube.grid_data[:] mutations always render fresh."""
    tmp = make_cube(np.ones((5, 5, 5), dtype=np.float32), step=0.3)
    op_cache = SurfaceCache()
    res1 = _get_isosurface_active_cells(tmp, 0.5, cache=op_cache)
    assert res1 is not None
    assert _get_isosurface_active_cells(tmp, 0.5, cache=op_cache) is res1
    tmp.grid_data[:] = 0.0
    assert _get_isosurface_active_cells(tmp, 0.5) is None

    def _sphere_field(cx: float, *, binary: bool) -> np.ndarray:
        ax = np.linspace(-3.0, 3.0, 13, dtype=np.float32)
        xx, yy, zz = np.meshgrid(ax, ax, ax, indexing="ij")
        r2 = (xx - cx) ** 2 + yy**2 + zz**2
        return (r2 <= 1.2**2).astype(np.float32) if binary else np.exp(-r2 / 1.0).astype(np.float32)

    for binary in (False, True):
        cube = make_cube(
            _sphere_field(-1.2, binary=binary), origin=(-3.0, -3.0, -3.0), step=0.5, atoms=[("C", (0.0, 0.0, 0.0))]
        )
        mol = Molecule(graph=make_graph([("C", (0.0, 0.0, 0.0), {"atomic_number": 6})]), cube_data=cube)
        svg1 = str(render(mol, cube=True, iso=0.5, orient=False))
        cube.grid_data[:] = _sphere_field(1.2, binary=binary)
        svg2 = str(render(mol, cube=True, iso=0.5, orient=False))
        assert svg1 != svg2


def test_parse_cube_streaming_chunk_boundaries_and_overflow():
    ref = parse_cube(STRUCTURES / "caffeine_dens.cube")
    body = "   \n  " + " ".join(f"{v:.6E}" for v in ref.grid_data.ravel()[:500]) + "\r\n   \t  "
    for chunk_sz in (3, 7, 13, 37):
        parsed = _read_cube_values(StringIO(body.replace(" ", "\r\n\t   ", 25)), 500, chunk_bytes=chunk_sz)
        np.testing.assert_allclose(parsed, ref.grid_data.ravel()[:500], rtol=1e-6, atol=1e-7)

    with pytest.raises(ValueError, match="Cube data count mismatch"):
        _read_cube_values(StringIO("1.0 2.0 3.0 4.0 5.0"), 4, chunk_bytes=5)
    with pytest.raises(ValueError, match=r"unmatched data|Cube data count mismatch"):
        _read_cube_values(StringIO("1.0 2.0 bad 4.0"), 4, chunk_bytes=5)


def test_active_box_cropping_spikes_oblique_and_bipolar():
    arr = np.zeros((40, 40, 40), dtype=np.float32)
    arr[2, 3, 4] = 1.0
    arr[37, 36, 35] = np.nan
    arr[18, 19, 20] = arr[19, 20, 21] = 0.8

    assert active_box_3d(np.zeros((5, 5, 5), dtype=bool)) is None
    assert active_box_from_field(arr, isovalue=0.5, pad=2, ignore_isolated=False) == (0, 22, 1, 23, 2, 24)
    box = active_box_from_field(arr, isovalue=0.5, pad=2, ignore_isolated=True)
    assert box == (16, 22, 17, 23, 18, 24)

    ob_steps = np.array([[0.35, 0.08, 0.0], [0.0, 0.35, 0.06], [0.05, 0.0, 0.35]])
    c_ob = make_cube(arr, origin=(-6.0, -5.0, -4.0), steps=ob_steps, atoms=())
    cropped = slice_cube(c_ob, box)
    assert cropped.grid_shape == (6, 6, 6)
    np.testing.assert_allclose(
        cropped.origin + np.array([2, 2, 2], dtype=float) @ cropped.steps,
        c_ob.origin + np.array([18, 19, 20], dtype=float) @ c_ob.steps,
        atol=1e-12,
    )

    aux_cropped = crop_cube_to_world_box(
        make_cube(arr + 1.0, origin=(-6.0, -5.0, -4.0), steps=ob_steps, atoms=()), cropped
    )
    assert aux_cropped.grid_shape == cropped.grid_shape
    np.testing.assert_allclose(aux_cropped.origin, cropped.origin, atol=1e-12)

    aux_far = make_cube(np.ones((8, 8, 8), dtype=np.float32), origin=(500.0, 500.0, 500.0), step=0.3, atoms=())
    assert crop_cube_to_world_box(aux_far, cropped) is aux_far

    neg_mo = np.zeros((40, 40, 40), dtype=np.float32)
    neg_mo[18:22, 18:22, 18:22] = -0.2
    neg_mo[1, 1, 1] = -0.5
    prep_neg = prepare_cube(make_cube(neg_mo, step=0.3, atoms=()), 0.05, bipolar=True)
    assert prep_neg.grid_shape == (12, 12, 12)
    assert float(prep_neg.grid_data.min()) <= -0.19

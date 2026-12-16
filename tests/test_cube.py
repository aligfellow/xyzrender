"""Tests for cube file parsing and MO math: marching squares, segment chaining, 3D lobe finding."""

from __future__ import annotations

import numpy as np

from xyzrender.contours import CropWindow, _marching_squares_levels_chained, cube_corners_ang, pad_and_contour
from xyzrender.cube import BOHR_TO_ANG, CubeData, parse_cube
from xyzrender.cube_surfaces import find_3d_lobes

# ---------------------------------------------------------------------------
# marching squares & closed contour extraction
# ---------------------------------------------------------------------------


def _circle_grid(radius: float = 3.0, size: int = 20) -> np.ndarray:
    """Create a 2D grid with a filled circle (values > 0 inside)."""
    y, x = np.mgrid[0:size, 0:size]
    cx, cy = size / 2, size / 2
    return radius**2 - ((x - cx) ** 2 + (y - cy) ** 2)


def test_pad_and_contour_circle():
    grid = _circle_grid()
    crop = CropWindow(0, grid.shape[0], 0, grid.shape[1], grid.shape[0])
    loops = pad_and_contour(grid, 0.0, crop, min_perimeter=2.0, adaptive_tol=None)
    assert len(loops) == 1
    assert len(loops[0]) >= 8


def test_pad_and_contour_empty_and_tiny():
    crop10 = CropWindow(0, 10, 0, 10, 10)
    assert pad_and_contour(np.zeros((10, 10)), 1.0, crop10) == []
    assert _marching_squares_levels_chained(np.ones((5, 5)), np.array([0.5])) == [[]]
    assert _marching_squares_levels_chained(np.array([[1.0]]), np.array([0.5])) == [[]]


# ---------------------------------------------------------------------------
# find_3d_lobes
# ---------------------------------------------------------------------------


def _two_blob_grid() -> np.ndarray:
    """Small 10x10x10 grid with two separated positive blobs."""
    g = np.zeros((10, 10, 10))
    g[1:4, 1:4, 1:4] = 1.0  # blob A at corner
    g[6:9, 6:9, 6:9] = 1.0  # blob B at opposite corner
    return g


def test_find_lobes_two_positive():
    lobes = find_3d_lobes(_two_blob_grid(), isovalue=0.5)
    pos_lobes = [lb for lb in lobes if lb.phase == "pos"]
    assert len(pos_lobes) == 2


def test_find_lobes_pos_and_neg():
    g = _two_blob_grid()
    g[6:9, 6:9, 6:9] = -1.0  # make second blob negative
    lobes = find_3d_lobes(g, isovalue=0.5)
    phases = {lb.phase for lb in lobes}
    assert phases == {"pos", "neg"}


def test_find_lobes_empty():
    g = np.zeros((5, 5, 5))
    assert find_3d_lobes(g, isovalue=0.5) == []


# ---------------------------------------------------------------------------
# cube_corners_ang
# ---------------------------------------------------------------------------


def test_cube_corners():
    cube = CubeData(
        atoms=[],
        origin=np.array([0.0, 0.0, 0.0]),
        steps=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        grid_shape=(3, 3, 3),
        grid_data=np.zeros((3, 3, 3)),
        mo_index=None,
    )
    corners = cube_corners_ang(cube)
    assert corners.shape == (8, 3)
    # Origin corner should be (0,0,0) in Angstrom
    assert np.allclose(corners[0], [0.0, 0.0, 0.0])
    # Far corner: (2,2,2) Bohr -> Angstrom
    assert np.allclose(corners[-1], np.array([2.0, 2.0, 2.0]) * BOHR_TO_ANG)


# ---------------------------------------------------------------------------
# parse_cube (synthetic file)
# ---------------------------------------------------------------------------


def test_parse_cube_synthetic(tmp_path):
    """Parse a minimal synthetic cube file with 1 atom and a 2x2x2 grid."""
    cube_file = tmp_path / "test.cube"
    cube_file.write_text(
        "title\n"
        "comment\n"
        " -1   0.0  0.0  0.0\n"
        "  2   1.0  0.0  0.0\n"
        "  2   0.0  1.0  0.0\n"
        "  2   0.0  0.0  1.0\n"
        "  6   6.0   0.0  0.0  0.0\n"
        "    1   42\n"
        " 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8\n"
    )
    cube = parse_cube(cube_file)
    assert len(cube.atoms) == 1
    assert cube.atoms[0][0] == "C"  # Z=6 -> carbon
    assert cube.grid_shape == (2, 2, 2)
    assert cube.grid_data.shape == (2, 2, 2)
    assert cube.mo_index == 42
    assert np.isclose(cube.grid_data[0, 0, 0], 0.1)
    assert np.isclose(cube.grid_data[1, 1, 1], 0.8)


def test_parse_cube_data_count_mismatch_raises_value_error(tmp_path):
    import pytest

    from xyzrender.cube import parse_cube

    bad_cube = tmp_path / "truncated.cube"
    bad_cube.write_text(
        "comment 1\n"
        "comment 2\n"
        "1 0.0 0.0 0.0\n"
        "2 0.5 0.0 0.0\n"
        "2 0.0 0.5 0.0\n"
        "2 0.0 0.0 0.5\n"
        "1 1.0 0.0 0.0 0.0\n"
        "0.1 0.2 0.3\n"
    )
    with pytest.raises(ValueError, match="Cube data count mismatch"):
        parse_cube(str(bad_cube))


def test_empty_smi_and_missing_abinit_keywords_raise_value_error(tmp_path):
    import pytest

    from xyzrender.inputs import parse_abinit_input
    from xyzrender.readers import load_molecule

    empty_smi = tmp_path / "empty.smi"
    empty_smi.write_text("\n")
    with pytest.raises(ValueError, match="Empty SMILES file"):
        load_molecule(str(empty_smi))

    bad_abinit = tmp_path / "bad.abi"
    bad_abinit.write_text("# missing natom/ntypat\nacell 5 5 5\n")
    with pytest.raises(ValueError, match="missing required"):
        parse_abinit_input(str(bad_abinit))


def test_marching_squares_even_cases():
    """Vectorized marching squares must close loops on horizontal, vertical, and corner steps."""
    # Horizontal step: top row 0, bottom row 1
    horiz = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    assert len(_marching_squares_levels_chained(np.pad(horiz, 1, constant_values=-1.0), np.array([0.5]))[0]) == 1

    # Vertical step: left col 0, right col 1
    vert = np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    assert len(_marching_squares_levels_chained(np.pad(vert, 1, constant_values=-1.0), np.array([0.5]))[0]) == 1

    # Single bottom-right corner above threshold
    corner = np.array([[0.0, 0.0], [0.0, 1.0]])
    assert len(_marching_squares_levels_chained(np.pad(corner, 1, constant_values=-1.0), np.array([0.5]))[0]) == 1


def test_crop_window_exact_world_mapping():
    """CropWindow maps cropped marching-squares coordinates back to exact world coordinates."""
    proj_res = 21  # indices 0..20 across [0.0, 20.0] -> 1.0 Å per cell
    bounds = (0.0, 20.0, 0.0, 20.0)
    r0, r1, c0, c1 = 5, 15, 4, 14  # 10x10 crop: x in [4, 13], y in [5, 14]
    crop = CropWindow(r0=r0, r1=r1, c0=c0, c1=c1, res=proj_res)

    # Interior Gaussian centered at (9.5, 8.5) -> contour centroid must sit at world (8.5, 9.5)
    yy, xx = np.mgrid[0:proj_res, 0:proj_res]
    grid = np.exp(-((xx - 8.5) ** 2 + (yy - 9.5) ** 2) / 4.0)
    loops = pad_and_contour(crop.slice_of(grid), 0.5, crop, min_perimeter=2.0, spacing=1.0, adaptive_tol=None)
    assert len(loops) == 1
    world_x = bounds[0] + (loops[0][:, 1] / (crop.res - 1)) * (bounds[1] - bounds[0])
    world_y = bounds[2] + (loops[0][:, 0] / (crop.res - 1)) * (bounds[3] - bounds[2])
    np.testing.assert_allclose([world_x.mean(), world_y.mean()], [8.5, 9.5], atol=0.1)


def test_contours_mesh_contour_dot_and_open_path_svg():
    """extract_mesh_geometry, open_path_to_d, and render_lobe_svg cover mesh/contour/dot modes."""
    from dataclasses import dataclass

    from xyzrender.contours import (
        LobeContour2D,
        extract_mesh_geometry,
        open_path_to_d,
        render_lobe_svg,
    )

    @dataclass
    class _Grid:
        resolution: int = 41
        x_min: float = -4.0
        x_max: float = 4.0
        y_min: float = -4.0
        y_max: float = 4.0

    yy, xx = np.mgrid[0:41, 0:41]
    field = np.exp(-((xx - 20.0) ** 2 + (yy - 20.0) ** 2) / 50.0)
    crop = CropWindow(0, 41, 0, 41, 41)
    loops = pad_and_contour(field, 0.3, crop, min_perimeter=4.0, adaptive_tol=None)
    iso_loops, grid_lines = extract_mesh_geometry(field, 0.3, np.zeros(2), n_iso_levels=4, n_lines=6)
    assert len(iso_loops) > 0
    assert len(grid_lines) > 0

    # Border-touching field still yields closed contour rings (no open border chords)
    corner_field = np.exp(-((xx - 2.0) ** 2 + (yy - 2.0) ** 2) / 40.0)
    corner_loops, _ = extract_mesh_geometry(corner_field, 0.2, np.zeros(2), n_iso_levels=3, n_lines=0)
    assert len(corner_loops) > 0
    for lp in corner_loops:
        assert float(np.linalg.norm(lp[0] - lp[-1])) < 2.5

    grid = _Grid()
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

    contour = render_lobe_svg(lobe, grid, "#3366cc", 0.7, 20.0, 0.0, 0.0, 200, 200, surface_style="contour")
    contour_paths = [ln for ln in contour if "<path " in ln]
    assert len(contour_paths) == 1 + len(iso_loops)
    assert all('fill="none"' in ln and 'z"' in ln and "stroke-dasharray=" not in ln for ln in contour_paths)

    mesh = render_lobe_svg(lobe, grid, "#3366cc", 0.7, 20.0, 0.0, 0.0, 200, 200, surface_style="mesh")
    mesh_paths = [ln for ln in mesh if "<path " in ln]
    assert len(mesh_paths) == 1 + len(grid_lines)
    assert 'z"' in mesh_paths[0]
    assert all('fill="none"' in ln and 'z"' not in ln for ln in mesh_paths[1:])

    dot = render_lobe_svg(lobe, grid, "#3366cc", 0.7, 20.0, 0.0, 0.0, 200, 200, surface_style="dot")
    dot_paths = [ln for ln in dot if "<path " in ln]
    assert len(dot_paths) == 1 + len(iso_loops)
    assert all('fill="none"' in ln and "stroke-dasharray=" in ln and 'stroke-linecap="round"' in ln for ln in dot_paths)


def test_voxel_positions_ang_matches_full_grid():
    """voxel_positions_ang matches exact origin + ijk @ steps on oblique cube grids."""
    from xyzrender.contours import voxel_positions_ang
    from xyzrender.cube import BOHR_TO_ANG

    cube = CubeData(
        atoms=[("C", (0.0, 0.0, 0.0))],
        origin=np.array([-1.5, -2.0, -1.0]),
        steps=np.array([[0.3, 0.05, 0.0], [0.0, 0.25, 0.02], [0.01, 0.0, 0.4]]),
        grid_shape=(7, 9, 11),
        grid_data=np.zeros((7, 9, 11), dtype=np.float32),
        mo_index=None,
    )
    n1, n2, n3 = cube.grid_shape
    ii, jj, kk = np.meshgrid(np.arange(n1), np.arange(n2), np.arange(n3), indexing="ij")
    ijk = np.column_stack((ii.ravel(), jj.ravel(), kk.ravel()))
    full = (cube.origin + ijk @ cube.steps) * BOHR_TO_ANG
    idx = np.array([0, 17, 123, 512, full.shape[0] - 1], dtype=np.intp)
    np.testing.assert_allclose(voxel_positions_ang(cube, idx), full[idx], atol=1e-5)
    assert voxel_positions_ang(cube, np.empty(0, dtype=np.intp)).shape == (0, 3)


def test_stitch_gif_mixed_opaque_and_late_transparent_frame(tmp_path):
    """_stitch_gif preserves all frames and colour/alpha fidelity on opaque and transparent inputs."""
    from io import BytesIO

    from PIL import Image

    from xyzrender.gif import _stitch_gif

    def _png(pos: int, alpha: int = 255) -> bytes:
        im = Image.new("RGBA", (32, 32), (255, 255, 255, alpha))
        im.paste((200, 40, 40, 255), (pos * 2, pos * 2, pos * 2 + 4, pos * 2 + 4))
        buf = BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()

    opaque_frames = [_png(i, alpha=255) for i in range(10)]
    out_opaque = tmp_path / "opaque.gif"
    _stitch_gif(opaque_frames, str(out_opaque), fps=10)
    with Image.open(out_opaque) as gim:
        assert getattr(gim, "n_frames", 1) == 10
        gim.seek(3)
        assert getattr(gim, "disposal_method", None) == 2

    frames = list(opaque_frames)
    frames[3] = _png(3, alpha=0)
    out = tmp_path / "mixed.gif"
    _stitch_gif(frames, str(out), fps=10)
    with Image.open(out) as gim:
        assert getattr(gim, "n_frames", 1) == 10
        gim.seek(3)
        assert getattr(gim, "disposal_method", None) == 2


def test_render_rot_frame_reused_worker_does_not_mutate_scene(tmp_path):
    """Calling _render_rot_frame repeatedly in the same worker must not accumulate rotations."""
    import pickle

    from xyzrender.api import load
    from xyzrender.appearance import bind_appearance
    from xyzrender.config import build_render_config
    from xyzrender.gif import _render_rot_frame
    from xyzrender.renderer import drawing_scene

    mol = load("examples/structures/caffeine_dens.cube")
    cfg = build_render_config({}, {})
    legend = bind_appearance(mol.graph, cfg)
    scene = drawing_scene(mol.graph, cfg, legend)
    orig_pos = np.array([d["position"] for _, d in scene.graph.nodes(data=True)], dtype=float)
    pivot = orig_pos.mean(axis=0)
    axis = np.array([0.0, 1.0, 0.0])

    # Call the same worker with the same shared scene for 0°, 90°, then 0° again
    for idx, angle in ((0, 0.0), (1, 90.0), (2, 0.0)):
        _render_rot_frame(
            (idx, angle),
            scene=scene,
            rotation_axis=axis,
            rotation_center=pivot,
            surfaces=(),
            surface_caches=(),
            spool_dir=str(tmp_path),
        )

    # Shared scene must remain unmutated, and frame 2 (0°) must match frame 0 (0°) exactly
    after_pos = np.array([d["position"] for _, d in scene.graph.nodes(data=True)], dtype=float)
    np.testing.assert_allclose(after_pos, orig_pos, atol=1e-12)
    with (tmp_path / "0.pickle").open("rb") as f0, (tmp_path / "2.pickle").open("rb") as f2:
        s0, s2 = pickle.load(f0), pickle.load(f2)
    p0 = np.array([d["position"] for _, d in s0.graph.nodes(data=True)], dtype=float)
    p2 = np.array([d["position"] for _, d in s2.graph.nodes(data=True)], dtype=float)
    np.testing.assert_allclose(p2, p0, atol=1e-12)


def test_refine_coarse_cube_accuracy_per_axis_and_gc():
    """refine_coarse_cube refines only coarse axes with exact cubic/boundary accuracy and operation-scoped caching."""
    from xyzrender.cube import refine_coarse_cube

    # Fine cube (all steps <= 0.40 Bohr): zero-copy identity fast path
    fine = CubeData(
        atoms=[("C", (0.0, 0.0, 0.0))],
        origin=np.zeros(3),
        steps=np.diag([0.30, 0.35, 0.40]),
        grid_shape=(6, 6, 6),
        grid_data=np.ones((6, 6, 6), dtype=np.float32),
        mo_index=None,
    )
    assert refine_coarse_cube(fine) is fine

    # Mixed spacing: axes 0 (0.60) and 2 (0.50) are coarse; axis 1 (0.30) stays untouched
    xs = np.arange(8, dtype=np.float32)
    ys = np.arange(5, dtype=np.float32)
    zs = np.arange(6, dtype=np.float32)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    # Quadratic in z, cubic in x, linear in y -> exact everywhere at interior & quadratic at boundaries
    data = (0.05 * xx**3 - 0.3 * xx**2 + 1.2 * xx + 0.4 * yy + 0.25 * zz**2 - 0.5 * zz + 2.0).astype(np.float32)
    coarse = CubeData(
        atoms=[("C", (0.0, 0.0, 0.0))],
        origin=np.array([-1.0, -1.0, -1.0]),
        steps=np.diag([0.60, 0.30, 0.50]),
        grid_shape=data.shape,
        grid_data=data,
        mo_index=None,
    )
    refined = refine_coarse_cube(coarse)
    assert refined.grid_shape == (15, 5, 11)
    np.testing.assert_allclose(np.diag(refined.steps), [0.30, 0.30, 0.25])
    # Exact preservation of original nodes
    np.testing.assert_allclose(refined.grid_data[0::2, :, 0::2], data, atol=1e-6)
    # Exact cubic interpolation in x interior & quadratic across all z (including boundaries)
    xr = np.arange(15, dtype=np.float32) * 0.5
    zr = np.arange(11, dtype=np.float32) * 0.5
    xxr, yyr, zzr = np.meshgrid(xr, ys, zr, indexing="ij")
    expected = (0.05 * xxr**3 - 0.3 * xxr**2 + 1.2 * xxr + 0.4 * yyr + 0.25 * zzr**2 - 0.5 * zzr + 2.0).astype(
        np.float32
    )
    np.testing.assert_allclose(refined.grid_data[2:-2, :, :], expected[2:-2, :, :], atol=1e-5)

    # Voxel ceiling selects smallest coarse axis first (axis 2: 6 -> 11 fits 8*5*11=440 <= 500, axis 0 would be 825)
    capped = refine_coarse_cube(coarse, max_voxels=500)
    assert capped.grid_shape == (8, 5, 11)

    # Operation-scoped cache hit (GIF worker reuse) vs fresh computation without cache (in-place mutation safety)
    from xyzrender.types import SurfaceCache

    op_cache = SurfaceCache()
    cached_ref = refine_coarse_cube(coarse, cache=op_cache)
    assert refine_coarse_cube(coarse, cache=op_cache) is cached_ref
    coarse.grid_data[:] += 10.0
    mutated = refine_coarse_cube(coarse)
    np.testing.assert_allclose(mutated.grid_data[0::2, :, 0::2], coarse.grid_data, atol=1e-6)
    assert not np.allclose(mutated.grid_data, refined.grid_data)


def test_coarse_nci_recompute_handles_refined_grid():
    """project_cube_surface on a coarse (>0.40 Bohr) NCI pair keeps field and dens grids compatible across frames."""
    import networkx as nx

    from xyzrender.cube_surfaces import build_nci_contours, project_cube_surface
    from xyzrender.surfaces import BoundSurface
    from xyzrender.types import NCIParams, RenderConfig, SurfaceCache
    from xyzrender.utils import RigidTransform

    n = 11
    coords = np.linspace(-2.5, 2.5, n, dtype=np.float32)
    xx, yy, zz = np.meshgrid(coords, coords, coords, indexing="ij")
    r2 = xx**2 + yy**2 + zz**2
    # High-field synthetic interaction patch (IGMH-like Gaussian peak > 0.05) + signed density
    grad_data = (0.12 * np.exp(-r2 / 1.8)).astype(np.float32)
    dens_data = (-0.03 * np.exp(-r2 / 2.5)).astype(np.float32)
    origin = np.array([-2.5, -2.5, -2.5])
    steps = np.diag([0.50, 0.50, 0.50])
    atoms = [("H", (0.0, 0.0, 0.0)), ("H", (1.2, 0.0, 0.0))]
    dens_cube = CubeData(
        atoms=atoms, origin=origin, steps=steps, grid_shape=(n, n, n), grid_data=dens_data, mo_index=None
    )
    grad_cube = CubeData(
        atoms=atoms, origin=origin, steps=steps, grid_shape=(n, n, n), grid_data=grad_data, mo_index=None
    )

    params = NCIParams(isovalue=0.04, color_mode="mapped")
    static = build_nci_contours(grad_cube, dens_cube, params, iso_was_explicit=True)
    assert static.lobes

    g = nx.Graph()
    g.add_node(0, symbol="H", position=(0.0, 0.0, 0.0))
    g.add_node(1, symbol="H", position=(1.2, 0.0, 0.0))
    cfg = RenderConfig(auto_orient=False)
    surf = BoundSurface(
        params=params,
        pose=RigidTransform(rotation=np.eye(3), source_center=np.zeros(3), target_center=np.zeros(3)),
        cube=dens_cube,
        aux_cube=grad_cube,
        iso_was_explicit=True,
    )
    from xyzrender.types import SceneState

    cache = SurfaceCache()
    state = SceneState()
    project_cube_surface(g, cfg, surf, state=state, cache=cache)
    assert state.nci_contours is not None
    assert state.nci_contours.lobes
    # Second frame reuses cached refined cubes cleanly
    project_cube_surface(g, cfg, surf, state=state, cache=cache)
    assert state.nci_contours is not None
    assert state.nci_contours.lobes


def test_parse_cube_angstrom_negative_counts_and_nci_worker_gc(tmp_path):
    """Negative voxel counts convert Angstrom steps to Bohr, and NCI worker data caches per operation."""
    from xyzrender.cube_surfaces import _get_nci_worker_data, find_nci_regions

    # 1. Angstrom step vectors (negative N_i on 1, 2, or 3 axes)
    for signs in ((-2, 2, 2), (-2, -2, 2), (-2, -2, -2)):
        lines = [
            "Angstrom cube",
            "test",
            "    1    0.0    0.0    0.0",
            f"   {signs[0]:2d}    0.5    0.0    0.0",
            f"   {signs[1]:2d}    0.0    0.5    0.0",
            f"   {signs[2]:2d}    0.0    0.0    0.5",
            "    1    1.0    0.0    0.0    0.0",
            " ".join(["0.1"] * 8),
        ]
        p = tmp_path / f"ang_{signs}.cube"
        p.write_text("\n".join(lines) + "\n")
        c = parse_cube(p)
        assert c.grid_shape == (2, 2, 2)
        for ax, s in enumerate(signs):
            expected = 0.5 / BOHR_TO_ANG if s < 0 else 0.5
            np.testing.assert_allclose(c.steps[ax, ax], expected, rtol=1e-6)

    # 2. _get_nci_worker_data reuses within an operation cache and never retains global state
    n = 10
    coords = np.linspace(-1.2, 1.2, n, dtype=np.float32)
    xx, yy, zz = np.meshgrid(coords, coords, coords, indexing="ij")
    data = (0.12 * np.exp(-(xx**2 + yy**2 + zz**2) / 0.8)).astype(np.float32)
    fine = CubeData(
        atoms=[("H", (0.0, 0.0, 0.0))],
        origin=np.full(3, -1.2),
        steps=np.eye(3) * 0.25,
        grid_shape=(n, n, n),
        grid_data=data,
        mo_index=None,
    )
    regions = find_nci_regions(fine.grid_data, fine.steps, isovalue=0.04, mode="high_field")
    assert regions
    from xyzrender.types import SurfaceCache

    op_cache = SurfaceCache()
    d1 = _get_nci_worker_data(
        fine, fine, 0.04, surface_mode="high_field", dens_cutoff=None, regions=regions, cache=op_cache
    )
    d2 = _get_nci_worker_data(
        fine, fine, 0.04, surface_mode="high_field", dens_cutoff=None, regions=regions, cache=op_cache
    )
    assert d1 is d2
    d3 = _get_nci_worker_data(fine, fine, 0.04, surface_mode="high_field", dens_cutoff=None, regions=regions)
    assert d3 is not d1


def test_inplace_cube_mutation_renders_fresh_continuous_and_binary():
    """Mutating cube.grid_data[:] in place between renders must never return stale cached geometry."""
    import networkx as nx

    from xyzrender.api import render
    from xyzrender.types import Molecule

    def _sphere_field(cx: float, *, binary: bool) -> np.ndarray:
        ax = np.linspace(-3.0, 3.0, 13, dtype=np.float32)
        xx, yy, zz = np.meshgrid(ax, ax, ax, indexing="ij")
        r2 = (xx - cx) ** 2 + yy**2 + zz**2
        if binary:
            return (r2 <= 1.2**2).astype(np.float32)
        return np.exp(-r2 / 1.0).astype(np.float32)

    for binary in (False, True):
        g = nx.Graph()
        g.add_node(0, symbol="C", atomic_number=6, position=(0.0, 0.0, 0.0))
        cube = CubeData(
            atoms=[("C", (0.0, 0.0, 0.0))],
            origin=np.full(3, -3.0),
            steps=np.eye(3) * 0.5,  # > 0.40 Bohr triggers coarse refinement too
            grid_shape=(13, 13, 13),
            grid_data=_sphere_field(-1.2, binary=binary),
            mo_index=None,
        )
        mol = Molecule(graph=g, cube_data=cube)
        svg1 = str(render(mol, cube=True, iso=0.5, orient=False))
        cube.grid_data[:] = _sphere_field(1.2, binary=binary)
        svg2 = str(render(mol, cube=True, iso=0.5, orient=False))
        assert svg1 != svg2


def test_centralized_tight_bounds_fast_blur_and_active_cache():
    """All cube routes get tight rotation bounds, fast blur matches edge-pad, and active cells cache per operation."""
    from xyzrender.api import load
    from xyzrender.contours import cube_corners_ang, cube_frame_bounds, gaussian_blur_2d
    from xyzrender.raycast import _get_isosurface_active_cells
    from xyzrender.surfaces import bind_surface, prime_surface_rotation_bounds, recompute_surface
    from xyzrender.types import DensParams, MOParams, RenderConfig, SceneState, SurfaceCache

    mol_mo = load("examples/structures/caffeine_homo.cube")
    mol_d = load("examples/structures/caffeine_dens.cube")
    assert mol_mo.cube_data is not None
    assert mol_d.cube_data is not None

    # 1. Tight rotation fixed_bounds seeded for MO & Dens (much tighter than full cube corner sphere)
    cfg = RenderConfig(auto_orient=False)
    for mol, params in ((mol_mo, MOParams()), (mol_d, DensParams())):
        assert mol.cube_data is not None
        pivot = np.array([d["position"] for _, d in mol.graph.nodes(data=True)], dtype=float).mean(axis=0)
        surf = bind_surface(mol, mol.cube_data, params)
        cache = SurfaceCache()
        recompute_surface(surf, mol.graph, cfg, cache, state=SceneState(), prime_only=True)
        prime_surface_rotation_bounds((surf,), pivot, (cache,))
        assert cache.fixed_bounds is not None
        _, ac, _, fb = cube_frame_bounds(mol.cube_data, mol.graph, cache, surf.pose)
        assert fb == cache.fixed_bounds
        full_cube_span = 2.0 * float(np.linalg.norm(cube_corners_ang(mol.cube_data) - ac, axis=1).max())
        assert (fb[1] - fb[0]) < 0.7 * full_cube_span

    # 2. Fast zero-np.pad gaussian_blur_2d matches edge-padded reference exactly
    rng = np.random.default_rng(7)
    arr = rng.random((19, 23), dtype=np.float32)
    got = gaussian_blur_2d(arr, 1.1)
    size = int(4 * 1.1 + 0.5) * 2 + 1
    kx = np.arange(size, dtype=np.float64) - size // 2
    k = np.exp(-0.5 * (kx / 1.1) ** 2)
    k = (k / k.sum()).astype(np.float32)
    pad = size // 2
    from numpy.lib.stride_tricks import sliding_window_view

    ref = sliding_window_view(np.pad(arr, ((0, 0), (pad, pad)), mode="edge"), size, axis=1) @ k
    ref = sliding_window_view(np.pad(ref, ((pad, pad), (0, 0)), mode="edge"), size, axis=0) @ k
    np.testing.assert_allclose(got, ref, atol=1e-6)

    # 3. _get_isosurface_active_cells caches inside an explicit SurfaceCache and skips global caching
    tmp = CubeData(
        atoms=[("H", (0.0, 0.0, 0.0))],
        origin=np.zeros(3),
        steps=np.eye(3) * 0.3,
        grid_shape=(5, 5, 5),
        grid_data=np.ones((5, 5, 5), dtype=np.float32),
        mo_index=None,
    )
    op_cache = SurfaceCache()
    res1 = _get_isosurface_active_cells(tmp, 0.5, cache=op_cache)
    assert res1 is not None
    assert _get_isosurface_active_cells(tmp, 0.5, cache=op_cache) is res1
    tmp.grid_data[:] = 0.0
    assert _get_isosurface_active_cells(tmp, 0.5) is None


def test_mo_single_refine_stereo_and_supercell_selectors():
    """Verify MO single refinement, aromatic stereo metadata, empty bounds, and supercell selectors."""
    import networkx as nx
    import pytest

    from xyzrender.appearance import _stereocenter_hydrogens
    from xyzrender.contours import LobeContour2D, SurfaceContours
    from xyzrender.cube_surfaces import ESPSurface, build_mo_contours, prime_mo_cache, project_cube_surface
    from xyzrender.renderer import drawing_scene, scene_bounds
    from xyzrender.surfaces import BoundSurface, resolve_surface_nodes
    from xyzrender.types import STYLE_SOURCE, MOParams, RenderConfig, SceneState, SurfaceCache
    from xyzrender.utils import RigidTransform

    # 1. MO cube with step=0.90 Bohr (> 2 * 0.40): must refine once, never crash or drop lobes in project_cube_surface
    n = 10
    step = 0.90
    coords = (np.arange(n, dtype=np.float32) - 4.5) * step
    xx, yy, zz = np.meshgrid(coords, coords, coords, indexing="ij")
    data = (
        0.3 * np.exp(-((xx - 1.8) ** 2 + yy**2 + zz**2) / 1.5) - 0.3 * np.exp(-((xx + 1.8) ** 2 + yy**2 + zz**2) / 1.5)
    ).astype(np.float32)
    origin = np.full(3, -4.5 * step)
    cube = CubeData(
        atoms=[("H", (-0.95, 0.0, 0.0)), ("H", (0.95, 0.0, 0.0))],
        origin=origin,
        steps=np.diag([step, step, step]),
        grid_shape=(n, n, n),
        grid_data=data,
        mo_index=1,
    )
    g = nx.Graph()
    g.add_node(0, symbol="H", position=(-0.95, 0.0, 0.0))
    g.add_node(1, symbol="H", position=(0.95, 0.0, 0.0))
    params = MOParams(isovalue=0.05)
    static = build_mo_contours(cube, params)
    assert len(static.lobes) == 2

    surf_mo = BoundSurface(
        params=params,
        pose=RigidTransform(rotation=np.eye(3), source_center=np.zeros(3), target_center=np.zeros(3)),
        cube=cube,
    )
    cfg1 = RenderConfig(auto_orient=False)
    state1 = SceneState()
    project_cube_surface(g, cfg1, surf_mo, state=state1, cache=SurfaceCache())
    assert state1.mo_contours is not None
    assert len(state1.mo_contours.lobes) == 2

    cfg2 = RenderConfig(auto_orient=False)
    state2 = SceneState()
    cache2 = SurfaceCache()
    prime_mo_cache(cube, params.isovalue, cache2)
    project_cube_surface(g, cfg2, surf_mo, state=state2, cache=cache2)
    assert state2.mo_contours is not None
    assert len(state2.mo_contours.lobes) == 2

    # 1b. scene_bounds unions multiple cube surfaces and uses MO grid-bounds fallback when lobe_x_min is None
    loop = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    cfg_multi = RenderConfig(auto_orient=False)
    state_multi = SceneState(
        mo_contours=SurfaceContours(
            lobes=[LobeContour2D(loops=[loop], phase="pos", z_depth=0.0)],
            resolution=10,
            x_min=-8.0,
            x_max=2.0,
            y_min=-3.0,
            y_max=3.0,
        ),
        esp_surface=ESPSurface(
            outer_loops=[loop],
            resolution=10,
            x_min=-1.0,
            x_max=9.0,
            y_min=-4.0,
            y_max=7.0,
        ),
    )
    from xyzrender.appearance import bind_appearance

    leg_multi = bind_appearance(g, cfg_multi)
    lo_b, hi_b = scene_bounds(drawing_scene(g, cfg_multi, leg_multi, state_multi))
    assert lo_b[0] <= -8.0
    assert hi_b[0] >= 9.0
    assert lo_b[1] <= -4.0
    assert hi_b[1] >= 7.0

    # 2. _stereocenter_hydrogens preserves aromatic_rings when NCI/TS edges exist
    ga = nx.Graph(aromatic_rings=[[0, 1, 2]])
    ga.add_node(0, symbol="C", position=(0.0, 0.0, 0.0))
    ga.add_node(1, symbol="C", position=(1.4, 0.0, 0.0))
    ga.add_node(2, symbol="C", position=(0.7, 1.2, 0.0))
    ga.add_node(3, symbol="H", position=(-0.8, -0.7, 0.0))
    ga.add_node(4, symbol="Fe", position=(0.0, 0.0, 2.0))
    ga.add_node(5, symbol="O", position=(2.5, 0.0, 0.0))
    ga.add_node(6, symbol="N", position=(0.7, 2.4, 0.0))
    ga.add_edges_from([(0, 1), (1, 2), (2, 0), (0, 3), (0, 4), (1, 5), (2, 6)])
    base_h = _stereocenter_hydrogens(ga)
    ga.add_edge(5, 6, NCI=True)
    assert _stereocenter_hydrogens(ga) == base_h

    # 3. Empty SurfaceContours(lobes=[]) must not pull scene_bounds toward origin (0, 0)
    g_off = nx.Graph()
    g_off.add_node(0, symbol="C", position=(10.0, 10.0, 0.0))
    g_off.add_node(1, symbol="C", position=(11.5, 10.0, 0.0))
    cfg_off = RenderConfig(auto_orient=False)
    leg_off = bind_appearance(g_off, cfg_off)
    lo0, _ = scene_bounds(drawing_scene(g_off, cfg_off, leg_off))
    state_off = SceneState(dens_contours=SurfaceContours(lobes=[]))
    lo1, _ = scene_bounds(drawing_scene(g_off, cfg_off, leg_off, state_off))
    np.testing.assert_allclose(lo1, lo0, atol=1e-9)

    # 4. Out-of-range string selector on supercell graph validates identically to int list
    g_sc = nx.Graph()
    g_sc.add_node(0, symbol="C", position=(0.0, 0.0, 0.0), **{STYLE_SOURCE: 0})
    g_sc.add_node(1, symbol="O", position=(1.2, 0.0, 0.0), **{STYLE_SOURCE: 1})
    g_sc.add_node(2, symbol="C", position=(5.0, 0.0, 0.0), **{STYLE_SOURCE: 0})
    assert resolve_surface_nodes("1", g_sc) == (0, 2)
    with pytest.raises(ValueError, match="out of range"):
        resolve_surface_nodes("1,999", g_sc)

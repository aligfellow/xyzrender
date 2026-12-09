"""Tests for cube file parsing and MO math: marching squares, segment chaining, 3D lobe finding."""

from __future__ import annotations

import numpy as np

from xyzrender.contours import chain_segments, cube_corners_ang, marching_squares
from xyzrender.cube import BOHR_TO_ANG, CubeData, parse_cube
from xyzrender.mo import find_3d_lobes

# ---------------------------------------------------------------------------
# marching_squares
# ---------------------------------------------------------------------------


def _circle_grid(radius: float = 3.0, size: int = 20) -> np.ndarray:
    """Create a 2D grid with a filled circle (values > 0 inside)."""
    y, x = np.mgrid[0:size, 0:size]
    cx, cy = size / 2, size / 2
    return radius**2 - ((x - cx) ** 2 + (y - cy) ** 2)


def test_marching_squares_circle():
    grid = _circle_grid()
    segments = marching_squares(grid, threshold=0.0)
    assert len(segments) > 10  # circle should produce many segments


def test_marching_squares_empty():
    grid = np.zeros((10, 10))
    assert len(marching_squares(grid, threshold=1.0)) == 0


def test_marching_squares_all_above():
    grid = np.ones((5, 5))
    assert len(marching_squares(grid, threshold=0.5)) == 0


def test_marching_squares_tiny_grid():
    assert len(marching_squares(np.array([[1.0]]), threshold=0.5)) == 0


# ---------------------------------------------------------------------------
# chain_segments
# ---------------------------------------------------------------------------


def test_chain_segments_circle():
    grid = _circle_grid()
    segs = marching_squares(grid, threshold=0.0)
    loops = chain_segments(segs)
    assert len(loops) >= 1
    # A circle should produce one closed loop
    for loop in loops:
        assert len(loop) >= 4  # minimum meaningful loop


def test_chain_segments_empty():
    assert chain_segments(np.empty((0, 4))) == []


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
    """marching_squares must not early-exit when all crossings have even case indices."""
    from xyzrender.contours import marching_squares

    # Horizontal step: top row 0, bottom row 1 -> all crossing cells are case 12 (even)
    horiz = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    assert len(marching_squares(horiz, 0.5)) == 2

    # Vertical step: left col 0, right col 1 -> all crossing cells are case 6 (even)
    vert = np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    assert len(marching_squares(vert, 0.5)) == 2

    # Single bottom-right corner above threshold -> case 4 (even)
    corner = np.array([[0.0, 0.0], [0.0, 1.0]])
    assert len(marching_squares(corner, 0.5)) == 1


def test_upsample_2d_and_crop_window_exact_world_mapping():
    """Cropped upsampling preserves exact physical coordinates for contours and rasters."""
    from xyzrender.contours import CropWindow, marching_squares, upsample_2d

    proj_res = 21  # base indices 0..20 across [0.0, 20.0] -> 1.0 Å per base cell
    up = 3
    bounds = (0.0, 20.0, 0.0, 20.0)
    r0, r1, c0, c1 = 5, 15, 4, 14  # 10x10 crop: base x in [4, 13], y in [5, 14]
    crop = CropWindow(r0=r0, r1=r1, c0=c0, c1=c1, proj_res=proj_res, up=up)

    # Linear ramp f(y, x) = x in world coords -> contour at 8.5 must lie at x = 8.5 Å
    xs = np.arange(proj_res, dtype=float)
    grid = np.broadcast_to(xs[None, :], (proj_res, proj_res)).copy()
    up_crop = upsample_2d(crop.slice_of(grid), up)
    assert up_crop.shape == ((r1 - r0 - 1) * up + 1, (c1 - c0 - 1) * up + 1)

    segs = marching_squares(up_crop, 8.5)
    assert len(segs) > 0
    full_cols = segs[:, [1, 3]] + c0 * up
    world_x = bounds[0] + (full_cols / (crop.res - 1)) * (bounds[1] - bounds[0])
    np.testing.assert_allclose(world_x, 8.5, atol=1e-12)

    img_bounds = crop.world_bounds(bounds, up_crop.shape)
    np.testing.assert_allclose(img_bounds, (4.0, 13.0, 5.0, 14.0), atol=1e-12)

    # 1-row degenerate crop stays 1 row without stretching
    row_up = upsample_2d(np.array([[1.0, 2.0, 3.0]]), up)
    assert row_up.shape == (1, 2 * up + 1)


def test_contours_mesh_contour_dot_and_open_path_svg():
    """extract_mesh_geometry, open_path_to_d, and render_lobe_svg cover mesh/contour/dot modes."""
    from dataclasses import dataclass

    from xyzrender.contours import (
        LobeContour2D,
        chain_segments,
        extract_mesh_geometry,
        marching_squares,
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
    loops = chain_segments(marching_squares(field, 0.3))
    iso_loops, grid_lines = extract_mesh_geometry(field, 0.3, np.zeros(2), n_iso_levels=4, n_lines=6)
    assert len(iso_loops) > 0
    assert len(grid_lines) > 0

    grid = _Grid()
    open_d = open_path_to_d(grid_lines[0], grid, 20.0, 0.0, 0.0, 200, 200)
    assert open_d is not None
    assert open_d.startswith("M ")
    assert not open_d.endswith("Z")

    lobe = LobeContour2D(loops=loops, phase="pos", z_depth=0.0, mesh_iso_loops=iso_loops, mesh_grid_lines=grid_lines)

    solid = "\n".join(render_lobe_svg(lobe, grid, "#3366cc", 0.7, 20.0, 0.0, 0.0, 200, 200, surface_style="solid"))
    assert solid.count("<path ") == 1
    assert 'fill="#3366cc"' in solid
    assert 'stroke="none"' in solid
    solid_out = "\n".join(
        render_lobe_svg(lobe, grid, "#3366cc", 0.7, 20.0, 0.0, 0.0, 200, 200, surface_style="solid", outline_width=1.2)
    )
    assert 'stroke="#000000" stroke-width="1.20"' in solid_out

    contour = render_lobe_svg(lobe, grid, "#3366cc", 0.7, 20.0, 0.0, 0.0, 200, 200, surface_style="contour")
    contour_paths = [ln for ln in contour if "<path " in ln]
    assert len(contour_paths) == 1 + len(iso_loops)
    assert all('fill="none"' in ln and ' Z"' in ln and "stroke-dasharray=" not in ln for ln in contour_paths)

    mesh = render_lobe_svg(lobe, grid, "#3366cc", 0.7, 20.0, 0.0, 0.0, 200, 200, surface_style="mesh")
    mesh_paths = [ln for ln in mesh if "<path " in ln]
    assert len(mesh_paths) == 1 + len(grid_lines)
    assert ' Z"' in mesh_paths[0]
    assert all('fill="none"' in ln and ' Z"' not in ln for ln in mesh_paths[1:])

    dot = render_lobe_svg(lobe, grid, "#3366cc", 0.7, 20.0, 0.0, 0.0, 200, 200, surface_style="dot")
    dot_paths = [ln for ln in dot if "<path " in ln]
    assert len(dot_paths) == 1 + len(iso_loops)
    assert all('fill="none"' in ln and "stroke-dasharray=" in ln and 'stroke-linecap="round"' in ln for ln in dot_paths)

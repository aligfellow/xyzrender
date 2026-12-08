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

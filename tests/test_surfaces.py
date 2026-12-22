"""Tests for volumetric cube surfaces (dens, esp, mo, nci), raycasting, molecular surfaces, and cavities."""

from __future__ import annotations

import math
import re
from typing import Any
from unittest.mock import patch

import cairosvg
import numpy as np
import pytest

import xyzrender as xr
import xyzrender.cube as cube_mod
import xyzrender.cube_surfaces as cs_mod
from tests.conftest import STRUCTURES, make_cube, make_graph
from xyzrender.api import load, render, render_gif
from xyzrender.appearance import bind_appearance
from xyzrender.colors import palette_color
from xyzrender.config import SurfaceOverrides, build_config, build_surface_params
from xyzrender.contours import connected_components_3d_flat, lobe_effective_z
from xyzrender.cube import (
    BOHR_TO_ANG,
    CubeData,
    cube_corners_ang,
    cube_frame_bounds,
    is_binary_grid,
    parse_cube,
    prepare_nci_cubes,
    smooth_binary_cube,
)
from xyzrender.cube_surfaces import (
    ESPSurface,
    _get_lobe_batch,
    build_density_contours,
    build_esp_surface,
    build_mo_contours,
    build_nci_contours,
    classify_surface_field,
    dens_layers_svg,
    esp_isosurface_range,
    esp_surface_svg,
    find_3d_lobes,
    find_nci_regions,
    lobe_svg_items,
    prime_mo_cache,
    prime_nci_cache,
    project_cube_surface,
)
from xyzrender.mol_surface import (
    _minimax_bottleneck_3d,
    _project_25d_spheres,
    build_molecular_surface,
    compute_cavity_volume,
    molecular_surface_svg,
    project_cavity_surface,
)
from xyzrender.raycast import (
    _eval_cell_cubic_corners,
    prepare_mo_lobe_batch,
    raycast_cube_isosurface,
    raycast_cube_lobes,
)
from xyzrender.renderer import render_svg
from xyzrender.scene import _filter_molecule_atoms, _hide_metals
from xyzrender.selectors import _ORIGINAL_INDEX_ATTR
from xyzrender.surfaces import (
    BoundSurface,
    _resolve_surf_scalars,
    bind_surface,
    build_mol_surface_params,
    compute_dens_surface,
    compute_esp_surface,
    compute_mo_surface,
    compute_nci_surface,
    prime_surface_rotation_bounds,
    recompute_surface,
    resolve_surface_nodes,
)
from xyzrender.types import (
    STYLE_SOURCE,
    DensParams,
    ESPParams,
    Molecule,
    MOParams,
    NCIParams,
    RenderConfig,
    SceneState,
    SurfaceCache,
    SurfParams,
    VoidParams,
)
from xyzrender.utils import RigidTransform, axis_angle_matrix

# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def _graph_from_cube(cube_data: CubeData):
    return make_graph([(sym, pos) for sym, pos in cube_data.atoms])


def _shell_points(radius: float = 5.0, center: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    """26-vertex cuboctahedral shell on a sphere of *radius* centered at *center*."""
    dirs = np.array(
        [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)],
        dtype=float,
    )
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return dirs * radius + np.array(center, dtype=float)


def _octahedral_cage_coords() -> np.ndarray:
    """12-atom octahedral cage around the origin (R=4.2 A, interior cavity R~2.4 A)."""
    return np.array(
        [
            [4.2, 0.0, 0.0],
            [-4.2, 0.0, 0.0],
            [0.0, 4.2, 0.0],
            [0.0, -4.2, 0.0],
            [0.0, 0.0, 4.2],
            [0.0, 0.0, -4.2],
            [3.0, 3.0, 0.0],
            [-3.0, 3.0, 0.0],
            [3.0, -3.0, 0.0],
            [-3.0, -3.0, 0.0],
            [0.0, 3.0, 3.0],
            [0.0, -3.0, -3.0],
        ],
        dtype=float,
    )


def _carbon_mol(coords: np.ndarray) -> Molecule:
    return Molecule(graph=make_graph([("C", p) for p in coords]))


def _centered_xyz(n: int = 20, step: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    axis = (np.arange(n) - (n - 1) / 2.0) * step
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    return axis, x, y, z


def _write_cube_file(path, cube: CubeData) -> None:
    """Serialize *cube* (in Bohr) to an ASCII Gaussian cube file."""
    n1, n2, n3 = cube.grid_shape
    ob = cube.origin
    lines = [
        "synthetic cube",
        "test",
        f"{len(cube.atoms):5d} {ob[0]:12.6f} {ob[1]:12.6f} {ob[2]:12.6f}",
        f"{n1:5d} {cube.steps[0, 0]:12.6f} {cube.steps[0, 1]:12.6f} {cube.steps[0, 2]:12.6f}",
        f"{n2:5d} {cube.steps[1, 0]:12.6f} {cube.steps[1, 1]:12.6f} {cube.steps[1, 2]:12.6f}",
        f"{n3:5d} {cube.steps[2, 0]:12.6f} {cube.steps[2, 1]:12.6f} {cube.steps[2, 2]:12.6f}",
    ]
    for _sym, (x, y, z) in cube.atoms:
        lines.append(f"    6 6.0 {x / BOHR_TO_ANG:12.6f} {y / BOHR_TO_ANG:12.6f} {z / BOHR_TO_ANG:12.6f}")
    vals = cube.grid_data.ravel()
    lines.extend(" ".join(f"{v:13.5e}" for v in vals[i : i + 6]) for i in range(0, vals.size, 6))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def caffeine_dens_cube():
    return parse_cube(STRUCTURES / "caffeine_dens.cube")


@pytest.fixture(scope="module")
def caffeine_esp_cube():
    return parse_cube(STRUCTURES / "caffeine_esp.cube")


@pytest.fixture(scope="module")
def caffeine_homo_cube():
    return parse_cube(STRUCTURES / "caffeine_homo.cube")


@pytest.fixture(scope="module")
def nci_dens_cube():
    return parse_cube(STRUCTURES / "base-pair-dens.cube")


@pytest.fixture(scope="module")
def nci_grad_cube():
    return parse_cube(STRUCTURES / "base-pair-grad.cube")


@pytest.fixture(scope="module")
def nci_mol(nci_dens_cube):
    return Molecule(graph=_graph_from_cube(nci_dens_cube))


@pytest.fixture(scope="module")
def igmh_inter_cube():
    return parse_cube(STRUCTURES / "phenol_di-dg_inter.cub")


@pytest.fixture(scope="module")
def igmh_intra_cube():
    return parse_cube(STRUCTURES / "phenol_di-dg_intra.cub")


@pytest.fixture(scope="module")
def pd_cage_quick():
    return load(STRUCTURES / "pd_cage.xyz", quick=True)


# ---------------------------------------------------------------------------
# Volume pose provenance & tight rotation bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("atom_count", [1, 2])
@pytest.mark.parametrize("surface", ["mo", "dens"])
def test_source_volume_retains_known_roll_through_copy_and_filter(atom_count, surface, tmp_path):
    """Atom symmetry must not erase a known camera roll of an attached volume."""
    atoms = [("H", (0.0, 0.0, 0.0))] if atom_count == 1 else [("H", (0.0, 0.0, -1.0)), ("H", (0.0, 0.0, 1.0))]
    cube = make_cube(np.zeros((2, 2, 2)), atoms=atoms, dtype=float)
    mol = Molecule(_graph_from_cube(cube), cube_data=cube)
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    mol._apply_camera(rotation)
    rotation[:] = np.eye(3)
    selected = _filter_molecule_atoms(mol.copy(), only="1")
    point = np.array([[1.0, 0.0, 0.0]])
    assert np.allclose(selected._surface_pose(cube).points(point), [[0.0, 1.0, 0.0]])
    selected._apply_camera(np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
    assert np.allclose(selected._surface_pose(cube).points(point), [[-1.0, 0.0, atom_count - 1.0]])
    assert np.allclose(mol._surface_pose(cube).points(point), [[0.0, 1.0, 0.0]])
    assert cube.atoms[0][1] == (0.0, 0.0, -(atom_count - 1.0))

    ref = tmp_path / "view.xyz"
    selected.to_xyz(ref)
    with patch("xyzrender.gif._render_rotation_gif") as worker:
        render_gif(
            selected, gif_rot="y", ref=ref, mo=surface == "mo", dens=surface == "dens", output=tmp_path / "view.gif"
        )
    (binding,) = worker.call_args.kwargs["surfaces"]
    assert binding.cube is cube
    assert isinstance(binding.params, MOParams if surface == "mo" else DensParams)
    np.testing.assert_allclose(
        binding.pose.points(np.eye(3)), np.diag([-1, -1, 1]) + np.array([0, 0, atom_count - 1]), atol=1e-8
    )


def test_prime_surface_rotation_bounds_tight_for_mo_and_dens(caffeine, caffeine_homo_cube, caffeine_dens_cube):
    """prime_surface_rotation_bounds seeds fixed_bounds tighter than the full cube corner sphere."""
    cfg = RenderConfig(auto_orient=False)
    for cube, params in ((caffeine_homo_cube, MOParams()), (caffeine_dens_cube, DensParams())):
        mol = Molecule(graph=caffeine.graph.copy(), cube_data=cube)
        pivot = np.array([d["position"] for _, d in mol.graph.nodes(data=True)], dtype=float).mean(axis=0)
        surf = bind_surface(mol, cube, params)
        cache = SurfaceCache()
        surf = recompute_surface(surf, mol.graph, cfg, cache, state=SceneState(), prime_only=True)
        prime_surface_rotation_bounds((surf,), pivot, (cache,))
        assert cache.fixed_bounds is not None
        fb = cube_frame_bounds(cube, surf.pose, cache)
        assert fb == cache.fixed_bounds
        full_span = 2.0 * float(np.linalg.norm(cube_corners_ang(cube) - surf.pose.source_center, axis=1).max())
        assert (fb[1] - fb[0]) < 0.7 * full_span


# ---------------------------------------------------------------------------
# NCI & IGMH surfaces
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shape", "fill", "slices", "blob_val", "mode", "expected_n"),
    [
        ((10, 10, 10), 1.0, [(slice(4, 6), slice(4, 6), slice(4, 6))], 0.1, "low_field", 1),
        (
            (15, 15, 15),
            1.0,
            [(slice(2, 4), slice(2, 4), slice(2, 4)), (slice(11, 13), slice(11, 13), slice(11, 13))],
            0.1,
            "low_field",
            2,
        ),
        ((8, 8, 8), 1.0, [], 0.1, "low_field", 0),
        ((10, 10, 10), 0.0, [(slice(4, 6), slice(4, 6), slice(4, 6))], 0.4, "high_field", 1),
    ],
)
def test_find_nci_regions(shape, fill, slices, blob_val, mode, expected_n):
    grid = np.full(shape, fill, dtype=float)
    for slc in slices:
        grid[slc] = blob_val
    regions = find_nci_regions(grid, np.eye(3) * 0.5, isovalue=0.3, mode=mode)
    assert len(regions) == expected_n
    assert all(len(r.flat_indices) > 0 for r in regions)


def test_classify_surface_field_nci_and_igmh(nci_grad_cube, igmh_inter_cube, igmh_intra_cube):
    assert classify_surface_field(nci_grad_cube.grid_data) == "low_field"
    assert classify_surface_field(igmh_inter_cube.grid_data) == "high_field"
    assert classify_surface_field(igmh_intra_cube.grid_data) == "high_field"


def test_build_nci_contours_rejects_mismatched_grids():
    with pytest.raises(ValueError, match="same grid shape"):
        build_nci_contours(make_cube(np.zeros((7, 8, 8))), make_cube(np.zeros((8, 8, 8))), NCIParams())


@pytest.mark.parametrize(
    ("dg_val", "iso", "mode"), [(0.4, 0.3, "high_field"), (0.02, None, "high_field"), (0.02, None, "auto")]
)
def test_build_nci_contours_igmh_and_auto_classify(dg_val, iso, mode):
    sl2r = np.zeros((12, 12, 12), dtype=float)
    sl2r[4:8, 4:8, 4:8] = -0.2
    dg = np.zeros((12, 12, 12), dtype=float)
    dg[4:8, 4:8, 4:8] = dg_val
    params = NCIParams(isovalue=iso) if iso is not None else NCIParams()
    assert build_nci_contours(make_cube(dg), make_cube(sl2r), params, surface_mode=mode).lobes


@pytest.mark.parametrize("mode", ["high_field", "auto"])
def test_compute_nci_surface_igmh_and_auto_classify(mode):
    sl2r = make_cube(np.zeros((12, 12, 12), dtype=float))
    dg = make_cube(np.pad(np.full((4, 4, 4), 0.02, dtype=float), 4))
    nci = compute_nci_surface(
        Molecule(graph=_graph_from_cube(sl2r)),
        sl2r,
        dg,
        RenderConfig(auto_orient=False),
        NCIParams(),
        surface_mode=mode,
    )
    assert nci is not None
    assert nci.lobes


def test_nci_lobe_svg_items(nci_mol, nci_dens_cube, nci_grad_cube):
    nci = compute_nci_surface(nci_mol, nci_dens_cube, nci_grad_cube, RenderConfig(auto_orient=False), NCIParams())
    assert nci is not None
    items = lobe_svg_items(nci, 0.7, 100.0, 400.0, 400.0, 800, 800, surface_style="flat")
    assert len(items) > 0
    assert any("<path" in line for _, lines in items for line in lines)


def test_nci_cutoff_changes_keep_worker_grids_and_regions_together():
    grad = np.full((12, 12, 12), 1.0, dtype=float)
    grad[4:8, 4:8, 4:8] = 0.1
    dens = np.zeros((12, 12, 12), dtype=float)
    dens[4:8, 4:8, 4:8] = -0.2
    field, density = make_cube(grad), make_cube(dens)
    cache = SurfaceCache()
    for cutoff, visible in ((None, True), (0.05, False), (None, True)):
        params = NCIParams(isovalue=0.5, dens_cutoff=cutoff)
        assert bool(build_nci_contours(field, density, params, cache=cache).lobes) is visible
    prime_nci_cache(density, field, NCIParams(isovalue=0.5, dens_cutoff=0.05), cache)
    assert build_nci_contours(field, density, NCIParams(isovalue=0.5), cache=cache).lobes


def test_nci_pure_vector_mapped_avg_depth_and_gif_rot(tmp_path, inline_gif, nci_mol, nci_dens_cube, nci_grad_cube):
    """Pure-SVG NCI defaults to mapped colouring, interleaves via lobe_effective_z, and rotates in GIFs."""
    assert NCIParams().color_mode == "mapped"
    nci_last = None
    for mode in ("mapped", "avg"):
        cfg = RenderConfig(auto_orient=False, surface_style="banded")
        state = SceneState()
        nci_last = compute_nci_surface(
            nci_mol, nci_dens_cube, nci_grad_cube, cfg, NCIParams(color_mode=mode), state=state
        )
        assert all(lb.voxel_pos is not None for lb in nci_last.lobes)
        svg = render_svg(nci_mol.graph, cfg, state=state)
        assert "<image" not in svg
        assert "<path" in svg
        clip = "nci_p0" if mode == "mapped" else "nci_0"
        assert re.search(rf'<clipPath id="[^"]*{clip}"', svg)

    pos = np.array([nci_mol.graph.nodes[n]["position"] for n in nci_mol.graph.nodes()])
    rads = np.full(len(pos), 0.35)
    assert nci_last is not None
    assert len(lobe_svg_items(nci_last, 0.7, 50.0, 0.0, 0.0, 400, 400, atom_pos=pos, atom_radii=rads)) == len(
        nci_last.lobes
    )
    assert all(np.isfinite(lobe_effective_z(lb, pos, rads)) for lb in nci_last.lobes)

    mol_with_cube = Molecule(graph=nci_mol.graph.copy(), cube_data=nci_dens_cube)
    with patch.object(cs_mod, "prepare_nci_cubes", wraps=prepare_nci_cubes) as prepare:
        res = render_gif(
            mol_with_cube,
            nci_surf=nci_grad_cube,
            gif_rot="y",
            rot_frames=2,
            canvas_size=160,
            output=tmp_path / "nci.gif",
        )
        assert prepare.call_count == 1
    assert res.path.exists()
    assert res.path.stat().st_size > 0


def test_coarse_nci_recompute_and_worker_cache():
    """Coarse NCI cubes refine compatibly across frames; worker data & paired axes cache cleanly."""
    coords = np.linspace(-2.5, 2.5, 11, dtype=np.float32)
    xx, yy, zz = np.meshgrid(coords, coords, coords, indexing="ij")
    r2 = xx**2 + yy**2 + zz**2
    atoms = [("H", (0.0, 0.0, 0.0)), ("H", (1.2, 0.0, 0.0))]
    dens_cube = make_cube(
        (-0.03 * np.exp(-r2 / 2.5)).astype(np.float32), origin=(-2.5, -2.5, -2.5), step=0.5, atoms=atoms
    )
    grad_cube = make_cube(
        (0.12 * np.exp(-r2 / 1.8)).astype(np.float32), origin=(-2.5, -2.5, -2.5), step=0.5, atoms=atoms
    )

    params = NCIParams(isovalue=0.04, color_mode="mapped")
    assert build_nci_contours(grad_cube, dens_cube, params, iso_was_explicit=True).lobes

    g = make_graph(atoms)
    cfg = RenderConfig(auto_orient=False)
    surf = BoundSurface(
        params=params,
        pose=RigidTransform(np.eye(3), np.zeros(3), np.zeros(3)),
        cube=dens_cube,
        aux_cube=grad_cube,
        iso_was_explicit=True,
    )
    cache, state = SurfaceCache(), SceneState()
    with patch.object(cs_mod, "prepare_nci_cubes", wraps=prepare_nci_cubes) as prepare:
        for _ in range(2):
            project_cube_surface(g, cfg, surf, state=state, cache=cache)
            assert state.nci_contours is not None
            assert state.nci_contours.lobes
        assert prepare.call_count == 1
        project_cube_surface(g, cfg, surf, state=state, cache=SurfaceCache())
        assert prepare.call_count == 2

    # Paired NCI cubes stay shape-aligned across 0.40 Bohr threshold and prime_nci_cache stays compact
    n = 12
    g_arr = np.full((n, n, n), 1.0, dtype=np.float32)
    g_arr[4:8, 4:8, 4:8] = 0.1
    d_arr = np.zeros((n, n, n), dtype=np.float32)
    d_arr[4:8, 4:8, 4:8] = -0.02
    pair_atoms = [("C", (0.0, 0.0, 0.0)), ("O", (1.5 * BOHR_TO_ANG, 0.0, 0.0))]
    gc = make_cube(g_arr, steps=np.diag([0.4000001, 0.30, 0.30]), atoms=pair_atoms)
    dc = make_cube(d_arr, steps=np.diag([0.3999999, 0.30, 0.30]), atoms=pair_atoms)
    field_c, dens_r = prepare_nci_cubes(gc, dc, 0.3, low_field=True)
    assert field_c.grid_shape == dens_r.grid_shape == (2 * n - 1, n, n)
    p_cache = SurfaceCache()
    pair_params = NCIParams(isovalue=0.3)
    prime_nci_cache(dc, gc, pair_params, p_cache)
    assert p_cache.nci_regions is not None
    assert p_cache.nci_worker_data is None
    assert build_nci_contours(gc, dc, pair_params, cache=p_cache).lobes


# ---------------------------------------------------------------------------
# Density & MO surfaces
# ---------------------------------------------------------------------------


def test_compute_dens_and_mo_surfaces_svg_and_cropping(caffeine, caffeine_dens_cube, caffeine_homo_cube):
    assert caffeine_dens_cube.grid_data.dtype == np.float32

    mol = caffeine.copy()
    mol._apply_camera(np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
    before = np.array([data["position"] for _, data in mol.graph.nodes(data=True)])
    cfg = RenderConfig(auto_orient=True)
    contours = compute_dens_surface(mol, caffeine_dens_cube, cfg, DensParams())
    assert contours is not None
    assert contours.lobes
    np.testing.assert_array_equal([data["position"] for _, data in mol.graph.nodes(data=True)], before)
    assert not cfg.auto_orient
    elems = dens_layers_svg(contours, 0.7, 100.0, 400.0, 400.0, 800, 800)
    assert elems
    assert all("<" in e for e in elems)

    mo = compute_mo_surface(caffeine, caffeine_homo_cube, RenderConfig(auto_orient=False), MOParams())
    assert mo is not None
    assert mo.lobes
    assert all(lb.loops and all(np.isfinite(lp).all() for lp in lb.loops) for lb in mo.lobes)

    # Cropped density contour inner rings stay inside outer contour box (no double scale_offset)
    ax, x, y, z = _centered_xyz(20, 0.5)
    cube = make_cube(np.exp(-((x * x + y * y + z * z) / 2.0)), origin=(ax[0],) * 3)
    c_crop = build_density_contours(
        cube, isovalue=0.1, color="#336699", fixed_bounds=(-12.0, 12.0, -12.0, 12.0), surface_style="contour"
    )
    assert c_crop.lobes
    assert c_crop.lobes[0].mesh_iso_loops
    outer, inner = np.vstack(c_crop.lobes[0].loops), np.vstack(c_crop.lobes[0].mesh_iso_loops)
    assert inner[:, 0].min() >= outer[:, 0].min() - 2.0
    assert inner[:, 0].max() <= outer[:, 0].max() + 2.0
    assert inner[:, 1].min() >= outer[:, 1].min() - 2.0
    assert inner[:, 1].max() <= outer[:, 1].max() + 2.0


def test_density_and_esp_empty_above_isovalue_return_empty():
    arr = np.full((6, 6, 6), 0.01, dtype=np.float32)
    c = make_cube(arr)
    assert build_density_contours(c, isovalue=10.0, color="#336699").lobes == []
    esp = build_esp_surface(c, c, ESPParams(isovalue=10.0))
    assert esp.layers == []
    assert esp.outer_loops == []
    assert esp.esp_bands == []


def test_dens_and_mo_surface_styles_and_outlines(caffeine_dens_cube, caffeine_homo_cube):
    """Banded, smooth, flat, and schematic density/MO styles emit consistent ray-cast vector output."""
    dens_band = build_density_contours(caffeine_dens_cube, isovalue=0.002, color="#4a7fb5", surface_style="banded")
    dens_flat = build_density_contours(caffeine_dens_cube, isovalue=0.002, color="#4a7fb5", surface_style="flat")
    dens_schem = build_density_contours(
        caffeine_dens_cube, isovalue=0.002, color="#4a7fb5", surface_style="schematic", surface_bands=9
    )
    assert dens_flat.resolution == dens_band.resolution == dens_schem.resolution
    assert len(dens_band.lobes) == 1
    assert len(dens_band.lobes[0].shade_bands) >= 3
    assert dens_flat.lobes
    assert dens_flat.lobes[0].shade_bands == []
    assert len(dens_schem.lobes) >= 7

    svg_db = "\n".join(dens_layers_svg(dens_band, 0.75, 80.0, 0.0, 0.0, 400, 400, surface_style="banded"))
    assert "<clipPath" in svg_db
    assert "<image" not in svg_db
    assert 'fill="none" stroke="' not in svg_db
    svg_db_out = "\n".join(
        dens_layers_svg(
            dens_band,
            0.75,
            80.0,
            0.0,
            0.0,
            400,
            400,
            surface_style="banded",
            outline_width=2.0,
            outline_color="#123456",
        )
    )
    assert 'stroke="#123456"' in svg_db_out
    svg_schem_out = "\n".join(
        dens_layers_svg(
            dens_schem,
            0.4,
            30.0,
            0.0,
            0.0,
            300,
            300,
            surface_style="schematic",
            outline_width=2.0,
            outline_color="#111111",
        )
    )
    assert 'stroke="#111111"' in svg_schem_out
    assert 'opacity="0.400"' in svg_schem_out

    dens_smooth = build_density_contours(caffeine_dens_cube, isovalue=0.002, color="#4a7fb5", surface_style="smooth")
    assert len(dens_smooth.lobes[0].shade_bands) >= 12
    assert "<clipPath" in "\n".join(
        dens_layers_svg(dens_smooth, 0.75, 80.0, 0.0, 0.0, 400, 400, surface_style="smooth")
    )
    assert (
        len(
            build_density_contours(
                caffeine_dens_cube, isovalue=0.002, color="#4a7fb5", surface_style="banded", surface_bands=11
            )
            .lobes[0]
            .shade_bands
        )
        == 10
    )

    # MO flat matches banded resolution/lobes; synthetic bipolar MO covers banded & smooth
    mo_b = build_mo_contours(caffeine_homo_cube, MOParams(), surface_style="banded")
    mo_f = build_mo_contours(caffeine_homo_cube, MOParams(), surface_style="flat")
    assert mo_f.resolution == mo_b.resolution
    assert len(mo_f.lobes) == len(mo_b.lobes)
    assert all(lb.shade_bands == [] for lb in mo_f.lobes)

    ax, x, y, z = _centered_xyz(20, 0.5)
    psi = np.exp(-((x - 1.5) ** 2 + y**2 + z**2) / 1.5) - np.exp(-((x + 1.5) ** 2 + y**2 + z**2) / 1.5)
    mo_cube = make_cube(psi, origin=(ax[0],) * 3)
    mo_syn = build_mo_contours(mo_cube, MOParams(isovalue=0.1), surface_style="banded")
    assert len(mo_syn.lobes) == 2
    assert all(len(lb.shade_bands) >= 2 for lb in mo_syn.lobes)
    items_b = lobe_svg_items(mo_syn, 0.7, 40.0, 0.0, 0.0, 400, 400, surface_style="banded")
    assert len(items_b) == 2
    assert all("mo_clip_" in "".join(lines) for _, lines in items_b)
    assert all(
        "<clipPath" in "\n".join(lines) and 'fill="none" stroke="' not in "\n".join(lines) for _, lines in items_b
    )
    assert all(
        len(lb.shade_bands) >= 8
        for lb in build_mo_contours(mo_cube, MOParams(isovalue=0.1), surface_style="smooth", surface_bands=14).lobes
    )


def test_mo_thin_slab_coarse_refine_and_lobe_batch_immutability():
    """Thin near-threshold MO slabs, step>0.8 Bohr single refinement, and immutable lobe batch corners."""
    slab = np.full((18, 18, 18), 0.048, dtype=np.float32)
    slab[5:13, 5:13, 9] = 0.055
    assert len(build_mo_contours(make_cube(slab, origin=(-4.5, -4.5, -4.5)), MOParams(isovalue=0.05)).lobes) == 1

    # MO cube with step=0.90 Bohr (> 2*0.40): single refinement preserves both lobes
    step = 0.90
    coords = (np.arange(10, dtype=np.float32) - 4.5) * step
    xx, yy, zz = np.meshgrid(coords, coords, coords, indexing="ij")
    data = (
        0.3 * np.exp(-((xx - 1.8) ** 2 + yy**2 + zz**2) / 1.5) - 0.3 * np.exp(-((xx + 1.8) ** 2 + yy**2 + zz**2) / 1.5)
    ).astype(np.float32)
    atoms = [("H", (-0.95, 0.0, 0.0)), ("H", (0.95, 0.0, 0.0))]
    cube = make_cube(data, origin=np.full(3, -4.5 * step), step=step, atoms=atoms, mo_index=1)
    g = make_graph(atoms)
    params = MOParams(isovalue=0.05)
    assert len(build_mo_contours(cube, params).lobes) == 2

    surf_mo = BoundSurface(params=params, pose=RigidTransform(np.eye(3), np.zeros(3), np.zeros(3)), cube=cube)
    for preprime in (False, True):
        state, cache = SceneState(), SurfaceCache()
        if preprime:
            prime_mo_cache(cube, params.isovalue, cache)
        project_cube_surface(g, RenderConfig(auto_orient=False), surf_mo, state=state, cache=cache)
        assert state.mo_contours is not None
        assert len(state.mo_contours.lobes) == 2

    # Operation-scoped _get_lobe_batch cache & immutable lobe_corners_ang across repeated rotations
    ax = np.linspace(-3.0, 3.0, 16)
    x2, y2, z2 = np.meshgrid(ax, ax, ax, indexing="ij")
    lobe_cube = make_cube(
        np.exp(-(x2**2 + y2**2 + z2**2) / 1.2).astype(np.float32),
        origin=(-3.0, -3.0, -3.0),
        step=6.0 / 15,
        atoms=(),
        mo_index=1,
    )
    lobes = find_3d_lobes(lobe_cube.grid_data, 0.2, steps=lobe_cube.steps)
    op_cache = SurfaceCache()
    b1 = _get_lobe_batch(lobe_cube, 0.2, lobes, cache=op_cache)
    assert _get_lobe_batch(lobe_cube, 0.2, lobes, cache=op_cache) is b1
    assert _get_lobe_batch(lobe_cube, 0.2, lobes) is not b1

    batch = prepare_mo_lobe_batch(lobe_cube, 0.2, [lb.flat_indices for lb in lobes], [lb.phase for lb in lobes])
    assert not batch.lobe_corners_ang.flags.writeable
    snap = batch.lobe_corners_ang.copy()
    ang = 0.6
    rot = np.array([[np.cos(ang), 0.0, np.sin(ang)], [0.0, 1.0, 0.0], [-np.sin(ang), 0.0, np.cos(ang)]])
    rc_a = raycast_cube_lobes(
        lobe_cube, batch, 0.2, rot, np.zeros(3), np.zeros(3), res=64, fixed_bounds=(-4.0, 4.0, -4.0, 4.0)
    )
    rc_b = raycast_cube_lobes(
        lobe_cube, batch, 0.2, rot, np.zeros(3), np.zeros(3), res=64, fixed_bounds=(-4.0, 4.0, -4.0, 4.0)
    )
    assert np.array_equal(batch.lobe_corners_ang, snap)
    assert rc_a[0] is not None
    assert rc_b[0] is not None
    assert int(rc_a[0].hit.sum()) == int(rc_b[0].hit.sum()) > 0


# ---------------------------------------------------------------------------
# ESP surfaces
# ---------------------------------------------------------------------------


def test_compute_esp_surface_svg_colorbar_and_palette(caffeine, caffeine_dens_cube, caffeine_esp_cube):
    cfg = RenderConfig(auto_orient=False, cbar=True)
    state = SceneState()
    esp = compute_esp_surface(caffeine, caffeine_dens_cube, caffeine_esp_cube, cfg, ESPParams(), state=state)
    assert esp is not None
    assert esp.outer_loops
    assert esp.esp_bands
    assert esp.esp_vmin < -0.01
    assert esp.esp_vmax > 0.01

    elems = esp_surface_svg(esp, 100.0, 400.0, 400.0, 800, 800, 0.9)
    assert elems
    assert all(isinstance(e, str) for e in elems)
    svg = render_svg(caffeine.graph, cfg, state=state)
    assert "linearGradient" in svg
    assert "\u2212" in svg

    # Palette changes colorbar stops
    cfg_cw = RenderConfig(auto_orient=False, cbar=True, cmap_palette="coolwarm")
    state_cw = SceneState()
    compute_esp_surface(caffeine, caffeine_dens_cube, caffeine_esp_cube, cfg_cw, ESPParams(), state=state_cw)
    svg_cw = render_svg(caffeine.graph, cfg_cw, state=state_cw)
    assert "#b40426" in svg_cw
    assert "#3b4cc0" in svg_cw

    # Colorbar formats exact asymmetric range
    svg_rng = render_svg(
        caffeine.graph,
        RenderConfig(auto_orient=False, cbar=True),
        state=SceneState(
            esp_surface=ESPSurface(
                resolution=10, x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0, esp_vmin=-0.029, esp_vmax=0.185
            )
        ),
    )
    assert all(tok in svg_rng for tok in (">0</text>", ">.185</text>", ">\u22120</text>", ">.029</text>"))


def test_esp_surface_ranges_and_exclusivity(caffeine, caffeine_dens_cube, caffeine_esp_cube):
    # Synthetic shell potential scale
    ax, x, y, z = _centered_xyz(28, 0.5)
    dens = np.exp(-((np.sqrt(x * x + y * y + z * z) / 2.0) ** 2))
    iso = 0.1
    shell_r = 2.0 * np.sqrt(np.log(1.0 / iso))
    surf = build_esp_surface(
        make_cube(dens, origin=(ax[0],) * 3), make_cube(x, origin=(ax[0],) * 3), ESPParams(isovalue=iso)
    )
    assert 0.5 * shell_r < surf.esp_vmax <= shell_r * 1.05
    assert -shell_r * 1.05 <= surf.esp_vmin < -0.5 * shell_r

    # Manual range + colorbar in one pass
    cfg_man = RenderConfig(auto_orient=False, cbar=True, cmap_range=(-0.003, 0.003))
    state_man = SceneState()
    esp_man = compute_esp_surface(
        caffeine, caffeine_dens_cube, caffeine_esp_cube, cfg_man, ESPParams(), state=state_man
    )
    assert esp_man.esp_vmin == pytest.approx(-0.003)
    assert esp_man.esp_vmax == pytest.approx(0.003)
    svg_man = render_svg(caffeine.graph, cfg_man, state=state_man)
    assert "\u22120</text>" in svg_man
    assert ">.003</text>" in svg_man

    # Symmetric range
    esp_sym = compute_esp_surface(
        caffeine, caffeine_dens_cube, caffeine_esp_cube, RenderConfig(auto_orient=False, cmap_symm=True), ESPParams()
    )
    assert esp_sym.esp_vmin == pytest.approx(-esp_sym.esp_vmax)

    # cmap_range and cmap_symm are mutually exclusive
    mol = Molecule(graph=caffeine.graph.copy(), cube_data=caffeine_dens_cube)
    with pytest.raises(ValueError, match="mutually exclusive"):
        render(mol, esp=caffeine_esp_cube, cmap_range=(-0.003, 0.003), cmap_symm=True)


def test_esp_pure_vector_cropped_pdf_and_wireframes(caffeine, caffeine_dens_cube, caffeine_esp_cube):
    """Pure-SVG ESP emits zero <image>, exports cleanly to PDF (#130), and differentiates wireframes."""
    ax, x, y, z = _centered_xyz(20, 0.5)
    d_syn = make_cube(np.exp(-((x * x + y * y + z * z) / 2.0)), origin=(ax[0],) * 3)
    e_syn = make_cube(x, origin=(ax[0],) * 3)
    for style in ("schematic", "flat", "banded", "smooth", "contour", "dot"):
        surf = build_esp_surface(
            d_syn, e_syn, ESPParams(isovalue=0.1), fixed_bounds=(-15.0, 15.0, -15.0, 15.0), surface_style=style
        )
        assert surf.img_bounds is not None
        assert all(-14.0 < b < 14.0 for b in surf.img_bounds)
        svg_text = "\n".join(esp_surface_svg(surf, scale=10.0, cx=0.0, cy=0.0, canvas_w=400, canvas_h=400))
        assert "<image" not in svg_text
        assert "<path" in svg_text
        assert "<clipPath" in svg_text

    # Issue #130: caffeine ESP styles export cleanly to PDF via cairosvg; reuse banded state for outline check
    banded_state: SceneState | None = None
    for style in ("schematic", "flat", "banded", "smooth"):
        cfg = RenderConfig(auto_orient=False, surface_style=style, surface_opacity=0.75)
        state = SceneState()
        esp = compute_esp_surface(caffeine, caffeine_dens_cube, caffeine_esp_cube, cfg, ESPParams(), state=state)
        if style == "schematic":
            assert len(esp.layers) >= 4
        if style == "banded":
            banded_state = state
        svg = render_svg(caffeine.graph, cfg, state=state)
        assert "<image" not in svg
        assert 'fill="none" stroke="' not in svg.split("</defs>")[-1] or style not in ("banded", "smooth", "flat")
        if style in ("banded", "schematic"):
            pdf_bytes = cairosvg.svg2pdf(bytestring=svg.encode("utf-8"))
            assert pdf_bytes.startswith(b"%PDF")
            assert len(pdf_bytes) > 1000

    assert banded_state is not None
    cfg_out = RenderConfig(
        auto_orient=False,
        surface_style="banded",
        surface_opacity=0.75,
        surface_outline_width=2.5,
        surface_outline_color="#112233",
    )
    assert 'stroke="#112233"' in render_svg(caffeine.graph, cfg_out, state=banded_state)

    # Wireframe contour/mesh/dot emit distinct pure SVG 1.0 coloured wireframes
    svgs: dict[str, str] = {}
    for style in ("contour", "mesh", "dot"):
        surf = build_esp_surface(caffeine_dens_cube, caffeine_esp_cube, ESPParams(), palette="vik", surface_style=style)
        assert len(surf.wire_palette) >= 6
        assert len(surf.mesh_lines if style == "mesh" else surf.layers) >= 4
        svg = "\n".join(esp_surface_svg(surf, 30.0, 0.0, 0.0, 400, 400))
        assert "<mask" not in svg
        assert "<image" not in svg
        assert len(set(re.findall(r'stroke="(#[0-9a-fA-F]{6})"', svg))) >= 4
        svgs[style] = svg
    assert svgs["contour"] != svgs["mesh"]
    assert svgs["contour"] != svgs["dot"]
    assert "h.1" in svgs["dot"]
    assert "h.1" not in svgs["contour"]


def test_esp_dipolar_range_constant_field_and_scale_invariance():
    """3D ESP shell range includes back hemisphere; constant fields map to midpoint; 1e-7 scaling is invariant."""
    n = 18
    ax = np.linspace(-3.0, 3.0, n)
    xx, yy, zz = np.meshgrid(ax, ax, ax, indexing="ij")
    step = 6.0 / (n - 1)
    c_d = make_cube(
        np.exp(-(xx**2 + yy**2 + zz**2) / 2.0).astype(np.float32), origin=(-3.0, -3.0, -3.0), step=step, atoms=()
    )
    c_dip = make_cube(np.where(zz >= 0, -0.1, 0.5).astype(np.float32), origin=(-3.0, -3.0, -3.0), step=step, atoms=())
    rng = esp_isosurface_range(c_d, c_dip, 0.2)
    assert rng is not None
    assert rng[0] < -0.05
    assert rng[1] > 0.45

    c_const = make_cube(np.full((n, n, n), 0.123, dtype=np.float32), origin=(-3.0, -3.0, -3.0), step=step, atoms=())
    s_const = build_esp_surface(c_d, c_const, ESPParams(isovalue=0.2), palette="vik", surface_style="banded")
    assert s_const.base_color == palette_color("vik", 0.5).hex
    assert s_const.esp_bands == []

    c_e1 = make_cube(xx.astype(np.float32), origin=(-3.0, -3.0, -3.0), step=step, atoms=())
    c_e7 = make_cube((xx * 1e-7).astype(np.float32), origin=(-3.0, -3.0, -3.0), step=step, atoms=())
    s_e1 = build_esp_surface(c_d, c_e1, ESPParams(isovalue=0.2), esp_range=(-2.0, 2.0), palette="vik")
    s_e7 = build_esp_surface(c_d, c_e7, ESPParams(isovalue=0.2), esp_range=(-2e-7, 2e-7), palette="vik")
    assert len(s_e1.esp_bands) > 0
    assert len(s_e7.esp_bands) == len(s_e1.esp_bands)

    pts2, rads2 = np.array([[-1.2, 0.0, 0.0], [1.2, 0.0, 0.0]]), np.array([1.7, 1.7])
    ms_1 = build_molecular_surface(
        pts2, rads2, atom_scalars=np.array([-1.0, 1.0]), scalar_range=(-1.0, 1.0), palette="vik"
    )
    ms_7 = build_molecular_surface(
        pts2, rads2, atom_scalars=np.array([-1e-7, 1e-7]), scalar_range=(-1e-7, 1e-7), palette="vik"
    )
    assert ms_1.lobe is not None
    assert ms_7.lobe is not None
    assert len(ms_1.lobe.prop_bands) > 0
    assert len(ms_7.lobe.prop_bands) == len(ms_1.lobe.prop_bands)


@pytest.mark.parametrize("prime_only", [True, False])
@pytest.mark.parametrize(
    ("params", "message"), [(ESPParams(), "auxiliary potential"), (NCIParams(), "auxiliary gradient")]
)
def test_recompute_surface_requires_aux_cube(caffeine, caffeine_dens_cube, prime_only, params, message):
    pose = RigidTransform(np.eye(3), np.zeros(3), np.zeros(3))
    bound = BoundSurface(caffeine_dens_cube, params, pose)
    cache = SurfaceCache()
    with pytest.raises(ValueError, match=message):
        recompute_surface(bound, caffeine.graph, RenderConfig(), cache, state=SceneState(), prime_only=prime_only)
    assert not cache.prepared_cubes


# ---------------------------------------------------------------------------
# 3D Raycasting
# ---------------------------------------------------------------------------


def test_raycast_catches_thin_front_sheet_over_rear_block():
    """Conservative front-voxel bracketing never skips a 1-voxel front sheet onto a rear block."""
    step_bohr = 0.10 / BOHR_TO_ANG
    dens = np.zeros((15, 15, 100), dtype=np.float32)
    dens[3:12, 3:12, 90] = 0.002
    dens[3:12, 3:12, 40:52] = 0.010
    z_vals = np.arange(100, dtype=np.float32) * 0.10
    esp = np.broadcast_to(z_vals[None, None, :], (15, 15, 100)).astype(np.float32).copy()
    rc = raycast_cube_isosurface(
        make_cube(dens, step=step_bohr, atoms=()),
        0.001,
        None,
        None,
        None,
        esp_cube=make_cube(esp, step=step_bohr, atoms=()),
        res=72,
    )
    assert rc is not None
    assert rc.hit.any()
    assert rc.esp_front is not None
    assert float(np.median(rc.z_front[rc.hit])) > 8.95
    assert float(np.median(rc.esp_front[rc.hit])) > 8.95

    dens_ext = np.zeros((15, 15, 500), dtype=np.float32)
    dens_ext[5:8, 5:8, 450] = 0.001001
    dens_ext[3:12, 3:12, 250] = 0.001001
    dens_ext[3:12, 3:12, 20:40] = 0.010
    rc_ext = raycast_cube_isosurface(make_cube(dens_ext, step=step_bohr, atoms=()), 0.001, None, None, None, res=60)
    assert rc_ext is not None
    gx_e, gy_e = np.meshgrid(
        np.linspace(rc_ext.x_min, rc_ext.x_max, rc_ext.resolution),
        np.linspace(rc_ext.y_min, rc_ext.y_max, rc_ext.resolution),
    )
    patch_mask = (gx_e > 0.82) & (gx_e < 1.05) & (gy_e > 0.45) & (gy_e < 0.75) & rc_ext.hit
    assert patch_mask.any()
    assert float(rc_ext.z_front[patch_mask].min()) > 24.95


def test_raycast_signed_negative_and_low_amplitude_cubes():
    """Signed, negative-iso, and tiny-amplitude cubes preserve silhouettes without OOB false hits."""
    ax, x, y, z = _centered_xyz(16, 0.5)
    neg_cube = make_cube(
        (-1.0 + 0.95 * np.exp(-((x * x + y * y + z * z) / 2.0))).astype(np.float32), origin=(ax[0],) * 3
    )
    rc_neg = raycast_cube_isosurface(neg_cube, -0.3, None, None, None, res=48)
    assert rc_neg is not None
    assert 0.01 < float(rc_neg.hit.mean()) < 0.5
    assert float((rc_neg.max_val >= -0.3).mean()) < 0.5

    ax2 = np.linspace(-3.0, 3.0, 16)
    x2, y2, z2 = np.meshgrid(ax2, ax2, ax2, indexing="ij")
    c_pos = make_cube(
        (np.exp(-(x2**2 + y2**2 + z2**2) / 1.5) - 0.5).astype(np.float32),
        origin=(-3.0, -3.0, -3.0),
        step=6.0 / 15,
        atoms=(),
    )
    rc_pos = raycast_cube_isosurface(c_pos, 0.2, None, None, None, res=64)
    assert rc_pos is not None
    assert rc_pos.hit.any()
    assert np.isfinite(rc_pos.z_front[rc_pos.hit]).all()

    xs, gx, gy, gz = _centered_xyz(18, 0.4)
    field_tiny = (0.005 * (1.0 - np.sqrt(gx**2 + gy**2 + gz**2) / 2.0)).astype(np.float32)
    c_tiny = make_cube(field_tiny, origin=np.full(3, xs[0] / BOHR_TO_ANG), step=0.4 / BOHR_TO_ANG, atoms=())
    rc_tiny = raycast_cube_isosurface(c_tiny, 0.0, None, None, None, res=60)
    assert rc_tiny is not None
    assert int(rc_tiny.hit.sum()) > 400


def test_raycast_boundary_esp_clamping_and_edge_geometries():
    """Boundary ESP clamping, small coarse ROI, rotated 260x10x260 DDA, triclinic cells, and full_max dual sheets."""
    # Upper-face boundary + rotated boundary ESP clamping
    v10 = np.zeros((10, 10, 10), dtype=np.float32)
    v10[:, :, 8:] = 1.0
    rc10 = raycast_cube_isosurface(
        make_cube(v10, step=1.0, atoms=()),
        0.5,
        None,
        None,
        None,
        esp_cube=make_cube(np.full((10, 10, 10), 42.0), step=1.0, atoms=()),
        res=40,
    )
    assert rc10 is not None
    assert rc10.hit.any()
    assert rc10.esp_front is not None
    assert np.allclose(rc10.esp_front[rc10.hit], 42.0)

    ang = 0.6
    rot_ob = np.array([[np.cos(ang), 0.0, np.sin(ang)], [0.0, 1.0, 0.0], [-np.sin(ang), 0.0, np.cos(ang)]])
    rc42 = raycast_cube_isosurface(
        make_cube(np.ones((16, 16, 16)), origin=(-3.0, -3.0, -3.0), step=6.0 / 15, atoms=()),
        0.5,
        rot_ob,
        np.zeros(3),
        np.zeros(3),
        esp_cube=make_cube(np.full((16, 16, 16), 42.0), origin=(-3.0, -3.0, -3.0), step=6.0 / 15, atoms=()),
        res=64,
    )
    assert rc42 is not None
    assert rc42.hit.any()
    assert rc42.esp_front is not None
    assert np.allclose(rc42.esp_front[rc42.hit], 42.0, atol=1e-4)

    # Small coarse cube survives ROI threshold
    small_arr = np.zeros((16, 16, 16), dtype=np.float32)
    small_arr[7:10, 7:10, 7:10] = 1.0
    rc_small = raycast_cube_isosurface(make_cube(small_arr, step=0.85), 0.5, None, None, None, res=145)
    assert rc_small is not None
    assert rc_small.hit.any()

    # Rotated 260x10x260 grid (no float32 DDA ULP collapse)
    v260 = np.zeros((260, 10, 260), dtype=np.float32)
    v260[10:250, 2:8, 10:250] = 1.0
    a37 = np.deg2rad(37.0)
    rot37 = np.array([[np.cos(a37), 0.0, np.sin(a37)], [0.0, 1.0, 0.0], [-np.sin(a37), 0.0, np.cos(a37)]])
    rc260 = raycast_cube_isosurface(
        make_cube(v260, steps=np.diag([0.2, 2.0, 0.2]), atoms=()), 0.5, rot37, np.zeros(3), np.zeros(3), res=60
    )
    assert rc260 is not None
    assert int(rc260.hit.sum()) > 200

    # Sheared triclinic cube
    vtri = np.zeros((16, 16, 16), dtype=np.float32)
    vtri[3:13, 3:13, 3:13] = 1.0
    rctri = raycast_cube_isosurface(
        make_cube(vtri, steps=np.array([[1.0, 0.6, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, 1.0]]), atoms=()),
        0.5,
        None,
        None,
        None,
        res=60,
    )
    assert rctri is not None
    assert int(rctri.hit.sum()) > 100

    # Dual thin sheets with full_max=True
    vdual = np.zeros((16, 16, 20), dtype=np.float32)
    vdual[4:12, 4:12, 3] = 2.0
    vdual[4:12, 4:12, 15] = 2.0
    rcdual = raycast_cube_isosurface(make_cube(vdual, step=0.5, atoms=()), 0.5, None, None, None, full_max=True, res=60)
    assert rcdual is not None
    assert rcdual.hit.any()
    assert float(np.median(rcdual.z_front[rcdual.hit])) > 3.5
    assert float(np.median(rcdual.max_val[rcdual.hit])) > 1.8


def test_eval_cell_cubic_corners_float32_iso_boundary():
    """Float32/float64 iso boundary (iso=0.002) never leaves z_front=NaN on hit."""
    iso_bnd = 0.002
    c_lo = np.array([np.nextafter(np.float32(iso_bnd), np.float32(0.0))], dtype=np.float32)
    c_hi = np.array([np.float32(0.01)], dtype=np.float32)
    z0 = np.array([0], dtype=np.int32)
    f5 = np.array([0.5], dtype=np.float32)
    h_b, zf_b, _ = _eval_cell_cubic_corners(
        c_lo,
        c_hi,
        c_lo,
        c_hi,
        c_lo,
        c_hi,
        c_lo,
        c_hi,
        z0,
        z0,
        z0,
        f5,
        f5,
        np.array([0.0], dtype=np.float32),
        np.float32(0.0),
        np.float32(0.0),
        np.float32(1.0),
        np.array([0.0], dtype=np.float32),
        np.array([1.0], dtype=np.float32),
        iso_bnd,
        np.array([True]),
    )
    assert bool(h_b[0])
    assert np.isfinite(zf_b[0])


# ---------------------------------------------------------------------------
# Molecular surfaces (--surf), shading strength, creases, selectors & hide_metals
# ---------------------------------------------------------------------------


def test_molecular_and_cavity_surfaces_pure_vector(caffeine):
    """External molecular surface (uniform/property/contour) and enclosed 3D cavity emit pure vector SVG."""
    host_pos = _shell_points(5.0)
    host_rad = np.full(len(host_pos), 1.7)

    ext = build_molecular_surface(host_pos, host_rad, surface_style="banded", grid_res=80)
    assert ext.lobe is not None
    assert len(ext.lobe.shade_bands) >= 3
    ext_svg = "\n".join(molecular_surface_svg(ext, 30.0, 0.0, 0.0, 400, 400))
    assert "<clipPath" in ext_svg
    assert "<image" not in ext_svg

    prop_ext = build_molecular_surface(
        host_pos, host_rad, surface_style="smooth", grid_res=80, atom_scalars=host_pos[:, 0], palette="vik"
    )
    assert prop_ext.lobe is not None
    assert len(prop_ext.lobe.prop_bands) >= 4
    prop_svg = "\n".join(molecular_surface_svg(prop_ext, 30.0, 0.0, 0.0, 400, 400))
    assert "<clipPath" in prop_svg
    assert 'fill="none" stroke="' not in prop_svg

    pos_c = np.array([d["position"] for _, d in caffeine.graph.nodes(data=True)], dtype=float)
    ms_wire = build_molecular_surface(
        pos_c, np.full(len(pos_c), 1.5), atom_scalars=pos_c[:, 0], surface_style="contour", grid_res=64
    )
    assert 'fill="none" stroke="' in "\n".join(molecular_surface_svg(ms_wire, 30.0, 0.0, 0.0, 300, 300))

    vol = compute_cavity_volume(host_pos, host_rad, grid_n=36)
    assert vol is not None
    assert vol.cube is not None
    assert len(vol.voxels_3d) >= 10
    assert float(np.linalg.norm(vol.voxels_3d, axis=1).max()) < 4.5
    cav = project_cavity_surface(vol, surface_style="banded", grid_res=80)
    assert cav.lobe is not None
    assert len(cav.lobe.shade_bands) >= 4
    assert "<clipPath" in "\n".join(molecular_surface_svg(cav, 30.0, 0.0, 0.0, 400, 400))


def test_surface_gradient_strength_scales_surface_shading(caffeine, caffeine_dens_cube, caffeine_esp_cube):
    """surface_gradient_strength=0 flattens single-colour/ESP/property surfaces; higher strength raises contrast."""
    svg_s0 = str(render(caffeine, surf=True, surface_style="banded", surface_gradient_strength=0.0, orient=False))
    svg_flat = str(render(caffeine, surf=True, surface_style="flat", orient=False))
    assert "sclip_" not in svg_s0
    assert abs(len(svg_s0) - len(svg_flat)) < 200

    esp_zero = build_esp_surface(
        caffeine_dens_cube, caffeine_esp_cube, ESPParams(), surface_style="banded", surface_gradient_strength=0.0
    )
    assert esp_zero.rim_bands == []
    assert esp_zero.specular_bands == []
    esp_hi = build_esp_surface(
        caffeine_dens_cube, caffeine_esp_cube, ESPParams(), surface_style="banded", surface_gradient_strength=2.0
    )
    esp_lo = build_esp_surface(
        caffeine_dens_cube, caffeine_esp_cube, ESPParams(), surface_style="banded", surface_gradient_strength=0.5
    )
    assert esp_hi.rim_bands
    assert esp_lo.rim_bands
    assert esp_hi.rim_bands[0][1] > esp_lo.rim_bands[0][1]

    pos = np.array([d["position"] for _, d in caffeine.graph.nodes(data=True)], dtype=float)
    ms_prop0 = build_molecular_surface(
        pos,
        np.full(len(pos), 1.5),
        atom_scalars=pos[:, 0],
        surface_style="banded",
        surface_gradient_strength=0.0,
        grid_res=64,
    )
    assert ms_prop0.lobe is not None
    assert ms_prop0.lobe.shadow_bands == []
    assert ms_prop0.lobe.highlight_bands == []

    ms_uni0 = build_molecular_surface(
        np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]),
        np.array([1.7, 1.7]),
        surface_style="banded",
        surface_gradient_strength=0.0,
        grid_res=48,
    )
    assert ms_uni0.lobe is not None
    assert ms_uni0.lobe.shade_bands == []


def test_mol_surface_outline_config_immutability_and_bounds(caffeine):
    """MolecularSurface inherits config outline, keeps RenderConfig immutable, handles bare hex/evenodd/large span."""
    shared_cfg = RenderConfig(auto_orient=False)
    assert "<svg" in str(render(caffeine, config=shared_cfg, surf=True))
    assert not hasattr(shared_cfg, "mol_surfaces")

    pos = np.array([d["position"] for _, d in caffeine.graph.nodes(data=True)], dtype=float)
    ms = build_molecular_surface(pos, np.full(len(pos), 1.5), surface_style="banded", grid_res=64)
    assert ms.outline_width is None
    assert 'stroke="#112233"' not in render_svg(
        caffeine.graph, RenderConfig(auto_orient=False), state=SceneState(mol_surfaces=[ms])
    )
    assert 'stroke="#112233"' in render_svg(
        caffeine.graph,
        RenderConfig(auto_orient=False, surface_outline_width=2.0, surface_outline_color="#112233"),
        state=SceneState(mol_surfaces=[ms]),
    )

    p2, r2 = np.array([[-0.9, 0.0, 0.0], [0.9, 0.0, 0.0]]), np.array([1.7, 1.7])
    svg_hex = "\n".join(
        molecular_surface_svg(
            build_molecular_surface(p2, r2, color="ff0000", surface_style="flat", grid_res=60), 20.0, 0.0, 0.0, 300, 300
        )
    )
    assert 'fill="#ff0000"' in svg_hex
    assert 'fill="ff0000"' not in svg_hex
    svg_prop = "\n".join(
        molecular_surface_svg(
            build_molecular_surface(p2, r2, atom_scalars=np.array([-1.0, 1.0]), surface_style="banded", grid_res=60),
            20.0,
            0.0,
            0.0,
            300,
            300,
        )
    )
    assert 'clip-rule="evenodd"' in svg_prop
    assert '<clipPath id="' in svg_prop
    assert 'fill-rule="evenodd"/></clipPath>' not in svg_prop

    # Elongated chain viewBox + 220 A span + constant scalar
    g_chain = make_graph(
        [("C", (i * 1.54, 0.0, 0.0), {"atomic_number": 6}) for i in range(15)], [(i - 1, i) for i in range(1, 15)]
    )
    m_vb = re.search(r'viewBox="0 0 (\d+) (\d+)"', str(render(Molecule(graph=g_chain), orient=False, surf=True)))
    assert m_vb is not None
    assert int(m_vb.group(2)) < int(m_vb.group(1)) * 0.5

    ms_big = build_molecular_surface(np.array([[-110.0, 0.0, 0.0], [110.0, 0.0, 0.0]]), np.array([1.7, 1.7]))
    assert ms_big.lobe is not None
    assert len(ms_big.lobe.loops) >= 2
    ms_const = build_molecular_surface(
        np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]),
        np.array([1.7, 1.7]),
        atom_scalars=np.array([5.0, 5.0]),
        palette="vik",
    )
    assert ms_const.lobe is not None
    assert ms_const.lobe.prop_base_color == palette_color("vik", 0.5).hex
    assert ms_const.lobe.prop_bands == []


def test_project_25d_spheres_occlusion_and_permutation_invariance():
    """Back atoms never bleed through front scalars, and atom reordering is scalar-invariant."""
    pos_occ = np.array([[0.0, 0.0, 10.0], *[[0.0, 0.0, -10.0 - k] for k in range(5)]], dtype=float)
    sc = _project_25d_spheres(
        pos_occ, np.full(6, 1.7), grid_res=60, atom_scalars=np.array([1.0, -1.0, -1.0, -1.0, -1.0, -1.0])
    ).scalars
    assert sc is not None
    assert float(sc[30, 30]) > 0.9

    pos, rad, vals = np.array([[-0.9, 0.0, 0.0], [0.9, 0.0, 0.0]]), np.array([1.7, 1.7]), np.array([-1.0, 1.0])
    f1 = _project_25d_spheres(pos, rad, atom_scalars=vals, grid_res=80).scalars
    f2 = _project_25d_spheres(pos[::-1], rad[::-1], atom_scalars=vals[::-1], grid_res=80).scalars
    assert f1 is not None
    assert f2 is not None
    assert float(np.max(np.abs(f1 - f2))) < 1e-5


def test_flat_surface_depth_jump_creases_across_surface_types(caffeine, caffeine_dens_cube, caffeine_esp_cube):
    """Flat stays crease-free; creased extracts ink outlines + interior depth-jump creases across surface types."""
    pos = np.array([[0.0, 0.0, 5.0], [1.8, 0.0, 5.0], [0.9, 1.4, -2.0], [2.4, 1.4, -2.0]], dtype=float)
    rad = np.full(4, 2.2)
    ms_flat = build_molecular_surface(pos, rad, surface_style="flat", grid_res=90, outline_width=1.4)
    assert ms_flat.lobe is not None
    assert ms_flat.lobe.crease_lines == []

    ms_cr = build_molecular_surface(pos, rad, surface_style="creased", grid_res=90, outline_width=1.4)
    assert ms_cr.lobe is not None
    assert len(ms_cr.lobe.crease_lines) >= 1
    assert 'stroke-linecap="round"' in "\n".join(molecular_surface_svg(ms_cr, 25.0, 0.0, 0.0, 400, 400))
    assert 'stroke-linecap="round"' not in "\n".join(
        molecular_surface_svg(ms_cr, 25.0, 0.0, 0.0, 400, 400, outline_width=0.0)
    )

    ms_sc = build_molecular_surface(
        pos, rad, atom_scalars=np.array([0.0, 0.3, 0.7, 1.0]), surface_style="creased", grid_res=90, outline_width=1.4
    )
    assert ms_sc.lobe is not None
    assert len(ms_sc.lobe.crease_lines) >= 1
    assert 'stroke-linecap="round"' in "\n".join(molecular_surface_svg(ms_sc, 25.0, 0.0, 0.0, 400, 400))

    dens_cr = build_density_contours(caffeine_dens_cube, 0.001, "#4682b4", surface_style="creased")
    assert dens_cr.lobes
    assert "<path " in "\n".join(
        dens_layers_svg(dens_cr, 0.7, 40.0, 0.0, 0.0, 400, 400, surface_style="creased", outline_width=1.2)
    )
    esp_cr = build_esp_surface(caffeine_dens_cube, caffeine_esp_cube, ESPParams(), surface_style="creased")
    assert esp_cr.outer_loops
    assert "<clipPath" in "\n".join(esp_surface_svg(esp_cr, 40.0, 0.0, 0.0, 400, 400, 0.7, outline_width=1.2))

    svg_auto = str(render(caffeine, surf=True, surface_style="creased", orient=False))
    m_sw = re.search(r'fill="#4682b4"[^>]*stroke="#000000" stroke-width="([0-9.]+)"', svg_auto)
    assert m_sw is not None
    assert 1.2 <= float(m_sw.group(1)) <= 1.6


def test_resolve_surface_nodes_filtered_supercell_and_validation(caffeine):
    """resolve_surface_nodes handles filtered graphs, supercell replicas, ghosts, and invalid selectors."""
    assert resolve_surface_nodes([], caffeine.graph) == ()
    bad_specs: list[Any] = [[0], [-1], [999], [True]]
    for bad in bad_specs:
        with pytest.raises(ValueError, match="surf:"):
            resolve_surface_nodes(bad, caffeine.graph)
    with pytest.raises(ValueError, match="invalid atom range"):
        resolve_surface_nodes("1,5-2", caffeine.graph)
    with pytest.raises(ValueError, match=">= 1"):
        resolve_surface_nodes("0", caffeine.graph)

    g_filt = make_graph(
        [("C", (0.0, 0.0, 0.0), {_ORIGINAL_INDEX_ATTR: 9}), ("N", (1.5, 0.0, 0.0), {_ORIGINAL_INDEX_ATTR: 10})]
    )
    assert resolve_surface_nodes([10, 11], g_filt) == (0, 1)
    assert resolve_surface_nodes("10-11", g_filt) == (0, 1)
    with pytest.raises(ValueError, match="excluded"):
        resolve_surface_nodes([1], g_filt)

    g_rep = make_graph(
        [("C", (4.0, 0.0, 0.0), {_ORIGINAL_INDEX_ATTR: 1}), ("C", (24.0, 0.0, 0.0), {_ORIGINAL_INDEX_ATTR: 1})]
    )
    assert resolve_surface_nodes("2", g_rep) == (0, 1)
    assert resolve_surface_nodes([2], g_rep) == (0, 1)

    g_sc = make_graph(
        [
            ("C", (0.0, 0.0, 0.0)),
            ("N", (2.0, 0.0, 0.0)),
            ("N", (12.0, 0.0, 0.0), {STYLE_SOURCE: 1}),
            ("N", (-8.0, 0.0, 0.0), {STYLE_SOURCE: 1, "image": True}),
        ]
    )
    assert resolve_surface_nodes("2", g_sc) == (1, 2)
    assert resolve_surface_nodes([2], g_sc) == (1, 2)
    with pytest.raises(ValueError, match="out of range"):
        resolve_surface_nodes("1,999", g_sc)


def test_recompute_surface_primes_style_source_and_hide_metals_remapping():
    """recompute_surface caches STYLE_SOURCE scalars during priming; _hide_metals preserves supercell/legend ranges."""
    g_rep = make_graph([("C", (0.0, 0.0, 0.0), {STYLE_SOURCE: 0}), ("C", (2.0, 0.0, 0.0), {STYLE_SOURCE: 0})])
    cfg_rep = RenderConfig(atom_cmap={0: 0.75})
    surf_b = BoundSurface(None, SurfParams(indices=(1,)), RigidTransform(np.eye(3), np.zeros(3), np.zeros(3)))
    cache, state_rep = SurfaceCache(), SceneState()
    recompute_surface(surf_b, g_rep, cfg_rep, cache, state=state_rep, prime_only=True)
    g_stripped = g_rep.copy()
    del g_stripped.nodes[1][STYLE_SOURCE]
    recompute_surface(surf_b, g_stripped, cfg_rep, cache, state=state_rep, prime_only=False)
    assert state_rep.mol_surfaces
    assert state_rep.mol_surfaces[0].lobe is not None
    assert state_rep.mol_surfaces[0].lobe.prop_base_color != ""

    g_sc = make_graph(
        [
            ("Fe", (0.0, 0.0, 0.0), {"atomic_number": 26}),
            ("N", (2.0, 0.0, 0.0), {"atomic_number": 7}),
            ("O", (3.2, 0.0, 0.0), {"atomic_number": 8}),
            ("Fe", (10.0, 0.0, 0.0), {"atomic_number": 26, STYLE_SOURCE: 0}),
            ("N", (12.0, 0.0, 0.0), {"atomic_number": 7, STYLE_SOURCE: 1}),
        ]
    )
    cfg_sc = RenderConfig(atom_cmap={0: -1.0, 1: 0.5, 2: 0.75})
    out = _hide_metals(Molecule(graph=g_sc), cfg_sc)
    assert out.graph.number_of_nodes() == 3
    assert out.graph.nodes[2][STYLE_SOURCE] == 0
    assert cfg_sc.atom_cmap == {0: 0.5, 1: 0.75}
    assert resolve_surface_nodes("2", out.graph) == (0, 2)
    assert resolve_surface_nodes([2], out.graph) == (0, 2)

    g_leg = make_graph([("Pd", (0.0, 0.0, 0.0)), ("C", (2.0, 0.0, 0.0)), ("C", (-2.0, 0.0, 0.0))], [(0, 1), (0, 2)])
    cfg_leg = RenderConfig(auto_orient=False, atom_cmap={0: 10.0, 1: 0.0, 2: 1.0})
    mol_leg = Molecule(graph=g_leg)
    legend = bind_appearance(mol_leg.graph, cfg_leg)
    assert legend is not None
    assert (legend.vmin, legend.vmax) == (0.0, 10.0)
    mol_hidden = _hide_metals(mol_leg, cfg_leg)
    scalars, s_range = _resolve_surf_scalars(mol_hidden.graph, sorted(mol_hidden.graph.nodes()), cfg_leg, legend=legend)
    assert scalars is not None
    assert s_range == (0.0, 10.0)


# ---------------------------------------------------------------------------
# Void cavities (--void & compute_void)
# ---------------------------------------------------------------------------


def test_render_api_surf_and_void_static_and_gif(caffeine, pd_cage_quick, inline_gif, tmp_path):
    """render() and render_gif() support first-class surf= and void= selectors."""
    svg_surf = str(render(caffeine, surf=True, surf_color="teal", surf_layer="back", orient=False))
    assert "<clipPath" in svg_surf
    assert "<image" not in svg_surf
    assert "<clipPath" in str(
        render(caffeine, surf="1-6", cmap={i + 1: float(i) for i in range(6)}, cmap_palette="vik", orient=False)
    )

    svg_void = str(
        render(
            pd_cage_quick,
            config="mtube",
            unbond=["Pd"],
            void="1-138",
            void_color="#d97742",
            orient=False,
            canvas_size=240,
        )
    )
    assert "<clipPath" in svg_void
    assert "<image" not in svg_void

    # Fast 27-atom host+guest cage for rotating void GIF coverage
    cage_mol = _carbon_mol(np.vstack([_shell_points(5.0), [[0.0, 0.0, 0.0]]]))
    gif_out = tmp_path / "cage_void.gif"
    render_gif(
        cage_mol, void="1-26", orient=False, gif_rot="y", rot_frames=2, gif_fps=8, canvas_size=120, output=str(gif_out)
    )
    assert gif_out.is_file()
    assert gif_out.stat().st_size > 500


def test_cavity_off_origin_and_multi_replica_supercell():
    """Off-origin (+500 A) and multi-replica supercell cavities avoid float32 cancellation and exterior leaks."""
    offset = np.array([500.0, -350.0, 420.0])
    pos_off = _shell_points(5.0, tuple(offset))
    vol_off = compute_cavity_volume(pos_off, np.full(len(pos_off), 1.7), grid_n=32)
    assert vol_off is not None
    assert float(np.linalg.norm(vol_off.voxels_3d - offset, axis=1).max()) < 4.5

    host_pos = np.vstack([_shell_points(5.0), _shell_points(5.0, (18.0, 0.0, 0.0))])
    vol = compute_cavity_volume(host_pos, np.full(len(host_pos), 1.7))
    assert vol is not None
    assert vol.cube is not None
    xs = vol.voxels_3d[:, 0]
    in_a, in_b = (xs > -4.5) & (xs < 4.5), (xs > 13.5) & (xs < 22.5)
    assert int(in_a.sum()) >= 10
    assert int(in_b.sum()) >= 10
    assert bool((in_a | in_b).all())


def test_cavity_minimax_open_plates_multi_scale_and_no_bulge():
    """Minimax + 3V cavity SDF rejects open plates, avoids face bulge, and finds multi-scale cavities."""

    def _sphere(r: float) -> np.ndarray:
        phi = np.linspace(0, np.pi, 10)[1:-1]
        th = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        pp, tt = np.meshgrid(phi, th)
        pts = (
            np.column_stack(
                [np.sin(pp.ravel()) * np.cos(tt.ravel()), np.sin(pp.ravel()) * np.sin(tt.ravel()), np.cos(pp.ravel())]
            )
            * r
        )
        return np.vstack([pts, [[0.0, 0.0, r], [0.0, 0.0, -r]]])

    xs = np.linspace(-5.0, 5.0, 7)
    xx, yy = np.meshgrid(xs, xs)
    plates = np.vstack(
        [
            np.column_stack([xx.ravel(), yy.ravel(), np.full(49, 5.0)]),
            np.column_stack([xx.ravel(), yy.ravel(), np.full(49, -5.0)]),
        ]
    )
    assert compute_cavity_volume(plates, np.full(len(plates), 1.7)) is None

    edges = []
    for a in (-5.0, 5.0):
        for b in (-5.0, 5.0):
            t = np.linspace(-5.0, 5.0, 7)
            edges.extend(
                [
                    np.column_stack([t, np.full(7, a), np.full(7, b)]),
                    np.column_stack([np.full(7, a), t, np.full(7, b)]),
                    np.column_stack([np.full(7, a), np.full(7, b), t]),
                ]
            )
    cube_cage = np.unique(np.vstack(edges), axis=0)
    cv_cube = compute_cavity_volume(cube_cage, np.full(len(cube_cage), 1.5))
    assert cv_cube is not None
    assert float(np.abs(cv_cube.voxels_3d).max()) <= 5.0

    small = _sphere(2.15)
    assert compute_cavity_volume(small, np.full(len(small), 1.5)) is None
    cv_small = compute_cavity_volume(small, np.full(len(small), 1.5), min_volume=0.0)
    assert cv_small is not None
    assert len(cv_small.voxels_3d) > 10

    hier = np.vstack([_sphere(5.0) + np.array([-10.0, 0.0, 0.0]), _sphere(3.2) + np.array([10.0, 0.0, 0.0])])
    cv_hier = compute_cavity_volume(hier, np.full(len(hier), 1.5))
    assert cv_hier is not None
    assert (cv_hier.voxels_3d[:, 0] < -5.0).any()
    assert (cv_hier.voxels_3d[:, 0] > 5.0).any()
    assert not (np.abs(cv_hier.voxels_3d[:, 0]) < 2.0).any()


def test_cavity_immutability_wireframe_and_fast_sweeping():
    """Cavity voxels stay immutable across rotations, wireframe extracts contours, and fast-sweep handles labyrinths."""
    pts = [
        [
            4.2 * math.sqrt(max(0.0, 1.0 - z * z)) * math.cos(k * 2.399963229728653),
            4.2 * math.sqrt(max(0.0, 1.0 - z * z)) * math.sin(k * 2.399963229728653),
            4.2 * z,
        ]
        for k in range(80)
        for z in (1.0 - 2.0 * (k + 0.5) / 80,)
    ]
    cage = np.asarray(pts, dtype=float)
    cv = compute_cavity_volume(cage, np.full(len(cage), 1.5), grid_n=36)
    assert cv is not None
    assert not cv.voxels_3d.flags.writeable
    snap = cv.voxels_3d.copy()
    rot_y = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    ms1 = project_cavity_surface(cv, rot=rot_y, source_center=np.array([0.5, 0.0, 0.0]), target_center=np.zeros(3))
    ms2 = project_cavity_surface(cv, rot=rot_y, source_center=np.array([0.5, 0.0, 0.0]), target_center=np.zeros(3))
    assert np.array_equal(cv.voxels_3d, snap)
    assert ms1.lobe is not None
    assert ms2.lobe is not None
    assert len(ms1.lobe.loops) == len(ms2.lobe.loops)

    ms_wire = project_cavity_surface(cv, surface_style="contour", surface_bands=6)
    assert ms_wire.lobe is not None
    assert ms_wire.lobe.mesh_iso_loops

    clear = np.full((7, 7, 7), -1.0, dtype=np.float32)
    path: list[tuple[int, int, int]] = [(0, 1, 1), (1, 1, 1)]
    for z in (1, 2, 3, 4, 5):
        xs = range(1, 6) if z % 2 == 1 else range(5, 0, -1)
        path.extend((x, 1 if z % 2 == 1 else 5, z) for x in xs)
        if z < 5:
            end_x = 5 if z % 2 == 1 else 1
            ys = range(1, 6) if z % 2 == 1 else range(5, 0, -1)
            path.extend((end_x, y, z) for y in ys)
            path.append((end_x, 5 if z % 2 == 1 else 1, z + 1))
    for i, j, k in path:
        clear[i, j, k] = 2.0
    assert float(_minimax_bottleneck_3d(clear)[path[-1]]) == pytest.approx(2.0, abs=1e-5)


def test_cavity_open_mouth_small_probe_and_d4h_scaling(caplog):
    """Two-probe cavity SDF preserves solid back walls, small-probe sub-chambers, and D4h scaling."""
    phi = np.linspace(0.05, np.pi - 0.05, 18)
    th = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    pp, tt = np.meshgrid(phi, th)
    pts = (
        np.column_stack(
            [np.sin(pp.ravel()) * np.cos(tt.ravel()), np.sin(pp.ravel()) * np.sin(tt.ravel()), np.cos(pp.ravel())]
        )
        * 10.0
    )
    shell = pts[pts[:, 0] <= 8.6]
    caplog.clear()
    with caplog.at_level("INFO", logger="xyzrender.mol_surface"):
        cv_mouth = compute_cavity_volume(shell, np.full(len(shell), 1.7))
    assert cv_mouth is not None
    assert cv_mouth.approx_volume > 1500.0
    assert "Void cavity:" in caplog.text
    assert float(cv_mouth.voxels_3d[:, 0].min()) < -7.0
    assert float(cv_mouth.voxels_3d[:, 0].max()) <= 10.0

    gx, gy, gz = np.meshgrid(
        np.linspace(-8.0, 4.5, 26), np.linspace(-4.5, 4.5, 19), np.linspace(-4.5, 4.5, 19), indexing="ij"
    )
    cand = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    r_a, r_b, r_t = (
        np.linalg.norm(cand - np.array([-4.0, 0.0, 0.0]), axis=1),
        np.linalg.norm(cand - np.array([1.5, 0.0, 0.0]), axis=1),
        np.hypot(cand[:, 1], cand[:, 2]),
    )
    in_void = (r_a < 3.6) | (r_b < 2.3) | ((cand[:, 0] >= -4.0) & (cand[:, 0] <= 1.5) & (r_t < 2.15))
    near_shell = (
        ((r_a >= 3.6) & (r_a <= 5.0))
        | ((r_b >= 2.3) & (r_b <= 3.7))
        | ((cand[:, 0] >= -4.0) & (cand[:, 0] <= 1.5) & (r_t >= 2.15) & (r_t <= 3.5))
    )
    two_ch = cand[near_shell & ~in_void]
    cv_small = compute_cavity_volume(two_ch, np.full(len(two_ch), 1.5), probe_radius=0.5, min_volume=0.0)
    assert cv_small is not None
    assert float(cv_small.voxels_3d[:, 0].min()) < -4.0
    assert float(cv_small.voxels_3d[:, 0].max()) > 1.0

    d4h = np.asarray(
        [[0.0, 0.0, 5.5], [0.0, 0.0, -5.5]]
        + [
            [
                (5.0 - 0.12 * z * z) * float(np.cos(np.deg2rad(a))),
                (5.0 - 0.12 * z * z) * float(np.sin(np.deg2rad(a))),
                z,
            ]
            for a in (0.0, 90.0, 180.0, 270.0)
            for z in (-4.2, -2.8, -1.4, 0.0, 1.4, 2.8, 4.2)
        ],
        dtype=float,
    )
    cv_1x = compute_cavity_volume(d4h, np.full(len(d4h), 1.7))
    cv_2x = compute_cavity_volume(d4h * 2.0, np.full(len(d4h), 1.7))
    assert cv_1x is not None
    assert cv_2x is not None
    assert float(np.linalg.norm(cv_1x.voxels_3d.mean(axis=0))) < 1e-6
    assert cv_2x.approx_volume > cv_1x.approx_volume * 3.0


def test_cavity_tight_dimer_and_unprimed_void_pose():
    """Tight dimer cavities respect min_volume and unprimed VoidParams pose never double-rotates."""
    dimer = np.vstack([_shell_points(3.1, (-6.0, 0.0, 0.0)), _shell_points(3.1, (6.0, 0.0, 0.0))])
    dimer_rad = np.full(len(dimer), 1.7)
    assert compute_cavity_volume(dimer, dimer_rad, grid_n=40, min_volume=4.0) is None
    vol = compute_cavity_volume(dimer, dimer_rad, grid_n=40, min_volume=2.0)
    assert vol is not None
    assert vol.approx_volume > 0.0
    assert vol.r_max > 0.0
    assert vol.n_cavities == 2

    pose = RigidTransform(axis_angle_matrix(np.array([0.0, 0.0, 1.0]), 90.0), np.zeros(3), np.zeros(3))
    g_rot = make_graph([("C", p) for p in pose.points(_shell_points(5.0, (4.0, 0.0, 0.0)))])
    state = SceneState()
    recompute_surface(
        BoundSurface(None, VoidParams(), pose),
        g_rot,
        RenderConfig(auto_orient=False),
        cache=SurfaceCache(),
        state=state,
    )
    assert len(state.mol_surfaces) == 1
    ms = state.mol_surfaces[0]
    assert abs(0.5 * (ms.x_min + ms.x_max)) < 1.0
    assert abs(0.5 * (ms.y_min + ms.y_max) - 4.0) < 1.0


def test_standalone_compute_void_and_two_probe_void_params():
    """Standalone compute_void() and render(..., void=VoidParams(...)) support two-probe config."""
    mol = _carbon_mol(_shell_points(5.0))
    v_auto = xr.compute_void(mol)
    assert v_auto is not None
    assert v_auto.approx_volume > 20.0
    assert v_auto.n_cavities == 1
    assert (v_2p := xr.compute_void(mol, probe=1.4, probe_out=4.0, trim=0.5)) is not None
    assert v_2p.approx_volume > 20.0
    assert (v_in := xr.compute_void(mol, probe=1.4)) is not None
    assert v_in.approx_volume > 20.0
    with pytest.raises(ValueError, match="probe_out"):
        xr.compute_void(mol, probe=4.0, probe_out=4.0)

    svg = str(
        xr.render(
            mol, void=VoidParams(color="teal", probe=1.4, probe_out=4.0), opacity=0.82, orient=False, canvas_size=220
        )
    )
    assert "msurf_0" in svg
    assert 'opacity="0.820"' in svg


def test_compute_void_enforces_min_volume_and_explicit_grid_n(pd_cage_quick):
    """compute_void honors post-smoothing min_volume (with/without probe) and explicit grid_n > 96."""
    mol = _carbon_mol(_shell_points(5.0))
    v_base = xr.compute_void(mol, grid_n=48)
    assert v_base is not None
    assert v_base.approx_volume > 20.0
    assert xr.compute_void(mol, min_volume=1000.0) is None
    assert xr.compute_void(mol, min_volume=1000.0, probe=0.5) is None
    assert xr.compute_void(mol, grid_n=48, min_volume=v_base.approx_volume + 1.0) is None

    v_cage = xr.compute_void(pd_cage_quick, atoms="1-138")
    assert v_cage is not None
    assert v_cage.approx_volume < 250.0
    assert xr.compute_void(pd_cage_quick, atoms="1-138", min_volume=250.0) is None

    # Elongated structure triggers the auto-96 cap on a compact grid while explicit grid_n=120 refines past 96.
    elong = _carbon_mol(np.vstack([_shell_points(5.0), [[65.0, 0.0, 0.0]]]))
    v_96 = xr.compute_void(elong, grid_n=96)
    v_120 = xr.compute_void(elong, grid_n=120)
    assert v_96 is not None
    assert v_120 is not None
    assert v_120.spacing < v_96.spacing * 0.85


def test_cavity_n_cavities_matches_final_smoothed_components():
    """n_cavities reflects surviving connected components after smoothing, not pre-smoothing candidates."""
    u = np.random.default_rng(7).normal(size=(80, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    pos = np.vstack([u * 4.2, u * 2.55 + np.array([12.0, 0.0, 0.0])])
    rad = np.full(len(pos), 1.7)
    vol_raw = compute_cavity_volume(pos, rad, grid_n=56, smooth_sigma=0.0, min_volume=0.0)
    assert vol_raw is not None
    assert vol_raw.n_cavities == 2
    for min_v in (0.0, 4.0):
        vol = compute_cavity_volume(pos, rad, grid_n=56, smooth_sigma=1.5, min_volume=min_v)
        assert vol is not None
        assert vol.cube is not None
        actual = len(connected_components_3d_flat(vol.cube.grid_data > 0.0))
        assert actual == 1
        assert vol.n_cavities == actual


# ---------------------------------------------------------------------------
# Generic --cube / --cube-map, unified cube_color, opacities & cache priming
# ---------------------------------------------------------------------------


def test_pore_cube_binary_and_sdf_spacings_auto_interleaved_dens(tmp_path, inline_gif, caffeine, caffeine_dens_cube):
    """Non-enclosing binary/SDF pore cubes auto-smooth and depth-interleave; enclosing QM cubes paint in front."""
    assert is_binary_grid(caffeine_dens_cube.grid_data) is False
    assert smooth_binary_cube(caffeine_dens_cube, 0.001) is caffeine_dens_cube
    caff_dens = build_density_contours(caffeine_dens_cube, isovalue=0.001, color="#4a7fb5")
    assert caff_dens.lobes[0].z_depth > max(pos[2] for _, pos in caffeine_dens_cube.atoms)

    host_coords = _octahedral_cage_coords()
    host_atoms = [("C", tuple(p.tolist())) for p in host_coords]
    host_z_min, host_z_max = float(host_coords[:, 2].min()), float(host_coords[:, 2].max())

    def _pore_cube(step_ang: float, *, binary: bool) -> CubeData:
        lo = -5.5
        n = round(11.0 / step_ang) + 1
        xs = lo + np.arange(n, dtype=float) * step_ang
        gx, gy, gz = np.meshgrid(xs, xs, xs, indexing="ij")
        r = np.sqrt(gx**2 + gy**2 + gz**2)
        grid = (r <= 2.4).astype(np.float32) if binary else (2.4 - r).astype(np.float32)
        return make_cube(grid, origin=np.full(3, lo / BOHR_TO_ANG), step=step_ang / BOHR_TO_ANG, atoms=host_atoms)

    coarse_bin_path = tmp_path / "pore_bin_0.70.cube"
    for sp in (0.7, 0.35):
        c_bin = _pore_cube(sp, binary=True)
        c_sdf = _pore_cube(sp, binary=False)
        if sp == 0.7:
            _write_cube_file(coarse_bin_path, c_bin)
            c_bin = parse_cube(coarse_bin_path)
        assert is_binary_grid(c_bin.grid_data) is True
        op_cache = SurfaceCache()
        sm = smooth_binary_cube(c_bin, 0.5, cache=op_cache)
        assert sm is not c_bin
        assert is_binary_grid(sm.grid_data) is False
        assert smooth_binary_cube(c_bin, 0.5, cache=op_cache) is sm

        assert host_z_min < build_density_contours(c_bin, isovalue=0.5, color="#cd853f").lobes[0].z_depth < host_z_max
        assert host_z_min < build_density_contours(c_sdf, isovalue=0.0, color="#cd853f").lobes[0].z_depth < host_z_max

        mol_bin = Molecule(graph=_graph_from_cube(c_bin), cube_data=c_bin)
        mol_sdf = Molecule(graph=_graph_from_cube(c_sdf), cube_data=c_sdf)
        for svg_out in (
            str(xr.render(mol_bin, dens=True, cube_color="peru", orient=False, canvas_size=220)),
            str(xr.render(mol_bin, dens=True, iso=0.5, cube_color="peru", orient=False, canvas_size=220)),
            str(xr.render(mol_sdf, dens=True, iso=0.0, cube_color="peru", orient=False, canvas_size=220)),
        ):
            assert 'dens_clip_0)"' in svg_out
            assert svg_out.index("<circle ") < svg_out.index('dens_clip_0)"') < svg_out.rindex("<circle ")

    svg_caff = str(
        xr.render(
            Molecule(graph=caffeine.graph.copy(), cube_data=caffeine_dens_cube),
            dens=True,
            iso=0.002,
            orient=False,
            canvas_size=220,
        )
    )
    assert svg_caff.rindex("<circle ") < svg_caff.index('dens_clip_0)"')

    out_gif = tmp_path / "pore_dens_rot.gif"
    xr.render_gif(
        coarse_bin_path,
        dens=True,
        iso=0.5,
        cube_color="peru",
        output=out_gif,
        gif_rot="y",
        rot_frames=2,
        gif_fps=10,
        canvas_size=120,
    )
    assert out_gif.is_file()
    assert out_gif.stat().st_size > 500


def test_generic_cube_and_cube_map_base_layer(tmp_path, inline_gif):
    """Base --cube / --cube-map handles binary, mapped-pore, bipolar, void-cube, external GIF, and guards."""
    host_coords = _octahedral_cage_coords()
    mol = _carbon_mol(host_coords)
    xyz_path = tmp_path / "cage.xyz"
    xyz_path.write_text(
        "\n".join([str(len(host_coords)), "cage", *[f"C {x:.4f} {y:.4f} {z:.4f}" for x, y, z in host_coords]]) + "\n"
    )

    xs = np.linspace(-5.4, 5.4, 19)
    step_ang = float(xs[1] - xs[0])
    gx, gy, gz = np.meshgrid(xs, xs, xs, indexing="ij")
    r = np.sqrt(gx**2 + gy**2 + gz**2)
    origin_b = np.full(3, xs[0] / BOHR_TO_ANG)
    step_b = step_ang / BOHR_TO_ANG

    bin_cube = make_cube(np.where(r <= 2.3, 20.0, 10.0).astype(np.float32), origin=origin_b, step=step_b, atoms=())
    prop_cube = make_cube((0.1 * gx + 0.05 * gy).astype(np.float32), origin=origin_b, step=step_b, atoms=())
    bipolar_cube = make_cube(
        (
            0.2 * np.exp(-((gx - 1.5) ** 2 + gy**2 + gz**2) / 1.4)
            - 0.2 * np.exp(-((gx + 1.5) ** 2 + gy**2 + gz**2) / 1.4)
        ).astype(np.float32),
        origin=origin_b,
        step=step_b,
        atoms=(),
    )

    svg_bin = str(xr.render(mol, cube=bin_cube, cube_color="peru", orient=False, canvas_size=220))
    assert svg_bin.index("<circle ") < svg_bin.index('dens_clip_0)"') < svg_bin.rindex("<circle ")

    svg_map = str(
        xr.render(mol, cube=bin_cube, cube_map=prop_cube, cmap_palette="vik", cbar=True, orient=False, canvas_size=220)
    )
    assert "<linearGradient" in svg_map
    assert svg_map.index("<circle ") < svg_map.index('esp_outer)"') < svg_map.rindex("<circle ")

    svg_bip = str(
        xr.render(mol, cube=bipolar_cube, iso=0.04, cube_color=("teal", "coral"), orient=False, canvas_size=220)
    )
    assert "mo_clip_0" in svg_bip
    assert "mo_clip_1" in svg_bip

    cav = xr.compute_void(mol)
    assert cav is not None
    assert cav.cube is not None
    assert 'esp_outer)"' in str(
        xr.render(
            mol, cube=cav.cube, iso=0.0, cube_map=prop_cube, cmap_palette="viridis", orient=False, canvas_size=200
        )
    )

    pore_path, prop_path = tmp_path / "pore.cube", tmp_path / "prop.cube"
    _write_cube_file(pore_path, bin_cube)
    _write_cube_file(prop_path, prop_cube)
    out_gif = tmp_path / "cube_map_rot.gif"
    xr.render_gif(
        xyz_path,
        cube=pore_path,
        cube_map=prop_path,
        cmap_palette="vik",
        gif_rot="y",
        rot_frames=2,
        gif_fps=10,
        canvas_size=120,
        output=out_gif,
    )
    assert out_gif.is_file()
    assert out_gif.stat().st_size > 500

    bad_renders: list[tuple[dict[str, Any], str]] = [
        ({"cube": True, "dens": True}, "mutually exclusive"),
        ({"mo": True, "dens": True}, "mutually exclusive"),
        ({"cube": bin_cube, "cube_map": prop_cube, "esp": prop_path}, "mutually exclusive"),
        ({"cube": bin_cube, "cube_map": prop_cube, "cube_color": ("teal", "coral")}, "cmap-palette"),
        ({"cube": bin_cube, "cube_color": "viridis"}, "cmap-palette"),
        ({"cube": bin_cube, "cube_color": ("red", "green", "blue")}, r"1 color .* or 2 colors"),
        ({"cube": True}, "cube="),
    ]
    for kw, match in bad_renders:
        with pytest.raises(ValueError, match=match):
            xr.render(mol, **kw)


def test_unified_cube_color_opacity_and_mo_default_tilt(
    caffeine, caffeine_homo_cube, nci_mol, nci_dens_cube, nci_grad_cube
):
    """Unified cube_color, decoupled opacities, NCI 0.90 default, and MO x:-30 tilt override."""
    cfg = build_config("default")
    mo_p, _, _, _ = build_surface_params(cfg, SurfaceOverrides(cube_color="maroon,teal"), has_mo=True)
    assert mo_p is not None
    assert (mo_p.pos_color, mo_p.neg_color) == ("maroon", "teal")
    _, dens_p, _, _ = build_surface_params(cfg, SurfaceOverrides(cube_color="teal"), has_dens=True)
    assert dens_p is not None
    assert dens_p.color == "teal"
    _, _, _, nci_p = build_surface_params(cfg, SurfaceOverrides(cube_color="forestgreen"), has_nci=True)
    assert nci_p is not None
    assert nci_p.color_mode == "uniform"
    assert nci_p.color == "#228b22"

    for ov, kw, match in (
        (SurfaceOverrides(cube_color="teal"), {"has_mo": True}, "requires 2 colors"),
        (SurfaceOverrides(cube_color=("teal", "coral")), {"has_dens": True}, "takes 1 color"),
        (SurfaceOverrides(cube_color="teal"), {"has_esp": True}, "cmap-palette"),
        (SurfaceOverrides(cube_color="vik"), {"has_dens": True}, "cmap-palette"),
        (
            SurfaceOverrides(cube_color="teal", nci_mode="avg"),
            {"has_nci": True},
            "Cannot combine --nci-mode with --cube-color",
        ),
        (SurfaceOverrides(nci_mode="pixel"), {"has_nci": True}, "Unknown nci_mode: 'pixel'"),
    ):
        with pytest.raises(ValueError, match=match):
            build_surface_params(cfg, ov, **kw)

    s_sole, _ = build_mol_surface_params(
        build_config("default", opacity=0.45), caffeine.graph, surf=True, has_cube=False
    )
    assert s_sole is not None
    assert s_sole.opacity == pytest.approx(0.45)
    cfg_combo = build_config("default", opacity=0.95, surf_opacity=0.25, void_opacity=0.8)
    s_combo, v_combo = build_mol_surface_params(cfg_combo, caffeine.graph, surf=True, void=True, has_cube=True)
    assert s_combo is not None
    assert s_combo.opacity == pytest.approx(0.25)
    assert v_combo is not None
    assert v_combo.opacity == pytest.approx(0.80)
    _, v_exp = build_mol_surface_params(cfg_combo, caffeine.graph, void=VoidParams(opacity=0.55), has_cube=True)
    assert v_exp is not None
    assert v_exp.opacity == pytest.approx(0.55)

    mol_nci = Molecule(graph=nci_mol.graph.copy(), cube_data=nci_dens_cube)
    assert 'opacity="0.900"' in str(xr.render(mol_nci, nci_surf=nci_grad_cube, canvas_size=220))
    assert 'opacity="1.000"' in str(xr.render(mol_nci, nci_surf=nci_grad_cube, opacity=1.0, canvas_size=220))

    def _strip_ids(s: str) -> str:
        return re.sub(r"x[0-9a-f]{32}", "X", s)

    mol_mo = Molecule(graph=caffeine.graph.copy(), cube_data=caffeine_homo_cube)
    svg_def = _strip_ids(str(xr.render(mol_mo, mo=True, canvas_size=200)))
    assert svg_def == _strip_ids(str(xr.render(mol_mo, mo=True, rot="x:-30", canvas_size=200)))
    assert svg_def != _strip_ids(str(xr.render(mol_mo, mo=True, rot="x:0", canvas_size=200)))


def test_prime_cube_caches_skip_redundant_prepare_cube(monkeypatch, inline_gif, tmp_path):
    """prime_dens_cache/prime_esp_cache skip unused prepare_cube and binary GIFs run edt_3d once."""
    xs, gx, gy, gz = _centered_xyz(16, 0.5)
    origin_b = np.full(3, xs[0] / BOHR_TO_ANG)
    step_b = 0.5 / BOHR_TO_ANG
    atoms = [("C", (0.0, 0.0, 0.0))]
    bin_cube = make_cube(
        ((gx**2 + gy**2 + gz**2) <= 2.2**2).astype(np.float32), origin=origin_b, step=step_b, atoms=atoms
    )
    esp_cube = make_cube((gx * 0.05).astype(np.float32), origin=origin_b, step=step_b, atoms=atoms)

    prep_calls = 0
    orig_prep = cs_mod.prepare_cube

    def _count_prep(*args, **kwargs):
        nonlocal prep_calls
        prep_calls += 1
        return orig_prep(*args, **kwargs)

    monkeypatch.setattr(cs_mod, "prepare_cube", _count_prep)
    cs_mod.prime_dens_cache(bin_cube, 0.5, "banded", SurfaceCache())
    cs_mod.prime_esp_cache(
        bin_cube,
        esp_cube,
        ESPParams(isovalue=0.5),
        RenderConfig(surface_style="banded", cmap_range=(-0.1, 0.1)),
        SurfaceCache(),
    )
    assert prep_calls == 0

    edt_calls = 0
    orig_edt = cube_mod.edt_3d

    def _count_edt(*args, **kwargs):
        nonlocal edt_calls
        edt_calls += 1
        return orig_edt(*args, **kwargs)

    monkeypatch.setattr(cube_mod, "edt_3d", _count_edt)
    mol = Molecule(graph=make_graph(atoms))
    gif_res = xr.render_gif(
        mol,
        gif_rot="y",
        cube=bin_cube,
        iso=0.5,
        rot_frames=4,
        orient=False,
        canvas_size=120,
        output=tmp_path / "bin.gif",
    )
    assert gif_res.path.read_bytes()[:6] == b"GIF89a"
    assert edt_calls == 2


def test_sparse_noisy_cubes_classify_crop_and_refine_isotropically():
    rng = np.random.default_rng(42)
    n, step_b = 120, 0.55  # 1.73M voxels (> 1.5M refinement ceiling)
    sl = slice(54, 66)
    steps = np.eye(3) * step_b

    # Strided classifier handles ultra-sparse zeros and mostly-NaN grids
    ultra_sparse = np.zeros((100, 100, 100), dtype=np.float32)
    ultra_sparse[50, 50, 50:53] = 0.05
    assert classify_surface_field(ultra_sparse) == "high_field"
    nan_low = np.full((100, 100, 100), np.nan, dtype=np.float32)
    nan_low[50:54, 50:54, 50:54] = 0.5
    assert classify_surface_field(nan_low) == "low_field"

    # Noisy high_field (IGMH) and low_field (RDG=100) cubes with corner spikes + NaNs crop then refine all 3 axes
    d_cube = make_cube(rng.normal(0.0, 1e-4, (n, n, n)).astype(np.float32), steps=steps, atoms=())
    for mode, bg, sig, iso, spike in (
        ("high_field", 0.0, 0.03, 0.005, 0.15),
        ("low_field", 100.0, 0.05, 0.3, 0.01),
    ):
        g_arr = (bg + np.abs(rng.normal(0.0, 1e-4, (n, n, n)))).astype(np.float32)
        g_arr[sl, sl, sl] = sig
        g_arr[2, 2, 2] = spike
        g_arr[115, 5, 5] = np.nan
        assert classify_surface_field(g_arr) == mode
        field_c, dens_r = prepare_nci_cubes(
            make_cube(g_arr, steps=steps, atoms=()), d_cube, iso, low_field=mode == "low_field"
        )
        assert field_c.grid_shape == dens_r.grid_shape == (39, 39, 39)
        np.testing.assert_allclose(np.diag(field_c.steps), [step_b / 2] * 3, rtol=1e-6)

    # Empty NCI returns tiny 2x2x2 instead of allocating a full-box field
    empty_f, empty_d = prepare_nci_cubes(d_cube, d_cube, 10.0, low_field=False)
    assert empty_f.grid_shape == empty_d.grid_shape == (2, 2, 2)

    # Coarse noisy MO (> 1.5M voxels) with opposite-sign corner spikes crops and refines isotropically
    mo_arr = rng.normal(0.0, 2e-4, (n, n, n)).astype(np.float32)
    mo_arr[sl, sl, sl] = 0.12
    mo_arr[3, 3, 3], mo_arr[115, 115, 115], mo_arr[10, 110, 10] = 0.25, -0.25, np.nan
    mo_prep = cube_mod.prepare_cube(make_cube(mo_arr, steps=steps, atoms=()), 0.05, bipolar=True)
    assert mo_prep.grid_shape == (39, 39, 39)
    np.testing.assert_allclose(np.diag(mo_prep.steps), [step_b / 2] * 3, rtol=1e-6)


def test_raycast_boundary_halo_keeps_silhouette_max_val_continuous():
    """Axis-aligned raycasts stay continuous across isovalue on the 1-px exterior skirt (no 0-cliff)."""
    n, step_b, iso = 25, 0.35, 0.05
    coords = (np.arange(n, dtype=np.float32) - n // 2) * step_b
    gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
    data = (0.20 * np.exp(-(gx**2 + gy**2 + gz**2) / 1.8)).astype(np.float32)
    cube = make_cube(data, origin=(-n // 2 * step_b,) * 3, step=step_b, atoms=())

    def _assert_continuous_skirt(rc):
        assert rc is not None
        assert rc.hit.any()
        h = rc.hit
        ring = np.zeros_like(h)
        ring[1:] |= h[:-1]
        ring[:-1] |= h[1:]
        ring[:, 1:] |= h[:, :-1]
        ring[:, :-1] |= h[:, 1:]
        skirt = ring & ~h
        assert skirt.any()
        assert float(rc.max_val[skirt].min()) > 0.5 * iso

    rc_iso = raycast_cube_isosurface(cube, iso, None, None, None, res=120)
    _assert_continuous_skirt(rc_iso)
    assert rc_iso is not None

    lobes = find_3d_lobes(cube.grid_data, iso, steps=cube.steps)
    batch = prepare_mo_lobe_batch(cube, iso, [lb.flat_indices for lb in lobes], [lb.phase for lb in lobes])
    fb = (rc_iso.x_min, rc_iso.x_max, rc_iso.y_min, rc_iso.y_max)
    rcs = raycast_cube_lobes(cube, batch, iso, None, None, None, res=120, fixed_bounds=fb)
    _assert_continuous_skirt(rcs[0])

    # Tiny 2x2x2 boundary edge case must not fail
    tiny = make_cube(np.full((2, 2, 2), 0.1, dtype=np.float32), step=0.5, atoms=())
    assert raycast_cube_isosurface(tiny, iso, None, None, None, res=32) is not None


def test_partial_and_reordered_cube_registration(caffeine, caffeine_homo_cube, caplog):
    """Partial/reordered cubes align across order, capping-H, translation, and 3D rotation."""
    from xyzrender.align import register_cube_to_source

    src: list[tuple[str, tuple[float, float, float]]] = [
        (d["symbol"], (float(d["position"][0]), float(d["position"][1]), float(d["position"][2])))
        for _, d in caffeine.graph.nodes(data=True)
    ]
    rng = np.random.default_rng(11)

    # 1. Partial fragment (shuffled + extra link-H atoms): in-place, translated, and 3D-rotated
    heavy_idx = [i for i, (s, _) in enumerate(src) if s != "H"]
    sub_idx = rng.permutation(heavy_idx[:8]).tolist()
    frag = [src[i] for i in sub_idx] + [("H", (9.0, 9.0, 9.0)), ("H", (-9.0, -9.0, -9.0))]

    reg_in = register_cube_to_source(frag, src)
    assert reg_in.is_partial
    assert reg_in.mode == "in_place"
    assert reg_in.n_matched == 8
    assert reg_in.rmsd < 1e-6

    def _pt3(arr: np.ndarray) -> tuple[float, float, float]:
        return (float(arr[0]), float(arr[1]), float(arr[2]))

    shift = np.array([12.5, -7.2, 4.1])
    frag_t = [(s, _pt3(np.array(p) + shift)) for s, p in frag]
    reg_t = register_cube_to_source(frag_t, src)
    assert reg_t.mode == "translated"
    assert reg_t.rmsd < 1e-6
    np.testing.assert_allclose(reg_t.transform.points(np.array(frag_t[0][1])), frag[0][1], atol=1e-6)

    ax, ay, az = np.deg2rad([38.0, -71.0, 124.0])
    rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    r_mat = rz @ ry @ rx
    frag_r = [(s, _pt3(np.array(p) @ r_mat.T + shift)) for s, p in frag]
    reg_r = register_cube_to_source(frag_r, src)
    assert reg_r.mode == "rotated"
    assert reg_r.rmsd < 1e-5
    np.testing.assert_allclose(np.linalg.det(reg_r.transform.rotation), 1.0, atol=1e-6)
    for orig_atom, rot_atom in zip(frag[:8], frag_r[:8], strict=True):
        np.testing.assert_allclose(reg_r.transform.points(np.array(rot_atom[1])), orig_atom[1], atol=1e-5)

    # 2. Full-size cube with scrambled atom order aligns without crashing
    reordered = [src[i] for i in rng.permutation(len(src))]
    reg_ord = register_cube_to_source(reordered, src)
    assert reg_ord.is_partial
    assert reg_ord.rmsd < 1e-6

    # 3. Chiral mirror-inverted fragment MUST NOT align with improper reflection
    chiral_src = [
        ("C", (0.0, 0.0, 0.0)),
        ("N", (1.5, 0.0, 0.0)),
        ("O", (0.0, 1.6, 0.0)),
        ("S", (0.0, 0.0, 1.9)),
        ("F", (1.5, 1.6, 1.9)),
    ]
    mirrored = [(s, (-p[0], p[1], p[2])) for s, p in chiral_src[:4]]
    with pytest.raises(ValueError, match="Could not align volumetric cube"):
        register_cube_to_source(mirrored, chiral_src)

    # 4. Rotated symmetric ring aligns cleanly to a valid proper rotation
    ang = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    ring = [("C", (1.4 * math.cos(t), 1.4 * math.sin(t), 0.0)) for t in ang]
    ring_rot = [(s, _pt3(np.array(p) @ r_mat.T + shift)) for s, p in ring]
    reg_sym = register_cube_to_source(ring_rot, [*ring, ("O", (5.0, 0.0, 0.0))])
    assert reg_sym.mode == "rotated"
    assert reg_sym.n_matched == 6
    assert reg_sym.rmsd < 1e-5
    np.testing.assert_allclose(np.linalg.det(reg_sym.transform.rotation), 1.0, atol=1e-6)

    # 5. Unrelated cube raises cleanly; shifted collinear fragment preserves identity roll;
    #    rare-element capping atom does not break translated matching
    with pytest.raises(ValueError, match="Could not align volumetric cube"):
        register_cube_to_source([("P", (0.0, 0.0, 0.0)), ("P", (2.0, 0.0, 0.0)), ("P", (0.0, 2.0, 0.0))], src)

    col_src = [("C", (0.0, 0.0, 0.0)), ("O", (1.2, 0.0, 0.0)), ("O", (-1.2, 0.0, 0.0)), ("N", (0.0, 4.0, 0.0))]
    col_frag = [(s, (p[0] + 0.08, p[1], p[2])) for s, p in col_src[:3]]
    reg_col = register_cube_to_source(col_frag, col_src)
    assert reg_col.mode == "in_place"
    np.testing.assert_allclose(reg_col.transform.rotation, np.eye(3), atol=1e-8)

    cap_t = [*frag_t, ("S", _pt3(np.array([5.0, 5.0, 5.0]) + shift))]
    reg_cap_t = register_cube_to_source(cap_t, src)
    assert reg_cap_t.mode == "translated"
    assert reg_cap_t.n_matched == 8

    # 6. End-to-end: cube= supplies volume for mo=True / dens=True on a plain XYZ + partial-cube warning
    caplog.clear()
    with caplog.at_level("WARNING", logger="xyzrender.types"):
        svg_mo = str(xr.render(caffeine, cube=caffeine_homo_cube, mo=True, orient=False, canvas_size=200))
    assert "<path" in svg_mo

    # Partial rotated MO cube on caffeine logs warning and renders cleanly
    partial_mo = CubeData(
        atoms=frag_r,
        origin=(caffeine_homo_cube.origin * BOHR_TO_ANG @ r_mat.T + shift) / BOHR_TO_ANG,
        steps=caffeine_homo_cube.steps @ r_mat.T,
        grid_shape=caffeine_homo_cube.grid_shape,
        grid_data=caffeine_homo_cube.grid_data,
        mo_index=caffeine_homo_cube.mo_index,
    )
    caplog.clear()
    with caplog.at_level("WARNING", logger="xyzrender.types"):
        svg_part = str(xr.render(caffeine, cube=partial_mo, mo=True, orient=False, canvas_size=200))
    assert "<path" in svg_part
    assert any("Partial cube" in rec.message for rec in caplog.records)

    # Partial rotated cube on a real protein (7rpz.pdb) aligns and warns cleanly
    prot = xr.load(STRUCTURES / "7rpz.pdb")
    assert prot.protein is not None
    p_atoms, _ = prot.protein.all_atoms_and_bonds(pose=None)
    p_sub = [p_atoms[i] for i in rng.permutation(20)]
    p_rot = [(s, _pt3(np.array(p) @ r_mat.T + shift)) for s, p in p_sub]
    prot_cube = make_cube(np.zeros((2, 2, 2), dtype=np.float32), atoms=p_rot)
    caplog.clear()
    with caplog.at_level("WARNING", logger="xyzrender.types"):
        pose = prot._surface_pose(prot_cube)
    assert any("Partial cube" in rec.message for rec in caplog.records)
    np.testing.assert_allclose(pose.points(np.array(p_rot[0][1])), p_sub[0][1], atol=1e-4)

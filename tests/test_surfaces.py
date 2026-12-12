"""Tests for surface modules: dens, esp, nci, mo (via surfaces.py)."""

from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from xyzrender.cube import CubeData, parse_cube
from xyzrender.surfaces import (
    compute_dens_surface,
    compute_esp_surface,
    compute_mo_surface,
    compute_nci_surface,
)
from xyzrender.types import DensParams, ESPParams, MOParams, NCIParams, RenderConfig

STRUCTURES = Path(__file__).parent.parent / "examples" / "structures"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def graph_from_cube(cube_data):
    """Build a minimal nx.Graph from the atom list embedded in a cube file."""
    g = nx.Graph()
    for i, (sym, pos) in enumerate(cube_data.atoms):
        g.add_node(i, symbol=sym, position=list(pos))
    return g


def cube_from_array(
    data: np.ndarray,
    *,
    shape: tuple[int, int, int] | None = None,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    steps: np.ndarray | None = None,
) -> CubeData:
    """Construct a minimal CubeData for synthetic surface tests."""
    arr = np.array(data, dtype=float)
    if shape is not None:
        arr = arr.reshape(shape)
    if steps is None:
        steps = np.eye(3) * 0.5
    return CubeData(
        atoms=[("H", (0.0, 0.0, 0.0))],
        origin=np.array(origin, dtype=float),
        steps=np.array(steps, dtype=float),
        grid_shape=arr.shape,
        grid_data=arr,
        mo_index=None,
    )


@pytest.mark.parametrize("atom_count", [1, 2])
@pytest.mark.parametrize("surface", ["mo", "dens"])
def test_source_volume_retains_known_roll_through_copy_and_filter(atom_count, surface, tmp_path):
    """Atom symmetry must not erase a known camera roll of an attached volume."""
    from unittest.mock import patch

    from xyzrender import render_gif
    from xyzrender.api import Molecule
    from xyzrender.scene import _filter_molecule_atoms

    cube = cube_from_array(np.zeros((2, 2, 2)))
    cube.atoms = (
        [("H", (0.0, 0.0, 0.0))]
        if atom_count == 1
        else [
            ("H", (0.0, 0.0, -1.0)),
            ("H", (0.0, 0.0, 1.0)),
        ]
    )
    mol = Molecule(graph_from_cube(cube), cube_data=cube)
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    mol._apply_camera(rotation)
    rotation[:] = np.eye(3)  # Retained provenance must own its pose arrays.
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


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def caffeine_graph():
    from xyzrender.readers import load_molecule

    g, _ = load_molecule(str(STRUCTURES / "caffeine.xyz"))
    return g


@pytest.fixture(scope="module")
def caffeine_mol(caffeine_graph):
    from xyzrender.api import Molecule

    return Molecule(graph=caffeine_graph)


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
def nci_graph(nci_dens_cube):
    return graph_from_cube(nci_dens_cube)


@pytest.fixture(scope="module")
def nci_mol(nci_graph):
    from xyzrender.api import Molecule

    return Molecule(graph=nci_graph)


@pytest.fixture(scope="module")
def igmh_inter_cube():
    return parse_cube(STRUCTURES / "phenol_di-dg_inter.cub")


@pytest.fixture(scope="module")
def igmh_intra_cube():
    return parse_cube(STRUCTURES / "phenol_di-dg_intra.cub")


# ---------------------------------------------------------------------------
# nci.find_nci_regions — unit tests with synthetic data
# ---------------------------------------------------------------------------


def test_find_nci_regions_detects_low_rdg_blob():
    from xyzrender.nci import find_nci_regions

    # 10x10x10 grid with a small low-RDG blob in the centre
    grad = np.ones((10, 10, 10), dtype=float)
    grad[4:6, 4:6, 4:6] = 0.1  # 2x2x2 low region
    steps = np.eye(3) * 0.5  # 0.5 Bohr spacing

    regions = find_nci_regions(grad, steps, isovalue=0.3)
    assert len(regions) == 1
    assert len(regions[0].flat_indices) > 0


def test_find_nci_regions_two_blobs():
    from xyzrender.nci import find_nci_regions

    grad = np.ones((15, 15, 15), dtype=float)
    grad[2:4, 2:4, 2:4] = 0.1
    grad[11:13, 11:13, 11:13] = 0.1
    steps = np.eye(3) * 0.5

    regions = find_nci_regions(grad, steps, isovalue=0.3)
    assert len(regions) == 2


def test_find_nci_regions_empty_when_all_above():
    from xyzrender.nci import find_nci_regions

    grad = np.ones((8, 8, 8), dtype=float)
    regions = find_nci_regions(grad, np.eye(3), isovalue=0.3)
    assert regions == []


def test_find_nci_regions_detects_high_dg_blob_for_igmh():
    from xyzrender.nci import find_nci_regions

    dg = np.zeros((10, 10, 10), dtype=float)
    dg[4:6, 4:6, 4:6] = 0.4
    steps = np.eye(3) * 0.5

    regions = find_nci_regions(dg, steps, isovalue=0.3, mode="high_field")
    assert len(regions) == 1
    assert len(regions[0].flat_indices) > 0


def test_classify_surface_field_identifies_nci_grad_as_low_field(nci_grad_cube):
    from xyzrender.nci import classify_surface_field

    assert classify_surface_field(nci_grad_cube.grid_data) == "low_field"


def test_classify_surface_field_identifies_igmh_cubes_as_high_field(igmh_inter_cube, igmh_intra_cube):
    from xyzrender.nci import classify_surface_field

    assert classify_surface_field(igmh_inter_cube.grid_data) == "high_field"
    assert classify_surface_field(igmh_intra_cube.grid_data) == "high_field"


def test_build_nci_contours_rejects_mismatched_grids():
    from xyzrender.nci import build_nci_contours

    color_cube = cube_from_array(np.zeros((8, 8, 8), dtype=float))
    surface_cube = cube_from_array(np.zeros((7, 8, 8), dtype=float))

    with pytest.raises(ValueError, match="same grid shape"):
        build_nci_contours(surface_cube, color_cube, NCIParams())


def test_build_nci_contours_supports_igmh_surface_mode():
    from xyzrender.nci import build_nci_contours

    sl2r = np.zeros((12, 12, 12), dtype=float)
    sl2r[4:8, 4:8, 4:8] = -0.2
    dg = np.zeros((12, 12, 12), dtype=float)
    dg[4:8, 4:8, 4:8] = 0.4

    color_cube = cube_from_array(sl2r)
    surface_cube = cube_from_array(dg)
    contours = build_nci_contours(surface_cube, color_cube, NCIParams(isovalue=0.3), surface_mode="high_field")

    assert contours.lobes


def test_build_nci_contours_uses_igmh_default_isovalue_when_nci_default_would_hide_surface():
    from xyzrender.nci import build_nci_contours

    sl2r = np.zeros((12, 12, 12), dtype=float)
    sl2r[4:8, 4:8, 4:8] = -0.2
    dg = np.zeros((12, 12, 12), dtype=float)
    dg[4:8, 4:8, 4:8] = 0.02

    color_cube = cube_from_array(sl2r)
    surface_cube = cube_from_array(dg)
    contours = build_nci_contours(surface_cube, color_cube, NCIParams(), surface_mode="high_field")

    assert contours.lobes


def test_build_nci_contours_auto_classifies_high_field_surface():
    from xyzrender.nci import build_nci_contours

    sl2r = np.zeros((12, 12, 12), dtype=float)
    sl2r[4:8, 4:8, 4:8] = -0.2
    dg = np.zeros((12, 12, 12), dtype=float)
    dg[4:8, 4:8, 4:8] = 0.02

    color_cube = cube_from_array(sl2r)
    surface_cube = cube_from_array(dg)
    contours = build_nci_contours(surface_cube, color_cube, NCIParams())

    assert contours.lobes


# ---------------------------------------------------------------------------
# compute_dens_surface
# ---------------------------------------------------------------------------


def test_compute_dens_surface_sets_contours(caffeine_mol, caffeine_dens_cube):
    mol = caffeine_mol.copy()
    mol._apply_camera(np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
    before = np.array([data["position"] for _, data in mol.graph.nodes(data=True)])
    cfg = RenderConfig(auto_orient=True)
    compute_dens_surface(mol, caffeine_dens_cube, cfg, DensParams())
    assert cfg.dens_contours is not None
    assert len(cfg.dens_contours.lobes) > 0
    np.testing.assert_array_equal([data["position"] for _, data in mol.graph.nodes(data=True)], before)
    assert not cfg.auto_orient


def test_dens_layers_svg_returns_paths(caffeine_mol, caffeine_dens_cube):
    from xyzrender.dens import dens_layers_svg

    cfg = RenderConfig(auto_orient=False)
    compute_dens_surface(caffeine_mol, caffeine_dens_cube, cfg, DensParams())
    assert cfg.dens_contours is not None
    elems = dens_layers_svg(cfg.dens_contours, 0.7, 100.0, 400.0, 400.0, 800, 800)
    assert len(elems) > 0
    assert all("<" in e for e in elems)


# ---------------------------------------------------------------------------
# compute_mo_surface
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("blur_sigma", [0.0, 0.8])
def test_compute_mo_surface_sets_contours(caffeine_mol, caffeine_homo_cube, blur_sigma):
    cfg = RenderConfig(auto_orient=False)
    compute_mo_surface(caffeine_mol, caffeine_homo_cube, cfg, MOParams(blur_sigma=blur_sigma))
    assert cfg.mo_contours is not None
    assert cfg.mo_contours.lobes
    for lobe in cfg.mo_contours.lobes:
        assert lobe.loops
        assert all(np.isfinite(loop).all() for loop in lobe.loops)


# ---------------------------------------------------------------------------
# compute_esp_surface
# ---------------------------------------------------------------------------


def test_compute_esp_surface_sets_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube):
    cfg = RenderConfig(auto_orient=False)
    compute_esp_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, cfg, ESPParams())
    assert cfg.esp_surface is not None
    assert len(cfg.esp_surface.outer_loops) > 0
    assert len(cfg.esp_surface.esp_bands) > 0
    assert len(cfg.esp_surface.layers) > 0


def test_esp_surface_svg_returns_elements(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube):
    from xyzrender.esp import esp_surface_svg

    cfg = RenderConfig(auto_orient=False)
    compute_esp_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, cfg, ESPParams())
    assert cfg.esp_surface is not None
    elems = esp_surface_svg(cfg.esp_surface, 100.0, 400.0, 400.0, 800, 800, 0.9)
    assert len(elems) > 0
    assert all(isinstance(e, str) for e in elems)


def test_render_svg_includes_esp_colorbar(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube):
    from xyzrender.renderer import render_svg

    cfg = RenderConfig(auto_orient=False, cbar=True)
    compute_esp_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, cfg, ESPParams())
    svg = render_svg(caffeine_mol.graph, cfg)

    assert "linearGradient" in svg
    assert "\u2212" in svg
    # Preserve the scale of caffeine's shell potential (a few 1e-2 a.u.).
    assert cfg.esp_surface is not None
    assert cfg.esp_surface.esp_vmin < -0.01
    assert cfg.esp_surface.esp_vmax > 0.01


def test_render_svg_esp_palette_changes_colorbar(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube):
    from xyzrender.renderer import render_svg

    cfg = RenderConfig(auto_orient=False, cbar=True, cmap_palette="coolwarm")
    compute_esp_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, cfg, ESPParams())
    svg = render_svg(caffeine_mol.graph, cfg)

    assert "#b40426" in svg
    assert "#3b4cc0" in svg


def test_render_svg_esp_colorbar_uses_actual_range(caffeine_mol):
    from xyzrender.esp import ESPSurface
    from xyzrender.renderer import render_svg

    cfg = RenderConfig(auto_orient=False, cbar=True)
    cfg.esp_surface = ESPSurface(
        resolution=10,
        x_min=0.0,
        x_max=1.0,
        y_min=0.0,
        y_max=1.0,
        esp_vmin=-0.029,
        esp_vmax=0.185,
    )

    svg = render_svg(caffeine_mol.graph, cfg)

    assert ">0</text>" in svg
    assert ">.185</text>" in svg
    assert ">\u22120</text>" in svg
    assert ">.029</text>" in svg


def test_esp_surface_preserves_shell_potential_scale():
    """A Gaussian density with ESP=x should retain a range comparable to its shell radius."""
    from xyzrender.esp import build_esp_surface

    n = 28
    step = 0.5
    axis = (np.arange(n) - (n - 1) / 2.0) * step
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    radius = np.sqrt(x * x + y * y + z * z)
    dens = np.exp(-((radius / 2.0) ** 2))
    origin = (axis[0],) * 3
    dens_cube = cube_from_array(dens, origin=origin)
    esp_cube = cube_from_array(x, origin=origin)

    iso = 0.1
    shell_radius = 2.0 * np.sqrt(np.log(1.0 / iso))
    surf = build_esp_surface(dens_cube, esp_cube, ESPParams(isovalue=iso))

    assert surf.esp_vmax > 0.5 * shell_radius
    assert surf.esp_vmin < -0.5 * shell_radius
    assert surf.esp_vmax <= shell_radius * 1.05
    assert surf.esp_vmin >= -shell_radius * 1.05


def test_esp_surface_uses_manual_cmap_range(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube):
    cfg = RenderConfig(auto_orient=False, cmap_range=(-0.003, 0.003))
    compute_esp_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, cfg, ESPParams())
    assert cfg.esp_surface is not None
    assert cfg.esp_surface.esp_vmin == pytest.approx(-0.003)
    assert cfg.esp_surface.esp_vmax == pytest.approx(0.003)


def test_esp_surface_uses_symmetric_cmap_range(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube):
    cfg = RenderConfig(auto_orient=False, cmap_symm=True)
    compute_esp_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, cfg, ESPParams())
    assert cfg.esp_surface is not None
    assert cfg.esp_surface.esp_vmin == pytest.approx(-cfg.esp_surface.esp_vmax)


def test_render_svg_esp_colorbar_uses_manual_cmap_range(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube):
    from xyzrender.renderer import render_svg

    cfg = RenderConfig(auto_orient=False, cbar=True, cmap_range=(-0.003, 0.003))
    compute_esp_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, cfg, ESPParams())
    svg = render_svg(caffeine_mol.graph, cfg)

    assert "\u22120</text>" in svg
    assert ">.003</text>" in svg


def test_esp_cmap_range_and_symm_are_mutually_exclusive():
    from xyzrender.api import load, render

    mol = load(str(STRUCTURES / "caffeine_dens.cube"))
    with pytest.raises(ValueError, match="mutually exclusive"):
        render(mol, esp=str(STRUCTURES / "caffeine_esp.cube"), cmap_range=(-0.003, 0.003), cmap_symm=True)


# ---------------------------------------------------------------------------
# compute_nci_surface
# ---------------------------------------------------------------------------


def test_compute_nci_surface_sets_contours(nci_mol, nci_dens_cube, nci_grad_cube):
    cfg = RenderConfig(auto_orient=False)
    compute_nci_surface(nci_mol, nci_dens_cube, nci_grad_cube, cfg, NCIParams())
    assert cfg.nci_contours is not None


def test_nci_loops_svg_returns_paths(nci_mol, nci_dens_cube, nci_grad_cube):
    from xyzrender.nci import nci_loops_svg

    cfg = RenderConfig(auto_orient=False)
    compute_nci_surface(nci_mol, nci_dens_cube, nci_grad_cube, cfg, NCIParams())
    assert cfg.nci_contours is not None
    elems = nci_loops_svg(cfg.nci_contours, 0.7, 100.0, 400.0, 400.0, 800, 800)
    assert len(elems) > 0
    assert all("<path" in e for e in elems)


def test_compute_nci_surface_supports_explicit_igmh_mode():
    from xyzrender.api import Molecule

    cfg = RenderConfig(auto_orient=False)
    sl2r = cube_from_array(np.zeros((12, 12, 12), dtype=float))
    dg = cube_from_array(np.pad(np.full((4, 4, 4), 0.02, dtype=float), 4))
    mol = Molecule(graph=graph_from_cube(sl2r))

    compute_nci_surface(mol, sl2r, dg, cfg, NCIParams(), surface_mode="high_field")

    assert cfg.nci_contours is not None
    assert cfg.nci_contours.lobes


def test_compute_nci_surface_auto_classifies_high_field_surface():
    from xyzrender.api import Molecule

    cfg = RenderConfig(auto_orient=False)
    sl2r = cube_from_array(np.zeros((12, 12, 12), dtype=float))
    dg = cube_from_array(np.pad(np.full((4, 4, 4), 0.02, dtype=float), 4))
    mol = Molecule(graph=graph_from_cube(sl2r))

    compute_nci_surface(mol, sl2r, dg, cfg, NCIParams())

    assert cfg.nci_contours is not None
    assert cfg.nci_contours.lobes


def test_density_contour_inner_rings_match_cropped_bounds():
    """Cropped density contour/dot inner rings must not double-apply scale_offset."""
    from xyzrender.dens import build_density_contours

    n = 20
    step = 0.5
    axis = (np.arange(n) - (n - 1) / 2.0) * step
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    dens = np.exp(-((x * x + y * y + z * z) / 2.0))
    cube = cube_from_array(dens, origin=(axis[0],) * 3)

    # Wide fixed_bounds forces cropping (r0 > 0, c0 > 0).
    contours = build_density_contours(
        cube,
        isovalue=0.1,
        color="#336699",
        fixed_bounds=(-12.0, 12.0, -12.0, 12.0),
        surface_style="contour",
    )
    assert contours.lobes
    lobe = contours.lobes[0]
    assert lobe.loops
    assert lobe.mesh_iso_loops
    outer = np.vstack(lobe.loops)
    inner = np.vstack(lobe.mesh_iso_loops)
    # Inner iso-loops must lie inside the outer contour bounding box (not shifted by +scale_offset).
    assert inner[:, 0].min() >= outer[:, 0].min() - 2.0
    assert inner[:, 0].max() <= outer[:, 0].max() + 2.0
    assert inner[:, 1].min() >= outer[:, 1].min() - 2.0
    assert inner[:, 1].max() <= outer[:, 1].max() + 2.0


def test_esp_pure_vector_has_no_raster_and_maps_cropped_bounds():
    """Pure-SVG ESP emits zero <image> elements and maps cropped contours to world bounds."""
    from xyzrender.esp import build_esp_surface, esp_surface_svg

    n = 20
    step = 0.5
    axis = (np.arange(n) - (n - 1) / 2.0) * step
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    dens = np.exp(-((x * x + y * y + z * z) / 2.0))
    dens_cube = cube_from_array(dens, origin=(axis[0],) * 3)
    esp_cube = cube_from_array(x, origin=(axis[0],) * 3)

    for style in ("schematic", "flat", "banded", "smooth", "contour", "dot"):
        surf = build_esp_surface(
            dens_cube,
            esp_cube,
            ESPParams(isovalue=0.1),
            fixed_bounds=(-15.0, 15.0, -15.0, 15.0),
            surface_style=style,
        )
        assert surf.img_bounds is not None
        ix_min, ix_max, iy_min, iy_max = surf.img_bounds
        assert ix_min > -14.0
        assert ix_max < 14.0
        assert iy_min > -14.0
        assert iy_max < 14.0
        svg_text = "\n".join(esp_surface_svg(surf, scale=10.0, cx=0.0, cy=0.0, canvas_w=400, canvas_h=400))
        assert "<image" not in svg_text
        assert "<path" in svg_text
        assert "<clipPath" in svg_text


def test_density_and_esp_empty_above_isovalue_return_empty():
    """Isovalues above cube maximum return empty surfaces instead of raising ValueError."""
    from xyzrender.dens import build_density_contours
    from xyzrender.esp import build_esp_surface

    arr = np.full((6, 6, 6), 0.01, dtype=float)
    dens_cube = cube_from_array(arr)
    esp_cube = cube_from_array(arr)

    dens = build_density_contours(dens_cube, isovalue=10.0, color="#336699")
    esp = build_esp_surface(dens_cube, esp_cube, ESPParams(isovalue=10.0))
    assert dens.lobes == []
    assert esp.layers == []
    assert esp.outer_loops == []
    assert esp.esp_bands == []


def test_nci_dens_cutoff_filters_high_density_voxels():
    """NCIParams.dens_cutoff excludes voxels where abs(rho) > dens_cutoff."""
    from xyzrender.nci import build_nci_contours

    grad = np.full((12, 12, 12), 1.0, dtype=float)
    grad[4:8, 4:8, 4:8] = 0.1  # low-RDG interaction region
    dens = np.zeros((12, 12, 12), dtype=float)
    dens[4:8, 4:8, 4:8] = -0.2  # |rho| = 0.2

    grad_cube = cube_from_array(grad)
    dens_cube = cube_from_array(dens)

    unfiltered = build_nci_contours(grad_cube, dens_cube, NCIParams(isovalue=0.5, dens_cutoff=None))
    filtered = build_nci_contours(grad_cube, dens_cube, NCIParams(isovalue=0.5, dens_cutoff=0.05))
    assert len(unfiltered.lobes) >= 1
    assert filtered.lobes == []


def test_esp_pure_vector_pdf_preserves_translucency(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube):
    """Issue #130: Pure-SVG ESP exports cleanly to PDF via cairosvg without turning opaque."""
    import cairosvg

    from xyzrender.renderer import render_svg

    for style in ("schematic", "flat", "banded", "smooth"):
        cfg = RenderConfig(auto_orient=False, surface_style=style, surface_opacity=0.75)
        compute_esp_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, cfg, ESPParams())
        svg = render_svg(caffeine_mol.graph, cfg)
        assert "<image" not in svg
        assert 'fill="none" stroke="' not in svg.split("</defs>")[-1] or style not in ("banded", "smooth", "flat")
        pdf_bytes = cairosvg.svg2pdf(bytestring=svg.encode("utf-8"))
        assert pdf_bytes.startswith(b"%PDF")
        assert len(pdf_bytes) > 1000

    # Explicit surface_outline_width emits an outline on ESP when requested
    cfg_out = RenderConfig(
        auto_orient=False,
        surface_style="banded",
        surface_opacity=0.75,
        surface_outline_width=2.5,
        surface_outline_color="#112233",
    )
    compute_esp_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, cfg_out, ESPParams())
    svg_out = render_svg(caffeine_mol.graph, cfg_out)
    assert 'stroke="#112233"' in svg_out


def test_mo_and_dens_shaded_styles_emit_vector_bands(caffeine_mol, caffeine_dens_cube):
    """Banded and gradient surface styles emit clean ray-cast pure-vector shading."""
    from xyzrender.dens import build_density_contours, dens_layers_svg
    from xyzrender.mo import build_mo_contours, mo_lobe_svg_items
    from xyzrender.types import MOParams

    dens_band = build_density_contours(caffeine_dens_cube, isovalue=0.002, color="#4a7fb5", surface_style="banded")
    assert len(dens_band.lobes) == 1
    assert len(dens_band.lobes[0].shade_bands) >= 3
    svg_db = "\n".join(dens_layers_svg(dens_band, 0.75, 80.0, 0.0, 0.0, 400, 400, surface_style="banded"))
    assert "<clipPath" in svg_db
    assert "<image" not in svg_db

    # No forced outline by default; outline appears only when outline_width > 0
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

    dens_smooth = build_density_contours(caffeine_dens_cube, isovalue=0.002, color="#4a7fb5", surface_style="smooth")
    assert len(dens_smooth.lobes) == 1
    assert len(dens_smooth.lobes[0].shade_bands) >= 12
    svg_dg = "\n".join(dens_layers_svg(dens_smooth, 0.75, 80.0, 0.0, 0.0, 400, 400, surface_style="smooth"))
    assert "<clipPath" in svg_dg
    assert "<image" not in svg_dg

    # Explicit surface_bands override controls band count cleanly
    dens_custom = build_density_contours(
        caffeine_dens_cube, isovalue=0.002, color="#4a7fb5", surface_style="banded", surface_bands=11
    )
    assert len(dens_custom.lobes[0].shade_bands) == 10

    dens_rings = build_density_contours(
        caffeine_dens_cube, isovalue=0.002, color="#4a7fb5", surface_style="solid", surface_bands=9
    )
    assert len(dens_rings.lobes) >= 7

    # Synthetic bipolar MO lobe: banded (9 default) & smooth (custom 14)
    n = 20
    ax = (np.arange(n) - (n - 1) / 2.0) * 0.5
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    psi = np.exp(-((x - 1.5) ** 2 + y**2 + z**2) / 1.5) - np.exp(-((x + 1.5) ** 2 + y**2 + z**2) / 1.5)
    mo_cube = cube_from_array(psi, origin=(ax[0],) * 3)

    mo_band = build_mo_contours(mo_cube, MOParams(isovalue=0.1), surface_style="banded")
    assert len(mo_band.lobes) == 2
    assert all(len(lb.shade_bands) >= 2 for lb in mo_band.lobes)
    items_b = mo_lobe_svg_items(mo_band, 0.7, 40.0, 0.0, 0.0, 400, 400, surface_style="banded")
    assert len(items_b) == 2
    assert all("<clipPath" in "\n".join(lines) for _, lines in items_b)
    assert all('fill="none" stroke="' not in "\n".join(lines) for _, lines in items_b)

    mo_smooth = build_mo_contours(mo_cube, MOParams(isovalue=0.1), surface_style="smooth", surface_bands=14)
    assert len(mo_smooth.lobes) == 2
    assert all(len(lb.shade_bands) >= 8 for lb in mo_smooth.lobes)


def test_molecular_and_cavity_surfaces_pure_vector():
    """External molecular surface and enclosed 3D cavity surface emit pure vector SVG."""
    from xyzrender.mol_surface import (
        build_molecular_surface,
        compute_cavity_volume,
        molecular_surface_svg,
        project_cavity_surface,
    )

    # Hollow icosahedral/cuboctahedral shell of 26 host atoms at radius ~5 Å
    dirs = np.array(
        [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)],
        dtype=float,
    )
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    host_pos = dirs * 5.0
    host_rad = np.full(len(host_pos), 1.7)

    ext = build_molecular_surface(host_pos, host_rad, surface_style="banded", grid_res=80)
    assert ext.lobe is not None
    assert len(ext.lobe.shade_bands) >= 3
    ext_svg = "\n".join(molecular_surface_svg(ext, 30.0, 0.0, 0.0, 400, 400))
    assert "<clipPath" in ext_svg
    assert "<image" not in ext_svg

    # Property-coloured molecular surface
    scalars = host_pos[:, 0]
    prop_ext = build_molecular_surface(
        host_pos, host_rad, surface_style="smooth", grid_res=80, atom_scalars=scalars, palette="vik"
    )
    assert len(prop_ext.prop_bands) >= 4
    prop_svg = "\n".join(molecular_surface_svg(prop_ext, 30.0, 0.0, 0.0, 400, 400))
    assert "<clipPath" in prop_svg
    assert 'fill="none" stroke="' not in prop_svg

    # Leak-free internal cavity inside the 5 Å hollow shell (automatic critical window sealing!)
    vol = compute_cavity_volume(host_pos, host_rad, grid_n=36)
    assert vol is not None
    assert vol.cube is not None
    assert len(vol.voxels_3d) >= 10
    # Every cavity voxel must remain strictly inside the 5 Å shell (no leaking!)
    assert float(np.linalg.norm(vol.voxels_3d, axis=1).max()) < 4.5
    cav = project_cavity_surface(vol, surface_style="banded", grid_res=80)
    assert cav.lobe is not None
    assert len(cav.lobe.shade_bands) >= 4
    cav_svg = "\n".join(molecular_surface_svg(cav, 30.0, 0.0, 0.0, 400, 400))
    assert "<clipPath" in cav_svg


def test_discrete_palette_and_shading_ramp():
    """discrete_palette handles default, named colormaps, single colours, and lists."""
    from xyzrender.colors import CATEGORICAL_PALETTE, discrete_palette, surface_shading_ramp

    assert discrete_palette(None, 3) == list(CATEGORICAL_PALETTE[:3])
    vir = discrete_palette("viridis", 5)
    assert len(vir) == 5
    assert all(c.startswith("#") and len(c) == 7 for c in vir)
    assert discrete_palette("steelblue", 2) == ["#4682b4", "#4682b4"]
    ramp = surface_shading_ramp("#3b6ea5", 9)
    assert len(ramp) == 9
    assert ramp[0] != ramp[-1]
    # 3-band highlights stay clearly tinted (never washed-out white merging into white canvas)
    from xyzrender.colors import Color

    for hex_base in ("#4682b4", "#d97742"):
        r3 = surface_shading_ramp(hex_base, 3)
        assert Color.from_hex(r3[-1]).to_hls()[1] <= 0.78


def test_cube_and_raycast_consistent_float32_and_schematic_style(caffeine_dens_cube, caffeine_esp_cube, caplog):
    """Cube grids store float32 consistently; 'schematic' is canonical and 'solid' logs a deprecation warning."""
    from xyzrender.config import build_config
    from xyzrender.dens import build_density_contours
    from xyzrender.esp import build_esp_surface

    assert caffeine_dens_cube.grid_data.dtype == np.float32
    dens_s = build_density_contours(caffeine_dens_cube, isovalue=0.002, color="#4f8fd6", surface_style="schematic")
    assert len(dens_s.lobes) >= 4
    esp_s = build_esp_surface(caffeine_dens_cube, caffeine_esp_cube, ESPParams(), surface_style="schematic")
    assert len(esp_s.layers) >= 4

    with caplog.at_level("WARNING"):
        cfg_dep = build_config("default", surface_style="solid")
    assert cfg_dep.surface_style == "schematic"
    assert "deprecated" in caplog.text


def test_marching_squares_shared_edges_close_cleanly_in_float32():
    """Shared horizontal/vertical edges in float32 marching_squares must never split loops."""
    from xyzrender.contours import chain_segments, marching_squares

    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:60, 0:60]
    base = np.exp(-((xx - 30.0) ** 2 + (yy - 30.0) ** 2) / 140.0).astype(np.float32)
    for thr in np.linspace(0.05, 0.85, 25):
        field = np.pad(base + rng.normal(0.0, 1e-4, base.shape).astype(np.float32), 1, constant_values=-1.0)
        segs = marching_squares(field, float(thr))
        loops = chain_segments(segs)
        assert len(loops) >= 1
        for lp in loops:
            assert float(np.linalg.norm(lp[0] - lp[-1])) < 1e-3


def test_gif_label_header_renders_without_cairosvg(monkeypatch):
    """GIF frequency label header uses resvg-py font fallback and does not import cairosvg."""
    import builtins
    from io import BytesIO

    from PIL import Image

    from xyzrender.gif import _render_label_header

    _render_label_header.cache_clear()
    real_import = builtins.__import__

    def _no_cairo(name, *args, **kwargs):
        if name == "cairosvg":
            raise ImportError("cairosvg blocked by test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_cairo)
    png = _render_label_header(320, "\u03bd\u0303 = -345.2 cm\u207b\u00b9", 24, 2, 8.0, 48, "#ffffff", "#222222")
    arr = np.array(Image.open(BytesIO(png)).convert("RGBA"))
    # Text glyphs must actually be painted (not blank transparent pixels!)
    assert int((arr[:, :, 3] > 20).sum()) > 100


def test_pore_sphere_respects_surface_style_and_outline(caffeine_mol):
    """Pore spheres respect surface_style (flat/banded/smooth) and optional surface_outline_width."""
    from dataclasses import replace

    from xyzrender.renderer import render_svg

    base_cfg = RenderConfig(
        auto_orient=False,
        pore_spheres=True,
        pore_node_ids=[[0, 1, 2, 3]],
        pore_centroids=[(0.0, 0.0, 0.0)],
        pore_radii=[1.5],
    )
    svg_flat = render_svg(caffeine_mol.graph, replace(base_cfg, surface_style="flat"))
    assert "pore_" not in svg_flat

    svg_default = render_svg(caffeine_mol.graph, replace(base_cfg, surface_style="banded"))
    assert "pore_" in svg_default
    assert "<radialGradient" in svg_default
    # Default pore spheres use the shared 3-stop sphere radialGradient (hi -> base -> lo)
    assert svg_default.count("<stop offset=") == 3

    svg_band = render_svg(
        caffeine_mol.graph,
        replace(
            base_cfg,
            surface_style="banded",
            surface_bands=5,
            surface_outline_width=2.0,
            surface_outline_color="#334455",
        ),
    )
    assert "pore_" in svg_band
    assert "<radialGradient" in svg_band
    assert svg_band.count("<stop offset=") >= 10
    assert 'stroke="#334455"' in svg_band

    svg_cartoon = render_svg(caffeine_mol.graph, replace(base_cfg, gradient="bands", gradient_bands=4))
    assert svg_cartoon.count("<stop offset=") >= 8

    # Named CSS4 colour resolves cleanly in both solid and banded pore-sphere modes
    for style in ("solid", "banded"):
        svg_named = render_svg(
            caffeine_mol.graph,
            replace(base_cfg, pore_sphere_color="gold", surface_style=style),
        )
        assert 'pore_ffd700"' in svg_named


def test_surface_gradient_strength_controls_contrast(
    caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, caffeine_homo_cube
):
    """surface_gradient_strength independently controls shading contrast (0=flat, higher=wider range)."""
    from xyzrender.colors import Color, surface_shading_ramp
    from xyzrender.config import build_config
    from xyzrender.esp import build_esp_surface
    from xyzrender.mol_surface import build_molecular_surface

    # 0.0 -> completely flat ramp AND single unclipped path on single-colour surfaces
    ramp_flat = surface_shading_ramp("#4f8fd6", 9, RenderConfig(surface_gradient_strength=0.0))
    assert len(set(ramp_flat)) == 1
    from xyzrender.api import render

    svg_s0 = str(render(caffeine_mol, surf=True, surface_style="banded", surface_gradient_strength=0.0, orient=False))
    svg_flat = str(render(caffeine_mol, surf=True, surface_style="flat", orient=False))
    assert "sclip_" not in svg_s0
    assert abs(len(svg_s0) - len(svg_flat)) < 200

    # Density flat & schematic use exact 3D raycast silhouettes (same resolution/extent as banded)
    from xyzrender.dens import build_density_contours
    from xyzrender.mo import build_mo_contours

    d_band = build_density_contours(caffeine_dens_cube, 0.002, "#4682b4", surface_style="banded")
    d_flat = build_density_contours(caffeine_dens_cube, 0.002, "#4682b4", surface_style="flat")
    d_schem = build_density_contours(caffeine_dens_cube, 0.002, "#4682b4", surface_style="schematic")
    assert d_flat.resolution == d_band.resolution == d_schem.resolution
    assert d_flat.lobes
    assert d_flat.lobes[0].shade_bands == []
    assert len(d_schem.lobes) >= 4

    # MO flat & schematic also use exact 3D raycast silhouettes matching banded
    mo_band_c = build_mo_contours(caffeine_homo_cube, MOParams(), surface_style="banded")
    mo_flat_c = build_mo_contours(caffeine_homo_cube, MOParams(), surface_style="flat")
    assert mo_flat_c.resolution == mo_band_c.resolution
    assert len(mo_flat_c.lobes) == len(mo_band_c.lobes)
    assert all(lb.shade_bands == [] for lb in mo_flat_c.lobes)

    ramp_low = surface_shading_ramp("#4f8fd6", 9, RenderConfig(surface_gradient_strength=0.4))
    ramp_def = surface_shading_ramp("#4f8fd6", 9, RenderConfig(surface_gradient_strength=1.25))
    ramp_high = surface_shading_ramp("#4f8fd6", 9, RenderConfig(surface_gradient_strength=2.2))

    def _l_span(ramp: list[str]) -> float:
        return Color.from_hex(ramp[-1]).to_hls()[1] - Color.from_hex(ramp[0]).to_hls()[1]

    assert _l_span(ramp_low) < _l_span(ramp_def) < _l_span(ramp_high)

    # Independent of atom_gradient_strength
    ramp_atom_zero = surface_shading_ramp(
        "#4f8fd6", 9, RenderConfig(atom_gradient_strength=0.0, surface_gradient_strength=1.5)
    )
    assert len(set(ramp_atom_zero)) > 1

    # ESP scales neutral shadow/highlight contrast (0.0 disables shading overlays completely)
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

    # Property-coloured MolecularSurface scales neutral shading overlays too
    pos = np.array([d["position"] for _, d in caffeine_mol.graph.nodes(data=True)], dtype=float)
    rad = np.full(len(pos), 1.5)
    ms_zero = build_molecular_surface(
        pos, rad, atom_scalars=pos[:, 0], surface_style="banded", surface_gradient_strength=0.0, grid_res=64
    )
    assert ms_zero.shadow_bands == []
    assert ms_zero.highlight_bands == []

    # Validation rejects negative strength
    with pytest.raises(ValueError, match="surface_gradient_strength"):
        build_config("default", surface_gradient_strength=-0.1)


def test_mol_surface_inherits_config_surface_outline(caffeine_mol):
    """cfg.surface_outline_width applies to RenderConfig.mol_surfaces when ms.outline_width == 0."""
    from xyzrender.mol_surface import build_molecular_surface
    from xyzrender.renderer import render_svg

    pos = np.array([d["position"] for _, d in caffeine_mol.graph.nodes(data=True)], dtype=float)
    rad = np.full(len(pos), 1.5)
    ms = build_molecular_surface(pos, rad, surface_style="banded", grid_res=64)
    assert ms.outline_width == 0.0

    svg_no_out = render_svg(caffeine_mol.graph, RenderConfig(auto_orient=False, mol_surfaces=[ms]))
    assert 'stroke="#112233"' not in svg_no_out

    svg_out = render_svg(
        caffeine_mol.graph,
        RenderConfig(
            auto_orient=False,
            mol_surfaces=[ms],
            surface_outline_width=2.0,
            surface_outline_color="#112233",
        ),
    )
    assert 'stroke="#112233"' in svg_out


def test_recompute_surface_esp_without_aux_cube_raises(caffeine_mol, caffeine_dens_cube):
    """recompute_surface raises ValueError (even under python -O) if ESP aux_cube is missing."""
    from xyzrender.surfaces import BoundSurface, recompute_surface
    from xyzrender.types import RigidTransform

    pose = RigidTransform(np.eye(3), np.zeros(3), np.zeros(3))
    bound = BoundSurface(caffeine_dens_cube, ESPParams(), pose, aux_cube=None)
    with pytest.raises(ValueError, match="auxiliary potential cube"):
        recompute_surface(bound, caffeine_mol.graph, RenderConfig(auto_orient=False), {})


def test_stitch_gif_opaque_global_palette(tmp_path):
    """Opaque GIF stitching builds a shared global palette with no dithering."""
    from io import BytesIO

    from PIL import Image

    from xyzrender.gif import _stitch_gif

    png_frames: list[bytes] = []
    for r in (40, 120, 200):
        img = Image.new("RGBA", (32, 32), (r, 80, 160, 255))
        buf = BytesIO()
        img.save(buf, format="PNG")
        png_frames.append(buf.getvalue())

    out = tmp_path / "opaque.gif"
    _stitch_gif(png_frames, str(out), fps=10)
    with Image.open(out) as gif:
        assert gif.format == "GIF"
        assert getattr(gif, "n_frames", 1) == 3


def test_cli_gif_forwards_esp_and_surface_gradient_strength(monkeypatch, tmp_path):
    """CLI forwards --esp and --surface-gradient-strength to render_gif as well as render."""
    import xyzrender.api as api_mod
    import xyzrender.cli as cli_mod

    dens_path = tmp_path / "dens.cube"
    esp_path = tmp_path / "esp.cube"
    dens_path.write_text("")
    esp_path.write_text("")
    captured: dict[str, object] = {}

    monkeypatch.setattr(api_mod, "load", lambda *a, **kw: object())
    monkeypatch.setattr(api_mod, "render", lambda *a, **kw: None)

    def _fake_render_gif(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(api_mod, "render_gif", _fake_render_gif)
    monkeypatch.setattr(
        "sys.argv",
        [
            "xyzrender",
            str(dens_path),
            "--esp",
            str(esp_path),
            "--surface-gradient-strength",
            "1.8",
            "--gif-rot",
        ],
    )
    cli_mod.main()
    assert captured.get("esp") == str(esp_path)
    assert captured.get("surface_gradient_strength") == pytest.approx(1.8)


def test_render_api_surf_and_void_static_and_gif(caffeine_mol, tmp_path):
    """render() and render_gif() support first-class surf= and void= selectors."""
    from xyzrender.api import load, render, render_gif
    from xyzrender.config import build_config

    svg_surf = str(render(caffeine_mol, surf=True, surf_color="teal", surf_layer="back", orient=False))
    assert "<clipPath" in svg_surf
    assert "<image" not in svg_surf

    # Subset selector + cmap property colouring on surf
    cmap_vals = {i + 1: float(i) for i in range(6)}
    svg_sub = str(render(caffeine_mol, surf="1-6", cmap=cmap_vals, cmap_palette="vik", orient=False))
    assert "<clipPath" in svg_sub

    # Enclosed void on Pd2L4 cage host subset (1-138), both static SVG and rotating GIF
    cage = load("examples/structures/pd_cage.xyz")
    svg_void = str(
        render(
            cage,
            config="mtube",
            unbond=["Pd"],
            void="1-138",
            void_color="#d97742",
            orient=False,
        )
    )
    assert "<clipPath" in svg_void
    assert "<image" not in svg_void

    gif_out = tmp_path / "cage_void.gif"
    render_gif(
        cage,
        config="mtube",
        unbond=["Pd"],
        void="1-138",
        orient=False,
        gif_rot="y",
        rot_frames=4,
        gif_fps=8,
        canvas_size=240,
        output=str(gif_out),
    )
    assert gif_out.is_file()
    assert gif_out.stat().st_size > 1000

    # Validation checks
    with pytest.raises(ValueError, match="surf_layer"):
        build_config("default", surf_layer="middle")
    with pytest.raises(ValueError, match="surf_layer"):
        build_config("default", surf_layer="interleaved")
    with pytest.raises(ValueError, match="surf_probe"):
        build_config("default", surf_probe=-0.5)
    with pytest.raises(ValueError, match="void_probe"):
        build_config("default", void_probe=0.0)


def test_cli_forwards_surf_and_void_flags(monkeypatch, tmp_path):
    """CLI forwards --surf and --void options cleanly to render()."""
    import xyzrender.api as api_mod
    import xyzrender.cli as cli_mod

    xyz_path = tmp_path / "mol.xyz"
    xyz_path.write_text("1\n\nC 0 0 0\n")
    captured: dict[str, object] = {}

    monkeypatch.setattr(api_mod, "load", lambda *a, **kw: object())

    def _fake_render(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(api_mod, "render", _fake_render)
    monkeypatch.setattr(
        "sys.argv",
        [
            "xyzrender",
            str(xyz_path),
            "--surf",
            "1-10",
            "--surf-layer",
            "back",
            "--void",
            "1-138",
            "--void-color",
            "orange",
        ],
    )
    cli_mod.main()
    assert captured.get("surf") == "1-10"
    assert captured.get("surf_layer") == "back"
    assert captured.get("void") == "1-138"
    assert captured.get("void_color") == "orange"


def test_ocr_audit_regression_guards(caffeine_mol, tmp_path):
    """Regression coverage for OCR audit findings across config, colors, gif, and surfaces."""
    from io import BytesIO

    from PIL import Image

    from xyzrender.api import render, render_gif
    from xyzrender.colors import Color, surface_shading_ramp
    from xyzrender.gif import _stitch_gif
    from xyzrender.mol_surface import compute_cavity_volume
    from xyzrender.surfaces import resolve_surface_nodes

    # 1. Reusing RenderConfig with surf=True must not mutate caller's mol_surfaces
    shared_cfg = RenderConfig(auto_orient=False)
    render(caffeine_mol, config=shared_cfg, surf=True)
    assert shared_cfg.mol_surfaces == []

    # 2. Extreme pale, dark, and high-strength colours stay strictly monotonic and preserve blue hue
    for col in ("ivory", "aliceblue", "#f5f5f5", "#1a1a2e", "#000000"):
        for s in (1.25, 2.0):
            ramp = surface_shading_ramp(col, 9, strength=s)
            ls = [Color.from_hex(h).to_hls()[1] for h in ramp]
            assert all(ls[i] <= ls[i + 1] + 1e-6 for i in range(len(ls) - 1))
    blue_hi = surface_shading_ramp("#4f8fd6", 9, strength=2.2)
    shadow_h = Color.from_hex(blue_hi[0]).to_hls()[0]
    assert 180.0 <= shadow_h <= 265.0

    # 3. Off-origin (+500 Å) hollow shell cavity matches centered cavity (no float32 cancellation)
    dirs = np.array(
        [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)],
        dtype=float,
    )
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    offset = np.array([500.0, -350.0, 420.0])
    vol_off = compute_cavity_volume(dirs * 5.0 + offset, np.full(len(dirs), 1.7), grid_n=32)
    assert vol_off is not None
    assert float(np.linalg.norm(vol_off.voxels_3d - offset, axis=1).max()) < 4.5

    # 3b. Coarse-cube small cavity (high roi_sigma ~ 13) must not vanish under Gaussian ROI threshold
    from xyzrender.contours import raycast_cube_isosurface

    small_arr = np.zeros((16, 16, 16), dtype=np.float32)
    small_arr[7:10, 7:10, 7:10] = 1.0
    small_cube = cube_from_array(small_arr, steps=np.eye(3) * 0.85)
    rc_small = raycast_cube_isosurface(small_cube, 0.5, None, None, None, res=145, nz=48)
    assert rc_small is not None
    assert rc_small.hit.any()

    # 4. Empty list selector returns empty tuple instead of raising
    assert resolve_surface_nodes([], caffeine_mol.graph) == ()

    # 5. render_gif rejects surf/void on unsupported gif_diffuse mode & esp without density cube before parse_cube
    with pytest.raises(ValueError, match="only supported with gif_rot"):
        render_gif(caffeine_mol, surf=True, gif_diffuse=True, output=str(tmp_path / "bad.gif"))
    with pytest.raises(ValueError, match="esp= requires a density"):
        render_gif(caffeine_mol, esp=str(tmp_path / "missing.cube"), gif_rot="y", output=str(tmp_path / "bad2.gif"))

    # 6. Opaque 10-frame GIF samples tail & avoids FASTOCTREE zero-padded black on unsampled frame 3
    frames: list[bytes] = []
    for fi in range(10):
        if fi == 3:
            rgb = (20, 40, 100, 255)
        elif fi < 6:
            rgb = (200, 200, 200, 255)
        else:
            rgb = (220, 30 + fi * 4, 30, 255)
        buf = BytesIO()
        Image.new("RGBA", (16, 16), rgb).save(buf, format="PNG")
        frames.append(buf.getvalue())
    gif_p = tmp_path / "tail.gif"
    _stitch_gif(frames, str(gif_p), fps=10)
    with Image.open(gif_p) as gif:
        # Check no frame quantized to phantom pure black (0, 0, 0)
        for fi in range(getattr(gif, "n_frames", 1)):
            gif.seek(fi)
            px = gif.convert("RGB").getpixel((8, 8))
            assert px != (0, 0, 0)
        gif.seek(getattr(gif, "n_frames", 1) - 1)
        last_px = gif.convert("RGB").getpixel((8, 8))
        assert isinstance(last_px, tuple)
        assert last_px[0] > 180

    # 7. Property-coloured surf respects wireframe contour style
    from xyzrender.mol_surface import build_molecular_surface, molecular_surface_svg

    pos = np.array([d["position"] for _, d in caffeine_mol.graph.nodes(data=True)], dtype=float)
    ms_wire = build_molecular_surface(
        pos, np.full(len(pos), 1.5), atom_scalars=pos[:, 0], surface_style="contour", grid_res=64
    )
    svg_wire = "\n".join(molecular_surface_svg(ms_wire, 30.0, 0.0, 0.0, 300, 300))
    assert 'fill="none" stroke="' in svg_wire


def test_compute_cavity_volume_multi_replica_supercell():
    """compute_cavity_volume detects all significant replica cavities in elongated supercells."""
    from xyzrender.mol_surface import compute_cavity_volume

    dirs = np.array(
        [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)],
        dtype=float,
    )
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    shell_a = dirs * 5.0
    shell_b = dirs * 5.0 + np.array([18.0, 0.0, 0.0])
    host_pos = np.vstack([shell_a, shell_b])
    host_rad = np.full(len(host_pos), 1.7)

    vol = compute_cavity_volume(host_pos, host_rad)
    assert vol is not None
    assert vol.cube is not None
    xs = vol.voxels_3d[:, 0]
    # Both replica cavities (centered near x=0 and x=18) must be populated without exterior leak
    in_a = (xs > -4.5) & (xs < 4.5)
    in_b = (xs > 13.5) & (xs < 22.5)
    assert int(in_a.sum()) >= 10
    assert int(in_b.sum()) >= 10
    assert bool((in_a | in_b).all())


def test_esp_wireframe_contour_mesh_dot_distinct_and_pdf_safe(caffeine_dens_cube, caffeine_esp_cube):
    """ESP contour, mesh, and dot emit distinct pure SVG 1.0 coloured wireframes (zero <mask>/<image>)."""
    import re

    from xyzrender.esp import build_esp_surface, esp_surface_svg

    svgs: dict[str, str] = {}
    for style in ("contour", "mesh", "dot"):
        surf = build_esp_surface(
            caffeine_dens_cube,
            caffeine_esp_cube,
            ESPParams(),
            palette="vik",
            surface_style=style,
        )
        assert len(surf.wire_palette) >= 6
        if style == "mesh":
            assert len(surf.mesh_lines) >= 4
        else:
            assert len(surf.layers) >= 4
        svg = "\n".join(esp_surface_svg(surf, 30.0, 0.0, 0.0, 400, 400))
        assert "<mask" not in svg
        assert "<image" not in svg
        strokes = set(re.findall(r'stroke="(#[0-9a-fA-F]{6})"', svg))
        assert len(strokes) >= 4
        svgs[style] = svg

    assert svgs["contour"] != svgs["mesh"]
    assert svgs["contour"] != svgs["dot"]
    assert "h.1" in svgs["dot"]
    assert "h.1" not in svgs["contour"]


def test_surface_selectors_occlusion_simplify_and_config_validation(caffeine_mol, caffeine_dens_cube):
    """Regression tests for selector validation, scalar occlusion, RDP bisect, outline opacity, config bounds."""
    from typing import Any, cast

    from xyzrender.colors import Color, surface_shading_ramp
    from xyzrender.config import build_config
    from xyzrender.contours import extract_neutral_shade_bands, simplify_loop
    from xyzrender.dens import build_density_contours, dens_layers_svg
    from xyzrender.mol_surface import _project_25d_spheres
    from xyzrender.surfaces import resolve_surface_nodes

    # 1. resolve_surface_nodes validates 1-based bounds and excluded indices
    bad_specs: list[Any] = [[0], [-1], [999], [True]]
    for bad in bad_specs:
        with pytest.raises(ValueError, match="surf:"):
            resolve_surface_nodes(bad, caffeine_mol.graph)

    # 2. Occluded back atoms do not bleed through front-surface scalar properties
    pos = np.array([[0.0, 0.0, 10.0], *[[0.0, 0.0, -10.0 - k] for k in range(5)]], dtype=float)
    rad = np.full(len(pos), 1.7)
    scalars = np.array([1.0, -1.0, -1.0, -1.0, -1.0, -1.0], dtype=float)
    _, _, _, _, sc = _project_25d_spheres(pos, rad, grid_res=60, atom_scalars=scalars)
    assert sc is not None
    assert float(sc[30, 30]) > 0.9

    # 3. simplify_loop bisects long collinear edges instead of splitting at s+1
    side = np.linspace(0.0, 40.0, 41)
    sq = np.vstack(
        [
            np.column_stack([np.zeros(40), side[:-1]]),
            np.column_stack([side[:-1], np.full(40, 40.0)]),
            np.column_stack([np.full(40, 40.0), side[:0:-1]]),
            np.column_stack([side[:0:-1], np.zeros(40)]),
        ]
    )
    simp = simplify_loop(sq, tol=0.55, max_segment=12.0)
    assert len(simp) <= 24

    # 4. half_lambert_field + extract_neutral_shade_bands emit zero spurious corner loops on flat front patch
    from xyzrender.contours import CropWindow, half_lambert_field

    mask = np.zeros((40, 40), dtype=bool)
    mask[15:25, 15:25] = True
    nrms = np.zeros((40, 40, 3), dtype=np.float32)
    nrms[:, :, 2] = 1.0
    shade = half_lambert_field(nrms, mask, extrap_sigma=1.4, blur_sigma=1.0)
    crop = CropWindow(0, 40, 0, 40, 40, 1)
    sh_b, _ = extract_neutral_shade_bands(shade, mask, crop, surface_style="banded", surface_gradient_strength=1.25)
    assert sh_b == []

    # 5. surface_shading_ramp respects light_shift_factor=0.0
    r_flat_l = surface_shading_ramp("steelblue", 5, RenderConfig(light_shift_factor=0.0))
    ls = [Color.from_hex(h).to_hls()[1] for h in r_flat_l]
    assert max(ls) - min(ls) < 0.03

    # 6. config validates surface_outline_width >= 0 and integer surface_bands
    with pytest.raises(ValueError, match="surface_outline_width"):
        build_config("default", surface_outline_width=-1.0)
    with pytest.raises(ValueError, match="surface_bands"):
        build_config("default", surface_bands=cast("Any", 2.5))

    # 7. Schematic density outline respects surface_opacity
    dens_s = build_density_contours(caffeine_dens_cube, isovalue=0.002, color="steelblue", surface_style="schematic")
    svg_s = "\n".join(
        dens_layers_svg(
            dens_s, 0.4, 30.0, 0.0, 0.0, 300, 300, surface_style="schematic", outline_width=2.0, outline_color="#111111"
        )
    )
    assert 'stroke="#111111"' in svg_s
    assert 'opacity="0.380"' in svg_s


def test_surface_edge_cases_negative_iso_bands_and_selectors():
    """Regressions for surface_bands=2, negative iso, thin MO halo, uniform strength=0, void contour & selectors."""
    import networkx as nx

    from xyzrender.contours import (
        CropWindow,
        extract_shaded_bands,
        raycast_cube_isosurface,
    )
    from xyzrender.mo import build_mo_contours
    from xyzrender.mol_surface import build_molecular_surface, compute_cavity_volume, project_cavity_surface
    from xyzrender.selectors import _ORIGINAL_INDEX_ATTR
    from xyzrender.surfaces import BoundSurface, recompute_surface, resolve_surface_nodes
    from xyzrender.types import _STYLE_SOURCE, MOParams, SurfParams
    from xyzrender.utils import RigidTransform

    # 1. surface_bands=2 places threshold at midpoint (0.59), never collapsing a 0.90-peak dome to 0 bands
    yy, xx = np.mgrid[0:40, 0:40]
    r2 = (xx - 20.0) ** 2 + (yy - 20.0) ** 2
    mask = r2 <= 12.0**2
    lf = np.clip(0.90 - 0.55 * (r2 / 144.0), 0.25, 0.90).astype(np.float32)
    bands2 = extract_shaded_bands(lf, mask, CropWindow(0, 40, 0, 40, 40, 1), n_bands=2, fixed_range=(0.24, 0.94))
    assert len(bands2) == 1

    # 2. Negative isovalue on raycast_cube_isosurface does not trigger OOB false hits
    ax = (np.arange(16) - 7.5) * 0.5
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    neg_field = -1.0 + 0.95 * np.exp(-((x * x + y * y + z * z) / 2.0))
    neg_cube = cube_from_array(neg_field.astype(np.float32), origin=(ax[0],) * 3)
    rc_neg = raycast_cube_isosurface(neg_cube, -0.3, None, None, None, res=48, nz=32)
    assert rc_neg is not None
    assert 0.01 < float(rc_neg.hit.mean()) < 0.5
    assert float((rc_neg.max_val >= -0.3).mean()) < 0.5

    # 3. Thin near-threshold MO slab survives raycast via sub-threshold halo preservation
    slab = np.full((18, 18, 18), 0.048, dtype=np.float32)
    slab[5:13, 5:13, 9] = 0.055
    slab_cube = cube_from_array(slab, origin=(-4.5, -4.5, -4.5))
    mo_slab = build_mo_contours(slab_cube, MOParams(isovalue=0.05), surface_style="banded")
    assert len(mo_slab.lobes) == 1

    # 4. Uniform build_molecular_surface respects surface_gradient_strength=0.0
    pts = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=float)
    rads = np.array([1.7, 1.7], dtype=float)
    ms_zero = build_molecular_surface(pts, rads, surface_style="banded", surface_gradient_strength=0.0, grid_res=48)
    assert ms_zero.lobe is not None
    assert ms_zero.lobe.shade_bands == []
    assert ms_zero.lobe.crease_loops == []

    # 5. project_cavity_surface populates mesh_iso_loops in wireframe styles
    dirs = np.array(
        [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)],
        dtype=float,
    )
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    vol = compute_cavity_volume(dirs * 5.0, np.full(len(dirs), 1.7), probe_radius=1.4, grid_n=36)
    assert vol is not None
    cav_contour = project_cavity_surface(vol, surface_style="contour", grid_res=72)
    assert cav_contour.lobe is not None
    assert len(cav_contour.lobe.mesh_iso_loops) > 0

    # 6. resolve_surface_nodes remaps integer lists through _ORIGINAL_INDEX_ATTR on filtered graphs
    g_filt = nx.Graph()
    g_filt.add_node(0, symbol="C", position=(0.0, 0.0, 0.0), **{_ORIGINAL_INDEX_ATTR: 9})
    g_filt.add_node(1, symbol="N", position=(1.5, 0.0, 0.0), **{_ORIGINAL_INDEX_ATTR: 10})
    assert resolve_surface_nodes([10, 11], g_filt) == (0, 1)
    assert resolve_surface_nodes("10-11", g_filt) == (0, 1)
    with pytest.raises(ValueError, match="excluded"):
        resolve_surface_nodes([1], g_filt)

    # 7. recompute_surface caches _STYLE_SOURCE scalars during priming before drawing_scene strips it
    g_rep = nx.Graph()
    g_rep.add_node(0, symbol="C", position=(0.0, 0.0, 0.0), **{_STYLE_SOURCE: 0})
    g_rep.add_node(1, symbol="C", position=(2.0, 0.0, 0.0), **{_STYLE_SOURCE: 0})
    cfg_rep = RenderConfig(atom_cmap={0: 0.75})
    surf_b = BoundSurface(None, SurfParams(indices=(1,)), RigidTransform(np.eye(3), np.zeros(3), np.zeros(3)))
    cache: dict = {}
    recompute_surface(surf_b, g_rep, cfg_rep, cache, prime_only=True)
    g_stripped = g_rep.copy()
    del g_stripped.nodes[1][_STYLE_SOURCE]
    recompute_surface(surf_b, g_stripped, cfg_rep, cache, prime_only=False)
    assert cfg_rep.mol_surfaces
    assert cfg_rep.mol_surfaces[0].prop_base_color != ""


def test_gif_stitch_preserves_mid_trajectory_new_colour(tmp_path):
    """A new atom colour appearing only in one unsampled trajectory frame must not be recoloured."""
    from io import BytesIO

    from PIL import Image

    from xyzrender.gif import _stitch_gif

    pngs: list[bytes] = []
    for fi in range(15):
        im = Image.new("RGB", (64, 64), (255, 255, 255))
        im.paste((0, 60, 220), (4 + fi * 2, 16, 20 + fi * 2, 32))
        if fi == 7:
            im.paste((240, 20, 20), (36, 36, 52, 52))
        buf = BytesIO()
        im.save(buf, format="PNG")
        pngs.append(buf.getvalue())

    out = tmp_path / "traj_color.gif"
    _stitch_gif(pngs, str(out), fps=10)
    with Image.open(out) as gim:
        assert getattr(gim, "n_frames", 1) == 15
        gim.seek(7)
        arr = np.asarray(gim.convert("RGB"))
        red_px = int(((arr[:, :, 0] > 200) & (arr[:, :, 1] < 60) & (arr[:, :, 2] < 60)).sum())
        assert red_px >= 240


def test_raycast_catches_thin_front_sheet_over_rear_block():
    """Conservative front-voxel bracketing must never skip a 1-voxel front sheet onto a rear block."""
    from xyzrender.contours import raycast_cube_isosurface
    from xyzrender.cube import BOHR_TO_ANG, CubeData

    nx_g, ny_g, nz_g = 15, 15, 100
    step_bohr = 0.10 / BOHR_TO_ANG
    dens = np.zeros((nx_g, ny_g, nz_g), dtype=np.float32)
    dens[3:12, 3:12, 90] = 0.002
    dens[3:12, 3:12, 40:52] = 0.010
    z_vals = np.arange(nz_g, dtype=np.float32) * 0.10
    esp = np.broadcast_to(z_vals[None, None, :], (nx_g, ny_g, nz_g)).astype(np.float32).copy()
    steps = np.diag([step_bohr, step_bohr, step_bohr])
    c_dens = CubeData(
        atoms=[], origin=np.zeros(3), grid_shape=(nx_g, ny_g, nz_g), steps=steps, grid_data=dens, mo_index=None
    )
    c_esp = CubeData(
        atoms=[], origin=np.zeros(3), grid_shape=(nx_g, ny_g, nz_g), steps=steps, grid_data=esp, mo_index=None
    )
    rc = raycast_cube_isosurface(c_dens, 0.001, None, None, None, esp_cube=c_esp, res=72, nz=64)
    assert rc is not None
    assert rc.hit.any()
    assert rc.esp_front is not None
    assert float(np.median(rc.z_front[rc.hit])) > 8.95
    assert float(np.median(rc.esp_front[rc.hit])) > 8.95

    # Extreme adversarial: nz=500, barely-above-iso (1.001*iso) Sheet 2 behind Sheet 1 silhouette halo
    dens_ext = np.zeros((15, 15, 500), dtype=np.float32)
    dens_ext[5:8, 5:8, 450] = 0.001001
    dens_ext[3:12, 3:12, 250] = 0.001001
    dens_ext[3:12, 3:12, 20:40] = 0.010
    c_ext = CubeData(
        atoms=[], origin=np.zeros(3), grid_shape=(15, 15, 500), steps=steps, grid_data=dens_ext, mo_index=None
    )
    rc_ext = raycast_cube_isosurface(c_ext, 0.001, None, None, None, res=60, nz=64)
    assert rc_ext is not None
    xs_e = np.linspace(rc_ext.x_min, rc_ext.x_max, rc_ext.resolution)
    ys_e = np.linspace(rc_ext.y_min, rc_ext.y_max, rc_ext.resolution)
    gx_e, gy_e = np.meshgrid(xs_e, ys_e)
    # Interior of Sheet 2 outside Sheet 1 (x in [0.85, 1.05], y in [0.45, 0.75]) must hit Sheet 2 at z ~ 25.0 A
    sheet2_patch = (gx_e > 0.82) & (gx_e < 1.05) & (gy_e > 0.45) & (gy_e < 0.75) & rc_ext.hit
    assert sheet2_patch.any()
    assert float(rc_ext.z_front[sheet2_patch].min()) > 24.95


def test_molecular_surface_scalars_permutation_invariant():
    """Reordering identical atoms and scalars must produce an invariant projected scalar field."""
    from xyzrender.mol_surface import _project_25d_spheres

    pos = np.array([[-0.9, 0.0, 0.0], [0.9, 0.0, 0.0]], dtype=float)
    rad = np.array([1.7, 1.7], dtype=float)
    sc = np.array([-1.0, 1.0], dtype=float)
    _, _, _, _, f1 = _project_25d_spheres(pos, rad, atom_scalars=sc, grid_res=80)
    _, _, _, _, f2 = _project_25d_spheres(pos[::-1], rad[::-1], atom_scalars=sc[::-1], grid_res=80)
    assert f1 is not None
    assert f2 is not None
    assert float(np.max(np.abs(f1 - f2))) < 1e-5


def test_resolve_surface_nodes_list_and_string_match_supercell_replicas():
    """List and string surface selectors must select identical replica subsets on replicated crystals."""
    import networkx as nx

    from xyzrender.selectors import _ORIGINAL_INDEX_ATTR
    from xyzrender.surfaces import resolve_surface_nodes

    g = nx.Graph()
    g.add_node(0, symbol="C", position=(4.0, 0.0, 0.0), **{_ORIGINAL_INDEX_ATTR: 1})
    g.add_node(1, symbol="C", position=(24.0, 0.0, 0.0), **{_ORIGINAL_INDEX_ATTR: 1})
    assert resolve_surface_nodes("2", g) == (0, 1)
    assert resolve_surface_nodes([2], g) == (0, 1)


def test_clip_rule_evenodd_bare_hex_and_elongated_surf_bounds():
    """Verify clip-rule=evenodd, bare-hex resolution, and tight loop bounds for elongated --surf."""
    import re

    import networkx as nx

    from xyzrender.api import render
    from xyzrender.mol_surface import build_molecular_surface, molecular_surface_svg
    from xyzrender.types import Molecule

    pos = np.array([[-0.9, 0.0, 0.0], [0.9, 0.0, 0.0]], dtype=float)
    rad = np.array([1.7, 1.7], dtype=float)
    ms_flat = build_molecular_surface(pos, rad, color="ff0000", surface_style="flat", grid_res=60)
    svg_flat = "\n".join(molecular_surface_svg(ms_flat, 20.0, 0.0, 0.0, 300, 300))
    assert 'fill="#ff0000"' in svg_flat
    assert 'fill="ff0000"' not in svg_flat

    ms_prop = build_molecular_surface(pos, rad, atom_scalars=np.array([-1.0, 1.0]), surface_style="banded", grid_res=60)
    svg_prop = "\n".join(molecular_surface_svg(ms_prop, 20.0, 0.0, 0.0, 300, 300))
    assert 'clip-rule="evenodd"' in svg_prop
    assert '<clipPath id="' in svg_prop
    assert 'fill-rule="evenodd"/></clipPath>' not in svg_prop

    g_chain = nx.Graph()
    for i in range(15):
        g_chain.add_node(i, symbol="C", atomic_number=6, position=(i * 1.54, 0.0, 0.0))
        if i > 0:
            g_chain.add_edge(i - 1, i, bond_order=1.0)
    svg_chain = str(render(Molecule(graph=g_chain), orient=False, surf=True))
    m_vb = re.search(r'viewBox="0 0 (\d+) (\d+)"', svg_chain)
    assert m_vb is not None
    assert int(m_vb.group(2)) < int(m_vb.group(1)) * 0.5

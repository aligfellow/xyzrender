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
    from xyzrender.cube_surfaces import find_nci_regions

    # 10x10x10 grid with a small low-RDG blob in the centre
    grad = np.ones((10, 10, 10), dtype=float)
    grad[4:6, 4:6, 4:6] = 0.1  # 2x2x2 low region
    steps = np.eye(3) * 0.5  # 0.5 Bohr spacing

    regions = find_nci_regions(grad, steps, isovalue=0.3)
    assert len(regions) == 1
    assert len(regions[0].flat_indices) > 0


def test_find_nci_regions_two_blobs():
    from xyzrender.cube_surfaces import find_nci_regions

    grad = np.ones((15, 15, 15), dtype=float)
    grad[2:4, 2:4, 2:4] = 0.1
    grad[11:13, 11:13, 11:13] = 0.1
    steps = np.eye(3) * 0.5

    regions = find_nci_regions(grad, steps, isovalue=0.3)
    assert len(regions) == 2


def test_find_nci_regions_empty_when_all_above():
    from xyzrender.cube_surfaces import find_nci_regions

    grad = np.ones((8, 8, 8), dtype=float)
    regions = find_nci_regions(grad, np.eye(3), isovalue=0.3)
    assert regions == []


def test_find_nci_regions_detects_high_dg_blob_for_igmh():
    from xyzrender.cube_surfaces import find_nci_regions

    dg = np.zeros((10, 10, 10), dtype=float)
    dg[4:6, 4:6, 4:6] = 0.4
    steps = np.eye(3) * 0.5

    regions = find_nci_regions(dg, steps, isovalue=0.3, mode="high_field")
    assert len(regions) == 1
    assert len(regions[0].flat_indices) > 0


def test_classify_surface_field_identifies_nci_grad_as_low_field(nci_grad_cube):
    from xyzrender.cube_surfaces import classify_surface_field

    assert classify_surface_field(nci_grad_cube.grid_data) == "low_field"


def test_classify_surface_field_identifies_igmh_cubes_as_high_field(igmh_inter_cube, igmh_intra_cube):
    from xyzrender.cube_surfaces import classify_surface_field

    assert classify_surface_field(igmh_inter_cube.grid_data) == "high_field"
    assert classify_surface_field(igmh_intra_cube.grid_data) == "high_field"


def test_build_nci_contours_rejects_mismatched_grids():
    from xyzrender.cube_surfaces import build_nci_contours

    color_cube = cube_from_array(np.zeros((8, 8, 8), dtype=float))
    surface_cube = cube_from_array(np.zeros((7, 8, 8), dtype=float))

    with pytest.raises(ValueError, match="same grid shape"):
        build_nci_contours(surface_cube, color_cube, NCIParams())


def test_build_nci_contours_supports_igmh_surface_mode():
    from xyzrender.cube_surfaces import build_nci_contours

    sl2r = np.zeros((12, 12, 12), dtype=float)
    sl2r[4:8, 4:8, 4:8] = -0.2
    dg = np.zeros((12, 12, 12), dtype=float)
    dg[4:8, 4:8, 4:8] = 0.4

    color_cube = cube_from_array(sl2r)
    surface_cube = cube_from_array(dg)
    contours = build_nci_contours(surface_cube, color_cube, NCIParams(isovalue=0.3), surface_mode="high_field")

    assert contours.lobes


def test_build_nci_contours_uses_igmh_default_isovalue_when_nci_default_would_hide_surface():
    from xyzrender.cube_surfaces import build_nci_contours

    sl2r = np.zeros((12, 12, 12), dtype=float)
    sl2r[4:8, 4:8, 4:8] = -0.2
    dg = np.zeros((12, 12, 12), dtype=float)
    dg[4:8, 4:8, 4:8] = 0.02

    color_cube = cube_from_array(sl2r)
    surface_cube = cube_from_array(dg)
    contours = build_nci_contours(surface_cube, color_cube, NCIParams(), surface_mode="high_field")

    assert contours.lobes


def test_build_nci_contours_auto_classifies_high_field_surface():
    from xyzrender.cube_surfaces import build_nci_contours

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
    contours = compute_dens_surface(mol, caffeine_dens_cube, cfg, DensParams())
    assert contours is not None
    assert len(contours.lobes) > 0
    np.testing.assert_array_equal([data["position"] for _, data in mol.graph.nodes(data=True)], before)
    assert not cfg.auto_orient


def test_dens_layers_svg_returns_paths(caffeine_mol, caffeine_dens_cube):
    from xyzrender.cube_surfaces import dens_layers_svg

    cfg = RenderConfig(auto_orient=False)
    contours = compute_dens_surface(caffeine_mol, caffeine_dens_cube, cfg, DensParams())
    assert contours is not None
    elems = dens_layers_svg(contours, 0.7, 100.0, 400.0, 400.0, 800, 800)
    assert len(elems) > 0
    assert all("<" in e for e in elems)


# ---------------------------------------------------------------------------
# compute_mo_surface
# ---------------------------------------------------------------------------


def test_compute_mo_surface_sets_contours(caffeine_mol, caffeine_homo_cube):
    cfg = RenderConfig(auto_orient=False)
    contours = compute_mo_surface(caffeine_mol, caffeine_homo_cube, cfg, MOParams())
    assert contours is not None
    assert contours.lobes
    for lobe in contours.lobes:
        assert lobe.loops
        assert all(np.isfinite(loop).all() for loop in lobe.loops)


# ---------------------------------------------------------------------------
# compute_esp_surface
# ---------------------------------------------------------------------------


def test_compute_esp_surface_sets_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube):
    cfg = RenderConfig(auto_orient=False)
    esp = compute_esp_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, cfg, ESPParams())
    assert esp is not None
    assert len(esp.outer_loops) > 0
    assert len(esp.esp_bands) > 0


def test_esp_surface_svg_returns_elements(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube):
    from xyzrender.cube_surfaces import esp_surface_svg

    cfg = RenderConfig(auto_orient=False)
    esp = compute_esp_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, cfg, ESPParams())
    assert esp is not None
    elems = esp_surface_svg(esp, 100.0, 400.0, 400.0, 800, 800, 0.9)
    assert len(elems) > 0
    assert all(isinstance(e, str) for e in elems)


def test_render_svg_includes_esp_colorbar(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube):
    from xyzrender.renderer import render_svg
    from xyzrender.types import SceneState

    cfg = RenderConfig(auto_orient=False, cbar=True)
    state = SceneState()
    esp = compute_esp_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, cfg, ESPParams(), state=state)
    svg = render_svg(caffeine_mol.graph, cfg, state=state)

    assert "linearGradient" in svg
    assert "\u2212" in svg
    # Preserve the scale of caffeine's shell potential (a few 1e-2 a.u.).
    assert esp.esp_vmin < -0.01
    assert esp.esp_vmax > 0.01


def test_render_svg_esp_palette_changes_colorbar(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube):
    from xyzrender.renderer import render_svg
    from xyzrender.types import SceneState

    cfg = RenderConfig(auto_orient=False, cbar=True, cmap_palette="coolwarm")
    state = SceneState()
    compute_esp_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, cfg, ESPParams(), state=state)
    svg = render_svg(caffeine_mol.graph, cfg, state=state)

    assert "#b40426" in svg
    assert "#3b4cc0" in svg


def test_render_svg_esp_colorbar_uses_actual_range(caffeine_mol):
    from xyzrender.cube_surfaces import ESPSurface
    from xyzrender.renderer import render_svg
    from xyzrender.types import SceneState

    cfg = RenderConfig(auto_orient=False, cbar=True)
    state = SceneState(
        esp_surface=ESPSurface(
            resolution=10,
            x_min=0.0,
            x_max=1.0,
            y_min=0.0,
            y_max=1.0,
            esp_vmin=-0.029,
            esp_vmax=0.185,
        )
    )

    svg = render_svg(caffeine_mol.graph, cfg, state=state)

    assert ">0</text>" in svg
    assert ">.185</text>" in svg
    assert ">\u22120</text>" in svg
    assert ">.029</text>" in svg


def test_esp_surface_preserves_shell_potential_scale():
    """A Gaussian density with ESP=x should retain a range comparable to its shell radius."""
    from xyzrender.cube_surfaces import build_esp_surface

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
    esp = compute_esp_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, cfg, ESPParams())
    assert esp.esp_vmin == pytest.approx(-0.003)
    assert esp.esp_vmax == pytest.approx(0.003)


def test_esp_surface_uses_symmetric_cmap_range(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube):
    cfg = RenderConfig(auto_orient=False, cmap_symm=True)
    esp = compute_esp_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, cfg, ESPParams())
    assert esp.esp_vmin == pytest.approx(-esp.esp_vmax)


def test_render_svg_esp_colorbar_uses_manual_cmap_range(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube):
    from xyzrender.renderer import render_svg
    from xyzrender.types import SceneState

    cfg = RenderConfig(auto_orient=False, cbar=True, cmap_range=(-0.003, 0.003))
    state = SceneState()
    compute_esp_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, cfg, ESPParams(), state=state)
    svg = render_svg(caffeine_mol.graph, cfg, state=state)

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
    nci = compute_nci_surface(nci_mol, nci_dens_cube, nci_grad_cube, cfg, NCIParams())
    assert nci is not None


def test_nci_lobe_svg_items_returns_paths(nci_mol, nci_dens_cube, nci_grad_cube):
    from xyzrender.cube_surfaces import nci_lobe_svg_items

    cfg = RenderConfig(auto_orient=False)
    nci = compute_nci_surface(nci_mol, nci_dens_cube, nci_grad_cube, cfg, NCIParams())
    assert nci is not None
    items = nci_lobe_svg_items(nci, 0.7, 100.0, 400.0, 400.0, 800, 800, surface_style="flat")
    assert len(items) > 0
    assert any("<path" in line for _, lines in items for line in lines)


def test_compute_nci_surface_supports_explicit_igmh_mode():
    from xyzrender.api import Molecule

    cfg = RenderConfig(auto_orient=False)
    sl2r = cube_from_array(np.zeros((12, 12, 12), dtype=float))
    dg = cube_from_array(np.pad(np.full((4, 4, 4), 0.02, dtype=float), 4))
    mol = Molecule(graph=graph_from_cube(sl2r))

    nci = compute_nci_surface(mol, sl2r, dg, cfg, NCIParams(), surface_mode="high_field")

    assert nci is not None
    assert nci.lobes


def test_compute_nci_surface_auto_classifies_high_field_surface():
    from xyzrender.api import Molecule

    cfg = RenderConfig(auto_orient=False)
    sl2r = cube_from_array(np.zeros((12, 12, 12), dtype=float))
    dg = cube_from_array(np.pad(np.full((4, 4, 4), 0.02, dtype=float), 4))
    mol = Molecule(graph=graph_from_cube(sl2r))

    nci = compute_nci_surface(mol, sl2r, dg, cfg, NCIParams())

    assert nci is not None
    assert nci.lobes


def test_density_contour_inner_rings_match_cropped_bounds():
    """Cropped density contour/dot inner rings must not double-apply scale_offset."""
    from xyzrender.cube_surfaces import build_density_contours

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
    from xyzrender.cube_surfaces import build_esp_surface, esp_surface_svg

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
    from xyzrender.cube_surfaces import build_density_contours, build_esp_surface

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
    from xyzrender.cube_surfaces import build_nci_contours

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
    from xyzrender.types import SceneState

    for style in ("schematic", "flat", "banded", "smooth"):
        cfg = RenderConfig(auto_orient=False, surface_style=style, surface_opacity=0.75)
        state = SceneState()
        compute_esp_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, cfg, ESPParams(), state=state)
        svg = render_svg(caffeine_mol.graph, cfg, state=state)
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
    state_out = SceneState()
    compute_esp_surface(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, cfg_out, ESPParams(), state=state_out)
    svg_out = render_svg(caffeine_mol.graph, cfg_out, state=state_out)
    assert 'stroke="#112233"' in svg_out


def test_mo_and_dens_shaded_styles_emit_vector_bands(caffeine_mol, caffeine_dens_cube):
    """Banded and gradient surface styles emit clean ray-cast pure-vector shading."""
    from xyzrender.cube_surfaces import build_density_contours, build_mo_contours, dens_layers_svg, mo_lobe_svg_items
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
        caffeine_dens_cube, isovalue=0.002, color="#4a7fb5", surface_style="schematic", surface_bands=9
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
    assert prop_ext.lobe is not None
    assert len(prop_ext.lobe.prop_bands) >= 4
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


def test_cube_and_raycast_consistent_float32_and_schematic_style(caffeine_dens_cube, caffeine_esp_cube):
    """Cube grids store float32 consistently; 'schematic' is canonical and removed 'solid' raises ValueError."""
    from xyzrender.config import build_config
    from xyzrender.cube_surfaces import build_density_contours, build_esp_surface

    assert caffeine_dens_cube.grid_data.dtype == np.float32
    dens_s = build_density_contours(caffeine_dens_cube, isovalue=0.002, color="#4f8fd6", surface_style="schematic")
    assert len(dens_s.lobes) >= 4
    esp_s = build_esp_surface(caffeine_dens_cube, caffeine_esp_cube, ESPParams(), surface_style="schematic")
    assert len(esp_s.layers) >= 4

    with pytest.raises(ValueError, match="Invalid surface_style: 'solid'"):
        build_config("default", surface_style="solid")


def test_marching_squares_shared_edges_close_cleanly_in_float32():
    """Shared horizontal/vertical edges in float32 marching squares must never split loops."""
    from xyzrender.contours import _marching_squares_levels_chained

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
    from xyzrender.types import SceneState

    base_cfg = RenderConfig(auto_orient=False, pore_spheres=True)
    pore_state = SceneState(
        pore_node_ids=[[0, 1, 2, 3]],
        pore_centroids=[(0.0, 0.0, 0.0)],
        pore_radii=[1.5],
    )
    svg_flat = render_svg(caffeine_mol.graph, replace(base_cfg, surface_style="flat"), state=pore_state)
    assert "pore_" not in svg_flat

    svg_default = render_svg(caffeine_mol.graph, replace(base_cfg, surface_style="banded"), state=pore_state)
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
        state=pore_state,
    )
    assert "pore_" in svg_band
    assert "<radialGradient" in svg_band
    assert svg_band.count("<stop offset=") >= 10
    assert 'stroke="#334455"' in svg_band

    svg_cartoon = render_svg(
        caffeine_mol.graph, replace(base_cfg, gradient="bands", gradient_bands=4), state=pore_state
    )
    assert svg_cartoon.count("<stop offset=") >= 8

    # Named CSS4 colour resolves cleanly in both schematic and banded pore-sphere modes
    for style in ("schematic", "banded"):
        svg_named = render_svg(
            caffeine_mol.graph,
            replace(base_cfg, pore_sphere_color="gold", surface_style=style),
            state=pore_state,
        )
        assert 'pore_ffd700"' in svg_named


def test_surface_gradient_strength_controls_contrast(
    caffeine_mol, caffeine_dens_cube, caffeine_esp_cube, caffeine_homo_cube
):
    """surface_gradient_strength independently controls shading contrast (0=flat, higher=wider range)."""
    from xyzrender.colors import Color, surface_shading_ramp
    from xyzrender.config import build_config
    from xyzrender.cube_surfaces import build_esp_surface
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
    from xyzrender.cube_surfaces import build_density_contours, build_mo_contours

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
    assert ms_zero.lobe is not None
    assert ms_zero.lobe.shadow_bands == []
    assert ms_zero.lobe.highlight_bands == []

    # Validation rejects negative strength
    with pytest.raises(ValueError, match="surface_gradient_strength"):
        build_config("default", surface_gradient_strength=-0.1)


def test_mol_surface_inherits_config_surface_outline(caffeine_mol):
    """cfg.surface_outline_width applies to SceneState.mol_surfaces when ms.outline_width is None."""
    from xyzrender.mol_surface import build_molecular_surface
    from xyzrender.renderer import render_svg
    from xyzrender.types import SceneState

    pos = np.array([d["position"] for _, d in caffeine_mol.graph.nodes(data=True)], dtype=float)
    rad = np.full(len(pos), 1.5)
    ms = build_molecular_surface(pos, rad, surface_style="banded", grid_res=64)
    assert ms.outline_width is None

    svg_no_out = render_svg(caffeine_mol.graph, RenderConfig(auto_orient=False), state=SceneState(mol_surfaces=[ms]))
    assert 'stroke="#112233"' not in svg_no_out

    svg_out = render_svg(
        caffeine_mol.graph,
        RenderConfig(
            auto_orient=False,
            surface_outline_width=2.0,
            surface_outline_color="#112233",
        ),
        state=SceneState(mol_surfaces=[ms]),
    )
    assert 'stroke="#112233"' in svg_out


def test_recompute_surface_esp_without_aux_cube_raises(caffeine_mol, caffeine_dens_cube):
    """recompute_surface raises ValueError (even under python -O) if ESP aux_cube is missing."""
    from xyzrender.surfaces import BoundSurface, recompute_surface
    from xyzrender.types import RigidTransform, SceneState, SurfaceCache

    pose = RigidTransform(np.eye(3), np.zeros(3), np.zeros(3))
    bound = BoundSurface(caffeine_dens_cube, ESPParams(), pose, aux_cube=None)
    with pytest.raises(ValueError, match="auxiliary potential cube"):
        recompute_surface(
            bound, caffeine_mol.graph, RenderConfig(auto_orient=False), SurfaceCache(), state=SceneState()
        )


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


def test_surface_edge_cases_and_selector_guards(caffeine_mol, tmp_path):
    """Verify RenderConfig immutability, color ramps, GIF stitching, and surface selector guards."""
    from io import BytesIO

    from PIL import Image

    from xyzrender.api import render, render_gif
    from xyzrender.colors import Color, surface_shading_ramp
    from xyzrender.gif import _stitch_gif
    from xyzrender.mol_surface import compute_cavity_volume
    from xyzrender.surfaces import resolve_surface_nodes

    # 1. Reusing RenderConfig with surf=True leaves the reusable preference config unchanged
    shared_cfg = RenderConfig(auto_orient=False)
    svg_shared = str(render(caffeine_mol, config=shared_cfg, surf=True))
    assert "<svg" in svg_shared
    assert not hasattr(shared_cfg, "mol_surfaces")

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
    from xyzrender.raycast import raycast_cube_isosurface

    small_arr = np.zeros((16, 16, 16), dtype=np.float32)
    small_arr[7:10, 7:10, 7:10] = 1.0
    small_cube = cube_from_array(small_arr, steps=np.eye(3) * 0.85)
    rc_small = raycast_cube_isosurface(small_cube, 0.5, None, None, None, res=145)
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

    from xyzrender.cube_surfaces import build_esp_surface, esp_surface_svg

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
    from xyzrender.cube_surfaces import build_density_contours, dens_layers_svg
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
    sc = _project_25d_spheres(pos, rad, grid_res=60, atom_scalars=scalars).scalars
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
    crop = CropWindow(0, 40, 0, 40, 40)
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
    assert 'opacity="0.400"' in svg_s


def test_surface_edge_cases_negative_iso_bands_and_selectors():
    """Regressions for surface_bands=2, negative iso, thin MO halo, uniform strength=0, void contour & selectors."""
    import networkx as nx

    from xyzrender.contours import (
        CropWindow,
        extract_shaded_bands,
    )
    from xyzrender.cube_surfaces import build_mo_contours
    from xyzrender.mol_surface import build_molecular_surface, compute_cavity_volume, project_cavity_surface
    from xyzrender.raycast import raycast_cube_isosurface
    from xyzrender.selectors import _ORIGINAL_INDEX_ATTR
    from xyzrender.surfaces import BoundSurface, recompute_surface, resolve_surface_nodes
    from xyzrender.types import STYLE_SOURCE, MOParams, SurfParams
    from xyzrender.utils import RigidTransform

    # 1. surface_bands=2 places threshold at midpoint (0.59), never collapsing a 0.90-peak dome to 0 bands
    yy, xx = np.mgrid[0:40, 0:40]
    r2 = (xx - 20.0) ** 2 + (yy - 20.0) ** 2
    mask = r2 <= 12.0**2
    lf = np.clip(0.90 - 0.55 * (r2 / 144.0), 0.25, 0.90).astype(np.float32)
    bands2 = extract_shaded_bands(lf, mask, CropWindow(0, 40, 0, 40, 40), n_bands=2, fixed_range=(0.24, 0.94))
    assert len(bands2) == 1

    # 2. Negative isovalue on raycast_cube_isosurface does not trigger OOB false hits
    ax = (np.arange(16) - 7.5) * 0.5
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    neg_field = -1.0 + 0.95 * np.exp(-((x * x + y * y + z * z) / 2.0))
    neg_cube = cube_from_array(neg_field.astype(np.float32), origin=(ax[0],) * 3)
    rc_neg = raycast_cube_isosurface(neg_cube, -0.3, None, None, None, res=48)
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

    # 7. recompute_surface caches STYLE_SOURCE scalars during priming before drawing_scene strips it
    g_rep = nx.Graph()
    g_rep.add_node(0, symbol="C", position=(0.0, 0.0, 0.0), **{STYLE_SOURCE: 0})
    g_rep.add_node(1, symbol="C", position=(2.0, 0.0, 0.0), **{STYLE_SOURCE: 0})
    cfg_rep = RenderConfig(atom_cmap={0: 0.75})
    from xyzrender.types import SceneState, SurfaceCache

    surf_b = BoundSurface(None, SurfParams(indices=(1,)), RigidTransform(np.eye(3), np.zeros(3), np.zeros(3)))
    cache = SurfaceCache()
    state_rep = SceneState()
    recompute_surface(surf_b, g_rep, cfg_rep, cache, state=state_rep, prime_only=True)
    g_stripped = g_rep.copy()
    del g_stripped.nodes[1][STYLE_SOURCE]
    recompute_surface(surf_b, g_stripped, cfg_rep, cache, state=state_rep, prime_only=False)
    assert state_rep.mol_surfaces
    assert state_rep.mol_surfaces[0].lobe is not None
    assert state_rep.mol_surfaces[0].lobe.prop_base_color != ""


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
    from xyzrender.cube import BOHR_TO_ANG, CubeData
    from xyzrender.raycast import raycast_cube_isosurface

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
    rc = raycast_cube_isosurface(c_dens, 0.001, None, None, None, esp_cube=c_esp, res=72)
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
    rc_ext = raycast_cube_isosurface(c_ext, 0.001, None, None, None, res=60)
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
    f1 = _project_25d_spheres(pos, rad, atom_scalars=sc, grid_res=80).scalars
    f2 = _project_25d_spheres(pos[::-1], rad[::-1], atom_scalars=sc[::-1], grid_res=80).scalars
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


def test_contours_cubic_raycast_case10_dda_and_simplify():
    """Regression coverage for exact cubic cell solver, Case 10 saddle, large/triclinic DDA, and simplify."""
    from xyzrender.contours import (
        _marching_squares_levels_chained,
        simplify_loop,
    )
    from xyzrender.cube import CubeData
    from xyzrender.raycast import raycast_cube_isosurface

    # 1. Upper-face k=9 boundary + ESP sampling
    v10 = np.zeros((10, 10, 10), dtype=np.float32)
    v10[:, :, 8:] = 1.0
    esp10 = np.full((10, 10, 10), 42.0, dtype=np.float32)
    c10 = CubeData(atoms=[], origin=np.zeros(3), steps=np.eye(3), grid_shape=(10, 10, 10), grid_data=v10, mo_index=None)
    e10 = CubeData(
        atoms=[], origin=np.zeros(3), steps=np.eye(3), grid_shape=(10, 10, 10), grid_data=esp10, mo_index=None
    )
    rc10 = raycast_cube_isosurface(c10, 0.5, None, None, None, esp_cube=e10, res=40)
    assert rc10 is not None
    assert rc10.hit.any()
    assert rc10.esp_front is not None
    assert np.allclose(rc10.esp_front[rc10.hit], 42.0)

    # 2. Marching squares Case 5 & Case 10 saddles (center=0.5: 0.6 -> 2 loops, 0.4 -> 1 loop)
    g5 = np.array(
        [[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32
    )
    g10 = np.array(
        [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32
    )
    for arr in (g5, g10):
        assert len(_marching_squares_levels_chained(arr, np.array([0.6]))[0]) == 2
        assert len(_marching_squares_levels_chained(arr, np.array([0.4]))[0]) == 1

    # 3. Large rotated 260x10x260 grid (no float32 DDA ULP collapse >= 258)
    v260 = np.zeros((260, 10, 260), dtype=np.float32)
    v260[10:250, 2:8, 10:250] = 1.0
    c260 = CubeData(
        atoms=[],
        origin=np.zeros(3),
        steps=np.diag([0.2, 2.0, 0.2]),
        grid_shape=(260, 10, 260),
        grid_data=v260,
        mo_index=None,
    )
    ang = np.deg2rad(37.0)
    rot = np.array([[np.cos(ang), 0.0, np.sin(ang)], [0.0, 1.0, 0.0], [-np.sin(ang), 0.0, np.cos(ang)]])
    rc260 = raycast_cube_isosurface(c260, 0.5, rot, np.zeros(3), np.zeros(3), res=60)
    assert rc260 is not None
    assert int(rc260.hit.sum()) > 200

    # 4. Sheared triclinic cube (exact 8-corner ROI)
    steps_tri = np.array([[1.0, 0.6, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, 1.0]])
    vtri = np.zeros((16, 16, 16), dtype=np.float32)
    vtri[3:13, 3:13, 3:13] = 1.0
    ctri = CubeData(
        atoms=[], origin=np.zeros(3), steps=steps_tri, grid_shape=(16, 16, 16), grid_data=vtri, mo_index=None
    )
    rctri = raycast_cube_isosurface(ctri, 0.5, None, None, None, res=60)
    assert rctri is not None
    assert int(rctri.hit.sum()) > 100

    # 5. Dual thin sheets with full_max=True preserve exact max_val and front crossing
    vdual = np.zeros((16, 16, 20), dtype=np.float32)
    vdual[4:12, 4:12, 3] = 2.0
    vdual[4:12, 4:12, 15] = 2.0
    cdual = CubeData(
        atoms=[], origin=np.zeros(3), steps=np.eye(3) * 0.5, grid_shape=(16, 16, 20), grid_data=vdual, mo_index=None
    )
    rcdual = raycast_cube_isosurface(cdual, 0.5, None, None, None, full_max=True, res=60)
    assert rcdual is not None
    assert rcdual.hit.any()
    assert float(np.median(rcdual.z_front[rcdual.hit])) > 3.5
    assert float(np.median(rcdual.max_val[rcdual.hit])) > 1.8

    # 6. Hairpin simplify_loop preserves far apex using segment distance
    hairpin = np.array([[0.0, 0.0], [10.0, 0.0], [0.01, 0.05], [0.0, 0.0]])
    simp = simplify_loop(hairpin, tol=0.5)
    assert float(simp[:, 0].max()) > 9.0


def test_cavity_minimax_open_plates_multi_scale_and_no_bulge():
    """Single-pass minimax + 3V cavity SDF rejects open plates, avoids face bulge, and finds multi-scale cavities."""
    from xyzrender.mol_surface import compute_cavity_volume

    def _sphere(r: float) -> np.ndarray:
        phi = np.linspace(0, np.pi, 10)[1:-1]
        th = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        pp, tt = np.meshgrid(phi, th)
        pp, tt = pp.ravel(), tt.ravel()
        pts = np.column_stack([np.sin(pp) * np.cos(tt), np.sin(pp) * np.sin(tt), np.cos(pp)]) * r
        return np.vstack([pts, [[0.0, 0.0, r], [0.0, 0.0, -r]]])

    # Open parallel plates must return None (no box-wall trapping)
    xs = np.linspace(-5.0, 5.0, 7)
    xx, yy = np.meshgrid(xs, xs)
    plates = np.vstack(
        [
            np.column_stack([xx.ravel(), yy.ravel(), np.full(49, 5.0)]),
            np.column_stack([xx.ravel(), yy.ravel(), np.full(49, -5.0)]),
        ]
    )
    assert compute_cavity_volume(plates, np.full(len(plates), 1.7)) is None

    # Open cubic wireframe [-5, 5]^3 must stay strictly inside its faces (zero bulge)
    edges = []
    for a in (-5.0, 5.0):
        for b in (-5.0, 5.0):
            t = np.linspace(-5.0, 5.0, 7)
            edges.append(np.column_stack([t, np.full(7, a), np.full(7, b)]))
            edges.append(np.column_stack([np.full(7, a), t, np.full(7, b)]))
            edges.append(np.column_stack([np.full(7, a), np.full(7, b), t]))
    cube_cage = np.unique(np.vstack(edges), axis=0)
    cv_cube = compute_cavity_volume(cube_cage, np.full(len(cube_cage), 1.5))
    assert cv_cube is not None
    assert float(np.abs(cv_cube.voxels_3d).max()) <= 5.0

    # Small R=0.65 cage (~0.39 A^3) is filtered by default min_volume=4.0 and detected at min_volume=0.0
    small = _sphere(2.15)
    assert compute_cavity_volume(small, np.full(len(small), 1.5)) is None
    cv_small = compute_cavity_volume(small, np.full(len(small), 1.5), min_volume=0.0)
    assert cv_small is not None
    assert len(cv_small.voxels_3d) > 10

    # Hierarchical big + small cages are both detected with 0 exterior voxels between them
    shift_l = np.array([-10.0, 0.0, 0.0])
    shift_r = np.array([10.0, 0.0, 0.0])
    hier = np.vstack([_sphere(5.0) + shift_l, _sphere(3.2) + shift_r])
    cv_hier = compute_cavity_volume(hier, np.full(len(hier), 1.5))
    assert cv_hier is not None
    assert (cv_hier.voxels_3d[:, 0] < -5.0).any()
    assert (cv_hier.voxels_3d[:, 0] > 5.0).any()
    assert not (np.abs(cv_hier.voxels_3d[:, 0]) < 2.0).any()


def test_mol_surface_large_span_constant_scalar_selectors_and_hide_metals():
    """Verify 220A span, constant scalars, supercell/ghost selectors, and hide_metals atom_cmap remapping."""
    import networkx as nx

    from xyzrender.colors import palette_color
    from xyzrender.mol_surface import build_molecular_surface
    from xyzrender.scene import _hide_metals
    from xyzrender.surfaces import resolve_surface_nodes
    from xyzrender.types import STYLE_SOURCE, Molecule

    # Large span=220A molecule must not vanish
    ms_big = build_molecular_surface(
        np.array([[-110.0, 0.0, 0.0], [110.0, 0.0, 0.0]]),
        np.array([1.7, 1.7]),
    )
    assert ms_big.lobe is not None
    assert len(ms_big.lobe.loops) >= 2

    # Constant scalar maps to midpoint colour with 0 bands
    ms_const = build_molecular_surface(
        np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]),
        np.array([1.7, 1.7]),
        atom_scalars=np.array([5.0, 5.0]),
        palette="vik",
    )
    assert ms_const.lobe is not None
    assert ms_const.lobe.prop_base_color == palette_color("vik", 0.5).hex
    assert ms_const.lobe.prop_bands == []

    # Supercell STYLE_SOURCE replicas & ghost image=True exclusion & out-of-range string raises
    g = nx.Graph()
    g.add_node(0, symbol="C", position=(0.0, 0.0, 0.0))
    g.add_node(1, symbol="N", position=(2.0, 0.0, 0.0))
    g.add_node(2, symbol="N", position=(12.0, 0.0, 0.0), **{STYLE_SOURCE: 1})
    g.add_node(3, symbol="N", position=(-8.0, 0.0, 0.0), **{STYLE_SOURCE: 1}, image=True)
    assert resolve_surface_nodes("2", g) == (1, 2)
    assert resolve_surface_nodes([2], g) == (1, 2)
    with pytest.raises(ValueError, match="out of range"):
        resolve_surface_nodes("999", g)

    # _hide_metals remaps cfg.atom_cmap keys cleanly
    gm = nx.Graph()
    gm.add_node(0, symbol="Fe", atomic_number=26, position=(0.0, 0.0, 0.0))
    gm.add_node(1, symbol="C", atomic_number=6, position=(2.0, 0.0, 0.0))
    gm.add_node(2, symbol="O", atomic_number=8, position=(3.2, 0.0, 0.0))
    gm.add_edge(0, 1, bond_order=1.0)
    gm.add_edge(1, 2, bond_order=2.0)
    cfg = RenderConfig(atom_cmap={0: -1.0, 1: 0.25, 2: 0.75})
    res_mol = _hide_metals(Molecule(graph=gm), cfg)
    assert res_mol.graph.number_of_nodes() == 2
    assert cfg.atom_cmap == {0: 0.25, 1: 0.75}


def test_mo_esp_colors_and_config_principled_fixes():
    """Verify MO z-order, 3D ESP shell range, constant ESP, asymptotic ramps, and direct RenderConfig validation."""
    from xyzrender.colors import Color, palette_color, surface_shading_ramp
    from xyzrender.config import build_render_config
    from xyzrender.contours import LobeContour2D, lobe_effective_z
    from xyzrender.cube import CubeData
    from xyzrender.cube_surfaces import build_esp_surface, esp_isosurface_range
    from xyzrender.types import ESPParams

    # 1. MO lobe_effective_z preserves relative order of front lobes sharing an atom
    lobe_far = LobeContour2D(loops=[], phase="pos", z_depth=1.0, voxel_pos=np.array([[0.0, 0.0, 1.0]]))
    lobe_near = LobeContour2D(loops=[], phase="pos", z_depth=3.0, voxel_pos=np.array([[0.0, 0.0, 3.0]]))
    z_far = lobe_effective_z(lobe_far, np.array([[0.0, 0.0, 0.0]]), np.array([1.0]))
    z_near = lobe_effective_z(lobe_near, np.array([[0.0, 0.0, 0.0]]), np.array([1.0]))
    assert z_near > z_far > 0.0

    # 2. Dipolar 3D ESP shell range includes back hemisphere + constant ESP maps to midpoint
    n = 18
    ax = np.linspace(-3.0, 3.0, n)
    xx, yy, zz = np.meshgrid(ax, ax, ax, indexing="ij")
    dens = np.exp(-(xx**2 + yy**2 + zz**2) / 2.0).astype(np.float32)
    esp_dip = np.where(zz >= 0, -0.1, 0.5).astype(np.float32)
    steps = np.eye(3) * (6.0 / (n - 1))
    c_d = CubeData(atoms=[], origin=np.full(3, -3.0), steps=steps, grid_shape=(n, n, n), grid_data=dens, mo_index=None)
    c_e = CubeData(
        atoms=[], origin=np.full(3, -3.0), steps=steps, grid_shape=(n, n, n), grid_data=esp_dip, mo_index=None
    )
    rng = esp_isosurface_range(c_d, c_e, 0.2)
    assert rng is not None
    assert rng[0] < -0.05
    assert rng[1] > 0.45

    c_const = CubeData(
        atoms=[],
        origin=np.full(3, -3.0),
        steps=steps,
        grid_shape=(n, n, n),
        grid_data=np.full((n, n, n), 0.123, dtype=np.float32),
        mo_index=None,
    )
    s_const = build_esp_surface(c_d, c_const, ESPParams(isovalue=0.2), palette="vik", surface_style="banded")
    assert s_const.base_color == palette_color("vik", 0.5).hex
    assert s_const.esp_bands == []

    # 2b. Scale invariance: scaling ESP or molecular-surface scalars + explicit range by 1e-7 preserves bands
    from xyzrender.mol_surface import build_molecular_surface

    esp_grad = xx.astype(np.float32)
    c_e1 = CubeData(
        atoms=[], origin=np.full(3, -3.0), steps=steps, grid_shape=(n, n, n), grid_data=esp_grad, mo_index=None
    )
    c_e7 = CubeData(
        atoms=[],
        origin=np.full(3, -3.0),
        steps=steps,
        grid_shape=(n, n, n),
        grid_data=esp_grad * np.float32(1e-7),
        mo_index=None,
    )
    s_e1 = build_esp_surface(
        c_d, c_e1, ESPParams(isovalue=0.2), esp_range=(-2.0, 2.0), palette="vik", surface_style="banded"
    )
    s_e7 = build_esp_surface(
        c_d, c_e7, ESPParams(isovalue=0.2), esp_range=(-2e-7, 2e-7), palette="vik", surface_style="banded"
    )
    assert len(s_e1.esp_bands) > 0
    assert len(s_e7.esp_bands) == len(s_e1.esp_bands)

    pts2 = np.array([[-1.2, 0.0, 0.0], [1.2, 0.0, 0.0]])
    rads2 = np.array([1.7, 1.7])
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

    # 3. Asymptotic surface_shading_ramp preserves distinct bands on pastel & dark bases and respects sat_factor=0
    for col in ("lightblue", "lightsteelblue", "maroon", "darkgreen", "#222222"):
        assert len(set(surface_shading_ramp(col, 6))) == 6
    base_s = Color.from_str("steelblue").to_hls()[2]
    r0 = surface_shading_ramp("steelblue", 6, RenderConfig(saturation_shift_factor=0.0, hue_shift_factor=0.0))
    assert all(abs(Color.from_hex(h).to_hls()[2] - base_s) < 0.03 for h in r0)

    # 4. Direct RenderConfig validation catches invalid surface_style and surface_bands
    with pytest.raises(ValueError, match="Invalid surface_style"):
        build_render_config(RenderConfig(surface_style="bogus"), {})
    with pytest.raises(ValueError, match="surface_bands"):
        build_render_config(RenderConfig(surface_bands=1), {})


def test_cavity_immutability_wireframe_and_fast_sweeping():
    """Verify cavity voxel immutability across rotations, wireframe elevation contours, and fast-sweep convergence."""
    import math

    from xyzrender.mol_surface import _minimax_bottleneck_3d, compute_cavity_volume, project_cavity_surface

    # 1. CavityVolume3D.voxels_3d is read-only and never drifts across repeated rotations
    pts = []
    for k in range(80):
        z = 1.0 - 2.0 * (k + 0.5) / 80
        r = math.sqrt(max(0.0, 1.0 - z * z))
        phi = k * 2.399963229728653
        pts.append([4.2 * r * math.cos(phi), 4.2 * r * math.sin(phi), 4.2 * z])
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

    # 2. Wireframe cavity extracts interior elevation contours (not collapsed flat rim)
    ms_wire = project_cavity_surface(cv, surface_style="contour", surface_bands=6)
    assert ms_wire.lobe is not None
    assert ms_wire.lobe.mesh_iso_loops

    # 3. Tortuous open labyrinth (> nx+ny+nz path steps) converges to exterior clearance
    clear = np.full((7, 7, 7), -1.0, dtype=np.float32)
    # Carve a serpentine open corridor from exterior (0,1,1) winding back and forth across 5 z-layers
    path: list[tuple[int, int, int]] = [(0, 1, 1), (1, 1, 1)]
    for z in (1, 2, 3, 4, 5):
        xs = range(1, 6) if z % 2 == 1 else range(5, 0, -1)
        for x in xs:
            path.append((x, 1 if z % 2 == 1 else 5, z))
        if z < 5:
            end_x = 5 if z % 2 == 1 else 1
            ys = range(1, 6) if z % 2 == 1 else range(5, 0, -1)
            for y in ys:
                path.append((end_x, y, z))
            path.append((end_x, 5 if z % 2 == 1 else 1, z + 1))
    for i, j, k in path:
        clear[i, j, k] = 2.0
    bn = _minimax_bottleneck_3d(clear)
    assert float(bn[path[-1]]) == pytest.approx(2.0, abs=1e-5)


def test_contours_robustness_mo_weakref_and_supercell_hide_metals():
    """Verify negative-min oob_val, pad_and_contour_levels edge cases, MO cache reuse, and supercell+hide_metals."""
    import networkx as nx

    from xyzrender.contours import CropWindow, pad_and_contour_levels
    from xyzrender.cube import CubeData
    from xyzrender.cube_surfaces import _get_mo_lobe_batch, find_3d_lobes
    from xyzrender.raycast import raycast_cube_isosurface
    from xyzrender.scene import _hide_metals
    from xyzrender.surfaces import resolve_surface_nodes
    from xyzrender.types import STYLE_SOURCE, Molecule

    # 1. Negative-min cube raycast preserves full positive-iso silhouette (asymmetric oob_val)
    n = 16
    ax = np.linspace(-3.0, 3.0, n)
    xx, yy, zz = np.meshgrid(ax, ax, ax, indexing="ij")
    data = (np.exp(-(xx**2 + yy**2 + zz**2) / 1.5) - 0.5).astype(np.float32)
    cube = CubeData(
        atoms=[],
        origin=np.full(3, -3.0),
        steps=np.eye(3) * (6.0 / (n - 1)),
        grid_shape=(n, n, n),
        grid_data=data,
        mo_index=None,
    )
    rc = raycast_cube_isosurface(cube, 0.2, None, None, None, res=64)
    assert rc is not None
    assert rc.hit.any()
    assert np.isfinite(rc.z_front[rc.hit]).all()

    # 1a. Rotated boundary ESP sampling clamps voxel coordinates instead of returning false zeros
    box_cube = CubeData(
        atoms=[],
        origin=np.full(3, -3.0),
        steps=np.eye(3) * (6.0 / (n - 1)),
        grid_shape=(n, n, n),
        grid_data=np.ones((n, n, n), dtype=np.float32),
        mo_index=None,
    )
    esp42 = CubeData(
        atoms=[],
        origin=np.full(3, -3.0),
        steps=np.eye(3) * (6.0 / (n - 1)),
        grid_shape=(n, n, n),
        grid_data=np.full((n, n, n), 42.0, dtype=np.float32),
        mo_index=None,
    )
    ang = 0.6
    rot_oblique = np.array([[np.cos(ang), 0.0, np.sin(ang)], [0.0, 1.0, 0.0], [-np.sin(ang), 0.0, np.cos(ang)]])
    rc42 = raycast_cube_isosurface(box_cube, 0.5, rot_oblique, np.zeros(3), np.zeros(3), esp_cube=esp42, res=64)
    assert rc42 is not None
    assert rc42.esp_front is not None
    assert rc42.hit.any()
    assert np.allclose(rc42.esp_front[rc42.hit], 42.0, atol=1e-4)

    # 1b. Float32/float64 iso boundary (iso=0.002 where float(float32(iso)) > iso) never leaves z_front=NaN on hit
    from xyzrender.raycast import _eval_cell_cubic_corners

    iso_bnd = 0.002
    c_lo = np.array([np.nextafter(np.float32(iso_bnd), np.float32(0.0))], dtype=np.float32)
    c_hi = np.array([np.float32(0.01)], dtype=np.float32)
    h_b, zf_b, _ = _eval_cell_cubic_corners(
        c_lo,
        c_hi,
        c_lo,
        c_hi,
        c_lo,
        c_hi,
        c_lo,
        c_hi,
        np.array([0], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([0.5], dtype=np.float32),
        np.array([0.5], dtype=np.float32),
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

    # 2. pad_and_contour_levels handles unsorted, NaN, and empty thresholds gracefully
    field = np.zeros((12, 12), dtype=np.float32)
    field[3:9, 3:9] = 1.0
    field[5:7, 5:7] = 2.0
    crop = CropWindow(0, 12, 0, 12, 12)
    unsorted = pad_and_contour_levels(field, [1.5, 0.5, float("nan")], crop, min_perimeter=2.0)
    assert len(unsorted) == 3
    assert unsorted[0]
    assert unsorted[1]
    assert unsorted[2] == []
    assert pad_and_contour_levels(np.empty((0, 0), dtype=np.float32), [0.5], crop) == [[]]

    # 3. MO lobe batch reuses within an explicit operation cache without retaining global state
    tmp_cube = CubeData(
        atoms=[],
        origin=np.full(3, -3.0),
        steps=np.eye(3) * (6.0 / (n - 1)),
        grid_shape=(n, n, n),
        grid_data=(np.exp(-(xx**2 + yy**2 + zz**2) / 1.2)).astype(np.float32),
        mo_index=1,
    )
    from xyzrender.types import SurfaceCache

    lobes = find_3d_lobes(tmp_cube.grid_data, 0.2, steps=tmp_cube.steps)
    op_cache = SurfaceCache()
    b1 = _get_mo_lobe_batch(tmp_cube, 0.2, lobes, cache=op_cache)
    assert _get_mo_lobe_batch(tmp_cube, 0.2, lobes, cache=op_cache) is b1
    assert _get_mo_lobe_batch(tmp_cube, 0.2, lobes) is not b1

    # 4. _hide_metals remaps STYLE_SOURCE on supercell replicas so surf & atom_cmap still match
    g = nx.Graph()
    g.add_node(0, symbol="Fe", atomic_number=26, position=(0.0, 0.0, 0.0))
    g.add_node(1, symbol="N", atomic_number=7, position=(2.0, 0.0, 0.0))
    g.add_node(2, symbol="Fe", atomic_number=26, position=(10.0, 0.0, 0.0), **{STYLE_SOURCE: 0})
    g.add_node(3, symbol="N", atomic_number=7, position=(12.0, 0.0, 0.0), **{STYLE_SOURCE: 1})
    cfg = RenderConfig(atom_cmap={0: -1.0, 1: 0.5})
    out = _hide_metals(Molecule(graph=g), cfg)
    assert out.graph.number_of_nodes() == 2
    assert out.graph.nodes[1][STYLE_SOURCE] == 0
    assert cfg.atom_cmap == {0: 0.5}
    assert resolve_surface_nodes("2", out.graph) == (0, 1)
    assert resolve_surface_nodes([2], out.graph) == (0, 1)

    # 5. MOLobeBatch.lobe_corners_ang is immutable across repeated rotations (never drifts on MO/NCI GIFs)
    from xyzrender.raycast import prepare_mo_lobe_batch, raycast_cube_lobes

    lobe_cube = CubeData(
        atoms=[],
        origin=np.full(3, -3.0),
        steps=np.eye(3) * (6.0 / (n - 1)),
        grid_shape=(n, n, n),
        grid_data=(np.exp(-(xx**2 + yy**2 + zz**2) / 1.2)).astype(np.float32),
        mo_index=1,
    )
    lbs = find_3d_lobes(lobe_cube.grid_data, 0.2, steps=lobe_cube.steps)
    batch = prepare_mo_lobe_batch(lobe_cube, 0.2, [lb.flat_indices for lb in lbs], [lb.phase for lb in lbs])
    assert not batch.lobe_corners_ang.flags.writeable
    snap_corners = batch.lobe_corners_ang.copy()
    rc_a = raycast_cube_lobes(
        lobe_cube, batch, 0.2, rot_oblique, np.zeros(3), np.zeros(3), res=64, fixed_bounds=(-4.0, 4.0, -4.0, 4.0)
    )
    rc_b = raycast_cube_lobes(
        lobe_cube, batch, 0.2, rot_oblique, np.zeros(3), np.zeros(3), res=64, fixed_bounds=(-4.0, 4.0, -4.0, 4.0)
    )
    assert np.array_equal(batch.lobe_corners_ang, snap_corners)
    assert rc_a[0] is not None
    assert rc_b[0] is not None
    assert int(rc_a[0].hit.sum()) == int(rc_b[0].hit.sum()) > 0


def test_nci_pure_vector_mapped_avg_depth_and_gif_rot(tmp_path, nci_mol, nci_dens_cube, nci_grad_cube):
    """Unified pure-SVG NCI defaults to mapped colouring, interleaves via lobe_effective_z, and rotates in GIFs."""
    from xyzrender.api import render_gif
    from xyzrender.contours import lobe_effective_z
    from xyzrender.cube_surfaces import nci_lobe_svg_items
    from xyzrender.renderer import render_svg
    from xyzrender.types import SceneState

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
        assert "<clipPath" in svg

    # Tilted NCI lobe uses per-atom 2D occlusion constraints (lobe_effective_z) rather than raw mean z
    pos = np.array([nci_mol.graph.nodes[n]["position"] for n in nci_mol.graph.nodes()])
    rads = np.full(len(pos), 0.35)
    assert nci_last is not None
    items = nci_lobe_svg_items(nci_last, 0.7, 50.0, 0.0, 0.0, 400, 400, atom_pos=pos, atom_radii=rads)
    assert len(items) == len(nci_last.lobes)
    assert all(np.isfinite(lobe_effective_z(lb, pos, rads)) for lb in nci_last.lobes)

    gif_out = tmp_path / "nci_rot.gif"
    res = render_gif(
        STRUCTURES / "base-pair-dens.cube",
        nci=STRUCTURES / "base-pair-grad.cube",
        gif_rot="y",
        rot_frames=4,
        output=gif_out,
    )
    assert res.path.exists()
    assert res.path.stat().st_size > 0


def test_two_probe_3v_void_solid_wall_small_probe_and_long_tunnel(caplog):
    """Two-probe 3V cavity SDF preserves solid back walls, small-probe sub-chambers, and long tunnels."""
    from xyzrender.mol_surface import compute_cavity_volume

    # 1. Large open-mouth hollow sphere (R=10 A, mouth radius ~5 A, solid back wall at x=-10):
    # additive face-normal BC must NOT penetrate through the solid back wall (x < -10 + r_vdw)
    phi = np.linspace(0.05, np.pi - 0.05, 18)
    th = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    pp, tt = np.meshgrid(phi, th)
    pts = (
        np.column_stack(
            [np.sin(pp.ravel()) * np.cos(tt.ravel()), np.sin(pp.ravel()) * np.sin(tt.ravel()), np.cos(pp.ravel())]
        )
        * 10.0
    )
    # Open a circular mouth on the +x cap (x > 8.6)
    shell = pts[pts[:, 0] <= 8.6]
    caplog.clear()
    with caplog.at_level("INFO", logger="xyzrender.mol_surface"):
        cv_mouth = compute_cavity_volume(shell, np.full(len(shell), 1.7))
    assert cv_mouth is not None
    assert cv_mouth.approx_volume > 1500.0
    assert "Void cavity:" in caplog.text
    # Cavity must reach near the solid back inner wall (~ -8.3 A), proving zero exterior BC over-penetration!
    assert float(cv_mouth.voxels_3d[:, 0].min()) < -7.0
    assert float(cv_mouth.voxels_3d[:, 0].max()) <= 10.0

    # 2. Small explicit probe_radius=0.5 A preserves sub-chamber with clearance 0.8 A connected via 0.65 A neck
    # Build two enclosed spheres along x: chamber A at x=-4 (inner R=2.1), chamber B at x=+1.5 (inner R=0.8),
    # joined by an open tunnel along x in [-2.5, +1.0] of inner radius 0.65 (all walls r_vdw=1.5).
    grid_x = np.linspace(-8.0, 4.5, 26)
    grid_y = np.linspace(-4.5, 4.5, 19)
    grid_z = np.linspace(-4.5, 4.5, 19)
    gx, gy, gz = np.meshgrid(grid_x, grid_y, grid_z, indexing="ij")
    cand = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    r_a = np.linalg.norm(cand - np.array([-4.0, 0.0, 0.0]), axis=1)
    r_b = np.linalg.norm(cand - np.array([1.5, 0.0, 0.0]), axis=1)
    r_t = np.hypot(cand[:, 1], cand[:, 2])
    in_void = (r_a < 3.6) | (r_b < 2.3) | ((cand[:, 0] >= -4.0) & (cand[:, 0] <= 1.5) & (r_t < 2.15))
    near_shell = (
        ((r_a >= 3.6) & (r_a <= 5.0))
        | ((r_b >= 2.3) & (r_b <= 3.7))
        | ((cand[:, 0] >= -4.0) & (cand[:, 0] <= 1.5) & (r_t >= 2.15) & (r_t <= 3.5))
    )
    two_chamber = cand[near_shell & ~in_void]
    cv_small = compute_cavity_volume(two_chamber, np.full(len(two_chamber), 1.5), probe_radius=0.5, min_volume=0.0)
    assert cv_small is not None
    # Both chamber A (x ~ -4) and smaller chamber B (x > +0.8) must be retained!
    assert float(cv_small.voxels_3d[:, 0].min()) < -4.0
    assert float(cv_small.voxels_3d[:, 0].max()) > 1.0

    # 3. Symmetric D4h cage preserves zero centroid drift and scales smoothly past b_pk > 4.0 A
    d4h_pts = [[0.0, 0.0, 5.5], [0.0, 0.0, -5.5]]
    for ang in (0.0, 90.0, 180.0, 270.0):
        th = np.deg2rad(ang)
        for z in (-4.2, -2.8, -1.4, 0.0, 1.4, 2.8, 4.2):
            r = 5.0 - 0.12 * z * z
            d4h_pts.append([r * float(np.cos(th)), r * float(np.sin(th)), z])
    d4h = np.asarray(d4h_pts, dtype=float)
    d4h_rad = np.full(len(d4h), 1.7)
    cv_1x = compute_cavity_volume(d4h, d4h_rad)
    cv_2x = compute_cavity_volume(d4h * 2.0, d4h_rad)  # window escape radius > 4.0 A!
    assert cv_1x is not None
    assert cv_2x is not None
    assert float(np.linalg.norm(cv_1x.voxels_3d.mean(axis=0))) < 1e-6
    assert cv_2x.approx_volume > cv_1x.approx_volume * 3.0


def test_pore_cube_binary_and_sdf_spacings_auto_interleaved_dens(tmp_path, caffeine_dens_cube):
    """Non-enclosing .cube files (binary 0/1 & SDF) auto-smooth and depth-interleave via --dens."""
    from pathlib import Path

    import xyzrender as xr
    from xyzrender.cube import BOHR_TO_ANG, is_binary_grid, parse_cube, smooth_binary_cube
    from xyzrender.cube_surfaces import build_density_contours

    # Continuous enclosing QM density cube places z_depth strictly in front of all atoms
    assert is_binary_grid(caffeine_dens_cube.grid_data) is False
    assert smooth_binary_cube(caffeine_dens_cube, 0.001) is caffeine_dens_cube
    caff_dens = build_density_contours(caffeine_dens_cube, isovalue=0.001, color="#4a7fb5")
    caff_z = [pos[2] for _, pos in caffeine_dens_cube.atoms]
    assert caff_dens.lobes[0].z_depth > max(caff_z)

    # Build a 12-atom octahedral cage host around origin (R = 4.2 A, interior cavity R = 2.4 A)
    host_coords = np.array(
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

    def _write_pore_cube(path, step_ang: float, *, binary: bool) -> None:
        lo = -5.5
        n = round(11.0 / step_ang) + 1
        xs = lo + np.arange(n, dtype=float) * step_ang
        gx, gy, gz = np.meshgrid(xs, xs, xs, indexing="ij")
        r = np.sqrt(gx**2 + gy**2 + gz**2)
        grid = (r <= 2.4).astype(np.float32) if binary else (2.4 - r).astype(np.float32)
        orig_b = lo / BOHR_TO_ANG
        step_b = step_ang / BOHR_TO_ANG
        lines = [
            "synthetic pore cube",
            f"step={step_ang:.2f} A binary={binary}",
            f"{len(host_coords):5d} {orig_b:12.6f} {orig_b:12.6f} {orig_b:12.6f}",
            f"{n:5d} {step_b:12.6f} 0.0 0.0",
            f"{n:5d} 0.0 {step_b:12.6f} 0.0",
            f"{n:5d} 0.0 0.0 {step_b:12.6f}",
        ]
        for x, y, z in host_coords:
            lines.append(f"    6 6.0 {x / BOHR_TO_ANG:12.6f} {y / BOHR_TO_ANG:12.6f} {z / BOHR_TO_ANG:12.6f}")
        vals = grid.ravel()
        lines.extend(" ".join(f"{v:13.5e}" for v in vals[i : i + 6]) for i in range(0, vals.size, 6))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Test coarse (0.7 A) and fine (0.35 A) grid spacings for both binary 0/1 and continuous SDF cubes
    for sp in (0.7, 0.35):
        bin_cube = tmp_path / f"pore_bin_{sp:.2f}.cube"
        sdf_cube = tmp_path / f"pore_sdf_{sp:.2f}.cube"
        _write_pore_cube(bin_cube, sp, binary=True)
        _write_pore_cube(sdf_cube, sp, binary=False)

        from xyzrender.types import SurfaceCache

        parsed_bin = parse_cube(bin_cube)
        assert is_binary_grid(parsed_bin.grid_data) is True
        op_cache = SurfaceCache()
        sm = smooth_binary_cube(parsed_bin, 0.5, cache=op_cache)
        assert sm is not parsed_bin
        assert is_binary_grid(sm.grid_data) is False
        # Cached within an explicit operation cache on repeated call
        assert smooth_binary_cube(parsed_bin, 0.5, cache=op_cache) is sm

        # Non-enclosing cubes resolve z_depth strictly between back and front cage atoms
        dc_bin = build_density_contours(parsed_bin, isovalue=0.5, color="#cd853f")
        dc_sdf = build_density_contours(parse_cube(sdf_cube), isovalue=0.0, color="#cd853f")
        host_z_min, host_z_max = float(host_coords[:, 2].min()), float(host_coords[:, 2].max())
        assert host_z_min < dc_bin.lobes[0].z_depth < host_z_max
        assert host_z_min < dc_sdf.lobes[0].z_depth < host_z_max

        # Default iso (0.001) also works seamlessly on binary 0/1 and SDF cubes!
        svg_default_iso = str(xr.render(bin_cube, dens=True, cube_color="peru", orient=False, canvas_size=300))
        svg_bin = str(xr.render(bin_cube, dens=True, iso=0.5, cube_color="peru", orient=False, canvas_size=300))
        svg_sdf = str(xr.render(sdf_cube, dens=True, iso=0.0, cube_color="peru", orient=False, canvas_size=300))
        for svg_out in (svg_default_iso, svg_bin, svg_sdf):
            assert 'dens_clip_0)"' in svg_out
            # Depth-interleaved: back cage circles appear before the density clip, front circles after!
            clip_pos = svg_out.index('dens_clip_0)"')
            first_circle = svg_out.index("<circle ")
            last_circle = svg_out.rindex("<circle ")
            assert first_circle < clip_pos < last_circle

    # Enclosing QM density cube paints AFTER all atoms (front layer)
    caff_path = Path(__file__).parent.parent / "examples" / "structures" / "caffeine_dens.cube"
    svg_caff = str(xr.render(caff_path, dens=True, iso=0.002, orient=False, canvas_size=300))
    assert svg_caff.rindex("<circle ") < svg_caff.index('dens_clip_0)"')

    # Rotating 360° GIF of a binary pore cube stays interleaved across frames
    out_gif = tmp_path / "pore_dens_rot.gif"
    xr.render_gif(
        tmp_path / "pore_bin_0.70.cube",
        dens=True,
        iso=0.5,
        cube_color="peru",
        output=out_gif,
        gif_rot="y",
        rot_frames=4,
        gif_fps=10,
        canvas_size=200,
    )
    assert out_gif.is_file()
    assert out_gif.stat().st_size > 500


def test_binary_grid_and_anisotropic_edt_robustness():
    """H1/M2: is_binary_grid rejects cusps & narrow float64 ramps; edt_3d is exact on anisotropic & n>64 grids."""
    from xyzrender.cube import CubeData, edt_3d, is_binary_grid, smooth_binary_cube

    # Heavy-atom all-electron nuclear cusp: continuous [0..0.5] plus one 1e5 nuclear spike
    cusp = np.linspace(0.0, 0.5, 1000, dtype=np.float32).reshape(10, 10, 10)
    cusp[5, 5, 5] = 1e5
    assert is_binary_grid(cusp) is False

    # Narrow float64 range (would collapse to 2 values if cast to float32)
    narrow = np.linspace(1.0, 1.0 + 1e-8, 1000, dtype=np.float64).reshape(10, 10, 10)
    assert is_binary_grid(narrow) is False

    # True binary grid passes, and smooth_binary_cube only triggers when lo_max < isovalue < hi_min
    bin_arr = np.zeros((10, 10, 10), dtype=np.float32)
    bin_arr[3:7, 3:7, 3:7] = 1.0
    assert is_binary_grid(bin_arr) is True
    bin_cube = CubeData(
        atoms=[],
        origin=np.zeros(3),
        steps=np.diag([0.5, 1.0, 2.0]),
        grid_shape=(10, 10, 10),
        grid_data=bin_arr,
        mo_index=None,
    )
    assert smooth_binary_cube(bin_cube, 0.0) is bin_cube
    assert smooth_binary_cube(bin_cube, 1.0) is bin_cube
    assert smooth_binary_cube(bin_cube, 0.5) is not bin_cube

    # Anisotropic O(N) 3D EDT matches exact Euclidean distance, including grids with n > 64
    occ = np.zeros((70, 9, 7), dtype=bool)
    occ[12, 4, 3] = True
    sx, sy, sz = 0.4, 0.9, 1.7
    dist = edt_3d(occ, (sx, sy, sz))
    ii, jj, kk = np.indices(occ.shape)
    exact = np.sqrt(((ii - 12) * sx) ** 2 + ((jj - 4) * sy) ** 2 + ((kk - 3) * sz) ** 2)
    assert float(np.max(np.abs(dist - exact))) < 1e-4


def test_cavity_tight_dimer_and_unprimed_void_pose():
    """Tight dimer cavities both survive filtering and unprimed VoidParams pose never double-rotates."""
    import networkx as nx

    from xyzrender.mol_surface import compute_cavity_volume
    from xyzrender.surfaces import BoundSurface, recompute_surface
    from xyzrender.types import RenderConfig, SceneState, SurfaceCache, VoidParams
    from xyzrender.utils import RigidTransform, axis_angle_matrix

    dirs = np.array(
        [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)],
        dtype=float,
    )
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    # Two identical tiny cages (R=3.1 A, vdw=1.7 -> ~3.4 A^3 reported each) separated by 12 A
    cage_a = dirs * 3.1 + np.array([-6.0, 0.0, 0.0])
    cage_b = dirs * 3.1 + np.array([6.0, 0.0, 0.0])
    dimer_pos = np.vstack([cage_a, cage_b])
    dimer_rad = np.full(len(dimer_pos), 1.7)
    assert compute_cavity_volume(dimer_pos, dimer_rad, grid_n=40, min_volume=4.0) is None
    vol = compute_cavity_volume(dimer_pos, dimer_rad, grid_n=40, min_volume=2.0)
    assert vol is not None
    assert vol.approx_volume > 0.0
    assert vol.r_max > 0.0
    assert vol.n_cavities == 2

    # Unprimed recompute_surface with a non-identity pose must match static projection of rotated geometry
    host_pos = dirs * 5.0 + np.array([4.0, 0.0, 0.0])
    rot = axis_angle_matrix(np.array([0.0, 0.0, 1.0]), 90.0)
    pose = RigidTransform(rot, np.zeros(3), np.zeros(3))
    rot_pos = pose.points(host_pos)

    g_rot = nx.Graph()
    for i, p in enumerate(rot_pos):
        g_rot.add_node(i, symbol="C", position=tuple(float(v) for v in p))

    cfg_unprimed = RenderConfig(auto_orient=False)
    state_unprimed = SceneState()
    bound = BoundSurface(None, VoidParams(), pose)
    recompute_surface(bound, g_rot, cfg_unprimed, cache=SurfaceCache(), state=state_unprimed)
    assert len(state_unprimed.mol_surfaces) == 1
    ms = state_unprimed.mol_surfaces[0]
    # Center of rotated cage is at (0, +4, 0), NOT (-4, 0, 0) from double-rotating by 180 deg!
    cx_ms = 0.5 * (ms.x_min + ms.x_max)
    cy_ms = 0.5 * (ms.y_min + ms.y_max)
    assert abs(cx_ms) < 1.0
    assert abs(cy_ms - 4.0) < 1.0


def test_raycast_low_amplitude_signed_cube_preserved():
    """M1: small-amplitude signed cubes (iso=0, peak=0.005) are not shrunk/erased by oob_val."""
    from xyzrender.cube import BOHR_TO_ANG, CubeData
    from xyzrender.raycast import raycast_cube_isosurface

    n = 18
    step_ang = 0.4
    xs = (np.arange(n) - (n - 1) / 2.0) * step_ang
    gx, gy, gz = np.meshgrid(xs, xs, xs, indexing="ij")
    r = np.sqrt(gx**2 + gy**2 + gz**2)
    # Positive inside R=2.0 A with tiny peak 0.005, smoothly negative outside
    field = (0.005 * (1.0 - r / 2.0)).astype(np.float32)
    cube = CubeData(
        atoms=[],
        origin=np.full(3, xs[0] / BOHR_TO_ANG),
        steps=np.eye(3) * (step_ang / BOHR_TO_ANG),
        grid_shape=(n, n, n),
        grid_data=field,
        mo_index=None,
    )
    rc = raycast_cube_isosurface(cube, 0.0, None, None, None, res=60)
    assert rc is not None
    # Sphere area pi*2^2 / bounding square area should cover a substantial fraction of rays
    assert int(rc.hit.sum()) > 400


def test_standalone_compute_void_and_two_probe_void_params():
    """Standalone compute_void() and render(..., void=VoidParams(...)) support pyKVFinder-style two-probe config."""
    import networkx as nx

    import xyzrender as xr
    from xyzrender.types import Molecule, VoidParams

    dirs = np.array(
        [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)],
        dtype=float,
    )
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    g = nx.Graph()
    for i, p in enumerate(dirs * 5.0):
        g.add_node(i, symbol="C", position=tuple(float(v) for v in p))
    mol = Molecule(graph=g)

    # Standalone analysis (no rendering) in auto and explicit two-probe modes
    v_auto = xr.compute_void(mol)
    assert v_auto is not None
    assert v_auto.approx_volume > 20.0
    assert v_auto.n_cavities == 1

    v_2p = xr.compute_void(mol, probe=1.4, probe_out=4.0, trim=0.5)
    assert v_2p is not None
    assert v_2p.approx_volume > 20.0

    # Validation rejects probe >= probe_out
    with pytest.raises(ValueError, match="probe_out"):
        xr.compute_void(mol, probe=4.0, probe_out=4.0)

    # Probe alone is strictly inner rolling probe (paired with auto minimax outer sealing)
    v_in = xr.compute_void(mol, probe=1.4)
    assert v_in is not None
    assert v_in.approx_volume > 20.0

    # Render directly with VoidParams (no extra CLI/API flag blowup) and uniform exact opacity
    svg = str(
        xr.render(
            mol,
            void=VoidParams(color="teal", probe=1.4, probe_out=4.0),
            opacity=0.82,
            orient=False,
            canvas_size=260,
        )
    )
    assert "msurf_0" in svg
    assert 'opacity="0.820"' in svg


def test_generic_cube_and_cube_map_base_layer(tmp_path):
    """Base --cube / --cube-map layer handles single-sign, bipolar, binary, atomless, mapped-pore & GIFs."""
    import networkx as nx

    import xyzrender as xr
    from xyzrender.cube import BOHR_TO_ANG, CubeData
    from xyzrender.types import Molecule

    # 12-atom octahedral cage host (R=4.2 A, interior cavity R=2.3 A)
    host_coords = np.array(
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
    g = nx.Graph()
    for i, p in enumerate(host_coords):
        g.add_node(i, symbol="C", position=tuple(float(v) for v in p))
    mol = Molecule(graph=g)

    # Write host .xyz file for external --cube / --cube-map tests
    xyz_path = tmp_path / "cage.xyz"
    xyz_lines = [str(len(host_coords)), "octahedral cage"] + [f"C {x:.4f} {y:.4f} {z:.4f}" for x, y, z in host_coords]
    xyz_path.write_text("\n".join(xyz_lines) + "\n", encoding="utf-8")

    n = 19
    xs = np.linspace(-5.4, 5.4, n)
    step_ang = float(xs[1] - xs[0])
    gx, gy, gz = np.meshgrid(xs, xs, xs, indexing="ij")
    r = np.sqrt(gx**2 + gy**2 + gz**2)
    origin_b = np.full(3, xs[0] / BOHR_TO_ANG)
    steps_b = np.eye(3) * (step_ang / BOHR_TO_ANG)

    # 1. Arbitrary-level binary mask {10, 20} (atomless CubeData) auto-selects iso=15 & interleaves
    bin_grid = np.where(r <= 2.3, 20.0, 10.0).astype(np.float32)
    bin_cube = CubeData(
        atoms=[], origin=origin_b, steps=steps_b, grid_shape=(n, n, n), grid_data=bin_grid, mo_index=None
    )
    svg_bin = str(xr.render(mol, cube=bin_cube, cube_color="peru", orient=False, canvas_size=260))
    assert 'dens_clip_0)"' in svg_bin
    assert svg_bin.index("<circle ") < svg_bin.index('dens_clip_0)"') < svg_bin.rindex("<circle ")

    # 2. Synthetic linear property cube mapped onto internal pore cube -> depth-interleaved + colorbar!
    prop_grid = (0.1 * gx + 0.05 * gy).astype(np.float32)
    prop_cube = CubeData(
        atoms=[], origin=origin_b, steps=steps_b, grid_shape=(n, n, n), grid_data=prop_grid, mo_index=None
    )
    svg_map = str(
        xr.render(mol, cube=bin_cube, cube_map=prop_cube, cmap_palette="vik", cbar=True, orient=False, canvas_size=260)
    )
    assert 'esp_outer)"' in svg_map
    assert "<linearGradient" in svg_map  # colorbar rendered
    # Mapped internal pore drains BETWEEN back and front cage atoms!
    assert svg_map.index("<circle ") < svg_map.index('esp_outer)"') < svg_map.rindex("<circle ")

    # 3. Bipolar generic cube (spin/difference field +-0.2) via 2-color cube_color=("teal", "coral")
    bipolar_grid = (
        0.2 * np.exp(-((gx - 1.5) ** 2 + gy**2 + gz**2) / 1.4) - 0.2 * np.exp(-((gx + 1.5) ** 2 + gy**2 + gz**2) / 1.4)
    ).astype(np.float32)
    bipolar_cube = CubeData(
        atoms=[], origin=origin_b, steps=steps_b, grid_shape=(n, n, n), grid_data=bipolar_grid, mo_index=None
    )
    svg_bip = str(
        xr.render(mol, cube=bipolar_cube, iso=0.04, cube_color=("teal", "coral"), orient=False, canvas_size=260)
    )
    assert "mo_clip_0" in svg_bip
    assert "mo_clip_1" in svg_bip

    # 4. In-memory compute_void().cube composes directly with cube= and cube_map=
    cav = xr.compute_void(mol)
    assert cav is not None
    assert cav.cube is not None
    svg_cav_map = str(
        xr.render(
            mol, cube=cav.cube, iso=0.0, cube_map=prop_cube, cmap_palette="viridis", orient=False, canvas_size=240
        )
    )
    assert 'esp_outer)"' in svg_cav_map

    # 5. External .cube files on .xyz molecule + 360 deg GIF with cube_map
    def _save_atomless_cube(path, data):
        ob = origin_b
        sb = step_ang / BOHR_TO_ANG
        lines = [
            "synthetic cube",
            "test",
            f"    0 {ob[0]:12.6f} {ob[1]:12.6f} {ob[2]:12.6f}",
            f"{n:5d} {sb:12.6f} 0.0 0.0",
            f"{n:5d} 0.0 {sb:12.6f} 0.0",
            f"{n:5d} 0.0 0.0 {sb:12.6f}",
        ]
        vals = data.ravel()
        lines.extend(" ".join(f"{v:13.5e}" for v in vals[i : i + 6]) for i in range(0, vals.size, 6))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    pore_path = tmp_path / "pore.cube"
    prop_path = tmp_path / "prop.cube"
    _save_atomless_cube(pore_path, bin_grid)
    _save_atomless_cube(prop_path, prop_grid)

    out_gif = tmp_path / "cube_map_rot.gif"
    xr.render_gif(
        xyz_path,
        cube=pore_path,
        cube_map=prop_path,
        cmap_palette="vik",
        gif_rot="y",
        rot_frames=4,
        gif_fps=10,
        canvas_size=200,
        output=out_gif,
    )
    assert out_gif.is_file()
    assert out_gif.stat().st_size > 500

    # 6. Validation & exclusivity errors
    with pytest.raises(ValueError, match="mutually exclusive"):
        xr.render(mol, cube=bin_cube, dens=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        xr.render(mol, cube=bin_cube, cube_map=prop_cube, esp=prop_path)
    with pytest.raises(ValueError, match="cmap-palette"):
        xr.render(mol, cube=bin_cube, cube_map=prop_cube, cube_color=("teal", "coral"))
    with pytest.raises(ValueError, match="cmap-palette"):
        xr.render(mol, cube=bin_cube, cube_color="viridis")
    with pytest.raises(ValueError, match=r"1 color .* or 2 colors"):
        xr.render(mol, cube=bin_cube, cube_color=("red", "green", "blue"))
    with pytest.raises(ValueError, match="cube="):
        xr.render(mol, cube=True)


def test_surface_config_validation_and_error_messages(caffeine_mol):
    """Removed legacy keys, invalid nci_mode, bad ranges, and NaN/Inf numeric parameters raise clear ValueErrors."""
    from xyzrender.config import SurfaceOverrides, build_config, build_surface_params
    from xyzrender.surfaces import resolve_surface_nodes

    with pytest.raises(ValueError, match=r"Unrecognized config key\(s\): mo_blur, mo_upsample"):
        build_config({"mo_blur": 0.8, "mo_upsample": 3})

    with pytest.raises(ValueError, match="Unknown nci_mode: 'pixel'"):
        build_config({"nci_mode": "pixel"})

    cfg = build_config("default")
    with pytest.raises(ValueError, match="Unknown nci_mode: 'pixel'"):
        build_surface_params(cfg, SurfaceOverrides(nci_mode="pixel"), has_nci=True)

    with pytest.raises(ValueError, match="invalid atom range"):
        resolve_surface_nodes("1,5-2", caffeine_mol.graph)
    with pytest.raises(ValueError, match=">= 1"):
        resolve_surface_nodes("0", caffeine_mol.graph)

    with pytest.raises(ValueError, match="surf_probe"):
        build_config("default", surf_probe=float("nan"))
    with pytest.raises(ValueError, match="surface_gradient_strength"):
        build_config("default", surface_gradient_strength=float("inf"))


def test_surf_cmap_matches_legend_under_hide_metals():
    """Molecular surface scalar range preserves scene.legend bounds even when hide_metals removes extreme atoms."""
    import networkx as nx

    from xyzrender.appearance import bind_appearance
    from xyzrender.scene import _hide_metals
    from xyzrender.surfaces import _resolve_surf_scalars
    from xyzrender.types import Molecule, RenderConfig

    g = nx.Graph()
    g.add_node(0, symbol="Pd", position=(0.0, 0.0, 0.0))
    g.add_node(1, symbol="C", position=(2.0, 0.0, 0.0))
    g.add_node(2, symbol="C", position=(-2.0, 0.0, 0.0))
    g.add_edge(0, 1, bond_order=1.0)
    g.add_edge(0, 2, bond_order=1.0)

    cfg = RenderConfig(auto_orient=False, atom_cmap={0: 10.0, 1: 0.0, 2: 1.0})
    mol = Molecule(graph=g)
    legend = bind_appearance(mol.graph, cfg)
    assert legend is not None
    assert (legend.vmin, legend.vmax) == (0.0, 10.0)

    mol_hidden = _hide_metals(mol, cfg)
    nodes = sorted(mol_hidden.graph.nodes())
    scalars, s_range = _resolve_surf_scalars(mol_hidden.graph, nodes, cfg, legend=legend)
    assert scalars is not None
    assert s_range == (0.0, 10.0)


def test_nci_worker_cache_compact_and_paired_axis_refinement():
    """M3/L1: prime_nci_cache omits giant cubes/batches; paired NCI cubes stay shape-aligned across threshold."""
    from xyzrender.cube import BOHR_TO_ANG, CubeData
    from xyzrender.cube_surfaces import _prepare_nci_cubes, prime_nci_cache
    from xyzrender.types import NCIParams, SurfaceCache

    n = 12
    # Put axis-0 right on the 0.40 Bohr coarse threshold with a 1e-7 mismatch between grad and dens
    grad_steps = np.diag([0.4000001, 0.30, 0.30])
    dens_steps = np.diag([0.3999999, 0.30, 0.30])
    grad_arr = np.full((n, n, n), 1.0, dtype=np.float32)
    grad_arr[4:8, 4:8, 4:8] = 0.1
    dens_arr = np.zeros((n, n, n), dtype=np.float32)
    dens_arr[4:8, 4:8, 4:8] = -0.02

    atoms = [("C", (0.0, 0.0, 0.0)), ("O", (1.5 * BOHR_TO_ANG, 0.0, 0.0))]
    grad_cube = CubeData(
        atoms=atoms, origin=np.zeros(3), steps=grad_steps, grid_shape=(n, n, n), grid_data=grad_arr, mo_index=None
    )
    dens_cube = CubeData(
        atoms=atoms, origin=np.zeros(3), steps=dens_steps, grid_shape=(n, n, n), grid_data=dens_arr, mo_index=None
    )

    field_c, dens_r = _prepare_nci_cubes(grad_cube, dens_cube, 0.3, surface_mode="low_field")
    assert field_c.grid_shape == dens_r.grid_shape == (2 * n - 1, n, n)

    cache = SurfaceCache()
    prime_nci_cache(dens_cube, grad_cube, NCIParams(isovalue=0.3), cache)
    assert cache.nci_regions is not None
    assert not cache.nci_worker_data


def test_unified_cube_color_opacity_and_camera_rot(tmp_path, monkeypatch):
    """Unified cube_color, decoupled surf/void/nci opacities, and post-orient --rot camera rotation."""
    import sys
    from unittest.mock import patch

    import xyzrender as xr
    from xyzrender import api
    from xyzrender.align import parse_camera_rotation
    from xyzrender.cli import main as cli_main
    from xyzrender.config import SurfaceOverrides, build_config, build_surface_params
    from xyzrender.surfaces import build_mol_surface_params
    from xyzrender.types import VoidParams

    # 1. Unified cube_color across --mo, --dens, --esp, --nci-surf (including comma syntax & validation)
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

    with pytest.raises(ValueError, match="requires 2 colors"):
        build_surface_params(cfg, SurfaceOverrides(cube_color="teal"), has_mo=True)
    with pytest.raises(ValueError, match="takes 1 color"):
        build_surface_params(cfg, SurfaceOverrides(cube_color=("teal", "coral")), has_dens=True)
    with pytest.raises(ValueError, match="cmap-palette"):
        build_surface_params(cfg, SurfaceOverrides(cube_color="teal"), has_esp=True)
    with pytest.raises(ValueError, match="cmap-palette"):
        build_surface_params(cfg, SurfaceOverrides(cube_color="vik"), has_dens=True)
    with pytest.raises(ValueError, match="Cannot combine --nci-mode with --cube-color"):
        build_surface_params(cfg, SurfaceOverrides(cube_color="teal", nci_mode="avg"), has_nci=True)

    # 2. Honest per-layer opacity hierarchy: sole surface inherits --opacity; coexisting layers decouple
    caff_path = Path(__file__).parent.parent / "examples" / "structures" / "caffeine.xyz"
    mol = xr.load(caff_path, quick=True)
    cfg_sole = build_config("default", opacity=0.45)
    s_sole, _ = build_mol_surface_params(cfg_sole, mol.graph, surf=True, has_cube=False)
    assert s_sole is not None
    assert s_sole.opacity == pytest.approx(0.45)

    cfg_combo = build_config("default", opacity=0.95, surf_opacity=0.25, void_opacity=0.8)
    s_combo, v_combo = build_mol_surface_params(cfg_combo, mol.graph, surf=True, void=True, has_cube=True)
    assert s_combo is not None
    assert s_combo.opacity == pytest.approx(0.25)
    assert v_combo is not None
    assert v_combo.opacity == pytest.approx(0.80)

    # Explicit VoidParams.opacity beats config void_opacity
    _, v_explicit = build_mol_surface_params(cfg_combo, mol.graph, void=VoidParams(opacity=0.55), has_cube=True)
    assert v_explicit is not None
    assert v_explicit.opacity == pytest.approx(0.55)

    # Default NCI opacity is 0.90 (honest preset key, overridable by explicit opacity=)
    bp_dens = Path(__file__).parent.parent / "examples" / "structures" / "base-pair-dens.cube"
    bp_grad = Path(__file__).parent.parent / "examples" / "structures" / "base-pair-grad.cube"
    svg_nci_def = str(xr.render(bp_dens, nci=bp_grad, canvas_size=260))
    svg_nci_full = str(xr.render(bp_dens, nci=bp_grad, opacity=1.0, canvas_size=260))
    assert 'opacity="0.900"' in svg_nci_def
    assert 'opacity="1.000"' in svg_nci_full

    # 3. Camera rotation parser & composition order (x:-30,y:90 = R_y(90) @ R_x(-30))
    rot_m = parse_camera_rotation("x:-30,y:90")
    assert rot_m.shape == (3, 3)
    assert np.allclose(rot_m.T @ rot_m, np.eye(3), atol=1e-12)
    assert np.allclose(parse_camera_rotation(["x:-30", "y:90"]), rot_m, atol=1e-12)
    with pytest.raises(ValueError, match="Invalid rot"):
        parse_camera_rotation("bad")
    with pytest.raises(ValueError, match="Invalid rot axis"):
        parse_camera_rotation("w:30")

    # --rot works with --no-orient and overrides MO's default x:-30 tilt cleanly
    svg_raw = str(xr.render(mol, orient=False, canvas_size=240))
    svg_rot = str(xr.render(mol, orient=False, rot="y:90", canvas_size=240))
    assert svg_raw != svg_rot

    import re

    def _strip_ids(s: str) -> str:
        return re.sub(r"x[0-9a-f]{32}", "X", s)

    homo_path = Path(__file__).parent.parent / "examples" / "structures" / "caffeine_homo.cube"
    svg_mo_def = _strip_ids(str(xr.render(homo_path, mo=True, canvas_size=240)))
    svg_mo_x30 = _strip_ids(str(xr.render(homo_path, mo=True, rot="x:-30", canvas_size=240)))
    svg_mo_x0 = _strip_ids(str(xr.render(homo_path, mo=True, rot="x:0", canvas_size=240)))
    assert svg_mo_def == svg_mo_x30  # default MO tilt IS exactly x:-30
    assert svg_mo_def != svg_mo_x0  # rot="x:0" cleanly overrides it (does not stack)

    # 4. CLI guards: trailing input path after --cube-color & rejecting -I + --rot
    monkeypatch.setattr(
        sys, "argv", ["xyzrender", "--dens", "--cube-color", "teal", str(bp_dens), "-o", str(tmp_path / "a.svg")]
    )
    with patch.object(api, "render") as mock_render:
        cli_main()
    assert mock_render.call_args.kwargs["cube_color"] == ["teal"]

    monkeypatch.setattr(sys, "argv", ["xyzrender", str(caff_path), "-I", "--rot", "x:-30"])
    with pytest.raises(SystemExit):
        cli_main()


def test_flat_surface_depth_jump_creases_across_surface_types(caffeine_mol, caffeine_dens_cube, caffeine_esp_cube):
    """Flat outlined surfaces extract and emit Goodsell-style interior depth-jump creases cleanly."""
    from xyzrender import render
    from xyzrender.contours import CropWindow, extract_depth_creases
    from xyzrender.cube_surfaces import build_density_contours, build_esp_surface, dens_layers_svg, esp_surface_svg
    from xyzrender.mol_surface import build_molecular_surface, molecular_surface_svg
    from xyzrender.types import ESPParams

    # 1. Synthetic overlapping depth step produces interior crease chains; smooth ramp produces none
    crop = CropWindow(0, 40, 0, 40, 40)
    mask = np.zeros((40, 40), dtype=bool)
    mask[4:36, 4:36] = True
    z_step = np.where(np.arange(40)[None, :] < 20, 4.0, 0.0).astype(np.float32)
    z_step = np.broadcast_to(z_step, (40, 40)).copy()
    creases = extract_depth_creases(z_step, mask, crop, dz_jump=1.5)
    assert len(creases) >= 1
    assert all(ch.ndim == 2 and ch.shape[1] == 2 and len(ch) >= 2 for ch in creases)
    z_smooth = np.broadcast_to(np.linspace(0.0, 2.0, 40, dtype=np.float32)[None, :], (40, 40)).copy()
    assert extract_depth_creases(z_smooth, mask, crop, dz_jump=1.5) == []

    # 2. Pure flat stays crease-free; creased extracts clean occlusion creases & built-in ink outline
    pos = np.array([[0.0, 0.0, 5.0], [1.8, 0.0, 5.0], [0.9, 1.4, -2.0], [2.4, 1.4, -2.0]], dtype=float)
    rad = np.full(4, 2.2)
    ms_flat = build_molecular_surface(pos, rad, surface_style="flat", grid_res=90, outline_width=1.4)
    assert ms_flat.lobe is not None
    assert ms_flat.lobe.crease_lines == []

    ms_cr = build_molecular_surface(pos, rad, surface_style="creased", grid_res=90, outline_width=1.4)
    assert ms_cr.lobe is not None
    assert len(ms_cr.lobe.crease_lines) >= 1
    svg_outlined = "\n".join(molecular_surface_svg(ms_cr, 25.0, 0.0, 0.0, 400, 400))
    svg_no_outline = "\n".join(molecular_surface_svg(ms_cr, 25.0, 0.0, 0.0, 400, 400, outline_width=0.0))
    assert 'stroke-linecap="round"' in svg_outlined
    assert 'stroke-linecap="round"' not in svg_no_outline

    # Scalar-coloured creased --surf also populates & emits creases inside clipPath
    ms_sc = build_molecular_surface(
        pos, rad, atom_scalars=np.array([0.0, 0.3, 0.7, 1.0]), surface_style="creased", grid_res=90, outline_width=1.4
    )
    assert ms_sc.lobe is not None
    assert len(ms_sc.lobe.crease_lines) >= 1
    svg_sc = "\n".join(molecular_surface_svg(ms_sc, 25.0, 0.0, 0.0, 400, 400))
    assert 'stroke-linecap="round"' in svg_sc

    # 3. Creased density & ESP cubes build and render cleanly (and canvas-relative outline applies on render())
    dens_cr = build_density_contours(caffeine_dens_cube, 0.001, "#4682b4", surface_style="creased")
    assert dens_cr.lobes
    dens_svg = "\n".join(
        dens_layers_svg(dens_cr, 0.7, 40.0, 0.0, 0.0, 400, 400, surface_style="creased", outline_width=1.2)
    )
    assert "<path " in dens_svg

    esp_cr = build_esp_surface(caffeine_dens_cube, caffeine_esp_cube, ESPParams(), surface_style="creased")
    assert esp_cr.outer_loops
    esp_svg = "\n".join(esp_surface_svg(esp_cr, 40.0, 0.0, 0.0, 400, 400, 0.7, outline_width=1.2))
    assert "<clipPath" in esp_svg

    # Zero-flag default ink outline fires on render(..., surface_style="creased") at canvas-relative width
    import re

    svg_auto_cr = str(render(caffeine_mol, surf=True, surface_style="creased", orient=False))
    m_sw = re.search(r'fill="#4682b4"[^>]*stroke="#000000" stroke-width="([0-9.]+)"', svg_auto_cr)
    assert m_sw is not None
    assert 1.2 <= float(m_sw.group(1)) <= 1.6


def test_compute_void_enforces_min_volume_and_explicit_grid_n():
    """compute_void honors min_volume (with or without explicit probe) and explicit grid_n > 96."""
    import networkx as nx

    import xyzrender as xr
    from xyzrender.types import Molecule

    dirs = np.array(
        [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)],
        dtype=float,
    )
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    g = nx.Graph()
    for i, p in enumerate(dirs * 5.0):
        g.add_node(i, symbol="C", position=tuple(float(v) for v in p))
    mol = Molecule(graph=g)

    v_base = xr.compute_void(mol, grid_n=48)
    assert v_base is not None
    assert v_base.approx_volume > 20.0

    # High min_volume must return None — never restore rejected cavities, even with explicit probe.
    assert xr.compute_void(mol, min_volume=1000.0) is None
    assert xr.compute_void(mol, min_volume=1000.0, probe=0.5) is None

    # Threshold applies to the final reported (post-smoothing) volume: a threshold above approx_volume rejects it.
    assert xr.compute_void(mol, grid_n=48, min_volume=v_base.approx_volume + 1.0) is None
    v_cage = xr.compute_void(STRUCTURES / "pd_cage.xyz", atoms="1-138")
    assert v_cage is not None
    assert v_cage.approx_volume < 250.0
    assert xr.compute_void(STRUCTURES / "pd_cage.xyz", atoms="1-138", min_volume=250.0) is None

    # Explicit grid_n > 96 must genuinely refine spacing beyond the auto-supercell 96 cap.
    v_96 = xr.compute_void(mol, grid_n=96)
    v_128 = xr.compute_void(mol, grid_n=128)
    assert v_96 is not None
    assert v_128 is not None
    assert v_128.spacing < v_96.spacing * 0.85


def test_prime_cube_caches_skip_redundant_prepare_cube(monkeypatch, tmp_path):
    """prime_dens_cache/prime_esp_cache skip prepare_cube when unused and reuse prepared cubes across GIF frames."""
    import networkx as nx

    import xyzrender as xr
    import xyzrender.cube as cube_mod
    import xyzrender.cube_surfaces as cs_mod
    from xyzrender.cube import BOHR_TO_ANG, CubeData
    from xyzrender.types import ESPParams, Molecule, RenderConfig, SurfaceCache

    n = 16
    step_ang = 0.5
    xs = (np.arange(n) - (n - 1) / 2.0) * step_ang
    gx, gy, gz = np.meshgrid(xs, xs, xs, indexing="ij")
    mask = ((gx**2 + gy**2 + gz**2) <= 2.2**2).astype(np.float32)
    bin_cube = CubeData(
        atoms=[("C", (0.0, 0.0, 0.0))],
        origin=np.full(3, xs[0] / BOHR_TO_ANG),
        steps=np.eye(3) * (step_ang / BOHR_TO_ANG),
        grid_shape=(n, n, n),
        grid_data=mask,
        mo_index=None,
    )
    esp_cube = CubeData(
        atoms=[("C", (0.0, 0.0, 0.0))],
        origin=bin_cube.origin.copy(),
        steps=bin_cube.steps.copy(),
        grid_shape=(n, n, n),
        grid_data=(gx * 0.05).astype(np.float32),
        mo_index=None,
    )

    prep_calls = 0
    orig_prep = cs_mod.prepare_cube

    def _count_prep(*args, **kwargs):
        nonlocal prep_calls
        prep_calls += 1
        return orig_prep(*args, **kwargs)

    monkeypatch.setattr(cs_mod, "prepare_cube", _count_prep)

    # Non-schematic prime_dens_cache must not call prepare_cube at all.
    cs_mod.prime_dens_cache(bin_cube, 0.5, "banded", SurfaceCache())
    assert prep_calls == 0

    # ESP with explicit cmap_range + banded style needs neither _upper_dens nor _esp_range.
    cfg_explicit = RenderConfig(surface_style="banded", cmap_range=(-0.1, 0.1))
    cs_mod.prime_esp_cache(bin_cube, esp_cube, ESPParams(isovalue=0.5), cfg_explicit, SurfaceCache())
    assert prep_calls == 0

    # Inline multi-frame binary surface GIF runs edt_3d only once (2 calls: d_in + d_out) for all 4 frames.
    edt_calls = 0
    orig_edt = cube_mod.edt_3d

    def _count_edt(*args, **kwargs):
        nonlocal edt_calls
        edt_calls += 1
        return orig_edt(*args, **kwargs)

    monkeypatch.setattr(cube_mod, "edt_3d", _count_edt)
    import xyzrender.gif as gif_mod

    monkeypatch.setattr(
        gif_mod, "_collect_jobs", lambda _pool, fn, items, _total: [v for _, v in sorted(fn(x) for x in items)]
    )

    g = nx.Graph()
    g.add_node(0, symbol="C", position=(0.0, 0.0, 0.0))
    mol = Molecule(graph=g)
    gif_out = tmp_path / "bin_cube.gif"
    gif_res = xr.render_gif(
        mol, gif_rot="y", cube=bin_cube, iso=0.5, rot_frames=4, orient=False, canvas_size=120, output=gif_out
    )
    assert gif_res.path.read_bytes()[:6] == b"GIF89a"
    assert edt_calls == 2


def test_cavity_n_cavities_matches_final_smoothed_components():
    """n_cavities reflects surviving connected components after smoothing, not pre-smoothing candidates."""
    from xyzrender.contours import connected_components_3d_flat
    from xyzrender.mol_surface import compute_cavity_volume

    rng = np.random.default_rng(7)
    u = rng.normal(size=(80, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    big_cage = u * 4.2
    small_cage = u * 2.55 + np.array([12.0, 0.0, 0.0])
    pos = np.vstack([big_cage, small_cage])
    rad = np.full(len(pos), 1.7)

    # Without smoothing, both cages produce positive cavities; with smoothing, the tiny pocket vanishes.
    vol_raw = compute_cavity_volume(pos, rad, grid_n=64, smooth_sigma=0.0, min_volume=0.0)
    vol_smooth = compute_cavity_volume(pos, rad, grid_n=64, smooth_sigma=1.5, min_volume=0.0)
    vol_default = compute_cavity_volume(pos, rad, grid_n=64, smooth_sigma=1.5)
    assert vol_raw is not None
    assert vol_raw.n_cavities == 2
    for vol in (vol_smooth, vol_default):
        assert vol is not None
        assert vol.cube is not None
        actual_comps = len(connected_components_3d_flat(vol.cube.grid_data > 0.0))
        assert actual_comps == 1
        assert vol.n_cavities == actual_comps
